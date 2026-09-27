"""Pairwise features for (S1, candidate) pairs, the matcher's input.

Inspired by the Foursquare Location Matching winners (GBDT on string similarities):
  * rapidfuzz scorers per field (ratio, partial, token_set, token_sort, WRatio, Jaro-Winkler,
    normalised Levenshtein): 2nd place used this family on every text column
  * set overlap (jaccard / containment) on tokens and address numbers
  * blocker scores and ranks (TF-IDF cosines, the 2nd place "tfidf" features)
  * per-S1 group statistics: max over the S1's candidates, gap to max, rank. 1st place's
    "similarity statistics using id as key" were among their strongest features.

Country is deliberately NOT a feature: France exists only in test.
All features are float32; missing = NaN (GBDTs handle it).
"""
from __future__ import annotations

import numpy as np
import polars as pl
from rapidfuzz import distance, fuzz, process

# fields from the normalised frames that the features read
PAIR_FIELDS = ["name_norm", "name_core", "name_skel", "addr_norm", "addr_num", "business_name"]

SCORERS = {
    "ratio": fuzz.ratio,
    "pratio": fuzz.partial_ratio,
    "tset": fuzz.token_set_ratio,
    "tsort": fuzz.token_sort_ratio,
    "wratio": fuzz.WRatio,
    "jw": distance.JaroWinkler.normalized_similarity,
    "lev": distance.Levenshtein.normalized_similarity,
}
# (field, scorers) - partial/WRatio are slower, so only where they help most
FIELD_SCORERS = {
    "name_norm": ["ratio", "tset", "tsort", "jw"],
    "name_core": ["ratio", "pratio", "tset", "tsort", "wratio", "jw", "lev"],
    "name_skel": ["ratio", "tset", "jw"],
    "addr_norm": ["ratio", "pratio", "tset", "tsort", "wratio", "jw", "lev"],
}
# features that also get per-S1 group statistics
GROUP_FEATURES = ["name_core_tset", "name_core_wratio", "addr_norm_tset", "addr_norm_wratio",
                  "name_skel_ratio", "addr_num_jacc", "blk_best_score", "sim_sum"]


def attach_fields(pairs: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame) -> pl.DataFrame:
    """Join normalised fields of both sides: `<field>_l` (S1) and `<field>_r` (pool)."""
    left = s1.select(pl.col("entity_id").alias("source1_entity_id"),
                     *[pl.col(f).fill_null("").alias(f + "_l") for f in PAIR_FIELDS])
    right = pool.select(pl.col("entity_id").alias("cand_id"),
                        *[pl.col(f).fill_null("").alias(f + "_r") for f in PAIR_FIELDS])
    return pairs.join(left, on="source1_entity_id", how="left").join(right, on="cand_id", how="left")


def _cpdist(a: pl.Series, b: pl.Series, scorer) -> np.ndarray:
    return process.cpdist(a.to_list(), b.to_list(), scorer=scorer, workers=-1, dtype=np.float32)


def _set_feats(df: pl.DataFrame, field: str, prefix: str) -> list:
    a = pl.col(f"{field}_l").str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    b = pl.col(f"{field}_r").str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    inter = a.list.set_intersection(b).list.len().cast(pl.Float32)
    la, lb = a.list.len().cast(pl.Float32), b.list.len().cast(pl.Float32)
    union = la + lb - inter
    return [
        inter.alias(f"{prefix}_inter"),
        pl.when(union > 0).then(inter / union).otherwise(None).alias(f"{prefix}_jacc"),
        pl.when(la > 0).then(inter / la).otherwise(None).alias(f"{prefix}_cont_l"),   # share of S1 tokens found
        pl.when(lb > 0).then(inter / lb).otherwise(None).alias(f"{prefix}_cont_r"),
        la.alias(f"{prefix}_ntok_l"), lb.alias(f"{prefix}_ntok_r"),
    ]


def blocker_columns(df: pl.DataFrame) -> tuple[list, list]:
    score_cols = [c for c in df.columns if c.endswith("_score") and c != "label"]
    rank_cols = [c for c in df.columns if c.endswith("_rank")]
    return score_cols, rank_cols


def build_features(pairs: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame) -> pl.DataFrame:
    """pairs: wide candidate table (source1_entity_id, cand_id, src, <blocker>_score/_rank[, label]).

    Returns the pair keys (+ label if present) and all feature columns.
    """
    df = attach_fields(pairs, s1, pool)
    feats = {}
    # 1. rapidfuzz scores (values 0..100 or 0..1; the scale does not matter for trees)
    for field, names in FIELD_SCORERS.items():
        a, b = df[f"{field}_l"], df[f"{field}_r"]
        empty = (a == "") | (b == "")
        for n in names:
            v = _cpdist(a, b, SCORERS[n])
            v[empty.to_numpy()] = np.nan
            feats[f"{field}_{n}"] = v
    # names without spaces: domain-style names ('brightindiamill.com') vs 'Bright (India) Mill'
    nosp_l = df["name_core_l"].str.replace_all(" ", "", literal=True)
    nosp_r = df["name_core_r"].str.replace_all(" ", "", literal=True)
    empty = ((nosp_l == "") | (nosp_r == "")).to_numpy()
    for n in ("ratio", "pratio"):
        v = _cpdist(nosp_l, nosp_r, SCORERS[n])
        v[empty] = np.nan
        feats[f"name_nosp_{n}"] = v
    df = df.with_columns(pl.Series(k, v) for k, v in feats.items())

    # 2. set overlap on tokens and address numbers; cheap string facts
    first_num = lambda c: pl.col(c).str.split(" ").list.first()
    df = df.with_columns(
        *_set_feats(df, "name_core", "name_core"),
        *_set_feats(df, "addr_norm", "addr"),
        *_set_feats(df, "addr_num", "addr_num"),
        pl.when((pl.col("addr_num_l") != "") & (pl.col("addr_num_r") != ""))
          .then((first_num("addr_num_l") == first_num("addr_num_r")).cast(pl.Float32))
          .alias("addr_first_num_eq"),
        (pl.col("addr_norm_r") == "").cast(pl.Float32).alias("pool_addr_empty"),
        pl.col("business_name_r").str.contains(r"[^\x00-\x7F]").cast(pl.Float32).alias("pool_name_native"),
        (pl.col("name_core_l") == pl.col("name_core_r")).cast(pl.Float32).alias("name_core_exact"),
        (pl.col("addr_norm_l") == pl.col("addr_norm_r")).cast(pl.Float32).alias("addr_exact"),
        pl.col("name_core_l").str.len_chars().cast(pl.Float32).alias("name_len_l"),
        pl.col("name_core_r").str.len_chars().cast(pl.Float32).alias("name_len_r"),
        pl.col("addr_norm_l").str.len_chars().cast(pl.Float32).alias("addr_len_l"),
        pl.col("addr_norm_r").str.len_chars().cast(pl.Float32).alias("addr_len_r"),
        (pl.col("src") == "S3").cast(pl.Float32).alias("is_s3"),
    )
    # postal codes: 5-digit (US/France) or 6-digit (India PIN) numbers in the address
    zip_l = pl.col("addr_num_l").str.extract(r"\b(\d{5,6})\b")
    zip_r = pl.col("addr_num_r").str.extract(r"\b(\d{5,6})\b")
    df = df.with_columns(
        pl.when(zip_l.is_not_null() & zip_r.is_not_null()).then((zip_l == zip_r).cast(pl.Float32)).alias("zip_eq"))

    # 3. blocker evidence
    score_cols, rank_cols = blocker_columns(pairs)
    df = df.with_columns(
        *[pl.col(c).cast(pl.Float32) for c in score_cols],
        *[pl.col(c).cast(pl.Float32) for c in rank_cols],
        pl.sum_horizontal([pl.col(c).is_not_null() for c in score_cols]).cast(pl.Float32).alias("n_blockers"),
        pl.max_horizontal([pl.col(c) for c in score_cols if not c.startswith("key_")] or [pl.lit(None)])
          .cast(pl.Float32).alias("blk_best_score"),
    )
    df = df.with_columns(
        (pl.col("name_core_tset").fill_nan(0).fill_null(0) + pl.col("addr_norm_tset").fill_nan(0).fill_null(0))
        .cast(pl.Float32).alias("sim_sum"))

    # 4. per-S1 group statistics (over all of the S1's candidates, both sources)
    grp = []
    for f in GROUP_FEATURES:
        x = pl.col(f).fill_nan(None)
        mx = x.max().over("source1_entity_id")
        grp += [
            mx.alias(f"{f}_s1max"),
            (x - mx).alias(f"{f}_s1gap"),
            x.rank("min", descending=True).over("source1_entity_id").cast(pl.Float32).alias(f"{f}_s1rank"),
            x.rank("min", descending=True).over("source1_entity_id", "src").cast(pl.Float32).alias(f"{f}_srcrank"),
        ]
    df = df.with_columns(
        *grp,
        pl.len().over("source1_entity_id").cast(pl.Float32).alias("s1_n_cands"),
        pl.len().over("source1_entity_id", "src").cast(pl.Float32).alias("s1_src_n_cands"),
    )

    raw = [f + s for f in PAIR_FIELDS for s in ("_l", "_r")]
    return df.drop([c for c in raw if c in df.columns])


def feature_names(df) -> list:
    """Numeric model inputs = everything except keys, label and raw text fields.

    `df`: a DataFrame, or a parquet schema (dict of column -> dtype)."""
    skip = {"source1_entity_id", "cand_id", "src", "label", "country"}
    raw = {f + s for f in PAIR_FIELDS for s in ("_l", "_r")}
    cols = df.columns if isinstance(df, pl.DataFrame) else list(df)
    return [c for c in cols if c not in skip and c not in raw]


def slim_inputs(df: pl.DataFrame) -> pl.DataFrame:
    """Only the columns build_features reads (a normalised frame also holds raw text)."""
    keep = ["entity_id", *PAIR_FIELDS]
    return df.select([c for c in keep if c in df.columns])


def build_feature_shards(cand: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame, out_dir, prefix: str,
                         chunk_s1: int = 100_000, verbose: bool = True, ctx=None) -> list:
    """build_features in chunks of S1 entities, each chunk written to its own parquet shard.

    Chunking by S1 is exact (group statistics only look inside one S1). Peak memory is one
    chunk, and the model later streams the shards (model.ShardIter), so the full feature matrix
    never has to fit in RAM. Features are float32. Returns the shard paths.
    """
    import gc
    import time
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s1, pool = slim_inputs(s1), slim_inputs(pool)
    ids = cand["source1_entity_id"].unique(maintain_order=True)
    paths, t = [], time.time()
    for i in range(0, len(ids), chunk_s1):
        part = cand.join(pl.DataFrame({"source1_entity_id": ids.slice(i, chunk_s1)}),
                         on="source1_entity_id", how="semi")
        X = build_features(part, s1, pool) if ctx is None else build_features_v3(part, s1, pool, *ctx)
        X = X.with_columns(pl.col(feature_names(X)).cast(pl.Float32))
        path = out_dir / f"{prefix}_{i // chunk_s1:03d}.parquet"
        X.write_parquet(path)
        paths.append(path)
        if verbose:
            print(f"  [{prefix}] shard {len(paths)}: {X.height:,} pairs ({time.time() - t:.0f}s)", flush=True)
        del X, part
        gc.collect()
    return paths


def shard_feature_names(paths) -> list:
    """Union of feature columns over shards, in first-seen order (a blocker can be absent in one)."""
    names = []
    for p in paths:
        for c in feature_names(pl.read_parquet_schema(p)):
            if c not in names:
                names.append(c)
    return names


# ---------------------------------------------------------------- v3 context ---
#
# Evidence from the train data (fold-0 error analysis):
#  * 26% of pool records belong to no S1: decoys = copies of a business with a changed legal
#    suffix, house number or an extra word. name_core deletes the suffix, so it is kept here
#    as a separate "legal form" signal.
#  * half the missed true pairs have an empty pool address and a name shared by several S1s:
#    "how many S1s carry this name" decides them (name frequency).
#  * renamed records get invented words ('Dovamira') that never occur in any S1 name.
#  * house numbers differ by typos in true pairs and by edits in decoys: numeric distance.

LEGAL_CANON = {
    "inc": "inc", "incorporated": "inc", "llc": "llc", "ltd": "ltd", "limited": "ltd", "limitet": "ltd",
    "limitid": "ltd", "li": "ltd", "corp": "corp", "corporation": "corp", "co": "co", "company": "co",
    "pvt": "pvt", "private": "pvt", "praivet": "pvt", "praibhet": "pvt", "piraivet": "pvt", "privet": "pvt",
    "prayvet": "pvt", "pra": "pvt", "pvtltd": "pvt", "llp": "llp", "elelpi": "llp", "eleelpi": "llp",
    "lp": "lp", "pllc": "pllc", "pc": "pc", "plc": "plc", "pa": "pa", "opc": "opc",
    "sarl": "sarl", "sas": "sas", "sasu": "sasu", "sa": "sa", "sci": "sci", "eurl": "eurl", "snc": "snc",
}


def _legal_set(col: str) -> pl.Expr:
    return (pl.col(col).str.split(" ").list.eval(pl.element().replace_strict(LEGAL_CANON, default=None))
              .list.drop_nulls().list.unique().list.sort())


def context_features(s1: pl.DataFrame, pool: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per-record frequency / novelty features over the WHOLE split (all S1, all pool records).

    Returns (ctx_s1 keyed by entity_id, ctx_pool keyed by entity_id). Computed once per split;
    counts are per country, so they work unchanged on France.
    """
    def cnt(df, key, name):
        return (df.filter(pl.col(key) != "").group_by("country", key).agg(pl.len().cast(pl.Float32).alias(name)))

    # name + legal form: separates same-named S1s ("Surya Power Pvt Ltd" vs "Surya Power LLP"); decides many
    # empty-address pool records, which almost always belong to one of the same-named S1s
    legal_key = _legal_set("name_norm").list.join(" ").alias("legal_key")
    s1n = s1.select("entity_id", "country", "name_core", "name_skel", "addr_norm", legal_key)
    pln = pool.select("entity_id", "country", "name_core", "name_skel", "addr_norm", legal_key)
    s1_nl = (s1n.filter(pl.col("name_core") != "").group_by("country", "name_core", "legal_key")
                .agg(pl.len().cast(pl.Float32).alias("c6")))
    s1_name, s1_skel, s1_addr = cnt(s1n, "name_core", "c1"), cnt(s1n, "name_skel", "c2"), cnt(s1n, "addr_norm", "c3")
    p_name, p_addr = cnt(pln, "name_core", "c4"), cnt(pln, "addr_norm", "c5")

    ctx_s1 = (s1n.join(s1_name, on=["country", "name_core"], how="left")
                 .join(s1_skel, on=["country", "name_skel"], how="left")
                 .join(s1_addr, on=["country", "addr_norm"], how="left")
                 .join(p_name, on=["country", "name_core"], how="left")
                 .join(s1_nl, on=["country", "name_core", "legal_key"], how="left")
                 .select("entity_id",
                         pl.col("c1").alias("s1_name_s1cnt"), pl.col("c2").alias("s1_skel_s1cnt"),
                         pl.col("c3").alias("s1_addr_s1cnt"), pl.col("c4").alias("s1_name_poolcnt"),
                         pl.col("c6").alias("s1_namelegal_s1cnt")))
    # vocabulary of words used in S1 names (per country): invented rename words are absent from it
    vocab = (s1n.select("country", pl.col("name_core").str.split(" ").alias("w")).explode("w")
                .filter(pl.col("w").str.len_chars() > 1).unique())
    ptok = (pln.select("entity_id", "country", pl.col("name_core").str.split(" ").alias("w")).explode("w")
               .filter(pl.col("w").str.len_chars() > 1))
    novel = (ptok.join(vocab.with_columns(pl.lit(1).alias("known")), on=["country", "w"], how="left")
                 .group_by("entity_id").agg((1 - pl.col("known").fill_null(0).mean()).cast(pl.Float32).alias("pool_novel_share"),
                                            pl.len().cast(pl.Float32).alias("pool_name_nword")))
    ctx_pool = (pln.join(s1_name, on=["country", "name_core"], how="left")
                   .join(s1_skel, on=["country", "name_skel"], how="left")
                   .join(s1_addr, on=["country", "addr_norm"], how="left")
                   .join(p_name, on=["country", "name_core"], how="left")
                   .join(p_addr, on=["country", "addr_norm"], how="left")
                   .join(novel, on="entity_id", how="left")
                   .join(s1_nl, on=["country", "name_core", "legal_key"], how="left")
                   .select("entity_id", pl.col("c6").alias("pool_namelegal_s1cnt"),
                           pl.col("c1").alias("pool_name_s1cnt"), pl.col("c2").alias("pool_skel_s1cnt"),
                           pl.col("c3").alias("pool_addr_s1cnt"), pl.col("c4").alias("pool_name_poolcnt"),
                           pl.col("c5").alias("pool_addr_poolcnt"), "pool_novel_share", "pool_name_nword"))
    return ctx_s1, ctx_pool


def add_v3_features(X: pl.DataFrame, raw: pl.DataFrame, ctx_s1: pl.DataFrame, ctx_pool: pl.DataFrame) -> pl.DataFrame:
    """X: build_features output; raw: (source1_entity_id, cand_id, name_norm_l/_r, addr_num_l/_r).
    Joined on the pair keys, so row order does not matter."""
    leg = raw.select(_legal_set("name_norm_l").alias("gl"), _legal_set("name_norm_r").alias("gr"))
    nl, nr = leg["gl"].list.len().to_numpy().copy(), leg["gr"].list.len().to_numpy().copy()
    inter = leg.select(pl.col("gl").list.set_intersection("gr").list.len())["gl"].to_numpy()
    a = raw["addr_num_l"].str.split(" ").list.first().fill_null("")
    b = raw["addr_num_r"].str.split(" ").list.first().fill_null("")
    both = ((a != "") & (b != "")).to_numpy()
    ai = a.str.extract(r"^(\d+)").cast(pl.Float64, strict=False).to_numpy()
    bi = b.str.extract(r"^(\d+)").cast(pl.Float64, strict=False).to_numpy()
    absdiff = np.abs(ai - bi)
    lev = _cpdist(a, b, distance.Levenshtein.distance)
    lev[~both] = np.nan
    prefix = (a.str.starts_with(b) | b.str.starts_with(a)).cast(pl.Float32).to_numpy().copy()
    prefix[~both] = np.nan
    f = raw.select("source1_entity_id", "cand_id").with_columns(
        pl.Series("legal_n_l", nl, dtype=pl.Float32), pl.Series("legal_n_r", nr, dtype=pl.Float32),
        pl.Series("legal_same", (nl > 0) & (nr > 0) & (inter == nl) & (inter == nr), dtype=pl.Float32),
        pl.Series("legal_conflict", (nl > 0) & (nr > 0) & (inter == 0), dtype=pl.Float32),
        pl.Series("legal_added", (nl == 0) & (nr > 0), dtype=pl.Float32),
        pl.Series("num_absdiff", np.minimum(absdiff, 1e6), dtype=pl.Float32),
        pl.Series("num_reldiff", absdiff / np.maximum(np.maximum(ai, bi), 1), dtype=pl.Float32),
        pl.Series("num_lev", lev, dtype=pl.Float32),
        pl.Series("num_prefix", prefix, dtype=pl.Float32),
    )
    X = (X.join(f, on=["source1_entity_id", "cand_id"], how="left")
          .join(ctx_s1.rename({"entity_id": "source1_entity_id"}), on="source1_entity_id", how="left")
          .join(ctx_pool.rename({"entity_id": "cand_id"}), on="cand_id", how="left"))
    # ambiguity of the pair: how many S1s could claim a record with this name
    return X.with_columns(
        (pl.col("pool_name_s1cnt").fill_null(0) == 1).cast(pl.Float32).alias("pool_name_unique_s1"),
        (pl.col("pool_namelegal_s1cnt").fill_null(0) == 1).cast(pl.Float32).alias("pool_namelegal_unique_s1"),
        # the pool record's name+legal form points to exactly one S1 and it is this one
        ((pl.col("pool_namelegal_s1cnt").fill_null(0) == 1) & (pl.col("legal_same") == 1)).cast(pl.Float32)
        .alias("namelegal_unique_match"),
        (pl.col("pool_novel_share") * (1 - pl.col("addr_norm_tset").fill_nan(None).fill_null(0) / 100))
        .cast(pl.Float32).alias("novel_x_addrdiff"),
    )


def build_features_v3(pairs: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame,
                      ctx_s1: pl.DataFrame, ctx_pool: pl.DataFrame) -> pl.DataFrame:
    """v2 features + v3 decoy / frequency / novelty features (same row order as build_features)."""
    X = build_features(pairs, s1, pool)
    raw = attach_fields(pairs.select("source1_entity_id", "cand_id"), s1, pool).select(
        "source1_entity_id", "cand_id", "name_norm_l", "name_norm_r", "addr_num_l", "addr_num_r")
    return add_v3_features(X, raw, ctx_s1, ctx_pool)
