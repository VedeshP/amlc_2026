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
                         chunk_s1: int = 100_000, verbose: bool = True) -> list:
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
        X = build_features(part, s1, pool)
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
