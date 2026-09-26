"""Loading source/ground-truth TSVs and writing submission files."""
from pathlib import Path

import polars as pl

from .config import DATA_DIR

SOURCE_SCHEMA = {"entity_id": pl.Utf8, "business_name": pl.Utf8,
                 "business_address": pl.Utf8, "country": pl.Utf8}


def read_tsv(path) -> pl.DataFrame:
    # quote_char=None: fields contain raw quotes; everything is read as string.
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)


def find_data_file(split: str, fname: str) -> Path:
    """Locate a dataset file whatever the folder layout (dataset/train/x.tsv, flat, nested...)."""
    root = Path(DATA_DIR)
    for p in (root / split / fname, root / fname):
        if p.exists():
            return p
    hits = sorted(root.rglob(fname))
    if not hits:
        raise FileNotFoundError(f"{fname} not found under {root}")
    return hits[0]


def load_source(split: str, source: int) -> pl.DataFrame:
    """Load one source ("train"/"test", 1/2/3). Nulls -> empty strings."""
    df = read_tsv(find_data_file(split, f"{split}_source{source}.tsv"))
    return df.with_columns(pl.col(c).fill_null("") for c in df.columns)


def load_sources(split: str) -> dict:
    """{'S1': df, 'S2': df, 'S3': df} for a split."""
    return {f"S{i}": load_source(split, i) for i in (1, 2, 3)}


def load_pool(split: str, sources=None) -> pl.DataFrame:
    """S2 and S3 concatenated, with a `src` column ('S2'/'S3')."""
    srcs = sources or load_sources(split)
    return pl.concat([srcs[s].with_columns(pl.lit(s).alias("src")) for s in ("S2", "S3")])


def load_ground_truth(split: str = "train") -> pl.DataFrame:
    """Ground truth as a list column: source1_entity_id, matches (list[str])."""
    gt = read_tsv(find_data_file(split, f"{split}_ground_truth.tsv"))
    return lists_from_tsv(gt, "matched_entity_ids", "matches")


def lists_from_tsv(df: pl.DataFrame, col: str, out: str) -> pl.DataFrame:
    """Comma-separated id string column -> list[str] column (empty/null -> [])."""
    return df.select(
        "source1_entity_id",
        pl.col(col).fill_null("").str.split(",")
        .list.eval(pl.element().filter(pl.element() != "")).alias(out),
    )


def explode_pairs(df: pl.DataFrame, list_col: str, out: str = "cand_id") -> pl.DataFrame:
    """List column -> long (source1_entity_id, out) pairs, dropping empty lists."""
    return (df.select("source1_entity_id", pl.col(list_col).alias(out))
              .explode(out).drop_nulls(out))


def pairs_to_lists(pairs: pl.DataFrame, s1_ids, id_col: str = "cand_id",
                   out: str = "ids") -> pl.DataFrame:
    """Long pairs -> one row per S1 id (all of s1_ids, empty list when none)."""
    agg = pairs.group_by("source1_entity_id").agg(pl.col(id_col).unique(maintain_order=True).alias(out))
    base = pl.DataFrame({"source1_entity_id": pl.Series(s1_ids, dtype=pl.Utf8)})
    return (base.join(agg, on="source1_entity_id", how="left")
                .with_columns(pl.col(out).fill_null(pl.lit([], dtype=pl.List(pl.Utf8)))))


def write_id_lists(df: pl.DataFrame, list_col: str, path, header_col: str):
    """Write the submission format: source1_entity_id <TAB> comma-joined ids."""
    out = df.select("source1_entity_id",
                    pl.col(list_col).list.join(",").alias(header_col))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(path, separator="\t", quote_style="never")


def check_id_lists(df: pl.DataFrame, list_col: str, s1_ids, pool_ids=None) -> list:
    """Mirror of the official validator rules. Returns a list of problems (empty = OK)."""
    problems = []
    ids = df["source1_entity_id"]
    if ids.n_unique() != df.height:
        problems.append(f"duplicate source1_entity_id rows: {df.height - ids.n_unique()}")
    missing = set(s1_ids) - set(ids.to_list())
    if missing:
        problems.append(f"missing S1 ids: {len(missing)}")
    extra = set(ids.to_list()) - set(s1_ids)
    if extra:
        problems.append(f"unknown S1 ids: {len(extra)}")
    lens = df[list_col].list.len()
    if (lens != df[list_col].list.unique().list.len()).any():
        problems.append("duplicate ids inside a list")
    flat = df[list_col].explode().drop_nulls()
    bad_prefix = flat.filter(~flat.str.starts_with("S2-") & ~flat.str.starts_with("S3-"))
    if bad_prefix.len():
        problems.append(f"non S2/S3 ids: {bad_prefix.len()}")
    if pool_ids is not None:
        unknown = flat.filter(~flat.is_in(pool_ids))
        if unknown.len():
            problems.append(f"ids not in test pool: {unknown.len()}")
    return problems


def write_matching_results(df, path, list_col="matches"):
    write_id_lists(df, list_col, path, "matched_entity_ids")


def write_candidate_pairs(df, path, list_col="candidates"):
    write_id_lists(df, list_col, path, "candidate_entity_ids")


def find_artifact(name: str):
    """First file called `name`: this run's ARTIFACTS_DIR, then attached Kaggle inputs
    (outputs of earlier notebooks). None if absent."""
    from .config import ARTIFACTS_DIR
    for root in (Path(ARTIFACTS_DIR), Path("/kaggle/input")):
        if root.exists():
            hits = sorted(root.rglob(name))
            if hits:
                return hits[0]
    return None


def find_artifacts(pattern: str) -> list:
    """All files matching a glob pattern (e.g. 'valid_*.parquet'), from the first root that has any."""
    from .config import ARTIFACTS_DIR
    for root in (Path(ARTIFACTS_DIR), Path("/kaggle/input")):
        if root.exists():
            hits = sorted(root.rglob(pattern))
            if hits:
                return hits
    return []
