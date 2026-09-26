"""Cached, normalised views of each split (parquet under ARTIFACTS_DIR)."""
import time

import polars as pl

from .config import ARTIFACTS_DIR
from .io import find_artifact, load_source
from .normalize import NORM_VERSION, normalize_frame


def normalized_source(split: str, source: int, refresh: bool = False) -> pl.DataFrame:
    path = ARTIFACTS_DIR / f"norm_{NORM_VERSION}_{split}_S{source}.parquet"
    cached = path if path.exists() else find_artifact(path.name)   # e.g. an attached notebook's output
    if cached is not None and not refresh:
        return pl.read_parquet(cached)
    t = time.time()
    df = normalize_frame(load_source(split, source))
    df.write_parquet(path)
    print(f"normalised {split} S{source}: {df.height:,} rows in {time.time() - t:.1f}s -> {path.name}")
    return df


def normalized_split(split: str, refresh: bool = False):
    """Returns (s1, pool) where pool = S2 ∪ S3 with a `src` column."""
    s1 = normalized_source(split, 1, refresh)
    pool = pl.concat([normalized_source(split, i, refresh).with_columns(pl.lit(f"S{i}").alias("src"))
                      for i in (2, 3)])
    return s1, pool
