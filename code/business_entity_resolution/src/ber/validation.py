"""Fold assignment over Source-1 entities (shared by every notebook)."""
from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold

from .config import ARTIFACTS_DIR, N_FOLDS, SEED
from .io import load_ground_truth, load_source

FOLDS_PATH = ARTIFACTS_DIR / "folds_train.parquet"


def make_folds(n_folds: int = N_FOLDS, seed: int = SEED, save: bool = True) -> pl.DataFrame:
    """Stratified by country x match-count bucket (0..6+). Columns: source1_entity_id, country, n_true, fold."""
    gt = load_ground_truth("train")
    s1 = load_source("train", 1).select(pl.col("entity_id").alias("source1_entity_id"), "country")
    g = gt.join(s1, on="source1_entity_id").with_columns(pl.col("matches").list.len().alias("n_true"))
    strata = (g["country"] + "_" + g["n_true"].clip(0, 6).cast(pl.Utf8)).to_numpy()
    fold = np.zeros(g.height, dtype=np.int8)
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for i, (_, va) in enumerate(skf.split(np.zeros(len(strata)), strata)):
        fold[va] = i
    folds = g.select("source1_entity_id", "country", "n_true").with_columns(pl.Series("fold", fold))
    if save:
        folds.write_parquet(FOLDS_PATH)
    return folds


def load_folds() -> pl.DataFrame:
    return pl.read_parquet(FOLDS_PATH) if FOLDS_PATH.exists() else make_folds()


def stratified_sample(folds: pl.DataFrame, fold_list, n: int | None, seed: int = SEED) -> pl.DataFrame:
    """S1 rows of `fold_list`, sampled to about `n` with the same country x match-count mix.

    Every stratum (country, n_true clipped at 6) keeps the same share, so singletons and
    many-match entities are represented exactly as in the full data. n=None keeps all rows.
    """
    ids = folds.filter(pl.col("fold").is_in(list(fold_list)))
    if n is None or n >= ids.height:
        return ids
    frac = n / ids.height
    stratum = pl.concat_str([pl.col("country"), pl.col("n_true").clip(0, 6).cast(pl.Utf8)], separator="_")
    return (ids.with_columns(stratum.alias("_s"))
               .with_columns(pl.int_range(pl.len()).shuffle(seed).over("_s").alias("_r"),
                             pl.len().over("_s").alias("_n"))
               .filter(pl.col("_r") < (pl.col("_n") * frac).round())
               .drop("_s", "_r", "_n"))
