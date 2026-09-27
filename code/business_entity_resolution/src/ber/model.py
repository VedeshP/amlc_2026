"""Pair classifier: XGBoost (CUDA when available, else CPU hist)."""
from __future__ import annotations

import json
import time

import numpy as np
import polars as pl
import xgboost as xgb


def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


DEFAULT_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": ["logloss", "aucpr"],
    "tree_method": "hist",
    "max_depth": 8,
    "learning_rate": 0.08,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_lambda": 1.0,
    "max_bin": 256,
    "seed": 42,
}


def best_iteration(booster):
    """None when training ran without early stopping."""
    try:
        return int(booster.best_iteration)
    except (AttributeError, TypeError, ValueError):
        return None


def to_matrix(df: pl.DataFrame, features: list) -> np.ndarray:
    """float32 matrix in `features` order; a feature missing from df (e.g. a blocker that proposed
    nothing in this chunk) becomes a NaN column instead of an error."""
    cols = [pl.col(c).cast(pl.Float32) if c in df.columns else pl.lit(None, dtype=pl.Float32).alias(c)
            for c in features]
    return df.select(cols).to_numpy()


def train_xgb(train: pl.DataFrame, valid: pl.DataFrame | None, features: list, params: dict | None = None,
              num_boost_round: int = 2000, early_stopping_rounds: int = 100, verbose_eval: int = 100,
              quantile: bool = False):
    """quantile=True builds xgb.QuantileDMatrix (features pre-binned, ~1 byte per value instead of 4):
    needed to fit tens of millions of pairs in Kaggle RAM / T4 memory."""
    p = {**DEFAULT_PARAMS, **(params or {}), "device": _device()}
    t = time.time()
    X = to_matrix(train, features)
    y = train["label"].to_numpy()
    if quantile:
        dtr = xgb.QuantileDMatrix(X, label=y, feature_names=features, max_bin=p.get("max_bin", 256))
    else:
        dtr = xgb.DMatrix(X, label=y, feature_names=features)
    del X
    evals = [(dtr, "train")]
    if valid is not None:
        Xv, yv = to_matrix(valid, features), valid["label"].to_numpy()
        dva = (xgb.QuantileDMatrix(Xv, label=yv, feature_names=features, ref=dtr) if quantile
               else xgb.DMatrix(Xv, label=yv, feature_names=features))
        del Xv
        evals.append((dva, "valid"))
    booster = xgb.train(p, dtr, num_boost_round=num_boost_round, evals=evals,
                        early_stopping_rounds=early_stopping_rounds if valid is not None else None,
                        verbose_eval=verbose_eval)
    print(f"trained on {train.height:,} pairs in {time.time() - t:.0f}s (device={p['device']}, "
          f"best_iteration={best_iteration(booster)})")
    return booster


class ShardIter(xgb.DataIter):
    """Streams parquet feature shards into XGBoost one at a time.

    With xgb.QuantileDMatrix, each shard is binned into 1-byte histogram indices as it arrives,
    so peak RAM is one shard, not the full float32 matrix (which crashed notebook 05).
    """

    def __init__(self, paths, features: list, label: str | None = "label"):
        self.paths, self.features, self.label, self._i = list(paths), features, label, 0
        super().__init__()

    def next(self, input_data):
        if self._i == len(self.paths):
            return False
        df = pl.read_parquet(self.paths[self._i])
        kw = {"label": df[self.label].to_numpy()} if self.label else {}
        input_data(data=to_matrix(df, self.features), feature_names=self.features, **kw)
        self._i += 1
        return True

    def reset(self):
        self._i = 0


def train_xgb_shards(train_paths, valid_paths, features: list, params: dict | None = None,
                     num_boost_round: int = 3000, early_stopping_rounds: int = 150, verbose_eval: int = 100):
    """Like train_xgb, but from feature shards on disk (memory-safe for tens of millions of pairs)."""
    p = {**DEFAULT_PARAMS, **(params or {}), "device": _device()}
    t = time.time()
    dtr = xgb.QuantileDMatrix(ShardIter(train_paths, features), max_bin=p.get("max_bin", 256))
    evals = [(dtr, "train")]
    if valid_paths:
        evals.append((xgb.QuantileDMatrix(ShardIter(valid_paths, features), ref=dtr,
                                          max_bin=p.get("max_bin", 256)), "valid"))
    print(f"quantised matrices built in {time.time() - t:.0f}s: train {dtr.num_row():,} x {dtr.num_col()}")
    booster = xgb.train(p, dtr, num_boost_round=num_boost_round, evals=evals,
                        early_stopping_rounds=early_stopping_rounds if valid_paths else None,
                        verbose_eval=verbose_eval)
    print(f"trained in {time.time() - t:.0f}s (device={p['device']}, best_iteration={best_iteration(booster)})")
    return booster


def predict_shards(booster, paths, features: list, keep=("source1_entity_id", "cand_id", "label")) -> pl.DataFrame:
    """Predict every shard; returns the key columns (+ label if present) and `p`."""
    out = []
    for path in paths:
        df = pl.read_parquet(path)
        out.append(df.select([c for c in keep if c in df.columns])
                     .with_columns(pl.Series("p", predict(booster, df, features), dtype=pl.Float32)))
        del df
    return pl.concat(out)


def predict(booster, df: pl.DataFrame, features: list, batch: int = 2_000_000) -> np.ndarray:
    out = []
    bi = best_iteration(booster)
    it = (0, bi + 1) if bi is not None else (0, 0)
    for i in range(0, df.height, batch):
        d = xgb.DMatrix(to_matrix(df.slice(i, batch), features), feature_names=features)
        out.append(booster.predict(d, iteration_range=it))
    return np.concatenate(out) if out else np.array([], dtype=np.float32)


def importance(booster, top: int = 40) -> pl.DataFrame:
    g = booster.get_score(importance_type="gain")
    return pl.DataFrame({"feature": list(g), "gain": list(g.values())}).sort("gain", descending=True).head(top)


def save(booster, features: list, path):
    booster.save_model(str(path))
    with open(str(path) + ".features.json", "w") as f:
        json.dump(features, f)


def load(path):
    b = xgb.Booster()
    b.load_model(str(path))
    with open(str(path) + ".features.json") as f:
        return b, json.load(f)
