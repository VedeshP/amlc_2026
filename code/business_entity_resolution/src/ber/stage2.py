"""Stage 2: judge each candidate in the context of its S1's other candidates.

Stage 1 (GBDT + cross-encoder blend) scores every pair on its own. But an S1's true matches are all
noisy copies of the same business, so they resemble each other; a decoy is an edited copy and a
hard true match often resembles a confident one. Stage 2 adds, per pair:
  * group context of the stage-1 probability: rank in its S1, gap to the best, sum / count of
    confident candidates, number of candidates
  * support: name / address similarity to the S1's most probable OTHER candidates
    (max, probability-weighted mean, similarity to the single best one)
and a small LightGBM re-scores the S1's top-K candidates. It is trained on validation predictions
(out-of-sample for stage 1) with folds grouped by S1.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

TOP_K = 12        # candidates per S1 re-scored by stage 2
SUPPORT_K = 5     # most probable other candidates used as support


def group_features(pred: pl.DataFrame, col: str = "pb") -> pl.DataFrame:
    """pred: source1_entity_id, cand_id, <col>. Keeps each S1's TOP_K by <col> and adds context."""
    g = "source1_entity_id"
    d = (pred.with_columns(pl.col(col).rank("ordinal", descending=True).over(g).alias("rk"))
             .filter(pl.col("rk") <= TOP_K))
    x = pl.col(col)
    return d.with_columns(
        pl.col("rk").cast(pl.Float32),
        (x.max().over(g) - x).alias("gap_best"),
        x.sum().over(g).alias("sum_p"),
        (x >= 0.5).sum().over(g).cast(pl.Float32).alias("n_p50"),
        (x >= 0.9).sum().over(g).cast(pl.Float32).alias("n_p90"),
        pl.len().over(g).cast(pl.Float32).alias("n_top"),
        x.sort(descending=True).slice(1, 1).first().over(g).alias("p_second"),
    )


def _sim(a: pl.Series, b: pl.Series, scorer) -> np.ndarray:
    return process.cpdist(a.to_list(), b.to_list(), scorer=scorer, workers=-1, dtype=np.float32)


def support_features(d: pl.DataFrame, pool: pl.DataFrame, col: str = "pb") -> pl.DataFrame:
    """d: group_features output. pool: normalised pool (entity_id, name_core, addr_norm)."""
    g = "source1_entity_id"
    sup = d.filter(pl.col("rk") <= SUPPORT_K).select(g, pl.col("cand_id").alias("sup_id"), pl.col(col).alias("sup_p"),
                                                     pl.col("rk").alias("sup_rk"))
    pr = pool.select("entity_id", "name_core", "addr_norm")
    x = (d.select(g, "cand_id").join(sup, on=g).filter(pl.col("cand_id") != pl.col("sup_id"))
          .join(pr.rename({"entity_id": "cand_id", "name_core": "n1", "addr_norm": "a1"}), on="cand_id", how="left")
          .join(pr.rename({"entity_id": "sup_id", "name_core": "n2", "addr_norm": "a2"}), on="sup_id", how="left")
          .with_columns(pl.col("n1", "n2", "a1", "a2").fill_null("")))
    ns = _sim(x["n1"], x["n2"], fuzz.token_set_ratio)
    as_ = _sim(x["a1"], x["a2"], fuzz.token_set_ratio)
    ns[((x["n1"] == "") | (x["n2"] == "")).to_numpy()] = np.nan
    as_[((x["a1"] == "") | (x["a2"] == "")).to_numpy()] = np.nan
    x = x.select(g, "cand_id", "sup_p", "sup_rk").with_columns(pl.Series("ns", ns), pl.Series("as", as_))
    conf = pl.col("sup_p") >= 0.5
    w = pl.col("sup_p")
    agg = x.group_by(g, "cand_id").agg(
        pl.col("ns").filter(conf).max().alias("sup_name_max"),
        pl.col("as").filter(conf).max().alias("sup_addr_max"),
        ((pl.col("ns").fill_nan(None) * w).sum() / w.sum()).alias("sup_name_wmean"),
        ((pl.col("as").fill_nan(None) * w).sum() / w.sum()).alias("sup_addr_wmean"),
        pl.col("ns").sort_by("sup_rk").first().alias("sim_name_top1"),
        pl.col("as").sort_by("sup_rk").first().alias("sim_addr_top1"),
    )
    return d.join(agg, on=[g, "cand_id"], how="left")


def feature_cols(df: pl.DataFrame) -> list:
    skip = {"source1_entity_id", "cand_id", "label", "country", "src"}
    return [c for c in df.columns if c not in skip]


def build(pred: pl.DataFrame, pool: pl.DataFrame, col: str = "pb", chunk_s1: int = 150_000) -> pl.DataFrame:
    """Stage-2 table for every S1 in `pred`, built in S1 chunks (memory)."""
    ids = pred["source1_entity_id"].unique(maintain_order=True)
    out = []
    for i in range(0, len(ids), chunk_s1):
        part = pred.join(pl.DataFrame({"source1_entity_id": ids.slice(i, chunk_s1)}), on="source1_entity_id", how="semi")
        out.append(support_features(group_features(part, col), pool, col))
    df = pl.concat(out)
    return df.with_columns(pl.col(feature_cols(df)).cast(pl.Float32))


LGB_PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
              "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "verbose": -1, "seed": 42}


def cv_oof(df: pl.DataFrame, n_folds: int = 5, rounds: int = 600):
    """Out-of-fold stage-2 probabilities on labelled data (folds grouped by S1). Returns (oof, models)."""
    import lightgbm as lgb
    feats = feature_cols(df)
    X, y = df.select(feats).to_numpy(), df["label"].to_numpy()
    fold = (df["source1_entity_id"].hash(11) % n_folds).to_numpy()
    oof, models = np.zeros(len(y), dtype=np.float32), []
    for k in range(n_folds):
        tr, va = fold != k, fold == k
        m = lgb.train(LGB_PARAMS, lgb.Dataset(X[tr], y[tr], feature_name=feats), rounds,
                      valid_sets=[lgb.Dataset(X[va], y[va], feature_name=feats)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = m.predict(X[va], num_iteration=m.best_iteration)
        models.append(m)
    return oof, models


def predict(models, df: pl.DataFrame) -> np.ndarray:
    feats = models[0].feature_name()
    X = df.select(feats).to_numpy()
    return np.mean([m.predict(X, num_iteration=m.best_iteration) for m in models], axis=0).astype(np.float32)
