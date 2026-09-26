"""Rule-based baselines: the floor the ML matcher has to beat.

Two families, both scored with the exact leaderboard metric:

* exact rules: match every pool record of the same country whose normalised key columns are
  all equal to the S1's (e.g. name_skel + addr_norm). Scored from counts, so nothing is
  materialised: per S1, n_pred = pool records sharing its key, tp = true matches sharing it.
  A frequent key (a common name) predicts hundreds of records, which is exactly why exact
  name rules lose precision at full scale.
* fuzzy rules: thresholds on the matcher's features over the blocking candidates
  (e.g. addr_norm_tset >= t and same house number). Thresholds are tuned on one half of the
  validation S1s and reported on the other half, so the number is not optimistic.
"""
from __future__ import annotations

import itertools

import polars as pl

from .io import pairs_to_lists
from .metrics import fbeta_from_counts, macro_fbeta

EXACT_RULES = {
    "name_skel + addr_norm": ["name_skel", "addr_norm"],
    "name_skel + addr_num": ["name_skel", "addr_num"],
    "addr_norm": ["addr_norm"],
    "name_core": ["name_core"],
    "name_skel": ["name_skel"],
}


def exact_rule_score(s1: pl.DataFrame, pool: pl.DataFrame, truth: pl.DataFrame, keys: list) -> dict:
    """Macro F0.5 of 'match all same-country pool records with identical `keys`'.

    s1: normalised S1 rows to evaluate; truth: (source1_entity_id, matches) for those S1.
    A record with any empty key column predicts / is predicted nothing.
    """
    by = ["country", *keys]
    nonempty = pl.all_horizontal([pl.col(k).fill_null("") != "" for k in keys])
    counts = pool.filter(nonempty).group_by(by).agg(pl.len().alias("n_pred"))
    s1k = s1.select(pl.col("entity_id").alias("source1_entity_id"), *by)
    pred = (s1k.join(counts, on=by, how="left")
               .with_columns(pl.when(nonempty).then(pl.col("n_pred").fill_null(0)).otherwise(0).alias("n_pred")))
    pairs = truth.explode("matches").drop_nulls("matches").rename({"matches": "cand_id"})
    pk = pool.select(pl.col("entity_id").alias("cand_id"), *[pl.col(k).alias(k + "_r") for k in by])
    tp = (pairs.join(s1k, on="source1_entity_id").join(pk, on="cand_id")
               .filter(pl.all_horizontal([pl.col(k) == pl.col(k + "_r") for k in by]) & nonempty)
               .group_by("source1_entity_id").agg(pl.len().alias("tp")))
    pe = (truth.select("source1_entity_id", pl.col("matches").list.len().alias("n_true"))
               .join(pred.select("source1_entity_id", "n_pred"), on="source1_entity_id", how="left")
               .join(tp, on="source1_entity_id", how="left")
               .with_columns(pl.col("n_pred").fill_null(0), pl.col("tp").fill_null(0).cast(pl.Int64))
               .with_columns(fbeta_from_counts().alias("fbeta")))
    return {"rule": "exact: " + " + ".join(keys), "F0.5": pe["fbeta"].mean(),
            "micro_precision": pe["tp"].sum() / max(pe["n_pred"].sum(), 1),
            "micro_recall": pe["tp"].sum() / max(pe["n_true"].sum(), 1),
            "mean_pred_per_s1": pe["n_pred"].mean()}


def _nz(c: str) -> pl.Expr:
    return pl.col(c).fill_nan(None).fill_null(0)


FUZZY_RULES = {
    # name: (function of thresholds -> boolean expr over feature columns, threshold grid)
    "address similar + same house number": (
        lambda ta: (_nz("addr_norm_tset") >= ta) & (_nz("addr_first_num_eq") == 1),
        {"ta": [70, 80, 90, 95, 100]}),
    "address similar + name similar": (
        lambda ta, tn: (_nz("addr_norm_tset") >= ta) & (_nz("name_core_tset") >= tn),
        {"ta": [60, 70, 80, 90], "tn": [50, 60, 70, 80, 90]}),
    "above, or name very similar when the pool address is empty": (
        lambda ta, tn, te: ((_nz("addr_norm_tset") >= ta) & (_nz("name_core_tset") >= tn))
                           | ((_nz("pool_addr_empty") == 1) & (_nz("name_core_tset") >= te)),
        {"ta": [60, 70, 80, 90], "tn": [50, 60, 70, 80], "te": [85, 90, 95, 100]}),
    "best candidate of its S1 by sim_sum, above a floor": (
        lambda ts: (_nz("sim_sum_s1rank") == 1) & (_nz("sim_sum") >= ts),
        {"ts": [100, 120, 140, 160, 180]}),
}


def _score_rule(feats: pl.DataFrame, truth: pl.DataFrame, expr: pl.Expr) -> float:
    kept = feats.filter(expr).select("source1_entity_id", "cand_id")
    return macro_fbeta(truth, pairs_to_lists(kept, truth["source1_entity_id"], out="matches"))


def fuzzy_rule_scores(feats: pl.DataFrame, truth: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    """Tune each rule's thresholds on half of the S1s, report on the other half.

    feats: candidate pairs with feature columns (a notebook-12 validation shard concat);
    truth: (source1_entity_id, matches) for every evaluated S1, including those without candidates.
    """
    ids = truth.select("source1_entity_id").with_columns(
        (pl.col("source1_entity_id").hash(seed) % 2).alias("half"))
    halves = {h: truth.join(ids.filter(pl.col("half") == h), on="source1_entity_id", how="semi") for h in (0, 1)}
    fh = {h: feats.join(halves[h].select("source1_entity_id"), on="source1_entity_id", how="semi") for h in (0, 1)}
    rows = []
    for name, (fn, grid) in FUZZY_RULES.items():
        keys = list(grid)
        best = None
        for vals in itertools.product(*grid.values()):
            kw = dict(zip(keys, vals))
            s = _score_rule(fh[0], halves[0], fn(**kw))
            if best is None or s > best[0]:
                best = (s, kw)
        rows.append({"rule": "fuzzy: " + name, "thresholds": str(best[1]),
                     "F0.5 (tuning half)": best[0], "F0.5": _score_rule(fh[1], halves[1], fn(**best[1]))})
    return pl.DataFrame(rows).sort("F0.5", descending=True)
