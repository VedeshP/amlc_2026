"""Exact reimplementation of the leaderboard metric plus blocking diagnostics.

Per Source-1 entity:
  truth empty & pred empty      -> 1.0
  truth empty & pred non-empty  -> 0.0
  truth non-empty & pred empty  -> 0.0
  otherwise                     -> F_beta(P, R), P = tp/|pred|, R = tp/|truth|
Score = mean over ALL Source-1 entities in the evaluation set.
"""
import polars as pl

from .config import BETA


def _per_entity(truth: pl.DataFrame, pred: pl.DataFrame, beta: float,
                truth_col: str, pred_col: str) -> pl.DataFrame:
    b2 = beta * beta
    df = truth.select("source1_entity_id", pl.col(truth_col).alias("_t")).join(
        pred.select("source1_entity_id", pl.col(pred_col).alias("_p")),
        on="source1_entity_id", how="left")
    empty = pl.lit([], dtype=pl.List(pl.Utf8))
    df = df.with_columns(pl.col("_p").fill_null(empty).list.unique(),
                         pl.col("_t").list.unique())
    df = df.with_columns(
        pl.col("_t").list.len().alias("n_true"),
        pl.col("_p").list.len().alias("n_pred"),
        pl.col("_t").list.set_intersection("_p").list.len().alias("tp"),
    )
    prec = pl.col("tp") / pl.col("n_pred")
    rec = pl.col("tp") / pl.col("n_true")
    f = ((1 + b2) * prec * rec / (b2 * prec + rec)).fill_nan(0.0)
    return df.with_columns(
        pl.when((pl.col("n_true") == 0) & (pl.col("n_pred") == 0)).then(1.0)
          .when((pl.col("n_true") == 0) | (pl.col("n_pred") == 0) | (pl.col("tp") == 0)).then(0.0)
          .otherwise(f).alias("fbeta"),
        pl.when(pl.col("n_pred") > 0).then(prec).alias("precision"),
        pl.when(pl.col("n_true") > 0).then(rec).alias("recall"),
    ).drop("_t", "_p")


def per_entity_scores(truth, pred, beta=BETA, truth_col="matches", pred_col="matches"):
    """Per-S1 table: n_true, n_pred, tp, precision, recall, fbeta."""
    return _per_entity(truth, pred, beta, truth_col, pred_col)


def macro_fbeta(truth, pred, beta=BETA, truth_col="matches", pred_col="matches") -> float:
    """Leaderboard score. `truth` defines the evaluation set of S1 ids."""
    return float(_per_entity(truth, pred, beta, truth_col, pred_col)["fbeta"].mean())


def score_report(truth, pred, beta=BETA, truth_col="matches", pred_col="matches",
                 by: pl.DataFrame = None) -> dict:
    """Macro F-beta plus breakdown (singletons vs non-singletons, optional group col).

    `by`: optional DataFrame(source1_entity_id, <group>) e.g. country.
    """
    pe = _per_entity(truth, pred, beta, truth_col, pred_col)
    rep = {
        "fbeta": pe["fbeta"].mean(),
        "fbeta_singletons": pe.filter(pl.col("n_true") == 0)["fbeta"].mean(),
        "fbeta_non_singletons": pe.filter(pl.col("n_true") > 0)["fbeta"].mean(),
        "singleton_share": (pe["n_true"] == 0).mean(),
        "pred_empty_share": (pe["n_pred"] == 0).mean(),
        "micro_precision": pe["tp"].sum() / max(pe["n_pred"].sum(), 1),
        "micro_recall": pe["tp"].sum() / max(pe["n_true"].sum(), 1),
    }
    if by is not None:
        g = by.columns[1]
        rep["by_" + g] = (pe.join(by, on="source1_entity_id", how="left")
                            .group_by(g).agg(pl.col("fbeta").mean(), pl.len())
                            .sort(g).to_dicts())
    return rep


# ---------------------------------------------------------------- blocking ---

def blocking_report(truth, cand, beta=BETA, truth_col="matches", cand_col="candidates",
                    n_pool: int = None) -> dict:
    """Quality of a candidate set.

    pair_recall      : share of true pairs that survive blocking (micro).
    entity_full_recall: share of non-singleton S1 whose whole match set survives.
    oracle_fbeta     : macro F-beta of a perfect matcher restricted to the candidates
                       (predict truth ∩ candidates) -> the ceiling blocking allows.
    cands_per_s1     : mean candidate list size (the cost of the next stage).
    reduction_ratio  : 1 - pairs / (n_S1 * n_pool)  (if n_pool given).
    """
    pe = _per_entity(truth, cand, beta, truth_col, cand_col)
    oracle = truth.select("source1_entity_id", pl.col(truth_col).alias("_t")).join(
        cand.select("source1_entity_id", pl.col(cand_col).alias("_c")),
        on="source1_entity_id", how="left",
    ).select("source1_entity_id",
             pl.col("_t").list.set_intersection(pl.col("_c").fill_null(pl.lit([], dtype=pl.List(pl.Utf8))))
             .alias("_o"))
    nonsing = pe.filter(pl.col("n_true") > 0)
    n_pairs = pe["n_pred"].sum()
    rep = {
        "pair_recall": pe["tp"].sum() / max(pe["n_true"].sum(), 1),
        "entity_full_recall": (nonsing["tp"] == nonsing["n_true"]).mean(),
        "entity_any_recall": (nonsing["tp"] > 0).mean(),
        "oracle_fbeta": macro_fbeta(truth, oracle, beta, truth_col, "_o"),
        "cands_per_s1": pe["n_pred"].mean(),
        "cands_p95": pe["n_pred"].quantile(0.95),
        "n_pairs": int(n_pairs),
    }
    if n_pool:
        rep["reduction_ratio"] = 1 - n_pairs / (pe.height * n_pool)
    return rep


def fbeta_from_counts(beta=BETA) -> pl.Expr:
    """Per-entity F-beta from integer columns n_true, n_pred, tp (same edge cases as the metric)."""
    b2 = beta * beta
    t, p, tp = pl.col("n_true"), pl.col("n_pred"), pl.col("tp")
    f = (1 + b2) * tp / (p + b2 * t)          # = (1+b2)PR/(b2 P + R) with P=tp/p, R=tp/t
    return (pl.when((t == 0) & (p == 0)).then(1.0)
              .when((t == 0) | (p == 0) | (tp == 0)).then(0.0)
              .otherwise(f))


# test-set country mix (from notebook 11); France is unseen in train, so its share is spread over
# the known countries in proportion when scoring validation
TEST_COUNTRY_SHARE = {"India": 0.4675, "US": 0.3827, "France": 0.1498}


def weighted_macro_fbeta(truth, pred, country: pl.DataFrame, shares: dict = TEST_COUNTRY_SHARE,
                         beta=BETA, truth_col="matches", pred_col="matches") -> float:
    """Macro F-beta with each country re-weighted to its share of the test set.

    country: DataFrame(source1_entity_id, country). Countries absent from the evaluation set
    (France in validation) are dropped and the remaining shares renormalised.
    """
    pe = _per_entity(truth, pred, beta, truth_col, pred_col).join(country, on="source1_entity_id", how="left")
    by = pe.group_by("country").agg(pl.col("fbeta").mean())
    present = {c: shares[c] for c in by["country"].to_list() if c in shares}
    tot = sum(present.values())
    return float(sum(present[c] / tot * f for c, f in by.iter_rows() if c in present))
