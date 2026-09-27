"""Turn pair probabilities into per-S1 match lists that maximise macro F0.5.

* `exclusive_assignment`: each S2/S3 record matches at most one S1 (a property of the
  ground truth), so when several S1 claim the same candidate only the most probable keeps it.
* `decide_threshold`: keep candidates with p >= t (baseline).
* `decide_expected_f`: per S1, choose the prefix of its probability-sorted candidates that
  maximises the *expected* F-beta, computed exactly under independent Bernoulli labels
  (Poisson-binomial DP), vectorised over S1. It naturally predicts an empty list (worth 1.0 on
  singletons) when every candidate is uncertain, and adds extra matches only when they pay off.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from .config import BETA
from .io import pairs_to_lists


def exclusive_assignment(df: pl.DataFrame, prob_col: str = "p", out_col: str = "p_excl",
                         soft: float = 0.0) -> pl.DataFrame:
    """p of non-best claimants of a candidate is multiplied by `soft` (0 = removed)."""
    best = pl.col(prob_col).max().over("cand_id")
    return df.with_columns(
        pl.when(pl.col(prob_col) >= best).then(pl.col(prob_col))
          .otherwise(pl.col(prob_col) * soft).alias(out_col))


def decide_threshold(df: pl.DataFrame, s1_ids, t: float, prob_col: str = "p") -> pl.DataFrame:
    return pairs_to_lists(df.filter(pl.col(prob_col) >= t), s1_ids, id_col="cand_id", out="matches")


def _pb_add(dist: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Add one Bernoulli(p) (shape N) to Poisson-binomial distributions dist (N x K)."""
    out = dist * (1 - p)[:, None]
    out[:, 1:] += dist[:, :-1] * p[:, None]
    return out


def expected_fbeta_table(P: np.ndarray, beta: float = BETA) -> np.ndarray:
    """P: (N, L) probabilities sorted descending per row (pad with 0).

    Returns E: (N, L+1), where E[:, k] = expected F-beta when predicting the top-k candidates.
    """
    n, L = P.shape
    b2 = beta * beta
    # suffix distributions of M (#true among items k..L-1), for k = L..0
    suf = [None] * (L + 1)
    d = np.zeros((n, L + 1)); d[:, 0] = 1.0
    suf[L] = d
    for k in range(L - 1, -1, -1):
        d = _pb_add(d, P[:, k]); suf[k] = d
    E = np.zeros((n, L + 1))
    E[:, 0] = suf[0][:, 0]                       # predict nothing: right only if no true match
    pre = np.zeros((n, L + 1)); pre[:, 0] = 1.0  # distribution of J (#true in the prefix)
    j = np.arange(L + 1)[:, None]
    m = np.arange(L + 1)[None, :]
    for k in range(1, L + 1):
        pre = _pb_add(pre, P[:, k - 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            F = np.where(j > 0, (1 + b2) * j / (k + b2 * (j + m)), 0.0)   # (J, M) grid
        E[:, k] = np.einsum("nj,jm,nm->n", pre, F, suf[k], optimize=True)
    return E


def decide_expected_f(df: pl.DataFrame, s1_ids, prob_col: str = "p", max_k: int = 12,
                      beta: float = BETA, chunk: int = 200_000, min_prob: float = 0.0) -> pl.DataFrame:
    """Per S1, keep the prefix with maximal expected F-beta. Returns (source1_entity_id, matches)."""
    d = (df.filter(pl.col(prob_col) > min_prob)
           .select("source1_entity_id", "cand_id", pl.col(prob_col).alias("p"))
           .sort(["source1_entity_id", "p"], descending=[False, True])
           .with_columns(pl.int_range(pl.len()).over("source1_entity_id").alias("pos"))
           .filter(pl.col("pos") < max_k))
    ids = d["source1_entity_id"].unique(maintain_order=True)
    keep = []
    for i in range(0, len(ids), chunk):
        part = d.join(pl.DataFrame({"source1_entity_id": ids.slice(i, chunk)}), on="source1_entity_id", how="semi")
        codes = part["source1_entity_id"].rank("dense").cast(pl.Int64).to_numpy() - 1
        n_ent = int(codes.max()) + 1 if len(codes) else 0
        if n_ent == 0:
            continue
        P = np.zeros((n_ent, max_k))
        P[codes, part["pos"].to_numpy()] = part["p"].to_numpy()
        best_k = expected_fbeta_table(P, beta).argmax(axis=1)
        keep.append(part.filter(pl.Series(part["pos"].to_numpy() < best_k[codes])))
    kept = pl.concat(keep) if keep else d.head(0)
    return pairs_to_lists(kept, s1_ids, id_col="cand_id", out="matches")


def decide_rule(df: pl.DataFrame, s1_ids, rule: dict, prob_col: str) -> pl.DataFrame:
    """Threshold-family decision rules (validated on the same grid for every model):
      {"kind": "thr",  "t": t}            keep p >= t
      {"kind": "src",  "t2": a, "t3": b}  separate thresholds for S2 and S3 candidates
      {"kind": "gate", "g": g, "a": a}    keep the S1's best candidate if p >= g, the others if p >= a
    """
    p = pl.col(prob_col)
    if rule["kind"] == "thr":
        keep = p >= rule["t"]
    elif rule["kind"] == "src":
        keep = pl.when(pl.col("cand_id").str.starts_with("S2-")).then(p >= rule["t2"]).otherwise(p >= rule["t3"])
    elif rule["kind"] == "gate":
        best = p == p.max().over("source1_entity_id")
        keep = pl.when(best).then(p >= rule["g"]).otherwise(p >= rule["a"])
    else:
        raise ValueError(rule)
    return pairs_to_lists(df.filter(keep), s1_ids, id_col="cand_id", out="matches")


def rule_grid(ts=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85)) -> list:
    g = [{"kind": "thr", "t": t} for t in ts]
    g += [{"kind": "src", "t2": a, "t3": b} for a in ts for b in ts if a != b]
    g += [{"kind": "gate", "g": x, "a": y} for x in (0.3, 0.4, 0.5, 0.6, 0.7) for y in ts if y > x]
    return g
