from _nbbuild import build, SETUP

cells = [
("md", r"""
# 02 · Validation: local scorer + folds

Nothing gets tuned without a scorer we trust. This notebook:
1. Unit-tests `ber.metrics.macro_fbeta` against the rules in the problem statement.
2. Builds **5 folds over Source-1 entities** (stratified by country × match-count bucket) → `artifacts/folds_train.parquet`.
3. Computes baselines and the metric's sensitivity, which fixes the decision strategy.
4. Estimates leaderboard noise (how big a delta is real).

**Leakage note.** Folds split S1 entities. The pool (S2 ∪ S3) stays whole on both sides because the test pool is also complete. Blocking is unsupervised and fitted per split, so it cannot leak labels. Only the matcher needs out-of-fold training.
"""),
("code", SETUP),
("code", r"""
from ber.metrics import macro_fbeta, per_entity_scores, score_report
from ber.io import load_ground_truth, load_source
L = lambda rows: pl.DataFrame({"source1_entity_id": [r[0] for r in rows], "matches": [r[1] for r in rows]},
                              schema={"source1_entity_id": pl.Utf8, "matches": pl.List(pl.Utf8)})
"""),
("md", r"""## 1. Metric unit tests"""),
("code", r"""
truth = L([("a", ["S2-47", "S3-812"]), ("b", []), ("c", []), ("d", ["S3-4"]), ("e", ["S2-1", "S2-2"])])
pred  = L([("a", ["S2-47", "S2-193", "S3-812"]), ("b", []), ("c", ["S2-9"]), ("d", []), ("e", ["S2-2", "S2-2"])])
pe = per_entity_scores(truth, pred); print(pe)
f = dict(zip(pe["source1_entity_id"], pe["fbeta"]))
assert abs(f["a"] - 0.7142857) < 1e-6          # worked example from the problem statement
assert f["b"] == 1.0 and f["c"] == 0.0          # singleton: empty -> 1, anything -> 0
assert f["d"] == 0.0                            # missed everything -> 0
assert abs(f["e"] - (1.25 * 1 * .5 / (.25 + .5))) < 1e-6   # duplicates in pred are de-duplicated
# S1 ids missing from the prediction count as empty predictions
assert abs(macro_fbeta(truth, pred.filter(pl.col("source1_entity_id") != "b")) - macro_fbeta(truth, pred)) < 1e-9
print("metric OK, macro =", macro_fbeta(truth, pred))
"""),
("md", r"""## 2. Folds"""),
("code", r"""
from ber.validation import make_folds, FOLDS_PATH
gt = load_ground_truth("train")
folds = make_folds()          # stratified by country x match-count bucket, saved for notebooks 03+
print("saved ->", FOLDS_PATH)
print(folds.group_by("fold").agg(pl.len(), (pl.col("country") == "India").mean().alias("india_share"),
                                 pl.col("n_true").mean().alias("mean_matches")).sort("fold"))
"""),
("md", r"""
## 3. Baselines and metric sensitivity

For an entity with *n* true matches, predicting *j* correct and *e* wrong gives
P = j/(j+e), R = j/n. The tables below show:
* **Recall pays off**: with perfect precision, finding 2 of 4 matches scores 0.83 and finding all 4 scores 1.0.
* **One wrong id is expensive**, and on a singleton it costs the whole 1.0.
"""),
("code", r"""
def fb(j, e, n, b2=.25):
    if n == 0: return 1.0 if j + e == 0 else 0.0
    if j == 0: return 0.0
    p, r = j / (j + e), j / n
    return (1 + b2) * p * r / (b2 * p + r)
tbl = pl.DataFrame([{"n_true": n, "found_j": j, **{f"wrong={e}": round(fb(j, e, n), 3) for e in range(0, 3)}}
                    for n in (1, 2, 3, 4, 5) for j in range(0, n + 1)])
tbl
"""),
("code", r"""
print("predict-nothing baseline :", round(macro_fbeta(gt, gt.with_columns(pl.lit([], dtype=pl.List(pl.Utf8)).alias("matches"))), 4))
print("perfect prediction        :", macro_fbeta(gt, gt))
# oracle that finds only ONE true match per entity (e.g. a top-1 matcher with perfect precision)
top1 = gt.with_columns(pl.col("matches").list.head(1))
print("perfect top-1 only        :", round(macro_fbeta(gt, top1), 4))
top2 = gt.with_columns(pl.col("matches").list.head(2))
print("perfect top-2 only        :", round(macro_fbeta(gt, top2), 4))
"""),
("md", r"""
### Decision rule: maximise expected F0.5 per entity

Given calibrated match probabilities p_i for one S1's candidates, pick the subset (possibly empty) with the highest **expected** F0.5. With candidates sorted by p, the best subset is (to a very good approximation) a prefix, so we only compare K+1 options. `expected_fbeta_prefix` below estimates it by Monte Carlo. The matcher notebook will ship a fast exact version.
"""),
("code", r"""
rng = np.random.default_rng(0)
def expected_fbeta_prefix(p, n_sims=4000, b2=.25):
    p = np.sort(np.asarray(p))[::-1]
    Y = rng.random((n_sims, len(p))) < p               # sampled truth for these candidates
    n_true = Y.sum(1)                                  # assumes no matches outside the candidates
    res = []
    for k in range(len(p) + 1):
        j = Y[:, :k].sum(1)
        if k == 0:
            f = (n_true == 0).astype(float)
        else:
            P, R = j / k, np.divide(j, n_true, out=np.zeros_like(j, float), where=n_true > 0)
            f = np.where(j > 0, (1 + b2) * P * R / (b2 * P + R + 1e-12), 0.0)
        res.append(f.mean())
    return np.array(res)
for p in ([.95, .9, .2], [.6, .5], [.35], [.9, .85, .8, .75, .1]):
    e = expected_fbeta_prefix(p); print(p, "-> E[F] by prefix size", np.round(e, 3), "best k =", e.argmax())
"""),
("md", r"""## 4. How noisy is a score difference?"""),
("code", r"""
# Bootstrap the std of the macro score for a realistic per-entity score distribution
sim = np.where(rng.random(gt.height) < .056, 1.0, rng.beta(6, 1.5, gt.height))
for n in (50_000, 200_000, 440_000, 1_700_000):
    std = np.std([sim[rng.integers(0, len(sim), n)].mean() for _ in range(100)])
    print(f"n={n:>9,}  std of macro score ≈ {std:.5f}")
"""),
("md", r"""
## Validation protocol (used everywhere downstream)

* **Blocking** (notebook 03): unsupervised. Evaluate recall/oracle on a sample of S1 queries against the **full** pool, since pool density drives difficulty.
* **Matcher**: train on folds ≠ k, predict fold k (OOF), then score every S1 with `macro_fbeta`. Report the overall score plus the US and India breakdown via `score_report(..., by=folds[["source1_entity_id","country"]])`.
* France has no labels, so watch **per-country candidate statistics** on test for drift and prefer country-agnostic features.
"""),
]

build("02_validation.ipynb", cells)
