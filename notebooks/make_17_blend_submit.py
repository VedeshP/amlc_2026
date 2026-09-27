from _nbbuild import build, SETUP

cells = [
("md", r"""
# 17 · Cross-encoder on uncertain pairs + blend → submission

**GPU (T4 x2)**, ~1–1.5 h. Attach `15_gbdt_v3`, `16_crossenc_train`, `10_candidates_train`, `11_candidates_test`.

1. **Band:** pairs where the GBDT v3 probability is in `[LO, HI]` (~5% of pairs, ~96% of its errors).
2. The cross-encoder scores the band on validation and on test.
3. A logistic-regression **blend** of `logit(p_gbdt)` and `logit(p_ce)` is fitted on the validation band
   (2-fold check by S1 first); outside the band the GBDT probability is kept.
4. Exclusive assignment + decision rule chosen by **test-mix weighted** validation F0.5, comparing GBDT-only
   with the blend. The better one is written to `output/matching_results.tsv` (+ `candidate_pairs.tsv`).
"""),
("code", SETUP),
("code", r"""
# ------------------------------------------------------------------ config ---
LO, HI = 0.01, 0.99
THRESHOLDS = [0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
MAX_K = 12
OUT_DIR = ARTIFACTS_DIR / "blend_v3"; OUT_DIR.mkdir(parents=True, exist_ok=True)
"""),
("code", r"""
import json, gc, subprocess
from sklearn.linear_model import LogisticRegression
from ber.data import normalized_split
from ber.io import (load_ground_truth, find_artifact, find_data_file, write_candidate_pairs,
                    write_matching_results, check_id_lists)
from ber.metrics import macro_fbeta, weighted_macro_fbeta, score_report
from ber import blocking as B, decision as D, crossenc as CE

pv, pt = (find_artifact(n) for n in ("pred_valid_v3.parquet", "pred_test_v3.parquet"))
from ber.io import find_artifacts
ce_dir = next((c.parent for c in find_artifacts("config.json") if c.parent.name == "ce_xlmr"), None)
print(pv, pt, ce_dir, sep="\n")
assert pv and pt and ce_dir, "attach 15_gbdt_v3 and 16_crossenc_train"
loaded = CE.load_model(str(ce_dir))
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
"""),
("md", "## 1. Validation: cross-encoder on the band, blend, decision"),
("code", r"""
t = time.time()
s1_all, pool = normalized_split("train")
s1_raw, pool_raw = (d.select("entity_id", "business_name", "business_address") for d in (s1_all, pool))
cty_all = s1_all.select(pl.col("entity_id").alias("source1_entity_id"), "country")
del s1_all, pool; gc.collect()

pred_va = pl.read_parquet(pv)
band = pred_va.filter((pl.col("p") >= LO) & (pl.col("p") <= HI))
print(f"valid band: {band.height:,} of {pred_va.height:,} pairs ({band.height / pred_va.height:.1%})")
band = CE.pair_texts(band, s1_raw, pool_raw)
ce_all = [CE.predict(band, loaded)]
band = band.with_columns(pl.Series("ce", np.mean(ce_all, axis=0)))
band.select("source1_entity_id", "cand_id", "label", "p", "ce").with_columns(
    *[pl.Series(f"ce_{i}", a) for i, a in enumerate(ce_all)]).write_parquet(OUT_DIR / "valid_band_ce.parquet")
print(f"cross-encoder on valid band in {time.time()-t:.0f}s")

X = np.c_[logit(band["p"].to_numpy()), logit(band["ce"].to_numpy())]
y = band["label"].to_numpy()
half = (band["source1_entity_id"].hash(7) % 2 == 0).to_numpy()
for h in (True, False):   # 2-fold check: fit on one half of the S1s, report log loss on the other
    lr_ = LogisticRegression(C=1.0).fit(X[half == h], y[half == h])
    q = lr_.predict_proba(X[half != h])[:, 1]
    from sklearn.metrics import log_loss
    print(f"fold: logloss gbdt {log_loss(y[half != h], band['p'].to_numpy()[half != h]):.4f} | "
          f"ce {log_loss(y[half != h], band['ce'].to_numpy()[half != h]):.4f} | blend {log_loss(y[half != h], q):.4f}")
blend = LogisticRegression(C=1.0).fit(X, y)
print("blend weights (gbdt, ce):", blend.coef_, blend.intercept_)
band = band.with_columns(pl.Series("pb", blend.predict_proba(X)[:, 1]))
"""),
("code", r"""
gt_all = load_ground_truth("train")
sample_ids = pl.read_parquet(find_artifact("sample_ids.parquet"))
gt_va = gt_all.join(sample_ids.filter(pl.col("role") == "valid").select("source1_entity_id"), on="source1_entity_id", how="semi")
ids_va = gt_va["source1_entity_id"]
cty_va = cty_all.join(gt_va.select("source1_entity_id"), on="source1_entity_id", how="semi")

pred_va = (pred_va.join(band.select("source1_entity_id", "cand_id", "pb"), on=["source1_entity_id", "cand_id"], how="left")
                  .with_columns(pl.coalesce("pb", "p").alias("p_blend")))
pred_va = D.exclusive_assignment(pred_va, "p", "p_excl")
pred_va = D.exclusive_assignment(pred_va, "p_blend", "p_blend_excl")
rows = []
for col in ("p_excl", "p_blend_excl"):
    for rule, t_ in [("threshold", x) for x in THRESHOLDS] + [("expected-F", None)]:
        sub = (D.decide_expected_f(pred_va, ids_va, col, max_k=MAX_K) if rule == "expected-F"
               else D.decide_threshold(pred_va, ids_va, t_, col))
        rows.append({"prob": col, "rule": rule if t_ is None else f"threshold {t_}",
                     "F0.5": macro_fbeta(gt_va, sub), "F0.5_testmix": weighted_macro_fbeta(gt_va, sub, cty_va)})
res = pl.DataFrame(rows).sort("F0.5_testmix", descending=True)
best = res.row(0, named=True)
best_gbdt = res.filter(pl.col("prob") == "p_excl").row(0, named=True)
print("best overall:", best)
print("best GBDT-only:", best_gbdt)
def apply_rule(pred, ids, r=best):
    if r["rule"] == "expected-F":
        return D.decide_expected_f(pred, ids, r["prob"], max_k=MAX_K)
    return D.decide_threshold(pred, ids, float(r["rule"].split()[1]), r["prob"])
rep = score_report(gt_va, apply_rule(pred_va, ids_va), by=cty_va)
print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rep.items()}, indent=1, default=str))
json.dump({"best": best, "best_gbdt_only": best_gbdt, "valid": rep, "all": res.to_dicts(),
           "blend_coef": blend.coef_.tolist(), "blend_intercept": blend.intercept_.tolist(), "band": [LO, HI]},
          open(OUT_DIR / "decision_blend.json", "w"), indent=1, default=str)
del s1_raw, pool_raw, band; gc.collect()
res
"""),
("md", "## 2. Test: cross-encoder on the band → blend → submission"),
("code", r"""
t = time.time()
s1_te, pool_te = normalized_split("test")
ids_te, pool_ids = s1_te["entity_id"], pool_te["entity_id"]
country_te = s1_te.select(pl.col("entity_id").alias("source1_entity_id"), "country")
s1_raw, pool_raw = (d.select("entity_id", "business_name", "business_address") for d in (s1_te, pool_te))
del s1_te, pool_te; gc.collect()
pred_te = pl.read_parquet(pt).select("source1_entity_id", "cand_id", "p")
band = pred_te.filter((pl.col("p") >= LO) & (pl.col("p") <= HI))
print(f"test band: {band.height:,} of {pred_te.height:,} pairs ({band.height / pred_te.height:.1%})")
band = CE.pair_texts(band, s1_raw, pool_raw)
ce_all = [CE.predict(band, loaded)]
ce = np.mean(ce_all, axis=0)
band.select("source1_entity_id", "cand_id", "p").with_columns(
    pl.Series("ce", ce), *[pl.Series(f"ce_{i}", a) for i, a in enumerate(ce_all)]).write_parquet(OUT_DIR / "test_band_ce.parquet")
if best["prob"].startswith("p_blend"):
    band = band.select("source1_entity_id", "cand_id").with_columns(
        pl.Series("pb", blend.predict_proba(np.c_[logit(band["p"].to_numpy()), logit(ce)])[:, 1]))
    band.write_parquet(OUT_DIR / "test_band_blend.parquet")
    pred_te = (pred_te.join(band, on=["source1_entity_id", "cand_id"], how="left")
                      .with_columns(pl.coalesce("pb", "p").alias("p_blend")))
    pred_te = D.exclusive_assignment(pred_te, "p_blend", "p_blend_excl")
else:
    print("the blend did not beat GBDT-only on validation: submitting GBDT v3")
    pred_te = D.exclusive_assignment(pred_te, "p", "p_excl")
sub_te = apply_rule(pred_te, ids_te)
cand_lists = B.candidate_lists(pl.read_parquet(find_artifact("candidates_test.parquet"), columns=["source1_entity_id", "cand_id"]), ids_te)
problems = check_id_lists(sub_te, "matches", ids_te.to_list(), pool_ids) + check_id_lists(cand_lists, "candidates", ids_te.to_list(), pool_ids)
subset_ok = sub_te.join(cand_lists, on="source1_entity_id").select(
    (pl.col("matches").list.set_difference("candidates").list.len() == 0).all()).item()
print("format problems:", problems or "none", "| matches subset of candidates:", subset_ok)
write_matching_results(sub_te, OUTPUT_DIR / "matching_results.tsv")
write_candidate_pairs(cand_lists, OUTPUT_DIR / "candidate_pairs.tsv")
print(sub_te.join(country_te, on="source1_entity_id").group_by("country").agg(
    pl.col("matches").list.len().mean().alias("mean_matches"), (pl.col("matches").list.len() == 0).mean().alias("empty_share")).sort("country"))
print(f"test done in {time.time()-t:.0f}s")
validator = find_artifact("validate_submission.py")
if validator:
    r = subprocess.run([sys.executable, str(validator), "--matching", str(OUTPUT_DIR / "matching_results.tsv"),
                        "--candidate", str(OUTPUT_DIR / "candidate_pairs.tsv"),
                        "--test-dir", str(find_data_file("test", "test_source1.tsv").parent)], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1000:])
"""),
]

build("17_blend_submit.ipynb", cells)
