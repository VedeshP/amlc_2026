from _nbbuild import build, SETUP

cells = [
("md", r"""
# 19 · Stage 2: re-score each S1's candidates in context

**GPU** (the cross-encoder runs only on the validation band, ~5 min; the rest is CPU), ~1.5 h.
Attach `15_gbdt_v3`, `16_crossenc_train`, `17_blend_submit`, `10_candidates_train`, `11_candidates_test`.

Stage 1 (GBDT + cross-encoder blend, `pb`) judges pairs one by one. Stage 2 sees the S1's whole candidate
list: rank / gap / sum of probabilities, and **support**: how similar a candidate is to the S1's most probable
*other* candidates (true matches are copies of the same business, decoys are edited copies).
A LightGBM trained on validation predictions (5 folds grouped by S1) re-scores each S1's top 12.
It is compared with the stage-1 decision on validation (test-mix weighted F0.5); the better one is written
to `output/matching_results.tsv`.
"""),
("code", SETUP),
("code", r"""
# ------------------------------------------------------------------ config ---
THRESHOLDS = [0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
OUT_DIR = ARTIFACTS_DIR / "stage2_v3"; OUT_DIR.mkdir(parents=True, exist_ok=True)
"""),
("code", r"""
import json, gc, subprocess
from ber.data import normalized_split
from ber.io import (load_ground_truth, find_artifact, find_artifacts, find_data_file,
                    write_candidate_pairs, write_matching_results, check_id_lists)
from ber.metrics import macro_fbeta, weighted_macro_fbeta, score_report
from ber import blocking as B, decision as D, crossenc as CE, stage2 as S2

dec = json.load(open(find_artifact("decision_blend.json")))
LO, HI = dec["band"]
coef, icpt = np.array(dec["blend_coef"])[0], dec["blend_intercept"][0]
ce_dir = next((c.parent for c in find_artifacts("config.json") if c.parent.name == "ce_xlmr"), None)
print("band", LO, HI, "| blend", coef, icpt, "| model", ce_dir)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
blend = lambda p, ce: 1 / (1 + np.exp(-(coef[0] * logit(p) + coef[1] * logit(ce) + icpt)))
"""),
("md", "## 1. Validation: stage-1 blend probability `pb`, then stage-2 features"),
("code", r"""
t = time.time()
s1_all, pool = normalized_split("train")
s1_raw, pool_raw = (d.select("entity_id", "business_name", "business_address") for d in (s1_all, pool))
pool_n = pool.select("entity_id", "name_core", "addr_norm")
cty_all = s1_all.select(pl.col("entity_id").alias("source1_entity_id"), "country")
del s1_all, pool; gc.collect()

pv = pl.read_parquet(find_artifact("pred_valid_v3.parquet")).select("source1_entity_id", "cand_id", "label", "p")
band = CE.pair_texts(pv.filter((pl.col("p") >= LO) & (pl.col("p") <= HI)), s1_raw, pool_raw)
ce = CE.predict(band, CE.load_model(str(ce_dir)))
band = band.select("source1_entity_id", "cand_id").with_columns(pl.Series("pb", blend(band["p"].to_numpy(), ce)))
pv = (pv.join(band, on=["source1_entity_id", "cand_id"], how="left").with_columns(pl.coalesce("pb", "p").alias("pb")))
del s1_raw, pool_raw, band; gc.collect()
S = S2.build(pv.select("source1_entity_id", "cand_id", "p", "pb"), pool_n)
S = S.join(pv.select("source1_entity_id", "cand_id", "label"), on=["source1_entity_id", "cand_id"], how="left")
print(f"stage-2 table {S.shape} in {time.time()-t:.0f}s; features: {S2.feature_cols(S.drop('label'))}")
"""),
("code", r"""
oof, models = S2.cv_oof(S)
S = S.with_columns(pl.Series("p2", oof))
from sklearn.metrics import log_loss
print(f"top-{S2.TOP_K} pairs: logloss stage-1 {log_loss(S['label'], S['pb'].clip(1e-6, 1-1e-6)):.4f} -> stage-2 {log_loss(S['label'], S['p2']):.4f}")
imp = sorted(zip(models[0].feature_name(), models[0].feature_importance("gain")), key=lambda z: -z[1])
print([(f, round(g)) for f, g in imp])

gt_va = load_ground_truth("train").join(pv.select("source1_entity_id").unique(), on="source1_entity_id", how="semi")
ids_va = gt_va["source1_entity_id"]
cty_va = cty_all.join(gt_va.select("source1_entity_id"), on="source1_entity_id", how="semi")
pv = (pv.join(S.select("source1_entity_id", "cand_id", "p2"), on=["source1_entity_id", "cand_id"], how="left")
        .with_columns(pl.coalesce("p2", pl.col("pb") * 0.5).alias("p2")))   # outside the top-K: keep low
pv = D.exclusive_assignment(D.exclusive_assignment(pv, "pb", "pb_excl"), "p2", "p2_excl")
rows = []
for col in ("pb_excl", "p2_excl"):
    for t_ in THRESHOLDS:
        sub = D.decide_threshold(pv, ids_va, t_, col)
        rows.append({"prob": col, "rule": f"threshold {t_}", "F0.5": macro_fbeta(gt_va, sub),
                     "F0.5_testmix": weighted_macro_fbeta(gt_va, sub, cty_va)})
res = pl.DataFrame(rows).sort("F0.5_testmix", descending=True)
best = res.row(0, named=True)
best_s1 = res.filter(pl.col("prob") == "pb_excl").row(0, named=True)
print("best:", best, "\nbest stage-1 only:", best_s1)
rep = score_report(gt_va, D.decide_threshold(pv, ids_va, float(best["rule"].split()[1]), best["prob"]), by=cty_va)
print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rep.items()}, indent=1, default=str))
json.dump({"best": best, "best_stage1": best_s1, "valid": rep, "all": res.to_dicts()},
          open(OUT_DIR / "decision_stage2.json", "w"), indent=1, default=str)
for i, m in enumerate(models):
    m.save_model(str(OUT_DIR / f"lgb_stage2_{i}.txt"))
del S; gc.collect()
res
"""),
("md", "## 2. Test"),
("code", r"""
t = time.time()
s1_te, pool_te = normalized_split("test")
ids_te, pool_ids = s1_te["entity_id"], pool_te["entity_id"]
country_te = s1_te.select(pl.col("entity_id").alias("source1_entity_id"), "country")
pool_n = pool_te.select("entity_id", "name_core", "addr_norm")
del s1_te, pool_te; gc.collect()
pt = pl.read_parquet(find_artifact("pred_test_v3.parquet"), columns=["source1_entity_id", "cand_id", "p"])
tb = pl.read_parquet(find_artifact("test_band_blend.parquet"))
pt = pt.join(tb, on=["source1_entity_id", "cand_id"], how="left").with_columns(pl.coalesce("pb", "p").alias("pb"))
del tb; gc.collect()
use_s2 = best["prob"] == "p2_excl"
if use_s2:
    St = S2.build(pt.select("source1_entity_id", "cand_id", "p", "pb"), pool_n)
    St = St.with_columns(pl.Series("p2", S2.predict(models, St)))
    pt = (pt.join(St.select("source1_entity_id", "cand_id", "p2"), on=["source1_entity_id", "cand_id"], how="left")
            .with_columns(pl.coalesce("p2", pl.col("pb") * 0.5).alias("p2")))
    del St; gc.collect()
    pt = D.exclusive_assignment(pt, "p2", "p2_excl")
else:
    print("stage 2 did not beat stage 1 on validation: writing the stage-1 decision")
    pt = D.exclusive_assignment(pt, "pb", "pb_excl")
sub_te = D.decide_threshold(pt, ids_te, float(best["rule"].split()[1]), best["prob"])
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

build("19_stage2.ipynb", cells)
