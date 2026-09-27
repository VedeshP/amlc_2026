from _nbbuild import build, SETUP

cells = [
("md", r"""
# 20 · Stacking: GBDT features + cross-encoder scores → one LightGBM on the uncertain band

**GPU not needed** (CPU, ~45 min). Attach `15_gbdt_v4`, `17_blend_v4`, `18_blocking_addon`, `10_candidates_train`.

17 blends the GBDT and the cross-encoders with a 2-input logistic regression. Here a LightGBM sees the
cross-encoder scores **together with the pair features** (legal form, empty address, native script, name
frequency, house numbers, …), so it can learn *when* to trust the text model. Trained on the validation band
(5 folds grouped by S1), compared with the logistic blend on the same data, and the better one is submitted.
Per-S1 group statistics are left out (they would need every candidate of the S1); the stage-1 probability
already carries them.
"""),
("code", SETUP),
("code", r"""
import json, gc, subprocess
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from ber.data import normalized_split
from ber.io import (load_ground_truth, find_artifact, find_artifacts, find_data_file,
                    write_candidate_pairs, write_matching_results, check_id_lists)
from ber.metrics import macro_fbeta, weighted_macro_fbeta, score_report
from ber import blocking as B, decision as D, features as FE

THRESHOLDS = [0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
OUT_DIR = ARTIFACTS_DIR / "stack_v4"; OUT_DIR.mkdir(parents=True, exist_ok=True)
KEYS = ["source1_entity_id", "cand_id"]
GROUP_SUFFIX = ("_s1max", "_s1gap", "_s1rank", "_srcrank")
GROUP_COLS = {"s1_n_cands", "s1_src_n_cands"}
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
LGB = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 40,
       "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 2.0, "verbose": -1, "seed": 42}
"""),
("md", "## 1. Validation band: features + cross-encoder scores"),
("code", r"""
vb = pl.read_parquet(find_artifact("valid_band_ce.parquet"))
ce_cols = [c for c in vb.columns if c.startswith("ce")]
shards = [p_ for p_ in find_artifacts("valid_*.parquet") if p_.parent.name == "features_v4"]
feat = pl.concat([pl.read_parquet(p_).join(vb.select(KEYS), on=KEYS, how="semi") for p_ in shards], how="diagonal_relaxed")
pair_feats = [c for c in FE.feature_names(feat) if not c.endswith(GROUP_SUFFIX) and c not in GROUP_COLS]
V = vb.join(feat.select(KEYS + pair_feats), on=KEYS, how="left")
V = V.with_columns(pl.Series("logit_p", logit(V["p"].to_numpy())),
                   *[pl.Series(f"logit_{c}", logit(V[c].to_numpy())) for c in ce_cols])
FEATS = pair_feats + ["p", "logit_p"] + ce_cols + [f"logit_{c}" for c in ce_cols]
print(f"band pairs {V.height:,} | cross-encoder columns {ce_cols} | {len(FEATS)} stack features")
del feat; gc.collect()
"""),
("code", r"""
X, y = V.select(FEATS).to_numpy().astype(np.float32), V["label"].to_numpy()
fold = (V["source1_entity_id"].hash(5) % 5).to_numpy()
oof_st, oof_lr, models = np.zeros(len(y)), np.zeros(len(y)), []
XL = np.c_[logit(V["p"].to_numpy()), logit(V["ce"].to_numpy())]
for k in range(5):
    tr, va = fold != k, fold == k
    m = lgb.train(LGB, lgb.Dataset(X[tr], y[tr], feature_name=FEATS), 3000,
                  valid_sets=[lgb.Dataset(X[va], y[va], feature_name=FEATS)], callbacks=[lgb.early_stopping(100, verbose=False)])
    oof_st[va] = m.predict(X[va], num_iteration=m.best_iteration)
    oof_lr[va] = LogisticRegression(C=1.0).fit(XL[tr], y[tr]).predict_proba(XL[va])[:, 1]
    models.append(m)
print(f"band logloss: gbdt {log_loss(y, V['p'].clip(1e-6, 1-1e-6)):.4f} | ce {log_loss(y, V['ce'].clip(1e-6, 1-1e-6)):.4f} | "
      f"logistic blend {log_loss(y, oof_lr):.4f} | STACK {log_loss(y, oof_st):.4f}")
imp = sorted(zip(FEATS, models[0].feature_importance("gain")), key=lambda z: -z[1])[:25]
print([(f, round(g)) for f, g in imp])
"""),
("md", "## 2. Decision on validation: logistic blend vs stack (test-mix weighted)"),
("code", r"""
gt_all = load_ground_truth("train")
sample_ids = pl.read_parquet(find_artifact("sample_ids.parquet"))
gt_va = gt_all.join(sample_ids.filter(pl.col("role") == "valid").select("source1_entity_id"), on="source1_entity_id", how="semi")
ids_va = gt_va["source1_entity_id"]
s1_tr, _ = normalized_split("train")
cty_va = s1_tr.select(pl.col("entity_id").alias("source1_entity_id"), "country").join(gt_va.select("source1_entity_id"), on="source1_entity_id", how="semi")
del s1_tr, _; gc.collect()
pv = pl.read_parquet(find_artifact("pred_valid_v4.parquet")).select(KEYS + ["label", "p"])
pv = pv.join(V.select(KEYS).with_columns(pl.Series("q_lr", oof_lr), pl.Series("q_st", oof_st)), on=KEYS, how="left")
pv = pv.with_columns(pl.coalesce("q_lr", "p").alias("p_lr"), pl.coalesce("q_st", "p").alias("p_st"))
pv = D.exclusive_assignment(D.exclusive_assignment(pv, "p_lr", "p_lr_excl"), "p_st", "p_st_excl")
rows = []
for col in ("p_lr_excl", "p_st_excl"):
    for r_ in D.rule_grid():
        sub = D.decide_rule(pv, ids_va, r_, col)
        rows.append({"prob": col, "rule": json.dumps(r_), "F0.5": macro_fbeta(gt_va, sub),
                     "F0.5_testmix": weighted_macro_fbeta(gt_va, sub, cty_va)})
res = pl.DataFrame(rows).sort("F0.5_testmix", descending=True)
best = res.row(0, named=True)
best_rule = json.loads(best["rule"])
for kind in ("thr", "src", "gate"):
    print(kind, res.filter(pl.col("rule").str.contains(f'"kind": "{kind}"')).row(0, named=True))
print("best:", best)
print("best logistic blend:", res.filter(pl.col("prob") == "p_lr_excl").row(0, named=True))
rep = score_report(gt_va, D.decide_rule(pv, ids_va, best_rule, best["prob"]), by=cty_va)
print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rep.items()}, indent=1, default=str))

# where the remaining validation loss is (small summary instead of downloading predictions)
bestcol = best["prob"]
chosen = D.decide_rule(pv, ids_va, best_rule, bestcol).explode("matches").drop_nulls().rename({"matches": "cand_id"})
pvd = pv.join(chosen.with_columns(pl.lit(True).alias("pred")), on=KEYS, how="left").with_columns(pl.col("pred").fill_null(False))
fp = pvd.filter(pl.col("pred") & (pl.col("label") == 0)).height
fn = pvd.filter(~pl.col("pred") & (pl.col("label") == 1)).height
n_true = gt_va["matches"].list.len().sum()
print(f"remaining errors: FP {fp:,} | FN in candidates {fn:,} | true pairs not in candidates {n_true - pvd['label'].sum():,}")
pvd.select(KEYS + ["label", bestcol, "pred"]).rename({bestcol: "pf"}).write_parquet(OUT_DIR / "final_valid_decisions.parquet")
json.dump({"best": best, "valid": rep, "all": res.to_dicts(), "fp": fp, "fn": fn, "features": FEATS},
          open(OUT_DIR / "decision_stack.json", "w"), indent=1, default=str)
res
"""),
("md", "## 3. Test: features for the band pairs → stack → submission"),
("code", r"""
t = time.time()
use_stack = best["prob"] == "p_st_excl"
tb = pl.read_parquet(find_artifact("test_band_ce.parquet"))
s1_te, pool_te = normalized_split("test")
ids_te, pool_ids = s1_te["entity_id"], pool_te["entity_id"]
country_te = s1_te.select(pl.col("entity_id").alias("source1_entity_id"), "country")
ctx = FE.context_features(s1_te, pool_te)
s1_s, pool_s = FE.slim_inputs(s1_te), FE.slim_inputs(pool_te)
del s1_te, pool_te; gc.collect()
cand_path = find_artifact("candidates_test_v4.parquet")
if use_stack:
    wide = pl.read_parquet(cand_path).drop("label", strict=False).join(tb.select(KEYS), on=KEYS, how="semi")
    Xt = []
    for i in range(0, wide.height, 1_000_000):
        part = wide.slice(i, 1_000_000)
        Xt.append(FE.build_features_v3(part, s1_s, pool_s, *ctx).select(KEYS + [c for c in pair_feats]))
        print(f"  band features {i + part.height:,}/{wide.height:,} ({time.time()-t:.0f}s)", flush=True)
    T = tb.join(pl.concat(Xt, how="diagonal_relaxed"), on=KEYS, how="left")
    T = T.with_columns(pl.Series("logit_p", logit(T["p"].to_numpy())),
                       *[pl.Series(f"logit_{c}", logit(T[c].to_numpy())) for c in ce_cols])
    for c in FEATS:
        if c not in T.columns:
            T = T.with_columns(pl.lit(None, dtype=pl.Float32).alias(c))
    XT = T.select(FEATS).to_numpy().astype(np.float32)
    q = np.mean([m.predict(XT, num_iteration=m.best_iteration) for m in models], axis=0)
    band_p = T.select(KEYS).with_columns(pl.Series("q", q))
else:
    lr = LogisticRegression(C=1.0).fit(XL, y)
    band_p = tb.select(KEYS).with_columns(pl.Series("q", lr.predict_proba(np.c_[logit(tb["p"].to_numpy()), logit(tb["ce"].to_numpy())])[:, 1]))
pt = pl.read_parquet(find_artifact("pred_test_v4.parquet"), columns=KEYS + ["p"])
pt = pt.join(band_p, on=KEYS, how="left").with_columns(pl.coalesce("q", "p").alias("pf"))
pt = D.exclusive_assignment(pt, "pf", "pf_excl")
pt.select(KEYS + ["pf", "pf_excl"]).write_parquet(OUT_DIR / "final_test_probs.parquet")
sub_te = D.decide_rule(pt, ids_te, best_rule, "pf_excl")
cand_lists = B.candidate_lists(pl.read_parquet(cand_path, columns=KEYS), ids_te)
problems = check_id_lists(sub_te, "matches", ids_te.to_list(), pool_ids) + check_id_lists(cand_lists, "candidates", ids_te.to_list(), pool_ids)
subset_ok = sub_te.join(cand_lists, on="source1_entity_id").select(
    (pl.col("matches").list.set_difference("candidates").list.len() == 0).all()).item()
print("used:", "stack" if use_stack else "logistic blend", "| format problems:", problems or "none", "| matches subset of candidates:", subset_ok)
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

build("20_stack.ipynb", cells)
