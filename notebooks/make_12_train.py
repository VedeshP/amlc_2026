from _nbbuild import build, SETUP

cells = [
("md", r"""
# 12 · Features + XGBoost + decision rule (memory-safe)

Pipeline v2, step 3 of 4. **GPU**, about 1 h. Needs notebook 10's output attached
(`--sources 10_candidates_train`). Output feeds notebooks 13 and 14.

Why 05 crashed and what changed: 05 held the whole 16.7M × 93 feature table in polars, then a second
float32 copy for XGBoost, plus the full normalised train data (~30 GB total). Here:

1. features are built **per chunk of S1** and each chunk goes straight to a parquet shard on disk;
2. the normalised text is freed before training;
3. XGBoost reads the shards one by one through a `DataIter` into a **`QuantileDMatrix`**, which stores
   each value as a 1-byte histogram bin (4× smaller than float32) and never needs the full matrix in RAM.

Outputs (`/kaggle/working/artifacts/matching_v2/`): `xgb_v2.json` (+ `.features.json`),
`decision_v2.json` (chosen rule + validation report), `pred_valid.parquet`, and the validation feature
shards `features/valid_*.parquet` (used by the rule baseline in 14).
"""),
("code", SETUP),
("code", r"""
# ------------------------------------------------------------------ config ---
FEATURE_CHUNK_S1 = 60_000   # S1 per feature shard (~2M pairs): peak RAM of the feature step
XGB_PARAMS = {"learning_rate": 0.05, "max_depth": 8, "min_child_weight": 20, "reg_lambda": 5.0,
              "colsample_bytree": 0.7, "subsample": 0.8}
NUM_BOOST_ROUND, EARLY_STOP = 5000, 150
MAX_K = 12
THRESHOLDS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
DELETE_TRAIN_SHARDS = True   # keep the output small; valid shards are kept for notebook 14

MATCH_DIR = ARTIFACTS_DIR / "matching_v2"; MATCH_DIR.mkdir(parents=True, exist_ok=True)
FEAT_DIR = ARTIFACTS_DIR / "features"
"""),
("code", r"""
import json, gc, shutil
from ber.data import normalized_split
from ber.io import load_ground_truth, find_artifact
from ber.metrics import score_report, macro_fbeta
from ber import blocking as B, features as FE, model as M, decision as D

paths = {r: find_artifact(f"candidates_{r}.parquet") for r in ("train", "valid")}
print(paths)
assert all(paths.values()), "attach notebook 10's output (kaggle_run --sources 10_candidates_train)"
rep_path = find_artifact("blocking_report_v2.json")
block_rep = json.load(open(rep_path)) if rep_path else {}
print("valid oracle F0.5 (blocking ceiling):", block_rep.get("valid", {}).get("oracle_fbeta"))
"""),
("md", "## 1. Features → shards on disk"),
("code", r"""
t = time.time()
s1_all, pool = normalized_split("train")          # reused from notebook 10's output when attached
s1_all, pool = FE.slim_inputs(s1_all), FE.slim_inputs(pool)
gc.collect()
shards = {}
for role in ("train", "valid"):
    cand = pl.read_parquet(paths[role])
    print(f"{role}: {cand.height:,} pairs, pos rate {cand['label'].mean():.3f}")
    shards[role] = FE.build_feature_shards(cand, s1_all, pool, FEAT_DIR, role, chunk_s1=FEATURE_CHUNK_S1)
    del cand; gc.collect()
del s1_all, pool; gc.collect()
FEATS = FE.shard_feature_names(shards["train"])
print(f"{len(FEATS)} features in {time.time()-t:.0f}s")
print(FEATS)
"""),
("md", "## 2. Train (streamed, quantised)"),
("code", r"""
booster = M.train_xgb_shards(shards["train"], shards["valid"], FEATS, XGB_PARAMS,
                             num_boost_round=NUM_BOOST_ROUND, early_stopping_rounds=EARLY_STOP)
M.save(booster, FEATS, MATCH_DIR / "xgb_v2.json")
print(M.importance(booster, 30))
"""),
("md", r"""
## 3. Decision rule on validation (exact leaderboard metric)

The score counts **all** true matches of each valid S1, including those blocking missed, so the
blocking oracle is the ceiling. Note: on valid, only valid S1s compete in the exclusive assignment
(on test every S1 competes), so `p_excl` is slightly optimistic here.
"""),
("code", r"""
gt_all = load_ground_truth("train")
sample_ids = pl.read_parquet(find_artifact("sample_ids.parquet"))
va_ids = sample_ids.filter(pl.col("role") == "valid")
gt_va = gt_all.join(va_ids.select("source1_entity_id"), on="source1_entity_id", how="semi")
ids_va = gt_va["source1_entity_id"]            # every valid S1, also those with no candidates

pred_va = M.predict_shards(booster, shards["valid"], FEATS)
pred_va = D.exclusive_assignment(pred_va, "p", "p_excl")
pred_va.write_parquet(MATCH_DIR / "pred_valid.parquet")

results = []
for t_ in THRESHOLDS:
    for col in ("p", "p_excl"):
        results.append({"rule": f"threshold {t_}", "prob": col,
                        "F0.5": macro_fbeta(gt_va, D.decide_threshold(pred_va, ids_va, t_, col))})
for col in ("p", "p_excl"):
    results.append({"rule": "expected-F", "prob": col,
                    "F0.5": macro_fbeta(gt_va, D.decide_expected_f(pred_va, ids_va, col, max_k=MAX_K))})
res = pl.DataFrame(results).sort("F0.5", descending=True)
res
"""),
("code", r"""
best = res.row(0, named=True)
if best["rule"] == "expected-F":
    sub_va = D.decide_expected_f(pred_va, ids_va, best["prob"], max_k=MAX_K)
else:
    sub_va = D.decide_threshold(pred_va, ids_va, float(best["rule"].split()[1]), best["prob"])
by_country = va_ids.select("source1_entity_id", "country")
rep = score_report(gt_va, sub_va, by=by_country)
print("best rule:", best)
print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rep.items()}, indent=1, default=str))
json.dump({"rule": best["rule"], "prob": best["prob"], "max_k": MAX_K, "valid": rep,
           "all_rules": res.to_dicts(), "blocking": block_rep.get("valid")},
          open(MATCH_DIR / "decision_v2.json", "w"), indent=1, default=str)
"""),
("md", "## 4. Error analysis (highest-confidence mistakes)"),
("code", r"""
chosen = sub_va.explode("matches").drop_nulls().rename({"matches": "cand_id"}).with_columns(pl.lit(1).alias("pred"))
ev = pred_va.join(chosen, on=["source1_entity_id", "cand_id"], how="left").with_columns(pl.col("pred").fill_null(0))
s1_all, pool = normalized_split("train")
def show(d):
    return (d.join(s1_all.select(pl.col("entity_id").alias("source1_entity_id"), "business_name", "business_address"), on="source1_entity_id")
             .join(pool.select(pl.col("entity_id").alias("cand_id"), pl.col("business_name").alias("name_p"),
                               pl.col("business_address").alias("addr_p")), on="cand_id")
             .select("p", "business_name", "name_p", "business_address", "addr_p"))
print("FALSE POSITIVES (predicted, not true):")
print(show(ev.filter((pl.col("pred") == 1) & (pl.col("label") == 0)).sort("p", descending=True).head(20)))
print("FALSE NEGATIVES (true candidate, not predicted):")
print(show(ev.filter((pl.col("pred") == 0) & (pl.col("label") == 1)).sort("p", descending=True).head(20)))
del s1_all, pool; gc.collect()
"""),
("code", r"""
if DELETE_TRAIN_SHARDS:
    for p_ in shards["train"]:
        p_.unlink()
print("kept:", sorted(str(p_.relative_to(ARTIFACTS_DIR)) for p_ in ARTIFACTS_DIR.rglob("*") if p_.is_file()))
"""),
]

build("12_train.ipynb", cells)
