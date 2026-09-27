from _nbbuild import build, SETUP

cells = [
("md", r"""
# 15 · GBDT v3: decoy / frequency features → validation → test predictions

**GPU**, ~3.5 h. Attach `10_candidates_train` and `11_candidates_test` (no new blocking).

New in v3 (from the fold-0 error analysis):
* **legal form** kept as a signal (`legal_same`, `legal_conflict`, `legal_added`): decoys are copies with a changed suffix
* **name / address frequency** over the whole split (`pool_name_s1cnt`, `pool_name_unique_s1`, …): half the missed
  pairs have an empty pool address and a name several S1s share
* **invented-word renames** (`pool_novel_share`): words that never occur in any S1 name
* **house-number distance** (`num_absdiff`, `num_lev`, `num_prefix`)
* decision rule chosen on validation **re-weighted to the test country mix**

Outputs (`artifacts/matching_v3/`): `xgb_v3.json`, `decision_v3.json`, `pred_valid_v3.parquet`, `pred_test_v3.parquet`
(inputs of notebook 17), and a GBDT-only submission in `output/` (safety net).
"""),
("code", SETUP),
("code", r"""
# ------------------------------------------------------------------ config ---
FEATURE_CHUNK_S1 = 60_000
TRAIN_S1_FRAC = 1.0        # share of training S1s used for the GBDT (memory: training builds one quantised matrix)
TEST_CHUNK_S1 = 100_000
XGB_PARAMS = {"learning_rate": 0.1, "max_depth": 9, "min_child_weight": 20, "reg_lambda": 5.0,
              "colsample_bytree": 0.7, "subsample": 0.8}
NUM_BOOST_ROUND, EARLY_STOP = 4000, 100
MAX_K = 12
THRESHOLDS = [0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]
MATCH_DIR = ARTIFACTS_DIR / "matching_v3"; MATCH_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FILE = "xgb_v3.json"
FEAT_DIR = ARTIFACTS_DIR / "features_v3"
"""),
("code", r"""
import json, gc
from ber.data import normalized_split
from ber.io import load_ground_truth, find_artifact, write_candidate_pairs, write_matching_results, check_id_lists
from ber.metrics import score_report, macro_fbeta, weighted_macro_fbeta
from ber import blocking as B, features as FE, model as M, decision as D

paths = {r: find_artifact(f"candidates_{r}.parquet") for r in ("train", "valid", "test")}
print(paths)
assert all(paths.values()), "attach 10_candidates_train and 11_candidates_test"
sample_ids = pl.read_parquet(find_artifact("sample_ids.parquet"))
"""),
("md", "## 1. Train/valid features (v2 + v3) → shards, in a separate process (all its memory is returned when it exits)"),
("code", r"""
import subprocess
from ber.normalize import NORM_VERSION
fjob, fres, fscript = ARTIFACTS_DIR / "feat_job.json", ARTIFACTS_DIR / "feat_result.json", ARTIFACTS_DIR / "feat_job.py"
json.dump({"paths": {r: str(paths[r]) for r in ("train", "valid")}, "feat_dir": str(FEAT_DIR), "chunk": FEATURE_CHUNK_S1,
           "frac": TRAIN_S1_FRAC, "result": str(fres)}, open(fjob, "w"))
fscript.write_text(
    "import sys, json, gc, time\n"
    f"sys.path.insert(0, {str(SRC)!r})\n"
    "import polars as pl\n"
    "from ber.data import normalized_split\n"
    "from ber import features as FE\n"
    f"cfg = json.load(open({str(fjob)!r}))\n"
    "t = time.time()\n"
    "s1_all, pool = normalized_split('train')\n"
    "ctx = FE.context_features(s1_all, pool)\n"
    "s1_s, pool_s = FE.slim_inputs(s1_all), FE.slim_inputs(pool)\n"
    "del s1_all, pool; gc.collect()\n"
    "print(f'inputs ready in {time.time()-t:.0f}s', flush=True)\n"
    "out = {}\n"
    "for role in ('train', 'valid'):\n"
    "    lf = pl.scan_parquet(cfg['paths'][role])\n"
    "    if role == 'train' and cfg['frac'] < 1:\n"
    "        keep = lf.select('source1_entity_id').unique().collect().sample(fraction=cfg['frac'], seed=3)\n"
    "        lf = lf.filter(pl.col('source1_entity_id').is_in(keep['source1_entity_id'].implode()))\n"
    "    cand = lf.collect()\n"
    "    print(f'{role}: {cand.height:,} pairs', flush=True)\n"
    "    out[role] = [str(p) for p in FE.build_feature_shards(cand, s1_s, pool_s, cfg['feat_dir'], role,\n"
    "                                                         chunk_s1=cfg['chunk'], ctx=ctx)]\n"
    "    del cand; gc.collect()\n"
    "json.dump(out, open(cfg['result'], 'w'))\n"
    "print('FEATURES_OK', flush=True)\n")
t = time.time()
r = subprocess.run([sys.executable, str(fscript)], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
assert r.returncode == 0 and "FEATURES_OK" in r.stdout, f"feature process failed (return code {r.returncode})"
shards = {k: [Path(p_) for p_ in v] for k, v in json.load(open(fres)).items()}
FEATS = FE.shard_feature_names(shards["train"])
country_tr = (pl.read_parquet(find_artifact(f"norm_{NORM_VERSION}_train_S1.parquet"), columns=["entity_id", "country"])
                .rename({"entity_id": "source1_entity_id"}))
print(f"{len(FEATS)} features in {time.time()-t:.0f}s")
"""),
("md", "## 2. Train (in a separate process: if it runs out of memory the notebook survives and retries smaller)"),
("code", r"""
import subprocess
job = ARTIFACTS_DIR / "train_job.json"
script = ARTIFACTS_DIR / "train_job.py"
script.write_text(
    "import sys, json\n"
    f"sys.path.insert(0, {str(SRC)!r})\n"
    "from ber import model as M\n"
    f"cfg = json.load(open({str(job)!r}))\n"
    "p = dict(cfg['params']); p.update(cfg.get('extra', {}))\n"
    "b = M.train_xgb_shards(cfg['train'], cfg['valid'], cfg['feats'], p,\n"
    "                       num_boost_round=cfg['rounds'], early_stopping_rounds=cfg['early'])\n"
    "M.save(b, cfg['feats'], cfg['out'])\n"
    "print('TRAIN_OK', flush=True)\n")
attempts = [
    ("gpu, all shards", shards["train"], {}),
    ("gpu, half the shards, 64 bins", shards["train"][::2], {"max_bin": 64}),
    ("cpu, a third of the shards", shards["train"][::3], {"device": "cpu", "max_bin": 64}),
]
model_path = MATCH_DIR / MODEL_FILE
for name, tr_paths, extra in attempts:
    json.dump({"train": [str(p_) for p_ in tr_paths], "valid": [str(p_) for p_ in shards["valid"][:1]],
               "feats": FEATS, "params": XGB_PARAMS, "extra": extra, "rounds": NUM_BOOST_ROUND,
               "early": EARLY_STOP, "out": str(model_path)}, open(job, "w"))
    print(f"== training attempt: {name} ({len(tr_paths)} shards)", flush=True)
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-2000:], flush=True)
    if r.returncode == 0 and "TRAIN_OK" in r.stdout:
        print(f"== trained with: {name}")
        break
    print(f"== attempt failed (return code {r.returncode})")
else:
    raise RuntimeError("all training attempts failed")
booster, _ = M.load(model_path)
print(M.importance(booster, 40))
for p_ in shards["train"]:
    p_.unlink()
"""),
("md", "## 3. Decision rule on validation (plain and test-mix weighted F0.5)"),
("code", r"""
gt_all = load_ground_truth("train")
va = sample_ids.filter(pl.col("role") == "valid").select("source1_entity_id")
gt_va = gt_all.join(va, on="source1_entity_id", how="semi")
ids_va = gt_va["source1_entity_id"]
cty_va = country_tr.join(va, on="source1_entity_id", how="semi")

pred_va = D.exclusive_assignment(M.predict_shards(booster, shards["valid"], FEATS), "p", "p_excl")
pred_va.write_parquet(MATCH_DIR / "pred_valid_v3.parquet")
rows = []
for col in ("p", "p_excl"):
    cands = [("threshold", t_) for t_ in THRESHOLDS] + [("expected-F", None)]
    for rule, t_ in cands:
        sub = (D.decide_expected_f(pred_va, ids_va, col, max_k=MAX_K) if rule == "expected-F"
               else D.decide_threshold(pred_va, ids_va, t_, col))
        rows.append({"rule": rule if t_ is None else f"threshold {t_}", "prob": col,
                     "F0.5": macro_fbeta(gt_va, sub), "F0.5_testmix": weighted_macro_fbeta(gt_va, sub, cty_va)})
res = pl.DataFrame(rows).sort("F0.5_testmix", descending=True)
best = res.row(0, named=True)
def apply_rule(pred, ids, rule=best["rule"], col=best["prob"]):
    if rule == "expected-F":
        return D.decide_expected_f(pred, ids, col, max_k=MAX_K)
    return D.decide_threshold(pred, ids, float(rule.split()[1]), col)
rep = score_report(gt_va, apply_rule(pred_va, ids_va), by=cty_va)
print("best:", best)
print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rep.items()}, indent=1, default=str))
json.dump({"rule": best["rule"], "prob": best["prob"], "max_k": MAX_K, "valid": rep, "valid_testmix": best["F0.5_testmix"],
           "all_rules": res.to_dicts()}, open(MATCH_DIR / "decision_v3.json", "w"), indent=1, default=str)
res
"""),
("md", "## 4. Test: features chunk by chunk → probabilities → GBDT-only submission"),
("code", r"""
t = time.time()
s1_te, pool_te = normalized_split("test")
ctx_te = FE.context_features(s1_te, pool_te)
ids_te, pool_ids = s1_te["entity_id"], pool_te["entity_id"]
country_te = s1_te.select(pl.col("entity_id").alias("source1_entity_id"), "country")
s1_s, pool_s = FE.slim_inputs(s1_te), FE.slim_inputs(pool_te)
del s1_te, pool_te; gc.collect()
cand_ids = pl.scan_parquet(paths["test"]).select("source1_entity_id").unique(maintain_order=True).collect()["source1_entity_id"]
preds = []
for i in range(0, len(cand_ids), TEST_CHUNK_S1):
    part = (pl.scan_parquet(paths["test"]).filter(pl.col("source1_entity_id").is_in(cand_ids.slice(i, TEST_CHUNK_S1).implode()))
              .collect().drop("label", strict=False))
    X = FE.build_features_v3(part, s1_s, pool_s, *ctx_te)
    preds.append(X.select("source1_entity_id", "cand_id").with_columns(pl.Series("p", M.predict(booster, X, FEATS), dtype=pl.Float32)))
    print(f"  chunk {i // TEST_CHUNK_S1}: {part.height:,} pairs ({time.time()-t:.0f}s)", flush=True)
    del X, part; gc.collect()
pred_te = D.exclusive_assignment(pl.concat(preds), "p", "p_excl")
pred_te.write_parquet(MATCH_DIR / "pred_test_v3.parquet")
sub_te = apply_rule(pred_te, ids_te)
cand_lists = B.candidate_lists(pl.read_parquet(paths["test"], columns=["source1_entity_id", "cand_id"]), ids_te)
problems = check_id_lists(sub_te, "matches", ids_te.to_list(), pool_ids) + check_id_lists(cand_lists, "candidates", ids_te.to_list(), pool_ids)
print("format problems:", problems or "none")
write_matching_results(sub_te, OUTPUT_DIR / "matching_results.tsv")
write_candidate_pairs(cand_lists, OUTPUT_DIR / "candidate_pairs.tsv")
print(sub_te.join(country_te, on="source1_entity_id").group_by("country").agg(
    pl.col("matches").list.len().mean().alias("mean_matches"), (pl.col("matches").list.len() == 0).mean().alias("empty_share")).sort("country"))
print(f"test done in {time.time()-t:.0f}s")
"""),
]

build("15_gbdt_v3.ipynb", cells)
