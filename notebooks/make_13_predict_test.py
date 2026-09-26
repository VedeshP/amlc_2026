from _nbbuild import build, SETUP

cells = [
("md", r"""
# 13 · Predict test → submission files

Pipeline v2, step 4 of 4. **GPU**, about 1 h. Needs notebook 11's output (test candidates) and notebook
12's output (model + decision rule) attached: `--sources 11_candidates_test 12_train`.

Test features are built per chunk of S1, scored right away and dropped, so memory stays at one chunk.
The exclusive assignment is **global** (every test S1 competes for each S2/S3 record).

Outputs:
* `/kaggle/working/output/matching_results.tsv`: the **leaderboard file**
* `/kaggle/working/output/candidate_pairs.tsv`: the blocking set for the zip (rebuilt from the same
  `candidates_test.parquet` the model scored, so matches ⊆ candidates by construction)
* `artifacts/matching_v2/pred_test.parquet`: all test probabilities; re-deciding with another rule takes seconds
Both files are checked with our validator copy and, if the organisers' `validate_submission.py` is in the
attached data, with that too.
"""),
("code", SETUP),
("code", r"""
# ------------------------------------------------------------------ config ---
TEST_CHUNK_S1 = 100_000   # S1 per feature/predict chunk (memory control)
MATCH_DIR = ARTIFACTS_DIR / "matching_v2"; MATCH_DIR.mkdir(parents=True, exist_ok=True)
"""),
("code", r"""
import json, gc, subprocess
from ber.data import normalized_split
from ber.io import find_artifact, find_data_file, write_candidate_pairs, write_matching_results, check_id_lists
from ber import blocking as B, features as FE, model as M, decision as D

cand_path, model_path, dec_path = (find_artifact(n) for n in ("candidates_test.parquet", "xgb_v2.json", "decision_v2.json"))
print(cand_path, model_path, dec_path, sep="\n")
assert cand_path and model_path and dec_path, "attach notebooks 11 and 12 (kaggle_run --sources 11_candidates_test 12_train)"
booster, FEATS = M.load(model_path)
decision = json.load(open(dec_path))
print("decision rule:", decision["rule"], decision["prob"], "| valid F0.5:", round(decision["valid"]["fbeta"], 5))
"""),
("code", r"""
t = time.time()
s1_te, pool_te = normalized_split("test")          # reused from notebook 11's output when attached
ids_te = s1_te["entity_id"]
pool_ids = pool_te["entity_id"]
country = s1_te.select(pl.col("entity_id").alias("source1_entity_id"), "country")
s1_slim, pool_slim = FE.slim_inputs(s1_te), FE.slim_inputs(pool_te)
del s1_te, pool_te; gc.collect()
wide_te = pl.read_parquet(cand_path).drop("label", strict=False)
print(f"test: {len(ids_te):,} S1, {wide_te.height:,} candidate pairs ({time.time()-t:.0f}s)")
"""),
("md", "## 1. Features + probabilities, chunk by chunk"),
("code", r"""
t = time.time()
cand_ids = wide_te["source1_entity_id"].unique(maintain_order=True)
preds = []
for i in range(0, len(cand_ids), TEST_CHUNK_S1):
    part = wide_te.join(pl.DataFrame({"source1_entity_id": cand_ids.slice(i, TEST_CHUNK_S1)}), on="source1_entity_id", how="semi")
    X = FE.build_features(part, s1_slim, pool_slim)
    preds.append(X.select("source1_entity_id", "cand_id").with_columns(pl.Series("p", M.predict(booster, X, FEATS), dtype=pl.Float32)))
    print(f"  chunk {i // TEST_CHUNK_S1}: {part.height:,} pairs ({time.time()-t:.0f}s)", flush=True)
    del X, part; gc.collect()
pred_te = D.exclusive_assignment(pl.concat(preds), "p", "p_excl")   # global: all test S1 compete
pred_te.write_parquet(MATCH_DIR / "pred_test.parquet")
print(f"{pred_te.height:,} scored pairs in {time.time()-t:.0f}s")
"""),
("md", "## 2. Decision → both submission files"),
("code", r"""
if decision["rule"] == "expected-F":
    sub_te = D.decide_expected_f(pred_te, ids_te, decision["prob"], max_k=decision.get("max_k", 12))
else:
    sub_te = D.decide_threshold(pred_te, ids_te, float(decision["rule"].split()[1]), decision["prob"])
cand_lists = B.candidate_lists(wide_te, ids_te)

problems = (check_id_lists(sub_te, "matches", ids_te.to_list(), pool_ids)
            + check_id_lists(cand_lists, "candidates", ids_te.to_list(), pool_ids))
subset_ok = sub_te.join(cand_lists, on="source1_entity_id").select(
    (pl.col("matches").list.set_difference("candidates").list.len() == 0).all()).item()
print("format problems:", problems or "none", "| matches subset of candidates:", subset_ok)
assert not problems and subset_ok
write_matching_results(sub_te, OUTPUT_DIR / "matching_results.tsv")
write_candidate_pairs(cand_lists, OUTPUT_DIR / "candidate_pairs.tsv")

stats = (sub_te.join(country, on="source1_entity_id")
               .group_by("country").agg(pl.len().alias("n_s1"),
                                        pl.col("matches").list.len().mean().alias("mean_matches"),
                                        (pl.col("matches").list.len() == 0).mean().alias("empty_share"))
               .sort("country"))
print(stats)   # train reference: ~3.5 matches per S1, 5.6% singletons. France far from that = drift.
"""),
("md", "## 3. Official validator (if the organisers' script is in the attached data)"),
("code", r"""
validator = find_artifact("validate_submission.py")
if validator:
    test_dir = find_data_file("test", "test_source1.tsv").parent
    r = subprocess.run([sys.executable, str(validator), "--matching", str(OUTPUT_DIR / "matching_results.tsv"),
                        "--candidate", str(OUTPUT_DIR / "candidate_pairs.tsv"), "--test-dir", str(test_dir)],
                       capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-2000:])
else:
    print("validate_submission.py not in the attached data: run it locally on the downloaded TSVs (see KAGGLE.md)")
"""),
]

build("13_predict_test.ipynb", cells)
