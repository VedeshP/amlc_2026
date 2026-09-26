from _nbbuild import build, SETUP

cells = [
("md", r"""
# 11 · Candidates for the test set (blocking v2)

Pipeline v2, step 2 of 4. **GPU (T4 x2)**, about 3 h. Independent of 10, so both can run at the same time
on different Kaggle accounts. Output feeds notebook 13.

Same `production_pipeline_v2` as notebook 10, over every test S1 (France included: blockers are fitted
per country on the split they run on, nothing is learned from train).

Outputs:
* `/kaggle/working/artifacts/candidates_test.parquet`: the candidate pairs with blocker scores/ranks
  (the matcher's input)
* `/kaggle/working/output/candidate_pairs.tsv`: the **submission file** for the zip (one row per test S1,
  empty list when blocking found nothing), format-checked here
* `norm_v2_test_S*.parquet` (reused by 13), `blocking_test_stats_v2.json`
"""),
("code", SETUP),
("code", r"""
import json
from ber.data import normalized_split
from ber.io import write_candidate_pairs, check_id_lists
from ber import blocking as B

t = time.time()
s1_te, pool_te = normalized_split("test")
print(f"test S1 {s1_te.height:,} | pool {pool_te.height:,} | {time.time()-t:.0f}s")
print(s1_te.group_by("country").len().sort("country"))
print(pool_te.group_by("country", "src").len().sort("country", "src"))
"""),
("code", r"""
pipe = B.production_pipeline_v2()
print(pipe.budgets)
t = time.time()
wide_te = pipe.run(s1_te, pool_te, out_path=ARTIFACTS_DIR / "candidates_test.parquet")
print(f"test candidates: {wide_te.height:,} pairs ({wide_te.height / s1_te.height:.1f}/S1) in {time.time()-t:.0f}s")
pipe.save(ARTIFACTS_DIR / "blocking_v2.json")
"""),
("md", "## candidate_pairs.tsv (submission file) + checks"),
("code", r"""
ids_te = s1_te["entity_id"]
cand_lists = B.candidate_lists(wide_te, ids_te)
problems = check_id_lists(cand_lists, "candidates", ids_te.to_list(), pool_te["entity_id"])
print("format problems:", problems or "none")
assert not problems, problems
write_candidate_pairs(cand_lists, OUTPUT_DIR / "candidate_pairs.tsv")

stats = (cand_lists.join(s1_te.select(pl.col("entity_id").alias("source1_entity_id"), "country"), on="source1_entity_id")
           .group_by("country").agg(pl.len().alias("n_s1"),
                                     pl.col("candidates").list.len().mean().alias("cands_per_s1"),
                                     (pl.col("candidates").list.len() == 0).mean().alias("no_candidates_share"))
           .sort("country"))
print(stats)   # France: compare with US/India; a very different profile means blocking drifts on the unseen country
json.dump({"n_pairs": wide_te.height, "by_country": stats.to_dicts()},
          open(ARTIFACTS_DIR / "blocking_test_stats_v2.json", "w"), indent=1)
print("->", OUTPUT_DIR / "candidate_pairs.tsv")
"""),
]

build("11_candidates_test.ipynb", cells)
