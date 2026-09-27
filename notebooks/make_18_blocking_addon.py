from _nbbuild import build, SETUP

cells = [
("md", r"""
# 18 · Blocking add-ons + France re-blocking → candidates v4

**GPU**, ~45 min. Attach `10_candidates_train` and `11_candidates_test`. Output feeds `15_gbdt_v4`.

Keeps every existing candidate and **adds** pairs, no full re-blocking:
* `native_skelnum@5`: India native-script names with shortened addresses: name skeleton + address numbers,
  searched only among native-script pool records (+0.30 pt pair recall on validation)
* `noaddr_name_skel@3`: skeleton search among empty-address pool records (+0.11 pt)
* **France (test)**: normalisation v3 (departement/region → one code, `N°`/`No`/filler words dropped) changes
  French addresses, so France's test candidates are rebuilt with the full pipeline + add-ons.

Outputs (`artifacts/`): `candidates_train_v4.parquet`, `candidates_valid_v4.parquet` (labelled),
`candidates_test_v4.parquet`, `blocking_report_v4.json`, `norm_v3_*` parquets, and `output/candidate_pairs.tsv`.
"""),
("code", SETUP),
("code", r"""
import json, gc
from ber.data import normalized_split
from ber.io import load_ground_truth, find_artifact, write_candidate_pairs, check_id_lists
from ber.metrics import blocking_report
from ber import blocking as B

KEYS = ["source1_entity_id", "cand_id", "src"]
addons = B.addon_blockers_v4()
print([b.name for b in addons])

def merge(old, new):
    new = new.drop([c for c in new.columns if c in old.columns and c not in KEYS])
    return old.join(new, on=KEYS, how="full", coalesce=True)
"""),
("md", "## 1. Train / valid: add-on blockers on the sampled S1s"),
("code", r"""
t = time.time()
s1_all, pool = normalized_split("train")
gt_all = load_ground_truth("train")
sample_ids = pl.read_parquet(find_artifact("sample_ids.parquet"))
q = s1_all.join(sample_ids.select(pl.col("source1_entity_id").alias("entity_id")), on="entity_id", how="semi")
add = B.build_wide(B.run_blockers(addons, q, pool))
print(f"add-on pairs: {add.height:,} ({time.time()-t:.0f}s)")
report = {}
for role in ("train", "valid"):
    old = pl.read_parquet(find_artifact(f"candidates_{role}.parquet")).drop("label", strict=False)
    ids = sample_ids.filter(pl.col("role") == role).select("source1_entity_id")
    new = merge(old, add.join(ids, on="source1_entity_id", how="semi"))
    new = B.label_pairs(new, gt_all)
    g = gt_all.join(ids, on="source1_entity_id", how="semi")
    r_old = blocking_report(g, B.candidate_lists(old, ids["source1_entity_id"]))
    r_new = blocking_report(g, B.candidate_lists(new, ids["source1_entity_id"]))
    report[role] = {"before": r_old, "after": r_new}
    print(f"{role}: recall {r_old['pair_recall']:.4f} -> {r_new['pair_recall']:.4f} | oracle {r_old['oracle_fbeta']:.4f} -> "
          f"{r_new['oracle_fbeta']:.4f} | cands/S1 {r_old['cands_per_s1']:.1f} -> {r_new['cands_per_s1']:.1f}")
    new.write_parquet(ARTIFACTS_DIR / f"candidates_{role}_v4.parquet")
    del old, new; gc.collect()
del s1_all, pool, add, q; gc.collect()
"""),
("md", "## 2. Test: add-ons for US/India, full re-blocking for France"),
("code", r"""
t = time.time()
s1_te, pool_te = normalized_split("test")
old = pl.read_parquet(find_artifact("candidates_test.parquet")).drop("label", strict=False)
fr_ids = s1_te.filter(pl.col("country") == "France").select(pl.col("entity_id").alias("source1_entity_id"))
q = s1_te.filter(pl.col("country") != "France")
add = B.build_wide(B.run_blockers(addons, q, pool_te.filter(pl.col("country") != "France")))
rest = merge(old.join(fr_ids, on="source1_entity_id", how="anti"), add)
fr = B.production_pipeline_v4().run(s1_te.filter(pl.col("country") == "France"), pool_te.filter(pl.col("country") == "France"))
wide_te = pl.concat([rest, fr], how="diagonal_relaxed")
wide_te.write_parquet(ARTIFACTS_DIR / "candidates_test_v4.parquet")
print(f"test: {old.height:,} -> {wide_te.height:,} pairs ({wide_te.height / s1_te.height:.1f}/S1) in {time.time()-t:.0f}s")
print("France pairs before/after:", old.join(fr_ids, on="source1_entity_id", how="semi").height, fr.height)

ids_te = s1_te["entity_id"]
cand_lists = B.candidate_lists(wide_te, ids_te)
problems = check_id_lists(cand_lists, "candidates", ids_te.to_list(), pool_te["entity_id"])
print("format problems:", problems or "none")
assert not problems
write_candidate_pairs(cand_lists, OUTPUT_DIR / "candidate_pairs.tsv")
report["test_pairs"] = {"before": old.height, "after": wide_te.height}
json.dump(report, open(ARTIFACTS_DIR / "blocking_report_v4.json", "w"), indent=1, default=str)
"""),
]

build("18_blocking_addon.ipynb", cells)
