from _nbbuild import build, SETUP

cells = [
("md", r"""
# 22b · Merge rescued India pairs into 20's submission

**CPU**, ~10 min. Attach `22a_rescue_score`, `20_stack`, `10_candidates_train`.

20's decisions stay as they are. A rescued pair (found only by the extra blockers, scored by the cross-encoder) is
added when its cross-encoder score is ≥ `t` and its pool record is **not already matched to any S1**; if several S1s
claim the same record, the highest score wins. `t` is chosen on validation (test-mix weighted F0.5); if no `t`
beats 20 alone, nothing is added. The rescued pairs are also added to `candidate_pairs.tsv` (they were scored by
a model, so they belong to the candidate set).
"""),
("code", SETUP),
("code", r"""
import json, subprocess
from ber.io import (load_ground_truth, find_artifact, find_data_file, read_tsv, lists_from_tsv,
                    write_candidate_pairs, write_matching_results, check_id_lists, pairs_to_lists)
from ber.metrics import macro_fbeta, weighted_macro_fbeta

KEYS = ["source1_entity_id", "cand_id"]
GRID = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]
nv = pl.read_parquet(find_artifact("valid_new.parquet"))
nt = pl.read_parquet(find_artifact("test_new.parquet"))
fv = pl.read_parquet(find_artifact("final_valid_decisions.parquet"))
sample = pl.read_parquet(find_artifact("sample_ids.parquet")).filter(pl.col("role") == "valid")
gt_va = load_ground_truth("train").join(sample.select("source1_entity_id"), on="source1_entity_id", how="semi")
ids_va = gt_va["source1_entity_id"]
cty_va = sample.select("source1_entity_id", "country")
print(f"rescued pairs: valid {nv.height:,} ({nv['label'].sum():,} true) | test {nt.height:,}")

def add_rescued(base_pairs, new, t):
    taken = base_pairs.select("cand_id").unique()
    add = (new.filter(pl.col("ce") >= t).join(taken, on="cand_id", how="anti")
              .sort("ce", descending=True).unique("cand_id", keep="first").select(KEYS))
    return pl.concat([base_pairs.select(KEYS), add]), add.height
"""),
("code", r"""
base = fv.filter(pl.col("pred")).select(KEYS)
f0 = weighted_macro_fbeta(gt_va, pairs_to_lists(base, ids_va, out="matches"), cty_va)
rows = [{"t": None, "added": 0, "F0.5_testmix": f0, "F0.5": macro_fbeta(gt_va, pairs_to_lists(base, ids_va, out="matches"))}]
for t_ in GRID:
    comb, n_add = add_rescued(base, nv, t_)
    sub = pairs_to_lists(comb, ids_va, out="matches")
    rows.append({"t": t_, "added": n_add, "F0.5_testmix": weighted_macro_fbeta(gt_va, sub, cty_va), "F0.5": macro_fbeta(gt_va, sub)})
res = pl.DataFrame(rows).sort("F0.5_testmix", descending=True)
best = res.row(0, named=True)
print(res)
print(f"20 alone: {f0:.5f} | best: {best}")
"""),
("code", r"""
s1_te = read_tsv(find_data_file("test", "test_source1.tsv")).select("entity_id")
pool_ids = pl.concat([read_tsv(find_data_file("test", f"test_source{i}.tsv")).select("entity_id") for i in (2, 3)])["entity_id"]
ids_te = s1_te["entity_id"]
m20 = lists_from_tsv(read_tsv(find_artifact("matching_results.tsv")), "matched_entity_ids", "matches")
c20 = lists_from_tsv(read_tsv(find_artifact("candidate_pairs.tsv")), "candidate_entity_ids", "candidates")
base_te = m20.explode("matches").drop_nulls().rename({"matches": "cand_id"})
if best["t"] is not None:
    comb, n_add = add_rescued(base_te, nt, best["t"])
    print(f"test: adding {n_add:,} rescued matches (t = {best['t']})")
else:
    comb, n_add = base_te, 0
    print("rescue did not beat 20 on validation: 20's matches kept as they are")
sub = pairs_to_lists(comb, ids_te, out="matches")
cand_pairs = pl.concat([c20.explode("candidates").drop_nulls().rename({"candidates": "cand_id"}), nt.select(KEYS)]).unique()
cands = pairs_to_lists(cand_pairs, ids_te, out="candidates")
problems = check_id_lists(sub, "matches", ids_te.to_list(), pool_ids) + check_id_lists(cands, "candidates", ids_te.to_list(), pool_ids)
subset_ok = sub.join(cands, on="source1_entity_id").select(
    (pl.col("matches").list.set_difference("candidates").list.len() == 0).all()).item()
print("format problems:", problems or "none", "| matches subset of candidates:", subset_ok)
assert not problems and subset_ok
write_matching_results(sub, OUTPUT_DIR / "matching_results.tsv")
write_candidate_pairs(cands, OUTPUT_DIR / "candidate_pairs.tsv")
json.dump({"best": best, "all": res.to_dicts(), "test_added": n_add}, open(ARTIFACTS_DIR / "rescue_merge.json", "w"), indent=1, default=str)
validator = find_artifact("validate_submission.py")
if validator:
    r = subprocess.run([sys.executable, str(validator), "--matching", str(OUTPUT_DIR / "matching_results.tsv"),
                        "--candidate", str(OUTPUT_DIR / "candidate_pairs.tsv"),
                        "--test-dir", str(find_data_file("test", "test_source1.tsv").parent)], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-800:])
"""),
]

build("22b_rescue_merge.ipynb", cells)
