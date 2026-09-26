from _nbbuild import build, SETUP

cells = [
("md", r"""
# 14 · Rule-based baseline vs the model

**CPU**, about 15 min. Attach notebook 10's output (normalised train + the validation sample) and, for the
fuzzy rules and the model comparison, notebook 12's output: `--cpu --sources 10_candidates_train 12_train`.

Everything is scored on the **same validation S1s** as the model (fold 0 sample), with the exact
leaderboard metric:

* **exact rules**: match every same-country pool record whose normalised keys are identical, over the
  **full pool** (no blocking). Scored from counts, so a common name that predicts 500 records costs nothing
  to evaluate and shows the precision problem at real scale.
* **fuzzy rules**: thresholds on the matcher's own features over the blocking candidates; tuned on half of
  the validation S1s, reported on the other half.

The resulting table goes into `Documentation_template.md` (why an ML matcher). Output:
`artifacts/rule_baseline.json`.
"""),
("code", SETUP),
("code", r"""
import json, gc
from ber.data import normalized_split
from ber.io import load_ground_truth, find_artifact, find_artifacts
from ber import rules as R

sample_ids = pl.read_parquet(find_artifact("sample_ids.parquet"))
va = sample_ids.filter(pl.col("role") == "valid").select("source1_entity_id")
gt_va = load_ground_truth("train").join(va, on="source1_entity_id", how="semi")
print(f"valid S1: {gt_va.height:,}")
"""),
("md", "## 1. Exact rules over the full pool"),
("code", r"""
s1_all, pool = normalized_split("train")
s1_va = s1_all.join(va.rename({"source1_entity_id": "entity_id"}), on="entity_id", how="semi")
rows = []
for name, keys in R.EXACT_RULES.items():
    t = time.time()
    rows.append(R.exact_rule_score(s1_va, pool, gt_va, keys))
    print(f"{name}: F0.5 {rows[-1]['F0.5']:.4f} ({time.time()-t:.0f}s)")
exact = pl.DataFrame(rows).sort("F0.5", descending=True)
del s1_all, pool; gc.collect()
exact
"""),
("md", "## 2. Fuzzy rules over the blocking candidates"),
("code", r"""
shards = find_artifacts("valid_*.parquet")
if shards:
    feats = pl.concat([pl.read_parquet(p) for p in shards], how="diagonal_relaxed")
    fuzzy = R.fuzzy_rule_scores(feats, gt_va)
    del feats; gc.collect()
else:
    fuzzy = None
    print("no validation feature shards: attach notebook 12's output for the fuzzy rules")
fuzzy
"""),
("md", "## 3. Rules vs model"),
("code", r"""
table = [{"method": r["rule"], "F0.5": r["F0.5"]} for r in exact.to_dicts()]
if fuzzy is not None:
    table += [{"method": r["rule"] + f"  {r['thresholds']}", "F0.5": r["F0.5"]} for r in fuzzy.to_dicts()]
dec = find_artifact("decision_v2.json")
if dec:
    d = json.load(open(dec))
    table.append({"method": f"XGBoost + {d['rule']} ({d['prob']})", "F0.5": d["valid"]["fbeta"]})
    if d.get("blocking"):
        table.append({"method": "ceiling: perfect matcher on our candidates (oracle)", "F0.5": d["blocking"]["oracle_fbeta"]})
table = pl.DataFrame(table).sort("F0.5", descending=True)
json.dump({"exact": exact.to_dicts(), "fuzzy": fuzzy.to_dicts() if fuzzy is not None else None,
           "table": table.to_dicts()}, open(ARTIFACTS_DIR / "rule_baseline.json", "w"), indent=1)
table
"""),
]

build("14_rule_baseline.ipynb", cells)
