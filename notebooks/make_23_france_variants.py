from _nbbuild import build, SETUP

cells = [
("md", r"""
# 23 · Submission variants: France thresholds lowered, everything else unchanged

**CPU**, ~10 min. Attach `20_stack` (final test probabilities + decision rule), `22a_rescue_score`, `18_blocking_addon`.

The leaderboard implies France scores ~0.953 while US/India validate at ~0.984, and France has about twice as many
"unsure" pairs. France has no labels, so its thresholds cannot be tuned on validation; these variants lower only the
French S2/S3 thresholds by `DELTA`, keep US and India exactly as in 20, and add the India rescue (22b's rule, t = 0.98).
`DELTA = 0` reproduces 22b. Each variant is written and validated separately; `candidate_pairs.tsv` is shared.
"""),
("code", SETUP),
("code", r"""
import json, subprocess
from ber.io import (find_artifact, find_data_file, read_tsv, write_candidate_pairs, write_matching_results,
                    check_id_lists, pairs_to_lists)
from ber import decision as D, blocking as B

DELTAS = [0.0, 0.10, 0.20, 0.30]
RESCUE_T = 0.98
KEYS = ["source1_entity_id", "cand_id"]
pt = pl.read_parquet(find_artifact("final_test_probs.parquet"))
rule = json.loads(json.load(open(find_artifact("decision_stack.json")))["best"]["rule"])
nt = pl.read_parquet(find_artifact("test_new.parquet"))
s1 = read_tsv(find_data_file("test", "test_source1.tsv")).select(pl.col("entity_id").alias("source1_entity_id"), "country")
pool_ids = pl.concat([read_tsv(find_data_file("test", f"test_source{i}.tsv")).select("entity_id") for i in (2, 3)])["entity_id"]
ids_all = s1["source1_entity_id"]
fr = s1.filter(pl.col("country") == "France")["source1_entity_id"]
rest = s1.filter(pl.col("country") != "France")["source1_entity_id"]
print("rule:", rule, "| test pairs", pt.height, "| rescued pairs", nt.height, "| France S1", len(fr))

def shifted(r, d):
    r = dict(r)
    for k in ("t", "t2", "t3", "g", "a"):
        if k in r:
            r[k] = max(0.3, r[k] - d)
    return r

def rescue(base):
    taken = base.select("cand_id").unique()
    add = (nt.filter(pl.col("ce") >= RESCUE_T).join(taken, on="cand_id", how="anti")
             .sort("ce", descending=True).unique("cand_id", keep="first").select(KEYS))
    return pl.concat([base.select(KEYS), add])

cand = pl.concat([pl.read_parquet(find_artifact("candidates_test_v4.parquet"), columns=KEYS), nt.select(KEYS)]).unique()
cand_lists = pairs_to_lists(cand, ids_all, out="candidates")
write_candidate_pairs(cand_lists, OUTPUT_DIR / "candidate_pairs.tsv")
validator = find_artifact("validate_submission.py")
pt_rest = pt.join(pl.DataFrame({"source1_entity_id": rest}), on="source1_entity_id", how="semi")
pt_fr = pt.join(pl.DataFrame({"source1_entity_id": fr}), on="source1_entity_id", how="semi")
base_rest = D.decide_rule(pt_rest, rest, rule, "pf_excl").explode("matches").drop_nulls().rename({"matches": "cand_id"})
rows = []
for d in DELTAS:
    r_fr = shifted(rule, d)
    base_fr = D.decide_rule(pt_fr, fr, r_fr, "pf_excl").explode("matches").drop_nulls().rename({"matches": "cand_id"})
    sub = pairs_to_lists(rescue(pl.concat([base_rest, base_fr])), ids_all, out="matches")
    problems = check_id_lists(sub, "matches", ids_all.to_list(), pool_ids)
    subset_ok = sub.join(cand_lists, on="source1_entity_id").select(
        (pl.col("matches").list.set_difference("candidates").list.len() == 0).all()).item()
    name = f"matching_results_fr{int(round(d * 100)):02d}.tsv"
    write_matching_results(sub, OUTPUT_DIR / name)
    fr_sub = sub.join(pl.DataFrame({"source1_entity_id": fr}), on="source1_entity_id", how="semi")
    v = "n/a"
    if validator:
        r = subprocess.run([sys.executable, str(validator), "--matching", str(OUTPUT_DIR / name), "--candidate",
                            str(OUTPUT_DIR / "candidate_pairs.tsv"), "--test-dir",
                            str(find_data_file("test", "test_source1.tsv").parent)], capture_output=True, text=True)
        v = "PASS" if "PASS" in r.stdout else r.stdout[-300:]
    rows.append({"file": name, "france_rule": json.dumps(r_fr), "problems": ", ".join(problems) or "none", "subset_ok": subset_ok,
                 "france_mean_matches": fr_sub["matches"].list.len().mean(),
                 "france_empty_share": (fr_sub["matches"].list.len() == 0).mean(), "validator": v})
res = pl.DataFrame(rows)
pl.Config.set_tbl_width_chars(220); pl.Config.set_fmt_str_lengths(60)
print(res)
json.dump(res.to_dicts(), open(ARTIFACTS_DIR / "france_variants.json", "w"), indent=1, default=str)
"""),
]

build("23_france_variants.ipynb", cells)
