from _nbbuild import build, SETUP

cells = [
("md", r"""
# 10 · Candidates for train + validation (blocking v2)

Pipeline v2, step 1 of 4. **GPU (T4 x2)**, about 1.5 h. Output feeds notebook 12.

* S1 sample: `TRAIN_S1` entities from folds 1–4 and `VALID_S1` from fold 0, **stratified by
  country × number of true matches**, so singletons and many-match entities keep their real share.
* Blocking v2 = v1 (`nameaddr_char@10`, `addr_word@5`, `name_char@3`) + two targeted blockers on small
  pool slices (`noaddr_name_char@3`: pool records with an empty address, `native_skeladdr@3`: pool
  names in Indic scripts). On the 03 dev sample they added +0.9 pt pair recall for +8 cands/S1.
* Normalisation v2 (letter runs `C.I.T.` → `cit`, `null` tokens dropped, Indian city aliases).

Outputs (`/kaggle/working/artifacts/`): `candidates_train.parquet`, `candidates_valid.parquet`
(labelled), `sample_ids.parquet`, `blocking_v2.json`, `blocking_report_v2.json`, and the normalised
train parquets (`norm_v2_train_S*.parquet`, reused by 12 and 14).
"""),
("code", SETUP),
("code", r"""
# ------------------------------------------------------------------ config ---
TRAIN_FOLDS, VALID_FOLD = [1, 2, 3, 4], 0
TRAIN_S1 = 450_000     # stratified sample from TRAIN_FOLDS
VALID_S1 = 100_000     # stratified sample from VALID_FOLD
SAMPLE_SEED = 7
"""),
("code", r"""
import json, gc
from ber.data import normalized_split
from ber.io import load_ground_truth
from ber.validation import load_folds, stratified_sample
from ber.metrics import blocking_report
from ber import blocking as B

t = time.time()
s1_all, pool = normalized_split("train")
gt_all = load_ground_truth("train")
folds = load_folds()
print(f"S1 {s1_all.height:,} | pool {pool.height:,} | loaded in {time.time()-t:.0f}s")
if ON_KAGGLE:
    print("CUDA devices:", B.cuda_devices() if B._cuda_available() else "none")
"""),
("md", "## 1. Stratified samples"),
("code", r"""
tr = stratified_sample(folds, TRAIN_FOLDS, TRAIN_S1, SAMPLE_SEED).with_columns(pl.lit("train").alias("role"))
va = stratified_sample(folds, [VALID_FOLD], VALID_S1, SAMPLE_SEED).with_columns(pl.lit("valid").alias("role"))
sample_ids = pl.concat([tr, va])
sample_ids.write_parquet(ARTIFACTS_DIR / "sample_ids.parquet")

def mix(df):
    return df.group_by("country").agg(pl.len(), (pl.col("n_true") == 0).mean().alias("singleton_share"),
                                      pl.col("n_true").mean().alias("mean_matches")).sort("country")
print("full train:"); print(mix(folds))
print("train sample:"); print(mix(tr))
print("valid sample:"); print(mix(va))
"""),
("md", "## 2. Blocking v2 (one run for both samples: the pool is hashed once per blocker)"),
("code", r"""
pipe = B.production_pipeline_v2()
print(pipe.budgets)
t = time.time()
q = s1_all.join(sample_ids.select(pl.col("source1_entity_id").alias("entity_id")), on="entity_id", how="semi")
wide = pipe.run(q, pool)
wide = B.label_pairs(wide, gt_all)
print(f"{wide.height:,} candidate pairs in {time.time()-t:.0f}s")
pipe.save(ARTIFACTS_DIR / "blocking_v2.json")
"""),
("md", "## 3. Blocking quality per role and country, and what each blocker adds"),
("code", r"""
report = {}
by_country = s1_all.select(pl.col("entity_id").alias("source1_entity_id"), "country")
for role in ("train", "valid"):
    ids = sample_ids.filter(pl.col("role") == role).select("source1_entity_id")
    w = wide.join(ids, on="source1_entity_id", how="semi")
    g = gt_all.join(ids, on="source1_entity_id", how="semi")
    rep = blocking_report(g, B.candidate_lists(w, ids["source1_entity_id"]))
    rep["by_country"] = {}
    for c in sorted(by_country.join(ids, on="source1_entity_id", how="semi")["country"].unique()):
        ic = by_country.filter(pl.col("country") == c).join(ids, on="source1_entity_id", how="semi")
        wc = w.join(ic, on="source1_entity_id", how="semi")
        gc_ = g.join(ic, on="source1_entity_id", how="semi")
        rc = blocking_report(gc_, B.candidate_lists(wc, ic["source1_entity_id"]))
        rep["by_country"][c] = {k: rc[k] for k in ("pair_recall", "oracle_fbeta", "cands_per_s1")}
    report[role] = rep
    print(role, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items()}, indent=1, default=str))

# unique contribution: true pairs found ONLY by this blocker (valid role)
wv = wide.join(sample_ids.filter(pl.col("role") == "valid").select("source1_entity_id"), on="source1_entity_id", how="semi")
n_true = wv["label"].sum()
names = list(pipe.budgets)
found = [pl.col(f"{n}_rank").is_not_null() for n in names]
uniq = {n: int(wv.filter(pl.col("label") == 1).filter(
            found[i] & ~pl.any_horizontal([f for j, f in enumerate(found) if j != i])).height) for i, n in enumerate(names)}
report["unique_true_pairs_valid"] = uniq
print("true pairs only this blocker finds (valid):", {n: f"{v:,} ({v / n_true:.2%})" for n, v in uniq.items()})
json.dump(report, open(ARTIFACTS_DIR / "blocking_report_v2.json", "w"), indent=1, default=str)
"""),
("md", "## 4. Save"),
("code", r"""
for role in ("train", "valid"):
    ids = sample_ids.filter(pl.col("role") == role).select("source1_entity_id")
    path = ARTIFACTS_DIR / f"candidates_{role}.parquet"
    wide.join(ids, on="source1_entity_id", how="semi").write_parquet(path)
    print(path.name, f"{path.stat().st_size / 1e6:,.0f} MB")
"""),
]

build("10_candidates_train.ipynb", cells)
