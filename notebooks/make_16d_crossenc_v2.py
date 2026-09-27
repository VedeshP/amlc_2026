from _nbbuild import build, SETUP

cells = [
("md", r"""
# 16d · Cross-encoder v2 (continues from 16's model, India-weighted)

**GPU (T4 x2)**, ~2.5 h budget. Attach `16_crossenc_train` (starting model) and `10_candidates_train`.

Changes vs 16:
* **input format v2**: `name: … | address: … | numbers: 128 331 1` for both records: the address numbers are listed
  explicitly (they separate typos from decoys) and the fields are labelled
* **A/B swap augmentation** (half the pairs are fed in reverse order)
* **pre-tokenised, length-bucketed batches**: less padding, faster than 16's loop
* **new S1s, India weighted 2×**: India loses the most (validation F0.5 0.974 vs US 0.986)
* continues from 16's fine-tuned model instead of starting from scratch

Output `artifacts/ce_xlmr_v2/` (+ `ber_ce.json` with the format); 17 v4 picks up every `ce_*` folder.
"""),
("code", SETUP),
("code", r"""
# ------------------------------------------------------------------ config ---
N_S1_TRAIN = 150_000
INDIA_WEIGHT = 2.0       # sampling weight of India S1s relative to US
N_S1_VALID = 5_000
NEG_PER_S1 = 8
SEED = 31
EPOCHS, BATCH, LR, MAX_LEN = 1, 64, 2e-5, 128
TIME_BUDGET_H = 2.4
OUT = ARTIFACTS_DIR / "ce_xlmr_v2"
"""),
("code", r"""
import gc
from ber.data import normalized_split
from ber.io import find_artifact, find_artifacts
from ber import crossenc as CE

init = next((c.parent for c in find_artifacts("config.json") if c.parent.name == "ce_xlmr"), None)
print("starting model:", init)
assert init, "attach 16_crossenc_train"
sample_ids = pl.read_parquet(find_artifact("sample_ids.parquet"))
s1_all, pool = normalized_split("train")
s1_raw = s1_all.select("entity_id", "business_name", "business_address")
pool_raw = pool.select("entity_id", "business_name", "business_address")
del s1_all, pool; gc.collect()

def hard_pairs(role, n_s1, seed, india_weight=1.0):
    cand = pl.read_parquet(find_artifact(f"candidates_{role}.parquet"))
    ids = cand.select("source1_entity_id").unique().join(
        sample_ids.select("source1_entity_id", "country"), on="source1_entity_id")
    w = np.where(ids["country"].to_numpy() == "India", india_weight, 1.0)
    rng = np.random.default_rng(seed)
    pick = rng.choice(ids.height, size=min(n_s1, ids.height), replace=False, p=w / w.sum())
    ids = ids[pick].select("source1_entity_id")
    cand = cand.join(ids, on="source1_entity_id", how="semi")
    score_cols = [c for c in cand.columns if c.endswith("_score")]
    cand = cand.with_columns(pl.max_horizontal(score_cols).alias("_best"))
    neg = (cand.filter(pl.col("label") == 0).sort("_best", descending=True)
               .group_by("source1_entity_id", maintain_order=True).head(NEG_PER_S1))
    df = pl.concat([cand.filter(pl.col("label") == 1), neg]).select("source1_entity_id", "cand_id", "label")
    return CE.pair_texts(df, s1_raw, pool_raw).sample(fraction=1.0, shuffle=True, seed=seed)

tr = hard_pairs("train", N_S1_TRAIN, SEED, INDIA_WEIGHT)
va = hard_pairs("valid", N_S1_VALID, 2)
print(f"train pairs {tr.height:,} (pos {tr['label'].mean():.2f}) | valid pairs {va.height:,}")
print("v2 input example:", CE.format_texts(tr["text_a"].head(2).to_list(), tr["text_b"].head(2).to_list(), "v2"))
"""),
("code", r"""
loaded = CE.train_v2(tr, OUT, init=str(init), epochs=EPOCHS, bs=BATCH, lr=LR, max_len=MAX_LEN, valid=va,
                     seed=SEED, time_budget_s=TIME_BUDGET_H * 3600)
"""),
]

build("16d_crossenc_v2.ipynb", cells)
