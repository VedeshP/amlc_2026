from _nbbuild import build, SETUP

cells = [
("md", r"""
# 16 · Cross-encoder training (xlm-roberta-base, MIT)

**GPU (T4 x2)**, ~1–1.5 h. Attach `10_candidates_train`. Runs in parallel with 15 (no dependency).

The model reads both records as raw text (`name ; address` [SEP] `name ; address`), including native
scripts, and learns P(same business). Training pairs are the *hard* part of the candidate lists: every
true match of the sampled S1s plus their most similar non-matches (highest blocker scores), which is
where the GBDT is unsure. Output: `artifacts/ce_xlmr/` (model + tokenizer) for notebook 17.
"""),
("code", SETUP),
("code", r"""
# ------------------------------------------------------------------ config ---
N_S1_TRAIN = 120_000     # S1 entities whose candidates become training pairs
N_S1_VALID = 5_000
NEG_PER_S1 = 6           # hardest non-matches per S1 (by best blocker score)
MODEL_NAME = "FacebookAI/xlm-roberta-base"
SEED = 1
EPOCHS, BATCH, LR, MAX_LEN = 1, 64, 3e-5, 96
TIME_BUDGET_H = 3.0      # stop training after this and save anyway
OUT = ARTIFACTS_DIR / "ce_xlmr"
"""),
("code", r"""
import gc
from ber.data import normalized_split
from ber.io import find_artifact
from ber import crossenc as CE

sample_ids = pl.read_parquet(find_artifact("sample_ids.parquet"))
s1_all, pool = normalized_split("train")
s1_raw = s1_all.select("entity_id", "business_name", "business_address")
pool_raw = pool.select("entity_id", "business_name", "business_address")
del s1_all, pool; gc.collect()

def hard_pairs(role, n_s1, seed):
    cand = pl.read_parquet(find_artifact(f"candidates_{role}.parquet"))
    ids = cand.select("source1_entity_id").unique()
    ids = ids.sample(min(n_s1, ids.height), seed=seed)
    cand = cand.join(ids, on="source1_entity_id", how="semi")
    score_cols = [c for c in cand.columns if c.endswith("_score")]
    cand = cand.with_columns(pl.max_horizontal(score_cols).alias("_best"))
    neg = (cand.filter(pl.col("label") == 0).sort("_best", descending=True)
               .group_by("source1_entity_id", maintain_order=True).head(NEG_PER_S1))
    df = pl.concat([cand.filter(pl.col("label") == 1), neg]).select("source1_entity_id", "cand_id", "label")
    return CE.pair_texts(df, s1_raw, pool_raw).sample(fraction=1.0, shuffle=True, seed=seed)

tr = hard_pairs("train", N_S1_TRAIN, SEED)
va = hard_pairs("valid", N_S1_VALID, 2)
print(f"train pairs {tr.height:,} (pos {tr['label'].mean():.2f}) | valid pairs {va.height:,}")
print(tr.head(5).select("text_a", "text_b", "label"))
"""),
("code", r"""
loaded = CE.train(tr, OUT, model_name=MODEL_NAME, epochs=EPOCHS, bs=BATCH, lr=LR, max_len=MAX_LEN, valid=va,
                  time_budget_s=TIME_BUDGET_H * 3600)
"""),
]

if __name__ == "__main__":
    build("16_crossenc_train.ipynb", cells)
