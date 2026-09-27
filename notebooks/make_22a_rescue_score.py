from _nbbuild import build, SETUP

cells = [
("md", r"""
# 22a · Rescue candidates for India: extra blockers → new pairs only → cross-encoder scores

**GPU (T4 x2)**. Attach `18_blocking_addon`, `10_candidates_train`, `16d_crossenc_v2`.
Runs before 20 finishes; `22b` merges the result into 20's submission.

For India S1s (validation sample and all of test): run the extra blockers chosen from the probe (21), keep only the
pairs that the v4 candidates do **not** already contain, and score them with the best cross-encoder (16d), which
reads the raw text and does not need the GBDT's blocker features.
Outputs: `artifacts/rescue/valid_new.parquet` (with label) and `test_new.parquet`, both with the cross-encoder score `ce`.
"""),
("code", SETUP),
("code", r"""
# ------------------------------------------------------------------ config (set from the probe, notebook 21) ---
TFIDF_SHORT_K = 5          # TF-IDF name+address among short-address pool records (probe 21: 18% of India misses)
DENSE_K = 0                # dense MiniLM retrieval: off (probe 21: 8% of misses at 7 pairs/S1 vs 18% at 4.6 for TF-IDF)
DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OUT = ARTIFACTS_DIR / "rescue"; OUT.mkdir(parents=True, exist_ok=True)
"""),
("code", r"""
import json, gc
from ber.data import normalized_split
from ber.io import load_ground_truth, find_artifact, find_artifacts
from ber import blocking as B, crossenc as CE

KEYS = ["source1_entity_id", "cand_id"]
ce_dir = next((c.parent for c in find_artifacts("config.json") if c.parent.name == "ce_xlmr_v2"), None)
assert ce_dir, "attach 16d_crossenc_v2"
if DENSE_K:
    from sentence_transformers import SentenceTransformer
    dense_model = SentenceTransformer(DENSE_MODEL, device="cuda"); dense_model.max_seq_length = 64; dense_model.half()

txt = lambda d: d.select(pl.concat_str([pl.col("business_name").fill_null(""), pl.col("business_address").fill_null("")],
                                       separator=", ").alias("t"))["t"].to_list()
def encode(texts):
    return dense_model.encode(texts, batch_size=1024, convert_to_numpy=True, normalize_embeddings=True,
                              show_progress_bar=False).astype(np.float32)

def new_pairs(q, pool, old_path):
    # extra blockers for India S1s `q` against the India pool; keep pairs absent from the v4 candidates
    parts = []
    if TFIDF_SHORT_K:
        nwords = pl.col("addr_norm").str.split(" ").list.len()
        short = pool.filter((pl.col("addr_norm") != "") & (nwords <= 8))
        r = B.TfidfKnnBlocker("x", "name_core+addr_norm", "char_wb", (3, 3), TFIDF_SHORT_K).run(q, short, verbose=False)
        parts.append(r.select(KEYS))
    if DENSE_K:
        qe = encode(txt(q))
        for src in ("S2", "S3"):
            p_df = pool.filter(pl.col("src") == src)
            qi, pi, sc = B.topk_dense_torch(qe, encode(txt(p_df)), DENSE_K, device="cuda")
            parts.append(B._pairs_frame(q, p_df, qi, pi, sc, src).select(KEYS))
            gc.collect()
    ids = q.select(pl.col("entity_id").alias("source1_entity_id"))
    old = pl.scan_parquet(old_path).select(KEYS).join(ids.lazy(), on="source1_entity_id", how="semi").collect()
    return pl.concat(parts).unique().join(old, on=KEYS, how="anti")

def score(pairs, s1, pool):
    t = time.time()
    df = CE.pair_texts(pairs, s1.select("entity_id", "business_name", "business_address"),
                       pool.select("entity_id", "business_name", "business_address"))
    ce = CE.predict(df, CE.load_model(str(ce_dir)))
    print(f"  cross-encoder on {len(ce):,} pairs in {time.time()-t:.0f}s", flush=True)
    return pairs.with_columns(pl.Series("ce", ce))
"""),
("md", "## Validation (India S1s of the validation sample)"),
("code", r"""
t = time.time()
ids = pl.read_parquet(find_artifact("sample_ids.parquet")).filter((pl.col("role") == "valid") & (pl.col("country") == "India"))
s1_all, pool = normalized_split("train")
q = s1_all.join(ids.select(pl.col("source1_entity_id").alias("entity_id")), on="entity_id", how="semi")
pool = pool.filter(pl.col("country") == "India")
del s1_all; gc.collect()
nv = new_pairs(q, pool, find_artifact("candidates_valid_v4.parquet"))
print(f"valid: {nv.height:,} new pairs ({nv.height / ids.height:.1f} per India S1) in {time.time()-t:.0f}s")
nv = score(nv, q, pool)
pos = load_ground_truth("train").join(ids.select("source1_entity_id"), on="source1_entity_id", how="semi") \
        .explode("matches").drop_nulls().rename({"matches": "cand_id"}).with_columns(pl.lit(1, pl.Int8).alias("label"))
nv = nv.join(pos, on=KEYS, how="left").with_columns(pl.col("label").fill_null(0))
hi = nv.filter(pl.col("ce") >= 0.5)
print(f"valid new pairs: {nv['label'].sum():,} true | {hi.height:,} with ce >= 0.5, of which {hi['label'].sum():,} true")
nv.write_parquet(OUT / "valid_new.parquet")
del q, pool; gc.collect()
"""),
("md", "## Test (all India S1s)"),
("code", r"""
t = time.time()
s1_te, pool_te = normalized_split("test")
q = s1_te.filter(pl.col("country") == "India")
pool_te = pool_te.filter(pl.col("country") == "India")
del s1_te; gc.collect()
nt = new_pairs(q, pool_te, find_artifact("candidates_test_v4.parquet"))
print(f"test: {nt.height:,} new pairs ({nt.height / q.height:.1f} per India S1) in {time.time()-t:.0f}s")
nt = score(nt, q, pool_te)
nt.write_parquet(OUT / "test_new.parquet")
json.dump({"valid_new": nv.height, "test_new": nt.height, "tfidf_short_k": TFIDF_SHORT_K, "dense_k": DENSE_K},
          open(OUT / "rescue_summary.json", "w"), indent=1)
print(f"done in {time.time()-t:.0f}s")
"""),
]

build("22a_rescue_score.ipynb", cells)
