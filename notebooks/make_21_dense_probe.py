from _nbbuild import build, SETUP

cells = [
("md", r"""
# 21 · Probe: what do extra blockers find beyond the v4 candidates? (India, validation)

**GPU**, ~30–40 min. Attach `18_blocking_addon` (v4 validation candidates + normalised data) and `10_candidates_train`.

Measures, for the 40k validation India S1s, the true pairs that the v4 candidates miss and that each extra
blocker would add, and at what candidate cost:
* **dense retrieval**: `paraphrase-multilingual-MiniLM-L12-v2` (Apache 2.0) embeds raw `name, address`
  (native scripts kept), exact GPU nearest neighbours
* **TF-IDF** name + address and name + numbers, searched only among short-address pool records
Prints a table and writes `artifacts/probe_21.json`.
"""),
("code", SETUP),
("code", r"""
import json, gc
from ber.data import normalized_split
from ber.io import load_ground_truth, find_artifact
from ber import blocking as B

DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
KS = (3, 5, 10)
ids = pl.read_parquet(find_artifact("sample_ids.parquet")).filter((pl.col("role") == "valid") & (pl.col("country") == "India"))
cv = pl.read_parquet(find_artifact("candidates_valid_v4.parquet"), columns=["source1_entity_id", "cand_id"])
gt = load_ground_truth("train").join(ids.select("source1_entity_id"), on="source1_entity_id", how="semi")
tp = gt.explode("matches").drop_nulls().rename({"matches": "cand_id"})
miss = tp.join(cv, on=["source1_entity_id", "cand_id"], how="anti")
N_all = 345_994   # all validation true pairs (US + India), to express gains in overall recall
print(f"India valid S1 {ids.height:,} | true pairs {tp.height:,} | missed by v4 {miss.height:,}")

s1_all, pool = normalized_split("train")
q = s1_all.join(ids.select(pl.col("source1_entity_id").alias("entity_id")), on="entity_id", how="semi")
pool = pool.filter(pl.col("country") == "India")
del s1_all; gc.collect()
nwords = pl.col("addr_norm").str.split(" ").list.len()
short = pool.filter((pl.col("addr_norm") != "") & (nwords <= 8))
mk = lambda d: d.with_columns((pl.col("name_core") + " " + pl.col("addr_num")).alias("namenum"))
q, short = mk(q), mk(short)
print(f"India pool {pool.height:,} | short-address slice {short.height:,}")

results, found = [], {}
def gain(res, label):
    for k in KS:
        c = res.filter(pl.col("rank") <= k).select("source1_entity_id", "cand_id")
        new = c.join(cv, on=["source1_entity_id", "cand_id"], how="anti")
        g = new.join(miss, on=["source1_entity_id", "cand_id"])
        found[(label, k)] = g.select("source1_entity_id", "cand_id")
        results.append({"blocker": label, "k": k, "new_true": g.height, "share_of_india_miss": g.height / miss.height,
                        "overall_recall_gain": g.height / N_all, "new_pairs_per_india_s1": new.height / ids.height})
"""),
("md", "## TF-IDF on the short-address slice"),
("code", r"""
t = time.time()
gain(B.TfidfKnnBlocker("x", "name_core+addr_norm", "char_wb", (3, 3), max(KS)).run(q, short, verbose=False), "tfidf name+addr (short)")
gain(B.TfidfKnnBlocker("x", "namenum", "char_wb", (3, 3), max(KS)).run(q, short, verbose=False), "tfidf name+numbers (short)")
print(f"tfidf done in {time.time()-t:.0f}s")
"""),
("md", "## Dense retrieval (whole India pool)"),
("code", r"""
from sentence_transformers import SentenceTransformer
t = time.time()
model = SentenceTransformer(DENSE_MODEL, device="cuda")
model.max_seq_length = 64
model.half()
txt = lambda d: d.select(pl.concat_str([pl.col("business_name").fill_null(""), pl.col("business_address").fill_null("")],
                                       separator=", ").alias("t"))["t"].to_list()
def encode(texts):
    return model.encode(texts, batch_size=1024, convert_to_numpy=True, normalize_embeddings=True,
                        show_progress_bar=False).astype(np.float32)
qe = encode(txt(q))
out = []
for src in ("S2", "S3"):
    p_df = pool.filter(pl.col("src") == src)
    pe = encode(txt(p_df))
    print(f"  embedded {src}: {p_df.height:,} in {time.time()-t:.0f}s", flush=True)
    qi, pi, sc = B.topk_dense_torch(qe, pe, max(KS), device="cuda")
    out.append(B._pairs_frame(q, p_df, qi, pi, sc, src))
    del pe; gc.collect()
dense = B._add_rank(pl.concat(out))
gain(dense, "dense MiniLM (full India pool)")
print(f"dense done in {time.time()-t:.0f}s")
"""),
("md", "## Results (and unions)"),
("code", r"""
for combo in [("tfidf name+addr (short)", 10, "tfidf name+numbers (short)", 3),
              ("tfidf name+addr (short)", 10, "dense MiniLM (full India pool)", 5),
              ("tfidf name+addr (short)", 10, "dense MiniLM (full India pool)", 10)]:
    u = pl.concat([found[(combo[0], combo[1])], found[(combo[2], combo[3])]]).unique()
    results.append({"blocker": f"UNION {combo[0]}@{combo[1]} + {combo[2]}@{combo[3]}", "k": None, "new_true": u.height,
                    "share_of_india_miss": u.height / miss.height, "overall_recall_gain": u.height / N_all,
                    "new_pairs_per_india_s1": None})
res = pl.DataFrame(results)
json.dump(res.to_dicts(), open(ARTIFACTS_DIR / "probe_21.json", "w"), indent=1)
pl.Config.set_tbl_rows(40); pl.Config.set_fmt_str_lengths(80); pl.Config.set_tbl_width_chars(200)
print(res)
"""),
]

build("21_dense_probe.ipynb", cells)
