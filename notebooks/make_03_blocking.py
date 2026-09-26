from _nbbuild import build, SETUP

cells = [
("md", r"""
# 03 · Blocking v1: candidate generation

Blocking sets the **recall ceiling**, since the matcher can only accept pairs it sees. This notebook:

1. Runs a **bank of blockers** on a dev sample of S1 queries against the **full** pool. Pool density drives difficulty, so the pool is never subsampled.
2. Measures each blocker alone (recall@k, speed) and **greedily picks per-blocker budgets** that maximise pair recall under a candidates-per-S1 limit.
3. Explains what is still missed.
4. Saves the chosen `BlockingPipeline` (`artifacts/blocking_v1.json`) and, if enabled, generates full candidate sets for train folds and test, including `output/candidate_pairs.tsv`.

**Engines.** TF-IDF blockers compute exact cosine top-k. With a GPU they run as a sparse × dense product on all visible GPUs (Kaggle T4 x2); without one they use `sparse_dot_topn` on the CPU. Key-join blockers are exact joins on rare compound keys (polars). Blocking is unsupervised and fitted on the split it runs on, so France in test is handled like any other country.

Everything below is driven by the config cell.
"""),
("code", SETUP),
("code", r"""
# ------------------------------------------------------------------ config ---
DEV_FOLD = 0
DEV_PER_COUNTRY = 25_000     # S1 queries per country for blocker evaluation (None = whole fold)
K_MAX = 50                   # each blocker proposes up to K_MAX per (S1, pool source) during eval
MAX_CANDS_PER_S1 = 30        # union budget (S2 + S3 together): the matcher's workload
USE_DENSE = False            # multilingual MiniLM blocker (needs internet for the model; GPU strongly advised)
USE_KEYJOIN = False          # key-join blockers: ran Kaggle out of RAM on the full pool (needs rewrite)
PRUNED_VARIANTS = 0.02       # also evaluate char blockers with n-grams in >2% of records dropped (~2x faster)
# the saved pipeline (used by 04 and for test) is chosen among these blockers only (speed):
PIPELINE_BLOCKERS = ["nameaddr_char_p02", "addr_word", "name_char_p02"]
# blockers to (re)compute; the first run showed addr_char / name_skel add little on top of these.
# None = the whole bank.
EVAL_BLOCKERS = ["addr_word", "name_char", "nameaddr_char", "name_char_p02", "nameaddr_char_p02"]

RUN_FULL_TRAIN = False       # candidates for train folds (matcher training data)
FULL_TRAIN_FOLDS = [0, 1]    # which folds (each ~441k S1); more folds = more training data + time
RUN_TEST = False             # candidates for the full test set + output/candidate_pairs.tsv

BLOCK_DIR = ARTIFACTS_DIR / "blocking_v1"
BLOCK_DIR.mkdir(parents=True, exist_ok=True)
"""),
("code", r"""
import json
from dataclasses import replace
from ber.data import normalized_split
from ber.io import load_ground_truth
from ber.validation import load_folds
from ber.metrics import blocking_report
from ber import blocking as B

try:
    import torch
    print("CUDA devices:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
except ImportError:
    print("torch not available -> CPU engine")

t = time.time()
s1_all, pool = normalized_split("train")
gt_all = load_ground_truth("train")
folds = load_folds()
print(f"S1 {s1_all.height:,} | pool {pool.height:,} | {time.time()-t:.0f}s")
"""),
("md", r"""## 1. Dev sample"""),
("code", r"""
dev_ids = folds.filter(pl.col("fold") == DEV_FOLD)
if DEV_PER_COUNTRY:
    dev_ids = pl.concat([g.pipe(sample, DEV_PER_COUNTRY, seed=0)
                         for _, g in dev_ids.group_by("country", maintain_order=True)])
s1_dev = s1_all.join(dev_ids.select(pl.col("source1_entity_id").alias("entity_id")), on="entity_id", how="semi")
gt_dev = gt_all.join(dev_ids.select("source1_entity_id"), on="source1_entity_id", how="semi")
N_TRUE = int(gt_dev["matches"].list.len().sum())
print(s1_dev.group_by("country").len(), "\ntrue pairs in dev:", N_TRUE)
"""),
("md", r"""
## 2. Blocker bank

| name | what | catches |
|---|---|---|
| `addr_word` | word TF-IDF on normalised address | reordered components, abbreviations (after canonicalisation) |
| `addr_char` | char 3-gram TF-IDF on address | typos (*Salisbruy*), glued tokens |
| `name_char` | char 3-gram TF-IDF on core name | name typos, legal-suffix noise, empty pool address |
| `name_skel` | char 2–3-gram on the consonant skeleton | transliterated native-script names (*praim imphrastrkcr* ≈ *prime infrastructure*) |
| `nameaddr_char` | char 3-gram on name + address | joint evidence, usually the strongest single blocker |
| `key_addr_bigram` | exact rare address bigram | near-identical addresses, very cheap |
| `key_name_x_num` | name token × address number | renamed or noisy addresses that keep a number |
| `dense_minilm` *(opt.)* | multilingual sentence embeddings | raw native script, semantic variants |
"""),
("code", r"""
bank = B.default_blockers_v1(top_k=K_MAX, use_dense=USE_DENSE, use_keyjoin=USE_KEYJOIN)
if PRUNED_VARIANTS:
    tag = f"_p{int(round(PRUNED_VARIANTS * 100)):02d}"
    bank += [replace(b, name=b.name + tag, max_df_ratio=PRUNED_VARIANTS) for b in bank
             if isinstance(b, B.TfidfKnnBlocker) and b.analyzer != "word" and b.name in ("nameaddr_char", "name_char")]
if EVAL_BLOCKERS:
    bank = [b for b in bank if b.name in EVAL_BLOCKERS]
for b in bank:
    print(b)

def find_artifact(name):
    # this run first, then outputs of attached notebooks (kaggle_run --sources 03_blocking)
    for root in (BLOCK_DIR, Path("/kaggle/input")):
        if root.exists():
            hits = sorted(root.rglob(name))
            if hits:
                return hits[0]
    return None
"""),
("code", r"""
results, timing = {}, {}
for b in bank:
    path = BLOCK_DIR / f"dev_{b.name}.parquet"
    cached = find_artifact(f"dev_{b.name}.parquet")
    if cached:
        # same fold, seed and DEV_PER_COUNTRY -> same queries; keep only this dev sample to be safe
        r = pl.read_parquet(cached).join(s1_dev.select(pl.col("entity_id").alias("source1_entity_id")),
                                         on="source1_entity_id", how="semi")
        results[b.name] = r.filter(pl.col("rank") <= K_MAX)
        if cached != path:
            results[b.name].write_parquet(path)
        print("cached", b.name, "<-", cached); continue
    t = time.time()
    results[b.name] = b.run(s1_dev, pool)
    timing[b.name] = time.time() - t
    results[b.name].write_parquet(path)

# projected time for a full split = dev time x (S1 per country full / dev), roughly linear in queries
scale = s1_all.height / s1_dev.height
pl.DataFrame([{"blocker": n, "dev_sec": round(s, 1), "proj_full_train_min": round(s * scale / 60, 1)}
              for n, s in timing.items()])
"""),
("md", r"""## 3. Each blocker alone: recall@k"""),
("code", r"""
LEVELS = [1, 2, 3, 5, 10, 20, 30, 50]
rows = []
for name, r in results.items():
    lab = B.label_pairs(r, gt_dev).join(s1_dev.select(pl.col("entity_id").alias("source1_entity_id"), "country"),
                                        on="source1_entity_id")
    n_true_c = gt_dev.join(s1_dev.select(pl.col("entity_id").alias("source1_entity_id"), "country"),
                           on="source1_entity_id").group_by("country").agg(pl.col("matches").list.len().sum().alias("n"))
    for k in LEVELS:
        sub = lab.filter(pl.col("rank") <= k)
        row = {"blocker": name, "k": k, "recall": sub["label"].sum() / N_TRUE,
               "cands_per_s1": sub.height / s1_dev.height}
        for c, n in n_true_c.iter_rows():
            row[f"recall_{c}"] = sub.filter(pl.col("country") == c)["label"].sum() / n
        rows.append(row)
recall_k = pl.DataFrame(rows)
print(recall_k.filter(pl.col("k").is_in([5, 20, 50])).sort("k", "recall", descending=[False, True]))

fig, ax = plt.subplots(figsize=(9, 5))
for name in results:
    d = recall_k.filter(pl.col("blocker") == name)
    ax.plot(d["cands_per_s1"], d["recall"], marker="o", label=name)
ax.set_xlabel("candidates per S1 (S2+S3)"); ax.set_ylabel("pair recall"); ax.set_xscale("log"); ax.grid(alpha=.3); ax.legend()
plt.show()
"""),
("md", r"""
## 4. Union: greedy budget selection

Each step raises the budget of the blocker with the **largest recall gain per extra candidate**, until `MAX_CANDS_PER_S1` is reached.
"""),
("code", r"""
wide = B.label_pairs(B.build_wide(results), gt_dev)
print(f"union of everything at K_MAX: recall={wide['label'].sum()/N_TRUE:.4f}, cands/S1={wide.height/s1_dev.height:.1f}")
pipe_names = [n for n in PIPELINE_BLOCKERS if n in results] or list(results)
print("pipeline chosen among:", pipe_names)
budgets, history = B.select_budgets(wide, pipe_names, N_TRUE, s1_dev.height, MAX_CANDS_PER_S1,
                                    levels=tuple(l for l in (1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50) if l <= K_MAX))
hist = pl.DataFrame(history)
plt.figure(figsize=(8, 4)); plt.plot(hist["cands_per_s1"], hist["pair_recall"], marker=".")
plt.xlabel("candidates per S1"); plt.ylabel("pair recall"); plt.title("greedy budget path"); plt.grid(alpha=.3); plt.show()
print("chosen budgets:", budgets)
"""),
("code", r"""
cand_dev = B.apply_budgets(wide, budgets)
rep = blocking_report(gt_dev, B.candidate_lists(cand_dev, s1_dev["entity_id"]), n_pool=pool.height)
print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rep.items()}, indent=1))
by_c = []
for c in s1_dev["country"].unique().sort().to_list():
    ids_c = s1_dev.filter(pl.col("country") == c)["entity_id"]
    g_c = gt_dev.filter(pl.col("source1_entity_id").is_in(ids_c.to_list()))
    r = blocking_report(g_c, B.candidate_lists(cand_dev.filter(pl.col("source1_entity_id").is_in(ids_c.to_list())), ids_c))
    by_c.append({"country": c, **{k: r[k] for k in ("pair_recall", "entity_full_recall", "oracle_fbeta", "cands_per_s1")}})
pl.DataFrame(by_c)
"""),
("code", r"""
# Drop-one: how much recall each blocker uniquely contributes at the chosen budgets
drop = []
base = B.budget_stats(wide, budgets, N_TRUE, s1_dev.height)
for n, k in budgets.items():
    if k == 0: continue
    st = B.budget_stats(wide, {**budgets, n: 0}, N_TRUE, s1_dev.height)
    drop.append({"blocker": n, "budget": k, "recall_loss_if_dropped": base["pair_recall"] - st["pair_recall"],
                 "cands_saved": base["cands_per_s1"] - st["cands_per_s1"]})
pl.DataFrame(drop).sort("recall_loss_if_dropped", descending=True)
"""),
("md", r"""### Pruned vs exact char blockers (speed/recall trade-off)"""),
("code", r"""
rows = []
for name in results:
    if "_p" not in name: continue
    base = name.rsplit("_p", 1)[0]
    for k in (3, 5, 10, 20):
        r_ex = recall_k.filter((pl.col("blocker") == base) & (pl.col("k") == k))["recall"]
        r_pr = recall_k.filter((pl.col("blocker") == name) & (pl.col("k") == k))["recall"]
        if len(r_ex) and len(r_pr):
            rows.append({"blocker": base, "k": k, "exact": r_ex[0], "pruned": r_pr[0], "delta": r_pr[0] - r_ex[0]})
pl.DataFrame(rows)
"""),
("md", r"""## 5. What is still missed?"""),
("code", r"""
true_pairs = gt_dev.explode("matches").drop_nulls().rename({"matches": "cand_id"})
missed = true_pairs.join(cand_dev.select("source1_entity_id", "cand_id"), on=["source1_entity_id", "cand_id"], how="anti")
m = (missed.join(s1_dev.rename({"entity_id": "source1_entity_id"}), on="source1_entity_id")
           .join(pool.select(pl.col("entity_id").alias("cand_id"), "src",
                             *[pl.col(c).alias(c + "_p") for c in ["business_name", "business_address", "name_core", "addr_norm"]]),
                 on="cand_id"))
def jacc(a, b):
    sa, sb = pl.col(a).str.split(" "), pl.col(b).str.split(" ")
    return (sa.list.set_intersection(sb).list.len() / sa.list.set_union(sb).list.len()).fill_nan(0.0)
m = m.with_columns(jacc("name_core", "name_core_p").alias("name_jacc"), jacc("addr_norm", "addr_norm_p").alias("addr_jacc"),
                   (pl.col("addr_norm_p") == "").alias("pool_addr_empty"),
                   pl.col("business_name_p").str.contains(r"[^\x00-\x7F]").alias("pool_name_native"))
print(f"missed {m.height:,} of {true_pairs.height:,} true pairs")
print(m.group_by("country", "src").agg(pl.len(), pl.col("pool_addr_empty").mean(), pl.col("pool_name_native").mean(),
                                       pl.col("name_jacc").mean(), pl.col("addr_jacc").mean()).sort("country", "src"))
m.pipe(sample, 25, seed=0).select("business_name", "business_name_p", "business_address", "business_address_p")
"""),
("md", r"""## 6. Save the pipeline"""),
("code", r"""
pipe = B.BlockingPipeline([b for b in bank if b.name in budgets], budgets)
pipe.save(ARTIFACTS_DIR / "blocking_v1.json")
json.dump({"dev_report": rep, "budgets": budgets, "max_cands_per_s1": MAX_CANDS_PER_S1, "dev_n_s1": s1_dev.height},
          open(BLOCK_DIR / "dev_summary.json", "w"), indent=1, default=float)
print(json.dumps(pipe.to_dict()["budgets"], indent=1))
"""),
("md", r"""
## 7. Full candidate generation *(flags in the config cell)*

* **Train folds** → `artifacts/candidates_train_f{fold}.parquet`: wide pairs with per-blocker score and rank plus `label`, the matcher's training data. Blocking is unsupervised, so candidates for each fold are generated against the full pool.
* **Test** → `artifacts/candidates_test.parquet` plus `output/candidate_pairs.tsv`, checked against the submission rules.
"""),
("code", r"""
pipe = B.BlockingPipeline.load(ARTIFACTS_DIR / "blocking_v1.json")
if RUN_FULL_TRAIN:
    for f in FULL_TRAIN_FOLDS:
        ids_f = folds.filter(pl.col("fold") == f).select(pl.col("source1_entity_id").alias("entity_id"))
        s1_f = s1_all.join(ids_f, on="entity_id", how="semi")
        t = time.time()
        wide_f = B.label_pairs(pipe.run(s1_f, pool), gt_all)
        wide_f.write_parquet(ARTIFACTS_DIR / f"candidates_train_f{f}.parquet")
        g_f = gt_all.join(ids_f.rename({"entity_id": "source1_entity_id"}), on="source1_entity_id", how="semi")
        r = blocking_report(g_f, B.candidate_lists(wide_f, s1_f["entity_id"]))
        print(f"fold {f}: {wide_f.height:,} pairs, recall={r['pair_recall']:.4f}, oracle={r['oracle_fbeta']:.4f}, "
              f"{r['cands_per_s1']:.1f}/S1, {time.time()-t:.0f}s")
        del wide_f
"""),
("code", r"""
if RUN_TEST:
    from ber.io import write_candidate_pairs, check_id_lists
    del s1_all, pool, results, wide  # free memory before the test run
    s1_test, pool_test = normalized_split("test")
    print(s1_test.group_by("country").len())
    t = time.time()
    wide_test = pipe.run(s1_test, pool_test, out_path=ARTIFACTS_DIR / "candidates_test.parquet")
    cand_test = B.candidate_lists(wide_test, s1_test["entity_id"])
    problems = check_id_lists(cand_test, "candidates", s1_test["entity_id"].to_list(), pool_test["entity_id"])
    print("format problems:", problems or "none")
    write_candidate_pairs(cand_test, OUTPUT_DIR / "candidate_pairs.tsv")
    stats = cand_test.join(s1_test.select(pl.col("entity_id").alias("source1_entity_id"), "country"), on="source1_entity_id")
    print(stats.group_by("country").agg(pl.col("candidates").list.len().mean().alias("cands_per_s1"),
                                        (pl.col("candidates").list.len() == 0).mean().alias("no_cands")))
    print(f"test candidates done in {time.time()-t:.0f}s -> {OUTPUT_DIR / 'candidate_pairs.tsv'}")
"""),
]

build("03_blocking.ipynb", cells)
