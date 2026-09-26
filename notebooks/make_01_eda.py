from _nbbuild import build, SETUP

cells = [
("md", r"""
# 01 · EDA: Business Entity Resolution

Goal: understand the data enough to design **blocking** (recall ceiling) and the **decision rule** (macro F0.5).

Questions this notebook answers:
1. Sizes, countries and field quality per source and split (train vs test; France is test-only).
2. Ground-truth structure: match-set sizes, singleton rate, S2 vs S3 split, whether a pool record can match more than one S1.
3. What noise separates true pairs (name vs address similarity, scripts, empty fields).
4. Hard negatives: repeated names and repeated addresses across distinct S1 entities.
"""),
("code", SETUP),
("code", r"""
from ber.io import load_sources, load_ground_truth
from ber.data import normalized_split
t = time.time()
train = load_sources("train"); test = load_sources("test")
gt = load_ground_truth("train")
print(f"loaded in {time.time()-t:.1f}s")
pl.DataFrame([{"split": sp, "source": s, "rows": d.height, **{c: d.filter(pl.col("country")==c).height for c in ["US","India","France"]}}
              for sp, dd in [("train", train), ("test", test)] for s, d in dd.items()])
"""),
("md", r"""## 1. Field quality per source"""),
("code", r"""
def quality(d, name):
    return {
        "source": name, "rows": d.height,
        "empty_addr": (d["business_address"] == "").mean(),
        "native_script_name": d["business_name"].str.contains(r"[^\x00-\x7F]").mean(),
        "native_script_addr": d["business_address"].str.contains(r"[^\x00-\x7F]").mean(),
        "upper_name": (d["business_name"] == d["business_name"].str.to_uppercase()).mean(),
        "upper_addr": (d["business_address"] == d["business_address"].str.to_uppercase()).mean(),
        "name_len": d["business_name"].str.len_chars().mean(),
        "addr_len": d["business_address"].str.len_chars().mean(),
    }
rows = []
for sp, dd in [("train", train), ("test", test)]:
    for s, d in dd.items():
        for c in d["country"].unique().sort().to_list():
            rows.append(quality(d.filter(pl.col("country") == c), f"{sp}/{s}/{c}"))
pl.DataFrame(rows)
"""),
("code", r"""
# France (test only): what does it look like?
for s in ("S1", "S2", "S3"):
    print(s); print(test[s].filter(pl.col("country") == "France").pipe(sample, 8, seed=0).select("business_name", "business_address"))
"""),
("md", r"""## 2. Ground-truth structure"""),
("code", r"""
g = gt.with_columns(
    pl.col("matches").list.len().alias("k"),
    pl.col("matches").list.eval(pl.element().str.starts_with("S2")).list.sum().alias("k2"),
).with_columns((pl.col("k") - pl.col("k2")).alias("k3"))
g = g.join(train["S1"].select(pl.col("entity_id").alias("source1_entity_id"), "country"), on="source1_entity_id")
print("S1 entities:", g.height, "| singleton rate:", round((g["k"] == 0).mean(), 4), "| mean matches:", round(g["k"].mean(), 3))
print(g.group_by("country").agg((pl.col("k") == 0).mean().alias("singleton_rate"), pl.col("k").mean().alias("mean_k"), pl.len()))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
for a, c in zip(ax, ["k", "k2", "k3"]):
    vc = g[c].value_counts().sort(c); a.bar(vc[c], vc["count"]); a.set_title(f"matches per S1: {c}")
plt.show()
"""),
("code", r"""
pairs = gt.explode("matches").drop_nulls().rename({"matches": "cand_id"})
print("true pairs:", pairs.height, "| unique pool ids among them:", pairs["cand_id"].n_unique())
print("=> every S2/S3 record matches AT MOST ONE S1 (1-to-many from S1 side)" if pairs.height == pairs["cand_id"].n_unique() else "some pool ids match several S1")
for s in ("S2", "S3"):
    n_match = pairs.filter(pl.col("cand_id").str.starts_with(s)).height
    print(f"{s}: {n_match/train[s].height:.3f} of records are matched -> {1-n_match/train[s].height:.3f} are distractors")
"""),
("md", r"""
## 3. What true pairs look like (after normalisation)

`normalized_split` caches the normalised frames to `artifacts/` (reused by notebooks 02–03).
"""),
("code", r"""
s1n, pooln = normalized_split("train")
tp = (pairs.join(s1n.rename({"entity_id": "source1_entity_id"}), on="source1_entity_id")
           .join(pooln.select(pl.col("entity_id").alias("cand_id"), "src",
                              *[pl.col(c).alias(c + "_p") for c in ["business_name", "business_address", "name_core", "name_skel", "addr_norm", "addr_num", "country"]]),
                 on="cand_id"))
print("country agreement on true pairs:", (tp["country"] == tp["country_p"]).mean())

def jacc(a, b):
    sa, sb = pl.col(a).str.split(" "), pl.col(b).str.split(" ")
    return (sa.list.set_intersection(sb).list.len() / sa.list.set_union(sb).list.len()).fill_nan(0.0)

tp = tp.with_columns(
    jacc("name_core", "name_core_p").alias("name_jacc"),
    jacc("addr_norm", "addr_norm_p").alias("addr_jacc"),
    jacc("addr_num", "addr_num_p").alias("num_jacc"),
    (pl.col("name_core") == pl.col("name_core_p")).alias("name_exact"),
    (pl.col("addr_norm_p") == "").alias("pool_addr_empty"),
    pl.col("business_name_p").str.contains(r"[^\x00-\x7F]").alias("pool_name_native"),
)
tp.group_by("country", "src").agg(
    pl.len(), pl.col("name_exact").mean(), pl.col("name_jacc").mean(), pl.col("addr_jacc").mean(),
    (pl.col("name_jacc") == 0).mean().alias("name_no_overlap"), (pl.col("addr_jacc") == 0).mean().alias("addr_no_overlap"),
    ((pl.col("name_jacc") == 0) & (pl.col("addr_jacc") == 0)).mean().alias("both_no_overlap"),
    pl.col("pool_addr_empty").mean(), pl.col("pool_name_native").mean(),
).sort("country", "src")
"""),
("code", r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
for a, c in zip(ax, ["name_jacc", "addr_jacc"]):
    for ctry in ["US", "India"]:
        a.hist(tp.filter(pl.col("country") == ctry)[c].to_numpy(), bins=40, alpha=.5, label=ctry, density=True)
    a.set_title(f"{c} on TRUE pairs"); a.legend()
plt.show()
"""),
("code", r"""
# the hard true pairs: no word overlap on the name (renamed / transliterated / DBA)
print(tp.filter(pl.col("name_jacc") == 0).pipe(sample, 20, seed=1).select("business_name", "business_name_p", "name_skel", "name_skel_p", "addr_jacc"))
"""),
("code", r"""
# true pairs where both name and address share no tokens: unreachable by token blockers
print(tp.filter((pl.col("name_jacc") == 0) & (pl.col("addr_jacc") == 0)).pipe(sample, 15, seed=2)
        .select("business_name", "business_name_p", "business_address", "business_address_p"))
"""),
("md", r"""## 4. Hard negatives: repeated names / addresses among distinct S1 entities"""),
("code", r"""
for c in ["name_core", "addr_norm"]:
    vc = s1n.filter(pl.col(c) != "").group_by("country", c).len()
    print(f"{c}: share of S1 whose value is shared with another S1 (same country):",
          round(vc.filter(pl.col("len") > 1)["len"].sum() / s1n.height, 4))
    print(vc.sort("len", descending=True).head(8))
"""),
("code", r"""
# Most frequent name tokens / address tokens (drive IDF and stop-word choices)
for c in ["name_core", "addr_norm"]:
    tok = s1n.select(pl.col(c).str.split(" ").alias("t")).explode("t")
    print(c, tok["t"].value_counts().sort("count", descending=True).head(25)["t"].to_list())
"""),
("md", r"""
## Key takeaways (fill in after running)

* Singletons are rare (~5.6%), so most of the score comes from multi-match entities where **recall inside the match set** matters.
* Each pool record belongs to at most one S1 → a global **assignment constraint** usable in post-processing and reverse-direction blocking.
* Country always agrees → block within country (open set, France-safe).
* A sizeable share of pool records have empty addresses or fully replaced / native-script names → need **both** name-only and address-only blockers plus a transliteration-robust name key.
"""),
]

build("01_eda.ipynb", cells)
