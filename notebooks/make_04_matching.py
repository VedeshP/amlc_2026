from _nbbuild import build, SETUP

CONFIG = "__CONFIG__"
CONFIG_TEMPLATE = r"""
# ------------------------------------------------------------------ config ---
TRAIN_FOLDS, VALID_FOLD = {train_folds}, 0
TRAIN_S1 = {train_s1}         # S1 entities sampled from TRAIN_FOLDS (None = all of them)
VALID_S1 = 100_000          # S1 entities sampled from VALID_FOLD (None = whole fold)
FEATURE_CHUNK_S1 = 100_000  # S1 per feature-building chunk (memory control)
MAX_K = 12                  # at most this many matches per S1 are considered by the decision rule
THRESHOLDS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
RUN_TEST = True             # predict the full test set -> output/matching_results.tsv + candidate_pairs.tsv
TEST_CHUNK_S1 = 150_000     # S1 per feature/predict chunk on test (memory control)
XGB_PARAMS = {xgb_params}
NUM_BOOST_ROUND, EARLY_STOP = {rounds}, 150
SAVE_TRAIN_CANDIDATES = True   # keep train/valid candidates in the output for later runs

# Candidates: blocking_v1.json / candidates_*.parquet from attached notebooks (kaggle_run --sources)
# are reused when present; otherwise the built-in production pipeline runs
# (nameaddr_char@10 + addr_word@5 + name_char@3, exact; dev recall ~0.963, oracle F0.5 ~0.987).
MATCH_DIR = ARTIFACTS_DIR / "matching_v1"; MATCH_DIR.mkdir(parents=True, exist_ok=True)
"""

cells = [
("md", r"""
# 04 · Matching v1: GBDT pair classifier + expected-F0.5 decision

The simplest version of the Foursquare winners' recipe:

| step | what | from |
|---|---|---|
| candidates | `BlockingPipeline` from notebook 03 (or fallback budgets) | our blocking |
| features | rapidfuzz scorers per field, token/number set overlap, zip/PIN equality, blocker scores and ranks, **per-S1 group stats** (max, gap to max, rank) | 2nd place (rapidfuzz, tf-idf), 1st place (id-keyed stats) |
| model | XGBoost binary classifier (GPU if available) | 1st and 2nd place GBDT stage |
| decision | **exclusive assignment** (each S2/S3 record matches at most one S1) + per-S1 **expected-F0.5 prefix** | this challenge's metric and structure |

Validation: train on a sample of fold `TRAIN_FOLD`, early-stop and score on a sample of fold `VALID_FOLD` using the exact leaderboard metric. Then, if `RUN_TEST`, predict the full test set and write both submission files.
"""),
("code", SETUP),
("code", CONFIG),
("code", r"""
import json, gc
from ber.data import normalized_split
from ber.io import load_ground_truth, write_candidate_pairs, write_matching_results, check_id_lists
from ber.validation import load_folds
from ber.metrics import score_report, blocking_report, macro_fbeta
from ber import blocking as B, features as FE, model as M, decision as D

def find_artifact(name):
    # this run's artifacts first, then outputs of attached notebooks (kaggle_run --sources 03_blocking)
    for root in (ARTIFACTS_DIR, Path("/kaggle/input")):
        if root.exists():
            hits = sorted(root.rglob(name))
            if hits:
                return hits[0]
    return None

cfg_path = find_artifact("blocking_v1.json")
if cfg_path:
    pipe = B.BlockingPipeline.load(cfg_path); print("blocking pipeline from", cfg_path)
else:
    pipe = B.production_pipeline_v1(); print("built-in production pipeline (ber.blocking.production_pipeline_v1)")
print(pipe.budgets)
"""),
("md", r"""## 1. Train / valid candidates"""),
("code", r"""
t = time.time()
s1_all, pool = normalized_split("train")
gt_all = load_ground_truth("train")
folds = load_folds()
print(f"loaded {time.time()-t:.0f}s")

def pick(fold_list, n, seed):
    ids = folds.filter(pl.col("fold").is_in(fold_list))
    if n is not None and n < ids.height:
        ids = ids.sample(n, seed=seed)
    return ids.select(pl.col("source1_entity_id").alias("entity_id"))

ids_tr, ids_va = pick(TRAIN_FOLDS, TRAIN_S1, 1), pick([VALID_FOLD], VALID_S1, 2)

def cached_candidates(ids):
    # previously saved train candidates (notebook 03 folds, earlier 04/05 runs) covering these S1
    found = []
    for name in ["candidates_trainsample.parquet"] + [f"candidates_train_f{f}.parquet" for f in range(5)]:
        path = find_artifact(name)
        if path:
            found.append(pl.read_parquet(path).join(ids.rename({"entity_id": "source1_entity_id"}),
                                                    on="source1_entity_id", how="semi"))
            print("reusing candidates from", path)
    if not found:
        return None
    return pl.concat(found, how="diagonal_relaxed").unique(["source1_entity_id", "cand_id"])

t = time.time()
need = pl.concat([ids_tr, ids_va]).unique()
wide_all = cached_candidates(need)
done = wide_all["source1_entity_id"].unique() if wide_all is not None else pl.Series([], dtype=pl.Utf8)
todo = need.filter(~pl.col("entity_id").is_in(done.to_list()))
if todo.height:
    # one blocking run for every S1 still missing: pays the pool hashing cost once
    print(f"blocking {todo.height:,} S1 ...")
    fresh = pipe.run(s1_all.join(todo, on="entity_id", how="semi"), pool)
    wide_all = fresh if wide_all is None else pl.concat([wide_all, fresh], how="diagonal_relaxed")
if SAVE_TRAIN_CANDIDATES:
    wide_all.drop([c for c in ("label",) if c in wide_all.columns]).write_parquet(
        ARTIFACTS_DIR / "candidates_trainsample.parquet")
parts = {"train": wide_all.join(ids_tr.rename({"entity_id": "source1_entity_id"}), on="source1_entity_id", how="semi"),
         "valid": wide_all.join(ids_va.rename({"entity_id": "source1_entity_id"}), on="source1_entity_id", how="semi")}
del wide_all; gc.collect()

def finish(fold, ids):
    wide = parts[fold]
    if "label" in wide.columns:
        wide = wide.drop("label")
    wide = B.label_pairs(wide, gt_all)
    s1_sub = s1_all.join(ids, on="entity_id", how="semi")
    g = gt_all.join(ids.rename({"entity_id": "source1_entity_id"}), on="source1_entity_id", how="semi")
    rep = blocking_report(g, B.candidate_lists(wide, s1_sub["entity_id"]))
    print(f"fold {fold}: {s1_sub.height:,} S1, {wide.height:,} pairs, pos rate {wide['label'].mean():.3f}, "
          f"recall {rep['pair_recall']:.4f}, oracle F0.5 {rep['oracle_fbeta']:.4f}, {rep['cands_per_s1']:.1f} cands/S1")
    return s1_sub, wide, g, rep

s1_tr, cand_tr, gt_tr, _ = finish("train", ids_tr)
s1_va, cand_va, gt_va, block_rep_va = finish("valid", ids_va)
del parts
print(f"candidates in {time.time()-t:.0f}s")
"""),
("md", r"""## 2. Features"""),
("code", r"""
def featurize(cand, s1, pool, chunk=FEATURE_CHUNK_S1):
    # per-S1 chunks: group features only look inside one S1, so chunking by S1 is exact
    ids = cand["source1_entity_id"].unique(maintain_order=True)
    out = []
    for i in range(0, len(ids), chunk):
        part = cand.join(pl.DataFrame({"source1_entity_id": ids.slice(i, chunk)}), on="source1_entity_id", how="semi")
        X = FE.build_features(part, s1, pool)
        out.append(X.with_columns(pl.col(FE.feature_names(X)).cast(pl.Float32)))
        del part; gc.collect()
    return pl.concat(out, how="diagonal_relaxed")

t = time.time()
X_tr = featurize(cand_tr, s1_all, pool)
X_va = featurize(cand_va, s1_all, pool)
del cand_tr, cand_va; gc.collect()
FEATS = FE.feature_names(X_tr)
print(f"{len(FEATS)} features, train {X_tr.shape}, valid {X_va.shape} in {time.time()-t:.0f}s")
print(FEATS)
"""),
("code", r"""
# sanity: feature distributions for positives vs negatives
X_tr.group_by("label").agg([pl.col(c).fill_nan(None).mean().round(3) for c in
    ["name_core_tset", "addr_norm_tset", "addr_num_jacc", "zip_eq", "blk_best_score", "name_core_tset_s1gap", "n_blockers"]])
"""),
("md", r"""## 3. Train"""),
("code", r"""
booster = M.train_xgb(X_tr, X_va, FEATS, XGB_PARAMS, num_boost_round=NUM_BOOST_ROUND,
                      early_stopping_rounds=EARLY_STOP, quantile=True)
M.save(booster, FEATS, MATCH_DIR / "xgb_v1.json")
print(M.importance(booster, 30))
"""),
("md", r"""
## 4. Decision rule on validation (exact leaderboard metric)

The valid score counts **all** true matches of each valid S1, including ones blocking missed. The blocking oracle is the ceiling.
"""),
("code", r"""
pred_va = X_va.select("source1_entity_id", "cand_id", "label").with_columns(pl.Series("p", M.predict(booster, X_va, FEATS)))
pred_va = D.exclusive_assignment(pred_va, "p", "p_excl")
ids_va = s1_va["entity_id"]
by_country = s1_va.select(pl.col("entity_id").alias("source1_entity_id"), "country")

results = []
for t_ in THRESHOLDS:
    for col in ("p", "p_excl"):
        sub = D.decide_threshold(pred_va, ids_va, t_, col)
        results.append({"rule": f"threshold {t_}", "prob": col, "F0.5": macro_fbeta(gt_va, sub)})
for col in ("p", "p_excl"):
    sub = D.decide_expected_f(pred_va, ids_va, col, max_k=MAX_K)
    results.append({"rule": "expected-F", "prob": col, "F0.5": macro_fbeta(gt_va, sub)})
res = pl.DataFrame(results).sort("F0.5", descending=True)
print(f"blocking ceiling (oracle F0.5) on valid: {block_rep_va['oracle_fbeta']:.4f}")
res
"""),
("code", r"""
best = res.row(0, named=True)
def apply_rule(pred, ids, rule=best["rule"], col=best["prob"]):
    if rule == "expected-F":
        return D.decide_expected_f(pred, ids, col, max_k=MAX_K)
    return D.decide_threshold(pred, ids, float(rule.split()[1]), col)

sub_va = apply_rule(pred_va, ids_va)
rep = score_report(gt_va, sub_va, by=by_country)
print("best rule:", best)
print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rep.items()}, indent=1, default=str))
json.dump({"rule": best["rule"], "prob": best["prob"], "valid": rep, "blocking": block_rep_va},
          open(MATCH_DIR / "decision_v1.json", "w"), indent=1, default=str)
"""),
("md", r"""## 5. Error analysis"""),
("code", r"""
chosen = sub_va.explode("matches").drop_nulls().rename({"matches": "cand_id"}).with_columns(pl.lit(1).alias("pred"))
ev = pred_va.join(chosen, on=["source1_entity_id", "cand_id"], how="left").with_columns(pl.col("pred").fill_null(0))
show = lambda d: (d.join(s1_all.select(pl.col("entity_id").alias("source1_entity_id"), "business_name", "business_address"), on="source1_entity_id")
                    .join(pool.select(pl.col("entity_id").alias("cand_id"), pl.col("business_name").alias("name_p"), pl.col("business_address").alias("addr_p")), on="cand_id")
                    .select("p", "business_name", "name_p", "business_address", "addr_p"))
print("FALSE POSITIVES (predicted, not true):")
print(show(ev.filter((pl.col("pred") == 1) & (pl.col("label") == 0)).sort("p", descending=True).head(15)))
print("FALSE NEGATIVES (true candidate, not predicted):")
print(show(ev.filter((pl.col("pred") == 0) & (pl.col("label") == 1)).sort("p", descending=True).head(15)))
"""),
("md", r"""## 6. Test: candidates → features → probabilities → submission"""),
("code", r"""
if RUN_TEST:
    del X_tr, X_va, s1_all, pool; gc.collect()
    s1_te, pool_te = normalized_split("test")
    print(s1_te.group_by("country").len())
    t = time.time()
    cached = find_artifact("candidates_test.parquet")
    wide_te = pl.read_parquet(cached) if cached else pipe.run(s1_te, pool_te, out_path=ARTIFACTS_DIR / "candidates_test.parquet")
    wide_te = wide_te.drop([c for c in ("label",) if c in wide_te.columns])
    print(f"test candidates: {wide_te.height:,} pairs ({wide_te.height/s1_te.height:.1f}/S1), {time.time()-t:.0f}s")

    cand_lists = B.candidate_lists(wide_te, s1_te["entity_id"])
    write_candidate_pairs(cand_lists, OUTPUT_DIR / "candidate_pairs.tsv")

    ids_te = s1_te["entity_id"]
    preds = []
    for i in range(0, len(ids_te), TEST_CHUNK_S1):
        chunk_ids = pl.DataFrame({"source1_entity_id": ids_te.slice(i, TEST_CHUNK_S1)})
        part = wide_te.join(chunk_ids, on="source1_entity_id", how="semi")
        Xp = FE.build_features(part, s1_te, pool_te)
        preds.append(Xp.select("source1_entity_id", "cand_id").with_columns(pl.Series("p", M.predict(booster, Xp, FEATS))))
        print(f"  chunk {i//TEST_CHUNK_S1}: {part.height:,} pairs ({time.time()-t:.0f}s)", flush=True)
        del Xp, part; gc.collect()
    pred_te = D.exclusive_assignment(pl.concat(preds), "p", "p_excl")   # global: all test S1 compete
    pred_te.write_parquet(MATCH_DIR / "pred_test.parquet")
    sub_te = apply_rule(pred_te, ids_te)

    problems = check_id_lists(sub_te, "matches", ids_te.to_list(), pool_te["entity_id"])
    cands_ok = sub_te.join(cand_lists, on="source1_entity_id").select(
        (pl.col("matches").list.set_difference("candidates").list.len() == 0).all()).item()
    print("format problems:", problems or "none", "| matches subset of candidates:", cands_ok)
    write_matching_results(sub_te, OUTPUT_DIR / "matching_results.tsv")
    stats = sub_te.join(s1_te.select(pl.col("entity_id").alias("source1_entity_id"), "country"), on="source1_entity_id")
    print(stats.group_by("country").agg(pl.col("matches").list.len().mean().alias("mean_matches"),
                                        (pl.col("matches").list.len() == 0).mean().alias("empty_share")))
    print(f"done in {time.time()-t:.0f}s ->", OUTPUT_DIR / "matching_results.tsv")
"""),
]

def make(path, **cfg):
    config = CONFIG_TEMPLATE.format(**cfg)
    build(path, [("code", config) if c == ("code", CONFIG) else c for c in cells])

# v1 baseline (what produced LB 0.954): 150k S1 from fold 1
make("04_matching.ipynb", train_folds=[1], train_s1="150_000", xgb_params="{}", rounds=2000)
# bigger + more regularised: 600k S1 from folds 1-3. Attach 04's output to reuse its test candidates:
#   python tools/kaggle_run.py notebooks/05_matching_big.ipynb --no-wait --sources 04_matching
make("05_matching_big.ipynb", train_folds=[1, 2, 3], train_s1="600_000", rounds=5000,
     xgb_params='{"learning_rate": 0.05, "max_depth": 8, "min_child_weight": 20, "reg_lambda": 5.0, '
                '"colsample_bytree": 0.7, "subsample": 0.8}')
