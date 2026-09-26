# Pipeline v2: what changed, how to run it, who runs what

v2 replaces notebooks 04/05 with five smaller notebooks. Each one saves its results, so a crash
costs one step, not the whole run. Every notebook was executed end to end on the tiny local dataset
(the organisers' `validate_submission.py` passes on the files it produces). None has run at full
scale yet.

## 1. What changed and why

| area | v1 (04/05) | v2 | evidence |
|---|---|---|---|
| **normalisation** | | letter runs merged (`C.I.T.`, `C I T` → `cit`; `North West`, `N.W.` → `nw`); `null`/`none`/`nan` dropped from addresses; ~25 Indian city aliases (`calcutta` → `kolkata`, `bengaluru` → `bangalore` …); 2 more transliterated state names. Cache files are versioned (`norm_v2_*`) | tiny sample: exact `addr_norm` agreement on true pairs 24.0% → 24.7% |
| **blocking** | `nameaddr_char@10 + addr_word@5 + name_char@3` | + `noaddr_name_char@3` (name search among pool records with an **empty address**) + `native_skeladdr@3` (skeleton+address search among **native-script** pool names) | 03 dev sample (50k S1): 3.7% of true pairs missed; 70% of US misses have an empty pool address, most India S2 misses a native name. The two blockers add **+0.52 pt and +0.37 pt** pair recall for +4 cands/S1 each; raising `nameaddr_char` 10→15 gives only +0.35 pt for +9.5 |
| **features** | 93 | + `name_nosp_ratio`, `name_nosp_pratio` (names compared without spaces) | domain-style pool names (`brightindiamill.com` vs "Bright (India) Mill") never match word by word |
| **train sample** | 600k S1 from folds 1–3, random | **450k S1 from folds 1–4, stratified** by country × number of matches; valid 100k from fold 0, stratified | same singleton / many-match mix as the full data |
| **memory** | whole feature table in RAM + a float32 copy + normalised text → OOM | features written per S1 chunk to parquet shards; text freed before training; XGBoost streams shards into a `QuantileDMatrix` (1 byte per value) | 05 died at the start of training (log) |
| **test** | inside the training notebook | separate notebooks: 11 (candidates + `candidate_pairs.tsv`), 13 (predict + `matching_results.tsv`, validator) | a crash in prediction no longer costs 3 h of blocking |
| **rule baseline** | none | notebook 14: exact rules over the full pool + tuned fuzzy rules, next to the model's score | for the methodology document |

## 2. The notebooks and how they connect

```
10_candidates_train  (GPU ~1.5 h) ─┬─► 12_train  (GPU ~1 h) ─┬─► 13_predict_test (GPU ~1.2 h) ─► output/*.tsv
                                   │                         │            ▲
11_candidates_test   (GPU ~3 h)  ──┼─────────────────────────┼────────────┘
                                   └───────────────► 14_rule_baseline (CPU ~15 min) ◄──┘
```

| notebook | needs attached | produces (in `/kaggle/working/`) |
|---|---|---|
| **10_candidates_train** | data only | `artifacts/candidates_train.parquet`, `candidates_valid.parquet` (labelled), `sample_ids.parquet`, `blocking_v2.json`, `blocking_report_v2.json`, `norm_v2_train_S*.parquet` |
| **11_candidates_test** | data only | `artifacts/candidates_test.parquet`, `norm_v2_test_S*.parquet`, `blocking_test_stats_v2.json`, **`output/candidate_pairs.tsv`** |
| **12_train** | 10 | `artifacts/matching_v2/xgb_v2.json` (+ features), `decision_v2.json`, `pred_valid.parquet`, `artifacts/features/valid_*.parquet` |
| **13_predict_test** | 11 + 12 | **`output/matching_results.tsv`**, `output/candidate_pairs.tsv`, `artifacts/matching_v2/pred_test.parquet` |
| **14_rule_baseline** | 10 + 12 | `artifacts/rule_baseline.json` |

Times are estimates scaled from the 03/04/05 Kaggle logs (T4 x2). Critical path:
11 (3 h), in parallel with 10 → 12 (2.5 h), then 13 (1.2 h) ≈ **4.5 h**.

## 3. Commands (from the repo root)

```bash
cd notebooks && for f in make_1*.py; do python $f; done && cd ..      # rebuild the .ipynb files
python tools/kaggle_run.py notebooks/10_candidates_train.ipynb --no-wait
python tools/kaggle_run.py notebooks/11_candidates_test.ipynb --no-wait
# when 10 is COMPLETE:
python tools/kaggle_run.py notebooks/12_train.ipynb --no-wait --sources 10_candidates_train
# when 11 and 12 are COMPLETE:
python tools/kaggle_run.py notebooks/13_predict_test.ipynb --no-wait --sources 11_candidates_test 12_train
python tools/kaggle_run.py notebooks/14_rule_baseline.ipynb --cpu --no-wait --sources 10_candidates_train 12_train
python tools/kaggle_run.py --status 13_predict_test
```

**Across Kaggle accounts** (each teammate uses their own GPU quota):
1. Everyone needs the data dataset `vedeshp/amlc-2026` shared with them (kaggle.com → dataset → Settings → Sharing).
2. Each teammate sets their own username in `tools/kaggle_config.json` (`"user"`), and keeps `data_dataset` as is.
3. A notebook whose output someone else needs must be **shared with them** (notebook → Share → add collaborator).
4. Attach a teammate's notebook with `owner:name`, e.g. `--sources alice:10_candidates_train`.
5. Only a **COMPLETE** run can be attached. An errored run's output can't be (that's why 05's candidates were lost).

## 4. Suggested split for 4 people

| person | runs | then works on |
|---|---|---|
| A | **10** now, then **12** when 10 completes | reads 12's validation report and error analysis; tunes `XGB_PARAMS` / the decision rule |
| B | **11** now (longest job, start first) | checks `blocking_test_stats_v2.json`, especially France vs US/India |
| C | **14** after 12 | fills `Documentation_template.md` from the reports (blocking, rules vs model, errors) |
| D | **13** after 11 + 12, submits | runs `validate_submission.py` locally on the downloaded TSVs, builds the final zip |

Before submitting, compare `decision_v2.json` → `valid.fbeta` with the v1 run (04 scored 0.954 on the
leaderboard). Submit v2 only if the validation score is clearly higher (more than ~0.002).

## 5. Memory design (why 12 will not die like 05)

* Normalised train is loaded once and reduced to the 7 columns features need (`features.slim_inputs`).
* `features.build_feature_shards`: one chunk of 60k S1 (~2M pairs) at a time → `features/<role>_NNN.parquet`.
  Peak RAM is one chunk (a few GB), not the whole table.
* The text columns are deleted before training.
* `model.train_xgb_shards`: `ShardIter` (an `xgb.DataIter`) feeds one shard at a time into
  `xgb.QuantileDMatrix`, which bins each feature into ≤256 buckets and stores 1 byte per value
  (16M pairs × ~100 features ≈ 1.6 GB on the GPU instead of 6.5 GB float32, plus no host copy).
* Prediction (valid in 12, test in 13) also goes chunk by chunk and keeps only `(S1, candidate, p)`.
* If RAM is still tight: lower `FEATURE_CHUNK_S1` (12) or `TEST_CHUNK_S1` (13). Results don't change.

## 6. Files touched

`ber/normalize.py` (v2 rules, `NORM_VERSION`), `ber/data.py` (versioned cache, reuses attached
normalised parquets), `ber/blocking.py` (`POOL_FILTERS`, `pool_filter`, `production_pipeline_v2`),
`ber/validation.py` (`stratified_sample`), `ber/features.py` (no-space name features, shards),
`ber/model.py` (`ShardIter`, `train_xgb_shards`, `predict_shards`), `ber/metrics.py`
(`fbeta_from_counts`), `ber/io.py` (`find_artifact(s)`), new `ber/rules.py`,
`notebooks/make_1{0..4}_*.py`, `tools/kaggle_run.py` (`owner:name` sources).
