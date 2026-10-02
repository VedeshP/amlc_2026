# business_entity_resolution

Pipeline package `ber` (in `src/`) for the Amazon ML Challenge 2026 entity-resolution task:
normalise → block (candidate generation) → pair features → XGBoost → cross-encoders on the uncertain band →
LightGBM stacker → decision (exclusive assignment + thresholds).

| module | role |
|---|---|
| `ber.config` | paths (env vars `BER_DATA_DIR`, `BER_ARTIFACTS_DIR`, `BER_OUTPUT_DIR`; Kaggle auto-detected) |
| `ber.io` | load TSVs, list/long conversions, write and check submission files, find artifacts |
| `ber.normalize` | transliteration (anyascii), name/address cleaning, legal-suffix removal, consonant skeleton |
| `ber.data` | cached normalised splits (`norm_v2_*.parquet`) |
| `ber.validation` | stratified folds and samples over Source-1 entities |
| `ber.metrics` | exact macro F0.5 (leaderboard metric) and blocking diagnostics |
| `ber.blocking` | TF-IDF kNN blockers (GPU or CPU), pool-slice blockers, budgets, `BlockingPipeline` |
| `ber.features` | ~130 pair features (rapidfuzz, set overlap, legal form, frequencies, blocker evidence, per-S1 group stats), sharded |
| `ber.model` | XGBoost training streamed from feature shards (`QuantileDMatrix`), prediction |
| `ber.crossenc` | xlm-roberta-base cross-encoder: pair text format, fine-tuning, batched scoring |
| `ber.stage2` | stage-2 re-scoring of each candidate in the context of its S1's other candidates (LightGBM) |
| `ber.decision` | exclusive assignment, thresholds (incl. S2/S3-specific), expected-F0.5 decision |
| `ber.rules` | rule-based baselines (exact and fuzzy) |

## Reproduce end to end

Layout of this folder:

```
src/ber/          the pipeline package (all logic)
src/notebooks/    thin driver notebooks, one per stage, plus the make_*.py scripts that generate them
src/tools/        kaggle_run.py: pushes a notebook to Kaggle with src/ber embedded in its first cell
requirements.txt  dependencies
```

Install: `pip install -r requirements.txt`. Data: the organisers' `dataset/` folder (train/test TSVs);
set `BER_DATA_DIR` to it (any layout below it works, files are found by name). Intermediate files go to
`BER_ARTIFACTS_DIR` (default `artifacts/`), submission files to `BER_OUTPUT_DIR` (default `output/`).
Make `ber` importable with `PYTHONPATH=src` (on Kaggle the notebooks' first cell recreates it).

Run the notebooks in this order (we ran them on Kaggle, GPU T4 x2, 30 GB RAM; each stage reads the previous
stages' artifacts, attached on Kaggle with `python src/tools/kaggle_run.py <notebook> --sources <earlier>`):

| step | notebook | produces |
|---|---|---|
| 1 | `10_candidates_train` | train / validation candidate pairs (main blockers) |
| 2 | `11_candidates_test` | test candidate pairs |
| 3 | `18_blocking_addon` | targeted blockers (empty-address, native-script slices) + France re-blocking: candidates v4, `candidate_pairs.tsv` |
| 4 | `15_gbdt_v4` | XGBoost pair model (features streamed from disk) + test probabilities |
| 5 | `16c_crossenc_base2`, `16d_crossenc_v2` | two fine-tuned xlm-roberta-base cross-encoders |
| 6 | `17_blend_v4` | cross-encoder scores on the uncertain band |
| 7 | `20_stack` | LightGBM stacker, decision rule (exclusive assignment + S2/S3 thresholds), final probabilities |
| 8 | `22a_rescue_score` | India rescue candidates (short-address blocker) scored by the cross-encoder |
| 9 | `23_france_variants` | final `matching_results.tsv` (with the India rescue merge of `22b_rescue_merge`) and `candidate_pairs.tsv` |

Exploration and evaluation notebooks (not needed to reproduce the submission): `01_eda`, `02_validation`,
`03_blocking`, `14_rule_baseline`, `19_stage2*`, `21_dense_probe`, `99_gpu_bench`.

Blocking and features are deterministic (up to the order of exactly tied scores); XGBoost, LightGBM and the
cross-encoders use seed 42. No external data, APIs or geocoding are used. Pretrained weights: `xlm-roberta-base`
(MIT). The only other non-code resource is anyascii's built-in transliteration table.
