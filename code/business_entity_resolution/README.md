# business_entity_resolution

Pipeline package `ber` (in `src/`) for the Amazon ML Challenge 2026 entity-resolution task.

| module | role |
|---|---|
| `ber.config` | paths (env vars `BER_DATA_DIR`, `BER_ARTIFACTS_DIR`, `BER_OUTPUT_DIR`; Kaggle auto-detected) |
| `ber.io` | load TSVs, list/long conversions, write and check submission files |
| `ber.normalize` | transliteration (anyascii), name/address cleaning, legal-suffix removal, consonant skeleton |
| `ber.data` | cached normalised splits |
| `ber.validation` | stratified folds over Source-1 entities |
| `ber.metrics` | exact macro F0.5 (leaderboard metric) and blocking diagnostics |
| `ber.blocking` | blockers (TF-IDF kNN on GPU or CPU, key joins, optional dense), budget selection, `BlockingPipeline` |

Install: `pip install -r requirements.txt`. The end-to-end run instructions will be completed once the
matcher stage is added.
