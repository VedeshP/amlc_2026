# Running the notebooks on Kaggle (CLI guide)

**One dataset, no code dataset.** The competition data lives in your private Kaggle dataset
`vedeshp/amlc-2026` (set in `tools/kaggle_config.json`). The code is sent **inside the
notebook**: at push time `tools/kaggle_run.py` inserts an extra first cell into the uploaded
copy, and that cell writes the whole `ber` package (`code/business_entity_resolution/src/ber/*.py`)
to `/kaggle/working/ber_src`. Every push therefore carries your current code. The local
`.ipynb` is not modified.

All commands run from the repo root (`B:\new_projects\amlc_2026`).

> **Current pipeline: v2 (notebooks 10–14).** Run order, dependencies, and how teammates attach each
> other's outputs (`--sources owner:name`) are in `docs/PIPELINE_v2.md`. The commands below for 01–04
> still work; 04/05 are superseded.

## Push (upload + start a run)

```bash
python tools/kaggle_run.py notebooks/01_eda.ipynb --cpu --no-wait
python tools/kaggle_run.py notebooks/02_validation.ipynb --cpu --no-wait
python tools/kaggle_run.py notebooks/03_blocking.ipynb --no-wait
python tools/kaggle_run.py notebooks/04_matching.ipynb --no-wait
```

* `--cpu` = no GPU (01/02 don't need one, which saves GPU quota).
* `--no-wait` = return right away. Without it the command waits for the run to finish and downloads the outputs.
* `--sources 03_blocking` attaches that notebook's latest output (`/kaggle/working`) as input.
  For example, 04 then reuses 03's `blocking_v1.json` / candidate parquets instead of recomputing:
  ```bash
  python tools/kaggle_run.py notebooks/04_matching.ipynb --no-wait --sources 03_blocking
  ```
* `--build-only` writes `kaggle_build/<name>/` (notebook + `kernel-metadata.json`) without pushing.

## Check / download

```bash
python tools/kaggle_run.py --status 04_matching
python tools/kaggle_run.py --fetch 04_matching      # -> kaggle_runs/04_matching/ (executed notebook + outputs)
```

Or open `https://www.kaggle.com/code/vedeshp/amlc-04-matching`. The executed notebook shows every
output, and `output/matching_results.tsv` is in its *Output* tab, ready to submit.

## Raw kaggle CLI (what the helper runs)

```bash
kaggle kernels push   -p kaggle_build/04_matching          # folder = .ipynb + kernel-metadata.json
kaggle kernels status vedeshp/amlc-04-matching
kaggle kernels output vedeshp/amlc-04-matching -p kaggle_runs/04_matching -o
```

## Editing notebooks

Notebooks are generated from `notebooks/make_0X_*.py`. After editing a generator, rebuild with
`cd notebooks && python make_04_matching.py`, then push. Editing the `.ipynb` directly also works,
but a rebuild overwrites those edits.

## Notes

* **GPU type.** CLI pushes get Kaggle's default GPU; the CLI cannot request *T4 x2*. To use both T4s,
  open the notebook on kaggle.com → *Settings → Accelerator → GPU T4 x2* → *Save Version*.
  The blocking code uses all visible GPUs automatically.
* A push always starts a batch run ("Save & Run All"). To work interactively, open the pushed notebook
  in the Kaggle editor. The first cell recreates the code, so run it first.
* Internet must be on (the setup cell pip-installs `anyascii`, `sparse_dot_topn`, `rapidfuzz`, recent `polars`).
* Local runs: tiny smoke tests only. Point the code at a sample with `BER_DATA_DIR`,
  `BER_ARTIFACTS_DIR`, `BER_OUTPUT_DIR`.
