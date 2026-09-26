# Architecture v1: how the whole pipeline works

This guide explains **what** each piece does, **why** it exists, and **how** the notebooks
and Python files fit together. It follows one record through the pipeline
and then goes file by file.

---

## 0. The problem in one paragraph

We get three tables of businesses (name, address, country). **Source 1 (S1)** is clean
and de-duplicated. **Source 2 / Source 3 (S2/S3)** are noisy copies from other vendors: typos,
abbreviations, reordered addresses, names written in Hindi/Tamil/…, missing fields, and plenty
of look-alikes that are *not* the same business. For every S1 record we must output
**the list of S2/S3 ids that are the same business** (possibly empty). The score is
**macro F0.5**: an F-score per S1 record, averaged over all S1 records, weighting precision 2× over recall.

Facts from our EDA that drive every design decision:

| fact | consequence |
|---|---|
| train: 2.2M S1, 5.0M S2, 5.3M S3 (test is similar and adds **France**) | we can't compare everything with everything (10¹³ pairs), so we need **blocking** |
| only **5.6%** of S1 have no match; mean **3.5** matches per S1 | finding *several* matches per S1 matters: a perfect "top-1 only" system scores just 0.696 |
| every S2/S3 record matches **at most one** S1 | a strong constraint we exploit in the decision step |
| country is identical on 100% of true pairs | we only compare records within the same country |
| names are synthetic from a small vocabulary (~40% of pool names repeat) | the **address** is the main identity signal; the name breaks ties |
| ~3% of pool addresses are empty; some names are in Indic scripts or fully replaced | we need both name-only and address-only evidence, plus transliteration |

---

## 1. The big picture

```
                 ┌───────────────────────────── ber (python package) ─────────────────────────────┐
 raw TSVs ──► io.load_* ──► normalize ──► blocking ──► features ──► model ──► decision ──► io.write_*
 (7 files)        │          (clean text)   (candidates)  (numbers     (P(match))  (final lists)   (2 TSVs)
                  │                                        per pair)
                  └──► metrics (the exact leaderboard score) + validation (folds): used to measure every stage
```

In words:

1. **Normalize**: turn every name and address into clean, comparable text.
2. **Blocking**: for each S1, cheaply pick ~30–60 *candidate* S2/S3 records that might match
   (→ `candidate_pairs.tsv`). Anything not picked here can never be matched, so this stage sets the
   **recall ceiling**.
3. **Features**: for each (S1, candidate) pair compute ~100 numbers describing how similar they are.
4. **Model**: a gradient-boosted tree model (XGBoost) turns those numbers into
   **P(same business)**.
5. **Decision**: turn probabilities into the final list per S1, choosing the list that maximises the
   *expected* F0.5 (→ `matching_results.tsv`).

This is exactly the structure used by the top Foursquare Location Matching solutions:
candidates → GBDT on similarity features → post-processing.

---

## 2. How the files relate (notebooks vs. Python package)

```
amlc_2026/
├── code/business_entity_resolution/src/ber/   ← ALL the real logic (reusable, importable)
│   ├── config.py      paths & constants
│   ├── io.py          read/write TSVs, list<->pair conversions, format checks
│   ├── normalize.py   text cleaning
│   ├── data.py        cached normalised data
│   ├── validation.py  folds
│   ├── metrics.py     leaderboard metric + blocking diagnostics
│   ├── blocking.py    candidate generation
│   ├── features.py    pair features
│   ├── model.py       XGBoost train/predict
│   └── decision.py    probabilities → final match lists
├── notebooks/
│   ├── make_01_eda.py … make_04_matching.py   ← generators: python files that WRITE the .ipynb
│   ├── _nbbuild.py                             ← shared helper + the common SETUP cell
│   └── 01_eda.ipynb … 04_matching.ipynb        ← thin "drivers": call ber functions, show results
├── tools/kaggle_run.py + kaggle_config.json    ← push a notebook to Kaggle with ber embedded
├── student_resource/                           ← organisers' files (data, validator, template)
├── artifacts/  (gitignored)                    ← cached intermediate files
└── output/     (gitignored)                    ← the two submission TSVs
```

**Why this split?**
* The **notebooks are thin**. They hold configuration, call functions, and show tables and plots.
  They contain almost no algorithm code.
* The **package holds the logic** once, so every notebook uses the same normalisation, the
  same metric, the same blocker. The final submission zip also has to contain
  `code/business_entity_resolution/src/`, and this is it.
* **Generators (`make_0X_*.py`)**: each notebook is written by a small Python script listing its
  cells. They keep notebooks reproducible and easy to diff. After editing a generator run
  `python make_04_matching.py` to rebuild `04_matching.ipynb`.

**How a notebook finds the package** (the SETUP cell, from `_nbbuild.py`):
* **Locally**: adds `code/business_entity_resolution/src` to `sys.path`, then `import ber...`.
* **On Kaggle**: `tools/kaggle_run.py` inserted an extra first cell containing the text of every
  `ber/*.py` file. That cell writes them to `/kaggle/working/ber_src/ber/`, and SETUP adds that folder
  to `sys.path`. So every push carries the current code, and no code dataset is needed.

**Where the data comes from**: `ber.config.DATA_DIR`. Locally it is `student_resource/dataset`; on
Kaggle it is `/kaggle/input`, and `ber.io.find_data_file` searches by file name, so any folder
layout inside your Kaggle dataset works. Env vars `BER_DATA_DIR`, `BER_ARTIFACTS_DIR`,
`BER_OUTPUT_DIR` override everything; that's how the tiny local smoke tests work.

---

## 3. One record through the whole pipeline

*(The normalised strings below are real outputs of our code; the scores and probabilities are
illustrative.)*

S1 record:
```
S1-…  | Prime Infrastructure Pvt Ltd | Shop No. 214, Diamond Trade Centre, Indore, Madhya Pradesh | India
```
A true match in S2 (native script, abbreviated state):
```
S2-…  | प्राइम इंफ्रास्ट्रक्चर प्रा. लि.   | SHOP NO. 214, INDORE, MP | India
```

**① normalize** (`normalize.normalize_frame`)

| column | S1 | S2 |
|---|---|---|
| `name_norm` | `prime infrastructure pvt ltd` | `praim imphrastrkcr pra li` (anyascii transliteration) |
| `name_core` (legal words removed) | `prime infrastructure` | `praim imphrastrkcr` |
| `name_skel` (consonant skeleton) | `prm nfrstrktr` | `prm mfrstrkr` ← now similar! |
| `addr_norm` | `shop no 214 diamond trade centre indore mp` | `shop no 214 indore mp` |
| `addr_num` | `214` | `214` |

**② blocking**: among the ~2M Indian S2 records, the `nameaddr_char` blocker (character
3-grams of name + address, TF-IDF cosine) ranks this S2 record near the top for our S1, so it
becomes a **candidate** with columns like `nameaddr_char_score=0.71, nameaddr_char_rank=1`,
`name_skel_score=0.62`, `key_addr_bigram_score=…`.

**③ features**: e.g. `addr_norm_tset=100` (every token of the shorter address is in the
longer one), `addr_num_jacc=1.0`, `name_skel_ratio≈80`, `name_core_tset` low (different
spelling), `pool_name_native=1`, `blk_best_score_s1gap=0` (this is the best candidate this S1 has).

**④ model** → `p = 0.97`.

**⑤ decision**: S1's candidates sorted by p: `[0.97, 0.94, 0.88, 0.12, 0.03…]` → expected F0.5
is highest when predicting the first 3 → output those 3 ids.

---

## 4. The Python package, file by file

### 4.1 `config.py`: where things live
* `ON_KAGGLE`: true if `/kaggle/input` exists.
* `DATA_DIR`, `ARTIFACTS_DIR`, `OUTPUT_DIR`: resolved as *env var → Kaggle default → local repo
  default*. Directories are created on import.
* `BETA = 0.5` (the F-beta), `SEED = 42`, `N_FOLDS = 5`.

### 4.2 `io.py`: reading and writing
* `read_tsv(path)`: polars reader with `separator="\t"` and **`quote_char=None`**. The data contains
  raw `"` characters that would otherwise break parsing. Everything is read as a string.
* `find_data_file(split, fname)`: finds e.g. `train_source2.tsv` anywhere under `DATA_DIR`.
* `load_source(split, i)`: one source table, nulls → `""`.
* `load_ground_truth()`: turns `"S2-1,S3-9"` into a **list column** `matches = ["S2-1","S3-9"]`
  (empty list for singletons). The whole code base uses this "one row per S1 + list" shape, which
  mirrors the submission format.
* `pairs_to_lists(pairs, s1_ids)`: long table `(S1, cand)` → one row per S1 with a list, **including
  S1s that have no pairs** (empty list). Every submission must contain every S1, and this
  function guarantees it.
* `write_matching_results` / `write_candidate_pairs`: write the exact submission format (tab-separated,
  ids comma-joined, no quotes).
* `check_id_lists(...)`: our own copy of the validator rules (all S1 present, no duplicates, only
  S2/S3 ids, ids exist in the test pool).

### 4.3 `normalize.py`: making text comparable
All operations are vectorised polars expressions (fast on 12M rows; ~1 min per split).

1. **`transliterate`**: runs `anyascii` only on the *unique* non-ASCII strings, then maps
   them back. `ગુજરાત → gujrat`, `Távern → Tavern`. Offline library, no external data.
2. **Names (`name_exprs`)**: lowercase; strip web suffixes (`privatelaxmiimpex.com`); strip ids and
   phone numbers appended as noise (`(ID: 4347)`, `#87378`, 6+ digit numbers); fix leetspeak zeros
   (`0rban → orban`); collapse dotted abbreviations (`l.l.c. → llc`); `&` → `and`; punctuation → space.
   → **`name_norm`**
3. **`name_core`**: `name_norm` minus `LEGAL_TOKENS` (inc, llc, ltd, pvt, private, sarl, shri, m/s,
   the transliterated forms `praivet`, `limitet`, `elelpi`, …). Legal suffixes are inconsistent
   between sources, so they're noise for matching. If nothing is left, it falls back to `name_norm`.
4. **`name_skel`, the consonant skeleton**: phonetic simplifications (ph→f, sh→s, c/q→k, w→v …),
   delete vowels, `h`, `y` and digits, collapse repeated letters. Transliteration mostly changes
   vowels, so English and transliterated spellings converge: `prime infrastructure → prm nfrstrktr`,
   `praim imphrastrkcr → prm mfrstrkr`.
5. **Addresses (`addr_exprs` + `_replace_phrases`)**: lowercase, drop `#`, `10th → 10`, punctuation
   → space, strip leading zeros (`001712 → 1712`); then map full state names to codes
   (`tennessee → tn`, `madhya pradesh → mp`) and canonicalise street words to one form
   (`street/str/saint → st`, `road → rd`, `rue → r` …). The direction doesn't matter, only that
   both sides end up with the same token. → **`addr_norm`**; its numbers → **`addr_num`**.

### 4.4 `data.py`: caching
`normalized_split("train")` returns `(s1, pool)` where `pool` = S2 ∪ S3 with a `src` column. Each
normalised table is saved as `artifacts/norm_<split>_S<i>.parquet` and reused on the next call.

### 4.5 `validation.py`: folds
`make_folds()` assigns each train S1 to one of 5 folds, **stratified by country × number of
matches** so every fold looks like the whole set. Saved to `artifacts/folds_train.parquet`;
`load_folds()` creates it if missing. We split **S1 entities**, not pairs: all candidates of one
S1 stay in the same fold, and the S2/S3 pool is always complete (as it is on test).

### 4.6 `metrics.py`: the ruler we trust
`_per_entity` computes for each S1: `n_true`, `n_pred`, `tp`, precision, recall and F0.5 with the
official edge cases:

| truth | prediction | score |
|---|---|---|
| empty | empty | **1.0** |
| empty | anything | 0.0 |
| non-empty | empty | 0.0 |
| non-empty | non-empty | F0.5 = 1.25·P·R / (0.25·P + R) |

* `macro_fbeta(truth, pred)`: the leaderboard number. S1s missing from `pred` count as empty
  predictions. Unit-tested in notebook 02 against the official worked example (0.714).
* `score_report`: the same plus breakdowns: singletons vs others, micro precision/recall, per country.
* `blocking_report(truth, candidates)`:
  * `pair_recall`: share of true pairs that are in the candidate set.
  * `entity_full_recall`: share of S1s whose *whole* match set survived.
  * **`oracle_fbeta`**: the score of a *perfect* matcher that can only choose among the candidates.
    This is the ceiling blocking allows.
  * `cands_per_s1`: how much work the matcher gets.

### 4.7 `blocking.py`: candidate generation (the biggest file)

**Why it's hard:** exact comparison is impossible (10¹³ pairs), and naive "share a word" joins
blow up because common words (`st`, `services`, state codes) connect millions of records. That's
what crashed the laptop. So we use **several complementary blockers**, each returning the top-k
most similar pool records per S1, and take their union.

**Common output format** of every blocker (a "long pairs" table):
`source1_entity_id, cand_id, src, score, rank` where `rank` is 1 for the best candidate *of this S1
within this source*. Every blocker works **per (country, source)**: queries are the S1s of one
country, the pool is the S2 (or S3) records of the same country.

**Blocker type 1: `TfidfKnnBlocker`** (exact TF-IDF cosine top-k)
1. `hash_texts`: turns each text into counts of its character 3-grams (`char_wb`) or words,
   using `HashingVectorizer` (no vocabulary to fit, parallel over CPU cores).
2. `tfidf_pair`: computes IDF on queries+pool together (rare n-grams weigh more), applies
   `log(1+tf)`, L2-normalises rows. Cosine similarity is then just a dot product. Optional
   `max_df_ratio` drops the most common n-grams (faster, slightly lower recall).
3. Top-k search, with two engines that give identical results:
   * `topk_sparse_torch` (**GPU**): keeps the pool as a sparse matrix P (N × V) on the GPU, takes a
     batch of B queries as a dense matrix Qᵀ (V × B), computes `S = P @ Qᵀ` (all N × B cosines at
     once), and keeps `torch.topk(S, k)`. With several GPUs the batches are split across them in
     threads (Kaggle T4 ×2). The batch size is chosen to fit `mem_gb` per GPU.
   * `topk_sparse_cpu`: `sparse_dot_topn` (multithreaded C++), used when there's no GPU.

The v1 bank (`default_blockers_v1`):

| name | text | catches |
|---|---|---|
| `addr_word` | words of `addr_norm` | same address, different order or abbreviations |
| `addr_char` | 3-grams of `addr_norm` | address typos (`Salisbruy`) |
| `name_char` | 3-grams of `name_core` | name typos; the only signal when the pool address is empty |
| `name_skel` | 2–3-grams of `name_skel` | transliterated native-script names |
| `nameaddr_char` | 3-grams of name + address | joint evidence, the strongest single blocker |

**Blocker type 2: `KeyJoinBlocker`** (exact shared rare keys, pure polars joins)
* Builds *compound keys* per record: `addr_bigrams` (`bennett_vill`), `name_x_num`
  (`prime|214`: a name word + a house number), and others.
* Keeps only keys that appear in ≤ `max_df` (50) pool records per country, so the joins stay small.
* Score = sum of IDF of the shared keys; keeps the top-k.
* Cheap and precise: catches near-identical addresses, and renamed businesses that keep their number.

**Blocker type 3: `DenseEmbeddingBlocker`** (optional, off by default): a multilingual sentence
transformer (Apache-2.0 MiniLM) embeds `"name, address"`, and `topk_dense_torch` finds the nearest
neighbours on the GPU.

**Combining blockers**
* `build_wide(results)`: full outer join of all blockers on `(S1, cand)` → one row per candidate
  pair with columns `<blocker>_score`, `<blocker>_rank` (null if that blocker didn't propose it).
  These columns are reused as **features** later.
* `select_budgets(...)`: **greedy budget search**. Start with every blocker at budget 0; repeatedly
  raise the budget (top-k) of the blocker that gives the **most extra recall per extra candidate**,
  until `MAX_CANDS_PER_S1` is reached. Result e.g. `{"nameaddr_char": 10, "name_skel": 8, "addr_word": 2, …}`.
* `apply_budgets`: keep a pair if *any* blocker ranked it within its budget.
* **`BlockingPipeline(blockers, budgets)`**: the chosen configuration as one object.
  `run(s1, pool)` runs each blocker with `top_k = budget`, one **country at a time** (bounded
  memory), and returns the wide candidate table. `save/load` ↔ `artifacts/blocking_v1.json`.
* `label_pairs(pairs, truth)`: adds `label` = 1 if the pair is a true match (train only).

### 4.8 `features.py`: describing each pair with numbers
`build_features(pairs, s1, pool)` attaches both sides' normalised fields (`_l` = S1, `_r` = pool)
and computes about 100 features:

1. **Fuzzy string scores** (`rapidfuzz`, computed in C++ over all pairs with `process.cpdist`):

   | scorer | meaning | good for |
   |---|---|---|
   | `ratio` | edit similarity of whole strings | typos |
   | `pratio` | best matching *substring* | one string contains the other |
   | `tset` | token-set ratio (ignores order and duplicates) | reordered or extra words |
   | `tsort` | tokens sorted, then compared | reordered words |
   | `wratio` | rapidfuzz's weighted mix | general |
   | `jw` | Jaro-Winkler | short strings, shared prefixes |
   | `lev` | normalised Levenshtein | typos |

   applied to `name_norm`, `name_core`, `name_skel`, `addr_norm` (NaN if either side is empty).
2. **Set overlap** on tokens of the name, the address and the address numbers: intersection size,
   Jaccard, containment on each side (what share of S1's tokens appear in the candidate), token counts.
3. **Facts**: first address number equal, **zip/PIN equal** (5–6 digit numbers), pool address empty,
   pool name in native script, exact equality, string lengths, `is_s3`.
4. **Blocker evidence**: every `<blocker>_score` / `_rank`, `n_blockers` (how many blockers
   proposed the pair: strong evidence), `blk_best_score`.
5. **Per-S1 group statistics** (1st-place idea): for key features, the max over *all candidates of
   the same S1*, the **gap to that max**, and the **rank** among them (overall and within its source),
   plus the number of candidates. The model learns *relative* evidence: "this is clearly the best
   candidate this S1 has" rather than just "similarity is 80".

**Country is deliberately not a feature**: France appears only in test, and the model must not
rely on country.

### 4.9 `model.py`: the classifier
* XGBoost binary classifier (`binary:logistic` → outputs a probability), `hist` trees, depth 8,
  learning rate 0.08, row/column subsampling. Runs on **CUDA** automatically when a GPU exists.
* `train_xgb(train, valid, features)`: early-stops on the validation fold's logloss.
* `predict(booster, df, features)`: batched, uses the best iteration.
* `importance`, `save`, `load` (model + feature list JSON).

**Why GBDT?** The features are heterogeneous numbers with missing values and non-linear
interactions ("name similarity matters only if the address number matches"). Trees handle that
natively and train in minutes. All three Foursquare winners had a GBDT stage.

### 4.10 `decision.py`: from probabilities to answers
The metric is per S1, so the decision is made per S1.

1. **`exclusive_assignment`**: in the ground truth, each S2/S3 record belongs to at most one S1.
   If several S1s have the same candidate, only the one with the highest p keeps it (the others
   get p = 0). Output column `p_excl`.
2. **`decide_threshold(t)`**: baseline, keep candidates with p ≥ t.
3. **`decide_expected_f`**: the main rule. For one S1, sort candidates by p: p₁ ≥ p₂ ≥ …
   For each k = 0…12 we compute the **expected F0.5 if we predict the top-k**, assuming each
   candidate is a true match independently with probability pᵢ:
   * J = number of true matches inside the top-k (Poisson-binomial distribution of p₁…p_k)
   * M = number of true matches outside it (distribution of p_{k+1}…)
   * F = 1.25·J / (k + 0.25·(J + M)) when J > 0; for k = 0, F = 1 only if J + M = 0 (singleton)
   * E[F(k)] = Σ P(J=j)·P(M=m)·F(j,m,k), computed exactly with a small dynamic program,
     vectorised over all S1s with numpy.
   * pick the k with the highest expected score.

   Examples (checked against a simulation in notebook 02):

   | probabilities | E[F] for k = 0,1,2,… | choice |
   |---|---|---|
   | [0.95, 0.90, 0.20] | 0.00, 0.78, **0.92**, 0.72 | predict 2 |
   | [0.35] | **0.65**, 0.35 | predict nothing (likely a singleton) |
   | [0.9, 0.85, 0.8, 0.75, 0.1] | …, 0.82, **0.84**, 0.72 | predict 4 |

   This automatically handles the singleton trade-off ("an empty list is worth 1.0 if right") and
   the precision-heavy metric, with no hand-tuned threshold.

---

## 5. The notebooks, cell by cell

Every notebook starts with **SETUP**: find the `ber` package, import polars/numpy/matplotlib, define
`sample(df, n)` (a sample that never asks for more rows than exist), print the paths. On Kaggle it
also pip-installs `polars`, `anyascii`, `sparse_dot_topn`, `rapidfuzz`.

### 01_eda.ipynb: understand the data *(read-only; produces the normalised cache)*
1. Load all train and test sources + ground truth; table of row counts per split/source/country.
2. **Field quality** per split/source/country: empty addresses, native-script names/addresses,
   ALL-CAPS share, average lengths. Then France examples (test only).
3. **Ground-truth structure**: singleton rate, mean matches, histograms of matches per S1 (total,
   S2, S3), and the check that each pool id appears in at most one match list.
4. **True pairs after normalisation**: country agreement, per-country/source means of name and
   address Jaccard, shares with *no* word overlap, histograms, and examples of the hard pairs
   (renamed businesses, native scripts, no overlap at all).
5. **Hard negatives**: how many S1s share an identical name or address with another S1; most frequent tokens.

### 02_validation.ipynb: the ruler *(cheap; produces `folds_train.parquet`)*
1. **Metric unit tests**: the official example (0.714), singleton rules, empty prediction,
   duplicates, a missing S1 counted as empty.
2. **Folds** via `make_folds()`, with a table showing each fold has the same size, India share and mean matches.
3. **Sensitivity table**: F0.5 for *n* true matches, *j* found, *e* wrong. Shows that each wrong
   id is costly and that finding more of the true matches pays off.
4. **Baselines**: predict nothing = 0.056; perfect top-1 only = 0.696; perfect top-2 = 0.873.
5. **Expected-F demo** (Monte Carlo version of the decision rule).
6. **Noise**: bootstrap std of the macro score at different sizes (≈0.0002 at 440k S1), which tells
   us how big a difference is real.

### 03_blocking.ipynb: build and choose the candidate generator
Config cell: `DEV_PER_COUNTRY` (queries per country), `K_MAX`, `MAX_CANDS_PER_S1`, `USE_DENSE`,
`CHAR_MAX_DF`, and the flags `RUN_FULL_TRAIN` / `RUN_TEST`.

1. Load normalised train, ground truth, folds; print the GPUs found.
2. **Dev sample**: `DEV_PER_COUNTRY` S1s per country from fold 0. The pool stays **complete**,
   because difficulty depends on how many look-alikes exist.
3. Show the blocker bank; **run each blocker** with top-`K_MAX` and cache to
   `artifacts/blocking_v1/dev_<name>.parquet`; timing table with a **projected full-train time**.
4. **Recall@k per blocker** (overall, US, India) + recall-vs-candidates plot.
5. **Union + greedy budgets**: recall of everything combined, then `select_budgets` path and
   chosen budgets; `blocking_report` of the final union (pair recall, oracle F0.5, candidates/S1),
   overall and per country.
6. **Drop-one analysis**: how much recall each blocker adds that no other blocker covers.
7. **Misses**: the true pairs still lost, by country/source, with examples.
8. **Save** `artifacts/blocking_v1.json` (the `BlockingPipeline`) + `dev_summary.json`.
9. If `RUN_FULL_TRAIN`: candidates for whole train folds → `candidates_train_f{k}.parquet` (with labels).
10. If `RUN_TEST`: candidates for the whole test set → `candidates_test.parquet` +
    `output/candidate_pairs.tsv`, format-checked.

### 04_matching.ipynb: classifier + decision + submission
Config: `TRAIN_FOLD=1`, `VALID_FOLD=0`, `TRAIN_S1`/`VALID_S1` sample sizes, `MAX_K`, `RUN_TEST`,
`TEST_CHUNK_S1`, `XGB_PARAMS`, `FALLBACK_BUDGETS`.

1. `find_artifact` looks for notebook 03's outputs (this run, or attached with
   `--sources 03_blocking`). Loads `blocking_v1.json` if found, else uses `FALLBACK_BUDGETS`.
2. **Candidates** for a train sample (fold 1) and a valid sample (fold 0): reuse 03's parquet or run
   the pipeline; attach labels; print pair count, positive rate, recall and the **oracle ceiling**.
3. **Features** for both (`build_features`), feature list, and a sanity table of feature means for
   true vs false pairs.
4. **Train** XGBoost (early stopping on valid), save the model, show feature importance.
5. **Decision rules on valid**: thresholds 0.2…0.7 and expected-F, each with raw `p` and with the
   exclusive assignment `p_excl`, all scored with the exact metric; compare to the oracle ceiling.
   The best rule is used for test and saved in `decision_v1.json`.
6. **Error analysis**: highest-probability false positives and false negatives, with both records shown.
7. **Test** (if `RUN_TEST`): candidates → `output/candidate_pairs.tsv`; features + predictions in
   chunks of `TEST_CHUNK_S1` S1s (memory); **global** exclusive assignment (all test S1s compete);
   decision rule → `output/matching_results.tsv`; checks (format, matches ⊆ candidates);
   per-country mean matches and empty share (watch France for drift).

---

## 6. Files produced (`artifacts/` and `output/`)

| file | made by | used by |
|---|---|---|
| `norm_{train,test}_S{1,2,3}.parquet` | `data.normalized_split` | every notebook |
| `folds_train.parquet` | 02 / `load_folds` | 03, 04 |
| `blocking_v1/dev_<blocker>.parquet`, `dev_summary.json` | 03 | 03 (cache) |
| `blocking_v1.json` | 03 | 04 |
| `candidates_train_f{k}.parquet`, `candidates_test.parquet` | 03 (flags) or 04 | 04 |
| `matching_v1/xgb_v1.json` (+ features), `decision_v1.json`, `pred_test.parquet` | 04 | later ensembling |
| `output/candidate_pairs.tsv`, `output/matching_results.tsv` | 03 / 04 | **submission** |

On Kaggle, these live in `/kaggle/working/...` and are downloaded with
`python tools/kaggle_run.py --fetch <notebook>`.

---

## 7. How it runs on Kaggle (`tools/kaggle_run.py`)

`python tools/kaggle_run.py notebooks/04_matching.ipynb --no-wait`:
1. copies the notebook to `kaggle_build/04_matching/`, inserting the **code cell** (every `ber/*.py` as text);
2. writes `kernel-metadata.json`: private, GPU on (unless `--cpu`), internet on, your data
   dataset `vedeshp/amlc-2026` attached, plus earlier notebooks' outputs if `--sources` is given;
3. runs `kaggle kernels push`, which uploads it and starts "Save & Run All" on Kaggle.

`--status <name>` asks Kaggle for the run state; `--fetch <name>` downloads the executed notebook
and its `/kaggle/working` files into `kaggle_runs/<name>/`.

---

## 7b. Lessons from the first full Kaggle run (v1.1)

* Real dev recall (50k S1 vs the full pool): `nameaddr_char` alone reaches 0.947 with its top-10;
  **`nameaddr_char@10 + addr_word@5 + name_char@3` gives recall 0.963 and oracle F0.5 0.987 at
  ~28 candidates/S1**, almost the same as all five TF-IDF blockers (0.965 / 0.9875 at 30).
  India is harder than the US (0.91 vs 0.98 for the best single blocker).
* Key-join blockers ran Kaggle out of RAM when building keys for the 10M-record pool, so they are off
  by default until a chunked rewrite.
* Each TF-IDF blocker took ~6–8 min for 50k queries on T4 ×2 (~2 ms/query for char blockers),
  so full test blocking needs to be lean. `ber.blocking.production_pipeline_v1()` = the 3 blockers
  above, with char n-grams present in >2% of records pruned (keeps ~45% of the matrix non-zeros,
  ~2× faster). Notebook 03 measures the recall cost (`*_p02` variants), and blockers now print
  hash / tfidf / top-k timings.
* **Update after 03 v2 + GPU benchmark (notebook 99):** pruning at 2% cost ~1.2pt recall
  (0.951 vs 0.963) and saved no time, because GPU time was dominated by `torch.topk` along a
  strided dimension (2.3 s vs 0.55 s for the sparse product per batch). Transposing the score block
  to contiguous memory before top-k cut the cost from ~4 ms to **1.3 ms per query** (T4 ×2).
  Production blocking is therefore **exact** (no pruning): `production_pipeline_v1()` =
  `nameaddr_char@10 + addr_word@5 + name_char@3`.
* Notebook 04 uses `blocking_v1.json` from 03 when attached (`--sources 03_blocking`), otherwise
  `production_pipeline_v1()`, and runs blocking once for the train and valid samples together.

## 8. Known limitations of v1 (and where v2 goes)

* **Blocking**: budgets are chosen on a dev sample; the dense blocker is off; no reverse direction
  (pool → S1). A reverse pass would fit the "each pool record has one S1" structure.
* **Features**: no candidate-side group stats (how does this S1 compare with *other S1s* claiming the
  same candidate?). That needs full-train candidates to avoid a train/test mismatch.
* **Model**: one XGBoost trained on a sample of one fold. Next steps: more data, LightGBM/CatBoost
  blend, and a cross-encoder (xlm-roberta / mdeberta on "record A [SEP] record B", 1st/2nd place) on the T4s.
* **Decision**: expected-F assumes independent, calibrated probabilities. Calibrating the
  probabilities on the valid fold, and graph consistency (if A–B and A–C match, B and C should be the same
  business), come next.

---

## 9. Glossary

* **Blocking / candidate generation**: cheap pre-selection of plausible pairs.
* **Recall ceiling / oracle F0.5**: the best score any matcher could reach with these candidates.
* **TF-IDF**: word/n-gram counts weighted so rare pieces count more; cosine = similarity of two such vectors.
* **Character 3-grams**: overlapping 3-letter chunks (`acme` → ` ac, acm, cme, me `); robust to typos.
* **Singleton**: an S1 with no true match; an empty prediction scores 1.0 on it.
* **GBDT**: gradient-boosted decision trees (XGBoost, LightGBM, CatBoost).
* **Macro F0.5**: F-score with β = 0.5 computed per S1, then averaged.
* **Expected F**: the average score a decision would get over the possible truths implied by the model's probabilities.
