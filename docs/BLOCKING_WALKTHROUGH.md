# Blocking, step by step: every variable, its type, and a real example

Every example below is **real output**. The code in `ber/blocking.py` was run on the tiny train
sample with 3 S1 queries and a pool of about 40k S2/S3 records (the trace script lives in the
session scratchpad). Real runs have millions of rows, but the types and columns are identical.

Type notation used below:

| notation | meaning |
|---|---|
| `pl.DataFrame` | polars table (columns listed as `name: dtype`) |
| `pl.Series` | one polars column |
| `list[str]` | python list |
| `np.ndarray[int64] (n,)` | numpy array, dtype, shape |
| `csr_matrix (rows × cols, nnz)` | scipy sparse matrix; nnz = number of stored non-zeros |
| `torch.Tensor` | PyTorch tensor (on GPU on Kaggle, CPU locally) |

---

## 0. The whole flow on one page

```
raw TSV ─► load_source ─► normalize_frame ─► s1 (queries), pool (S2∪S3)
                                                   │
             ┌─────────────────────────────────────┼──────────────────────────────┐
             ▼                                     ▼                              ▼
     TfidfKnnBlocker.run                  KeyJoinBlocker.run            DenseEmbeddingBlocker.run
  (per country × source:              (rare compound keys,           (sentence embeddings,
   text → n-gram counts → TF-IDF        polars joins, sum IDF)          GPU dot-product top-k)
   → top-k cosine on GPU/CPU)
             │                                     │                              │
             └──── each returns "long pairs": source1_entity_id, cand_id, src, score, rank ─┘
                                                   │
                         results = {blocker name: long pairs}          (dict)
                                                   │
                         wide = build_wide(results)                    one row per unique pair,
                                                   │                   <name>_score/_rank columns
               dev (notebook 03):  label_pairs → select_budgets → budgets → apply_budgets
               production:         BlockingPipeline(blockers, budgets).run(s1, pool)  → wide
                                                   │
                         lists = candidate_lists(wide, s1_ids)         one row per S1, list column
                                                   │
                         write_candidate_pairs(lists, "output/candidate_pairs.tsv")
```

---

## 1. Inputs

### `s1`: the queries (normalised Source 1)
Made by `ber.data.normalized_split(split)` → `(s1, pool)`, which calls `ber.normalize.normalize_frame`
on each source and caches the result as parquet.

`pl.DataFrame`: `entity_id: String, business_name: String, business_address: String, country: String,
name_norm, name_core, name_skel, addr_norm, addr_num: String`

```
entity_id     business_name               country  name_core                name_skel        addr_norm                                     addr_num
S1-844896591  Modern Packaging Global PC  US       modern packaging global  mdrn pkgng glbl  8935 georgetown pike fairfax county va        8935
S1-539879230  Novent Owl PLLC             US       novent owl               nvnt vl          des plaines il 9308 home crt                  9308
S1-55344266   Raj Investments LLP         India    raj investments          rj nvstmnts      6 29 c i t cly 2 main rd mylapore chennai tn  6 29 2
```

### `pool`: the candidates to search in (normalised S2 ∪ S3)
Same columns plus **`src: String`** (`"S2"` or `"S3"`). On Kaggle it has about 10M rows per split.

```
entity_id     src  country  business_name               name_core            addr_norm
S2-126037988  S2   India    ಯುನಿವರ್ಸಲ್ ಪ್ರಾಪರ್ಟೀಸ್ …        yunivrsl praprtis    bangalore bengaluru ka c o parveen taj 6410 s…
S2-437914811  S2   US       Empire Titan Partners       empire titan partners  2029 cinderella st springfield mo
```
(The Kannada name was transliterated to `yunivrsl praprtis` by `anyascii`.)

### `gt`: ground truth (train only; used for evaluation, never by the blockers)
`pl.DataFrame`: `source1_entity_id: String, matches: List(String)`, from `ber.io.load_ground_truth()`.
```
source1_entity_id  matches
S1-844896591       ["S2-362218588", "S3-11966366"]
S1-55344266        ["S2-249013014", "S2-197070651", …, "S3-384364074"]
```

---

## 2. `TfidfKnnBlocker`: the main blocker family

### The blocker object
`b`: `ber.blocking.TfidfKnnBlocker` (a dataclass, i.e. just settings)
```python
TfidfKnnBlocker(name='nameaddr_char', field='name_core+addr_norm', analyzer='char_wb',
                ngram_range=(3, 3), top_k=5, max_df_ratio=None, engine='cpu', devices=None,
                mem_gb=5.0, topk_chunk=4096, n_features=2097152)
```
* `field`: which normalised column(s) to compare; `+` joins columns with a space.
* `analyzer`: `char_wb` = character n-grams inside word boundaries; `word` = whole words.
* `top_k`: candidates kept **per S1 per source** (S2 and S3 separately).
* `engine` / `devices`: `"auto"` means torch on all GPUs if CUDA exists, else CPU.

### `b.run(s1, pool)`, line by line

**① loop over (country, source)**: `_iter_country_src(s1, pool)` is a generator yielding tuples:

| variable | type | example |
|---|---|---|
| `country` | `str` | `'India'` |
| `src` | `str` | `'S2'` |
| `q_df` | `pl.DataFrame` | the S1 rows of that country (here 1 row: `S1-55344266 raj investments …`) |
| `p_df` | `pl.DataFrame` | the pool rows of that country **and** source (here 7,862 India S2 rows) |

**② text to embed**: `_texts(q_df, b.field)` returns `list[str]`, one string per row:
```python
['raj investments 6 29 c i t cly 2 main rd mylapore chennai tn']
```

**③ raw n-gram counts**: `hash_texts(texts, analyzer, ngram_range, n_features)` returns `csr_matrix`
* Each text is cut into 3-character chunks (` ra`, `raj`, `aj `, …). Each chunk is hashed to one
  of `n_features = 2,097,152` columns, and the cell holds how many times it occurs.
* Internally: `chunks: list[list[str]]` (200k texts each) → `mats: list[csr_matrix]` computed in
  parallel with joblib → `sp.vstack(mats)`.

| variable | type | example |
|---|---|---|
| `qc` | `csr_matrix (1 × 2,097,152, nnz 47)` | row 0: `{52780: 1.0, 96570: 1.0, 253140: 1.0, …}` (column → count) |
| `pc` | `csr_matrix (7,862 × 2,097,152, nnz 426,450)` | row 0: `{59188: 1.0, 60398: 1.0, 65526: 2.0, …}` |

**④ TF-IDF + normalisation**: `tfidf_pair(qc, pc)` returns `[q, p]` (a `list` of 2 `csr_matrix`)
* `n: int` = rows of q + rows of p (queries and pool are counted together).
* `df: np.ndarray[int64] (2,097,152,)` = in how many texts each column appears.
* `idf: np.ndarray[float32] (2,097,152,)` = `log((1+n)/(1+df)) + 1`, so rare n-grams weigh more.
  With `max_df_ratio`, columns with `df > ratio·n` get idf 0 (pruning; **off in production**).
* Each matrix: `log1p(count)` → multiply by `idf` → L2-normalise every row (length 1), so
  **dot product = cosine similarity**.

| variable | type | example |
|---|---|---|
| `q` | `csr_matrix (1 × 2,097,152, nnz 47)` float32 | row 0: `{2074443: 0.144, 2000447: 0.126, 1950771: 0.241, …}` |
| `p` | `csr_matrix (7,862 × 2,097,152, nnz 426,450)` | row 0: `{2081674: 0.063, 2077461: 0.127, …}` |

**⑤ top-k search** returns 3 parallel numpy arrays (one entry per found pair):

| variable | type | example | meaning |
|---|---|---|---|
| `qi` | `np.ndarray[int64] (5,)` | `[0 0 0 0 0]` | row number in `q_df` |
| `pi` | `np.ndarray[int64] (5,)` | `[4753 3919 7369 4245 …]` | row number in `p_df` |
| `sc` | `np.ndarray[float32] (5,)` | `[1.0 1.0 0.4406 0.3910 …]` | cosine similarity |

Two engines give identical results (verified in the trace: `topk_sparse_torch == topk_sparse_cpu → True`):

*CPU:* `topk_sparse_cpu(q, p, k)` → `sp_matmul_topn(q, p.T, top_n=k)`, a sparse×sparse product
that keeps the top k per row.

*GPU:* `topk_sparse_torch(q, p, k, devices=("cuda:0","cuda:1"))`. Its internals:

| variable | type | example | meaning |
|---|---|---|---|
| `used` | `np.ndarray[int32] (10,150,)` | `[150 270 508 545 …]` | hashed columns that occur in the pool (others can't score) |
| `p_c`, `q_c` | `csr_matrix (7,862 × 10,150)` / `(1 × 10,150)` | | same matrices with only those columns (**compact vocab**) |
| `n, v` | `int, int` | `7862, 10150` | pool rows, vocab size |
| `n_pad` | `int` | `8192` | `n` rounded up to a multiple of `topk_chunk` (4096) |
| `indptr` | `np.ndarray[int64] (8,193,)` | | CSR row pointers, padded with empty rows |
| `bsz` | `int` | `2048` (≈200 on the real 3M pool) | queries per GPU batch, sized to fit `mem_gb` |
| `starts` | `list[int]` | `[0, 2048, 4096, …]` | batch start offsets, split across GPUs `starts[i::n_gpus]` |
| `P` | `torch.Tensor` sparse CSR `(8192 × 10150)`, nnz 426,450 | | the pool, one copy per GPU |
| `qb` | `coo_matrix (B × 10150)` | | one batch of queries |
| `Qt` | `torch.Tensor` dense `(10150 × 1)`, 47 non-zeros | | the batch as a dense (vocab × queries) block |
| `S` | `torch.Tensor` dense `(8192 × 1)` | | `torch.sparse.mm(P, Qt)`: cosine of every pool row vs every query |
| `St` | `torch.Tensor` `(1 × 8192)` | | `S.T.contiguous()`, transposed to contiguous memory (3.6× faster top-k) |
| `sc, ix` | `torch.Tensor (1 × 5)` → numpy | `[[1.0, 1.0, 0.441, 0.391, 0.391]]`, `[[3919, 4753, 7369, 1154, 4245]]` | `_topk_rows(St, k, 4096)`: top-k per query in two stages |
| `keep` | `np.ndarray[bool] (B, k)` | | drop zero scores and padded rows (`ix >= n`) |
| `rows, cols, vals` | `list[np.ndarray]` | | per-batch results, concatenated at the end |
| `parts` | `list[tuple(rows, cols, vals)]` | | one tuple per GPU thread |

**⑥ ids back**: `_pairs_frame(q_df, p_df, qi, pi, sc, src)` turns positions into ids.
`pl.DataFrame`: `source1_entity_id: String, cand_id: String, src: String, score: Float32`
```
source1_entity_id  cand_id       src  score
S1-55344266        S2-249013014  S2   1.0
S1-55344266        S2-197070651  S2   1.0
S1-55344266        S2-594777938  S2   0.440599
S1-55344266        S2-944324248  S2   0.391007
```
Both true matches (`S2-249013014`, `S2-197070651`) score 1.0, meaning identical text after normalisation.
This S1 was picked because one of its true matches is written in an Indic script in the raw data.

`out: list[pl.DataFrame]` collects one such frame per (country, source).

**⑦ rank**: `_add_rank(pl.concat(out))` adds `rank: Int16`, 1 = best **within that S1 and that source**:
```
source1_entity_id  cand_id       src  score     rank
S1-55344266        S2-249013014  S2   1.0       1
S1-55344266        S2-197070651  S2   1.0       2
S1-55344266        S2-594777938  S2   0.440599  3
S1-55344266        S3-478195123  S3   1.0       1     ← ranks restart for S3
S1-55344266        S3-384364074  S3   1.0       2
```

**Return value of every blocker: "long pairs"** (`PAIR_SCHEMA`)
`pl.DataFrame`: `source1_entity_id: String, cand_id: String, src: String, score: Float32, rank: Int16`.
At most `top_k` rows per S1 per source.

---

## 3. `KeyJoinBlocker`: exact shared rare keys (currently off: needs a memory-safe rewrite)

`kb`: `KeyJoinBlocker(name='key_addr_bigram', key_func='addr_bigrams', name_col='name_core',
addr_col='addr_norm', top_k=5, max_df=50, chunk=100000)`

**Key functions** (`KEY_FUNCS: dict[str, function]`), each `(name: str, addr: str) -> list[str]`:

| key_func | example input | example keys |
|---|---|---|
| `addr_bigrams` | addr `1712 bennett vill dr maryville tn` | `['bennett_vill', 'dr_maryville', 'maryville_tn', '1712_bennett', 'vill_dr']` |
| `name_x_num` | name `prime infrastructure`, addr `shop no 214 indore mp` | `['prime\|214', 'infrastructure\|214']` |
| `num_x_word` | addr | `214\|indore`, `214\|shop` … |
| `name_pairs` | name | `infrastructure+prime` |
| `name_exact` | name | `infrastructure prime` (sorted tokens) |

`_cross_batches(fn)(name_col, addr_col)` wraps the python function as a **polars expression**
(`pl.Expr`) that produces a `List(String)` column.

**`kb.run(s1, pool)`, line by line:**

| step / variable | type | real example |
|---|---|---|
| `cols` | `list[str]` | `['entity_id', 'country', 'name_core', 'addr_norm']` |
| `kb.keys(pool)`: one row per (record, key), exploded and de-duplicated | `pl.DataFrame` `entity_id, country, key` | `S3-711189905 US 320_winchester` · `S2-300884659 India c_o` |
| `pk`: + `src` | `pl.DataFrame` `entity_id, country, key, src` | `S3-711189905 US 320_winchester S3` |
| `n_pool`: pool size per country | `pl.DataFrame` `country, n: UInt32` | `US 24180` · `India 16091` |
| `dfk`: keys appearing in ≤ `max_df` pool records, with `idf = log(n/df)` | `pl.DataFrame` `country, key, idf: Float32` | `India attari_bazar 9.686` · `India mdl_durgi 8.587` |
| `pk` (filtered to rare keys, renamed) | `pl.DataFrame` `cand_id, country, key, src` | `S3-735325351 India 220_lodariyal S3` |
| `qk_all`: S1 keys that are rare in the pool, with idf | `pl.DataFrame` `source1_entity_id, country, key, idf` | `S1-55344266 India 6_29 8.077` · `S1-539879230 US home_crt 9.400` |
| `ids` | `pl.Series[String]` | all S1 ids, processed `chunk` at a time |
| `qk`: this chunk's query keys | `pl.DataFrame` | |
| `pairs`: join query keys to pool keys on (country, key), sum idf per pair | `pl.DataFrame` `source1_entity_id, cand_id, src, score` | `S1-55344266 S2-197070651 S2 66.61` (shares many rare bigrams) · `S1-55344266 S2-824835654 S2 6.80` |
| `out` | `list[pl.DataFrame]` | per chunk: `_add_rank(pairs)` filtered to `rank <= top_k` |

Return value: long pairs, e.g.
```
source1_entity_id  cand_id       src  score      rank
S1-55344266        S3-478195123  S3   66.607109  1
S1-539879230       S3-117651018  S3   34.892487  1
```
**Why it crashed on Kaggle:** `kb.keys(pool)` materialises every key of every pool record at once
(about 10M records × about 10 bigrams = about 100M rows of strings) before the rare-key filter. The fix is
to generate pool keys per chunk and filter to rare keys immediately.

---

## 4. `DenseEmbeddingBlocker`: neural sentence embeddings (optional, off by default)

`db`: `DenseEmbeddingBlocker(name='dense_minilm',
model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', text_cols=('business_name','business_address'),
top_k=5, device='cuda', batch_size=512, max_seq_length=64)`. The model is Apache-2.0 (allowed).
It reads the **raw** name and address, so native scripts are seen directly with no transliteration loss.

| variable | type | real example |
|---|---|---|
| `db._model` | `SentenceTransformer` | loaded once, fp16 on GPU |
| `texts` (inside `_encode`) | `list[str]` | `['Raj Investments LLP, <raw business_address>']` (raw name + ", " + raw address) |
| `q_emb = db._encode(q_df)` | `np.ndarray[float32] (n_queries × 384)` | `[[0.0397, -0.0492, -0.0193, 0.0098, …]]` (unit length) |
| `p_emb = db._encode(p_df)` | `np.ndarray[float32] (n_pool × 384)` | shape `(2000, 384)` in the trace |
| inside `topk_dense_torch`: `P` | `torch.Tensor` fp16 `(n_pool × 384)` on GPU | |
| `Q` | `torch.Tensor` `(1024 × 384)` batch | |
| `Q @ P.T` | `torch.Tensor (1024 × n_pool)` | cosine of each query to every pool row |
| `sc, ix` | `torch.topk(…, k, dim=1)` → numpy | `sc = [0.771, 0.728, 0.726, 0.720 …]` |

Return value: long pairs, e.g. `S1-55344266 → S3-478195123 score 0.987 rank 1` and
`S2-197070651 score 0.966 rank 1`: both true matches rank first.

---

## 5. Combining blockers

### `results`: `dict[str, pl.DataFrame]`
`run_blockers(blockers, s1, pool)` → `{blocker.name: blocker.run(s1, pool)}`
```python
{'nameaddr_char':   DataFrame (30, 5),
 'addr_word':       DataFrame (30, 5),
 'key_addr_bigram': DataFrame (20, 5),
 'dense_minilm':    DataFrame (25, 5)}
```

### `wide = build_wide(results)`: one row per unique (S1, candidate, src)
Full outer join of all blockers on `source1_entity_id, cand_id, src`. Each blocker contributes
`<name>_score: Float32` and `<name>_rank: Int16`, which are **null if that blocker didn't propose the pair**.

`pl.DataFrame` schema: `source1_entity_id, cand_id, src, nameaddr_char_score, nameaddr_char_rank,
addr_word_score, addr_word_rank, key_addr_bigram_score, key_addr_bigram_rank, dense_minilm_score, dense_minilm_rank`
```
cand_id       nameaddr_char_rank  addr_word_rank  key_addr_bigram_rank  dense_minilm_rank
S2-249013014  1                   1               1                     null
S2-197070651  2                   2               2                     1
S2-594777938  3                   3               5                     null
S2-298390170  null                4               null                  null   ← only addr_word proposed it
S3-478195123  1                   1               1                     1
```
These score/rank columns later become **features**. For example, `n_blockers` = how many are non-null.

### Dev only (notebook 03): choosing budgets
| step | type | real example |
|---|---|---|
| `labeled = label_pairs(wide, gt)` | `pl.DataFrame` = wide + `label: Int8` (1 = true match) | `S2-197070651 … label 1`, `S2-594777938 … label 0` |
| `N_TRUE` | `int` | total true pairs of the dev S1 (5 here; 173,117 in the real dev run) |
| `budget_stats(labeled, budgets, N, n_s1)` | `dict[str, float]` | `{'pair_recall': 0.8, 'cands_per_s1': 2.67}` |
| `budgets, history = select_budgets(labeled, names, N, n_s1, max_cands_per_s1=…)` | `dict[str,int]`, `list[dict]` | see below |

```python
budgets = {'nameaddr_char': 2, 'addr_word': 0, 'key_addr_bigram': 0, 'dense_minilm': 1}
history = [
  {'nameaddr_char': 1, 'addr_word': 0, 'key_addr_bigram': 0, 'dense_minilm': 0, 'pair_recall': 0.6, 'cands_per_s1': 2.0},
  {'nameaddr_char': 1, …, 'dense_minilm': 1, 'pair_recall': 0.8, 'cands_per_s1': 2.67},
  {'nameaddr_char': 2, …, 'dense_minilm': 1, 'pair_recall': 1.0, 'cands_per_s1': 4.33}]
```
Greedy: each step raises the one budget that buys the most recall per extra candidate.
Production (v1) budgets: `PRODUCTION_BUDGETS_V1 = {"nameaddr_char": 10, "addr_word": 5, "name_char": 3}`.

`cand = apply_budgets(wide, budgets)` keeps a row if **any** blocker ranked it within its budget
(`nameaddr_char_rank <= 2 OR dense_minilm_rank <= 1`). It returns a `pl.DataFrame` with the same columns as `wide`.

---

## 6. `BlockingPipeline`: the production object

`pipe = BlockingPipeline(blockers: list, budgets: dict)`, e.g.
`BlockingPipeline([nameaddr_char blocker, addr_word blocker, key blocker], {"nameaddr_char": 3, "addr_word": 2, "key_addr_bigram": 2})`

| call | returns | example |
|---|---|---|
| `pipe.active()` | `list[blocker]` | copies with `top_k = budget`: `TfidfKnnBlocker(name='nameaddr_char', …, top_k=3)`, `…addr_word…top_k=2`, `KeyJoinBlocker(…top_k=2)` |
| `pipe.to_dict()` | `dict` | `{"blockers": [{"type": "TfidfKnnBlocker", "name": "nameaddr_char", "field": "name_core+addr_norm", "analyzer": "char_wb", "ngram_range": [3, 3], "top_k": 5, …}, {"type": "KeyJoinBlocker", …}], "budgets": {"nameaddr_char": 3, "addr_word": 2, "key_addr_bigram": 2}}` |
| `pipe.save(path)` | writes that dict as JSON | → `artifacts/blocking_v1.json` |
| `BlockingPipeline.load(path)` | `BlockingPipeline` | rebuilds blockers via `blocker_from_dict` (looks up the class in `BLOCKER_TYPES: dict[str, type]`, lists → tuples) |
| `pipe.run(s1, pool, out_path=None)` | `pl.DataFrame` (wide) | see below |

Inside `run`: for each `country: str`, `s1_c` / `pool_c` (`pl.DataFrame` for that country) →
`res = run_blockers(pipe.active(), s1_c, pool_c)` (`dict`) → `wide = build_wide(res)` →
`parts: list[pl.DataFrame]` → `pl.concat(parts, how="diagonal_relaxed")`.

`wide_pipe = pipe.run(s1, pool)`:
```
source1_entity_id  cand_id       src  nameaddr_char_score  addr_word_rank  key_addr_bigram_score  key_addr_bigram_rank
S1-55344266        S2-249013014  S2   1.0                  1               66.607109              1
S1-55344266        S2-594777938  S2   0.440599             null            null                   null
S1-55344266        S3-478195123  S3   1.0                  1               66.607109              1
```
In notebooks 04/05 this is `wide_te = pipe.run(s1_te, pool_te, out_path=ARTIFACTS_DIR/"candidates_test.parquet")`.
On the real test set it had **47,444,034 rows** (27.4 per S1).

---

## 7. From `wide` to `output/candidate_pairs.tsv`

**① `lists = candidate_lists(wide_pipe, s1["entity_id"])`**
calls `ber.io.pairs_to_lists(pairs, s1_ids, id_col="cand_id", out="candidates")`:
* `agg = pairs.group_by("source1_entity_id").agg(pl.col("cand_id").unique(maintain_order=True))`
  (one list per S1 that has candidates)
* `base = pl.DataFrame({"source1_entity_id": s1_ids})`: **every** S1 id (`s1_ids: pl.Series[String]`)
* `base.join(agg, how="left")` + fill missing with `[]`, so S1s without candidates still get a row.

`pl.DataFrame`: `source1_entity_id: String, candidates: List(String)`
```
source1_entity_id  candidates
S1-844896591       ["S2-362218588", "S2-589492301", … "S2-109795050"]
S1-539879230       ["S2-83796020", "S2-654771613", … "S3-64523595"]
S1-55344266        ["S2-249013014", "S2-197070651", … "S3-656312289"]
```

**② sanity**
* `blocking_report(gt, lists)` returns a `dict` (train/dev only, needs labels):
  `{'pair_recall': 1.0, 'entity_full_recall': 1.0, 'entity_any_recall': 1.0, 'oracle_fbeta': 1.0,
    'cands_per_s1': 7.0, 'cands_p95': 8.0, 'n_pairs': 21}`
* `check_id_lists(lists, "candidates", s1_ids, pool_ids)` returns a `list[str]` of problems (the official
  validator's rules). Here: `[]` (no problems).

**③ write**: `write_candidate_pairs(lists, OUTPUT_DIR / "candidate_pairs.tsv")` calls
`write_id_lists(df, "candidates", path, header_col="candidate_entity_ids")`:
* `out = df.select("source1_entity_id", pl.col("candidates").list.join(",").alias("candidate_entity_ids"))`
  (`List(String)` → one comma-joined `String`)
* `out.write_csv(path, separator="\t", quote_style="never")`

The file (real content from the trace):
```
source1_entity_id	candidate_entity_ids
S1-844896591	S2-362218588,S2-589492301,S2-739833289,S3-11966366,S3-57914560,S3-37660094,S3-346377341,S2-109795050
S1-539879230	S2-83796020,S2-654771613,S2-106705001,S3-945547250,S3-127246506,S3-117651018,S3-64523595
S1-55344266	S2-249013014,S2-197070651,S2-594777938,S3-478195123,S3-384364074,S3-656312289
```
One line per S1, tab between the two columns, ids separated by commas, empty after the tab when
there are no candidates. Exactly the format `utils/validate_submission.py` checks.

`matching_results.tsv` is made the same way. The matcher keeps a subset of each S1's candidates
(`decision.py` returns `source1_entity_id, matches: List(String)`), and `write_matching_results`
writes it with header `matched_entity_ids`. Because matches are chosen *from* `wide`, every matched
id is guaranteed to be in `candidate_pairs.tsv`.

---

## 8. Where each piece runs

| notebook | blocking calls |
|---|---|
| 03_blocking | `default_blockers_v1` → each `b.run(s1_dev, pool)` → `results` → `build_wide` → `label_pairs` → `select_budgets` → `BlockingPipeline(...).save("blocking_v1.json")`; optional full runs |
| 04 / 05 matching | `BlockingPipeline.load(...)` or `production_pipeline_v1()` → `pipe.run(train sample)` for training candidates; `pipe.run(test, out_path=candidates_test.parquet)` (or reuse the saved file) → `candidate_lists` → `write_candidate_pairs` |
