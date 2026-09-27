"""Candidate generation (blocking), v1.

Blockers are unsupervised, so each is fitted on the split it runs on (train or test);
unseen countries (France, test only) work unchanged. All blocking runs inside
(country, pool source): country agrees on 100% of true train pairs, and S2 and S3
each hold their own share of the matches, so top-k is taken per pool source.

Blocker families
  TfidfKnnBlocker       exact TF-IDF cosine top-k (char n-grams or words).
                        engine="torch": GPU sparse x dense product (fast on Kaggle T4)
                        engine="cpu"  : sparse_dot_topn (multithreaded)
                        engine="auto" : torch if CUDA is available, else cpu
  DenseEmbeddingBlocker sentence-transformer embeddings + exact GPU kNN (optional).
  KeyJoinBlocker        exact shared compound keys (address bigrams, name x number)
                        with a document-frequency cap; cheap and high precision.

Every blocker returns long pairs:
  source1_entity_id, cand_id, src, score (float32), rank (int16, 1 = best in that src)
`build_wide` / `select_budgets` / `apply_budgets` combine blockers; per-blocker
score and rank columns are kept as features for the matcher.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize as l2_normalize

N_JOBS = -1

PAIR_SCHEMA = {"source1_entity_id": pl.Utf8, "cand_id": pl.Utf8, "src": pl.Utf8,
               "score": pl.Float32, "rank": pl.Int16}


def _empty_pairs() -> pl.DataFrame:
    return pl.DataFrame(schema=PAIR_SCHEMA)


def _add_rank(pairs: pl.DataFrame) -> pl.DataFrame:
    """rank within (S1, src): 1 = highest score."""
    return pairs.with_columns(
        pl.col("score").rank("ordinal", descending=True)
          .over("source1_entity_id", "src").cast(pl.Int16).alias("rank"))


def _texts(df: pl.DataFrame, field: str) -> list:
    """`field` may join several columns with '+' (e.g. 'name_core+addr_norm')."""
    cols = field.split("+")
    expr = pl.concat_str([pl.col(c).fill_null("") for c in cols], separator=" ").str.strip_chars()
    return df.select(expr.alias("t"))["t"].to_list()


def _iter_country_src(s1: pl.DataFrame, pool: pl.DataFrame):
    """Yields (country, src, s1 subset, pool subset) for non-empty combos."""
    for country in sorted(s1["country"].unique().to_list()):
        q_df = s1.filter(pl.col("country") == country)
        for src in ("S2", "S3"):
            p_df = pool.filter((pl.col("country") == country) & (pl.col("src") == src))
            if q_df.height and p_df.height:
                yield country, src, q_df, p_df


def _pairs_frame(q_df, p_df, qi, pi, sc, src) -> pl.DataFrame:
    return pl.DataFrame({
        "source1_entity_id": q_df["entity_id"].gather(qi),
        "cand_id": p_df["entity_id"].gather(pi),
        "src": pl.Series([src] * len(qi), dtype=pl.Utf8),
        "score": pl.Series(sc, dtype=pl.Float32),
    })


# ------------------------------------------------------------ vectorising ---

def _hash_chunk(texts, analyzer, ngram_range, n_features):
    hv = HashingVectorizer(analyzer=analyzer, ngram_range=ngram_range, n_features=n_features,
                           alternate_sign=False, norm=None, lowercase=False,
                           token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    return hv.transform(texts)


def hash_texts(texts: list, analyzer="char_wb", ngram_range=(3, 3), n_features=2 ** 21,
               chunk=200_000) -> sp.csr_matrix:
    """Parallel HashingVectorizer returning raw term counts (CSR, float32)."""
    if not texts:
        return sp.csr_matrix((0, n_features), dtype=np.float32)
    chunks = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
    if len(chunks) == 1:
        return _hash_chunk(chunks[0], analyzer, ngram_range, n_features).tocsr()
    mats = Parallel(n_jobs=N_JOBS)(
        delayed(_hash_chunk)(c, analyzer, ngram_range, n_features) for c in chunks)
    return sp.vstack(mats).tocsr()


def tfidf_pair(q_counts: sp.csr_matrix, p_counts: sp.csr_matrix, sublinear=True,
               max_df_ratio: float | None = None):
    """Fit IDF on queries + pool together, then L2-normalise both sides.

    max_df_ratio: drop features present in more than this share of documents. The most
    common n-grams carry little signal but most of the non-zeros, and the GPU cost is
    proportional to the pool's non-zero count.
    """
    n = q_counts.shape[0] + p_counts.shape[0]
    df = np.bincount(q_counts.indices, minlength=q_counts.shape[1]) +         np.bincount(p_counts.indices, minlength=p_counts.shape[1])
    idf = (np.log((1 + n) / (1 + df)) + 1).astype(np.float32)
    if max_df_ratio is not None:
        idf[df > max_df_ratio * n] = 0.0
    out = []
    for m in (q_counts, p_counts):
        m = m.copy()
        if sublinear:
            m.data = np.log1p(m.data)
        m = (m @ sp.diags(idf)).tocsr()
        m.eliminate_zeros()
        out.append(l2_normalize(m, norm="l2", copy=False).astype(np.float32).tocsr())
    return out


# ----------------------------------------------------------- top-k engines ---

def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def topk_sparse_cpu(q: sp.csr_matrix, p: sp.csr_matrix, k: int):
    """Exact cosine top-k with sparse_dot_topn. Returns (q_idx, p_idx, score)."""
    from sparse_dot_topn import sp_matmul_topn
    c = sp_matmul_topn(q, p.T.tocsr(), top_n=k, threshold=0.0, sort=True, n_threads=-1).tocoo()
    return c.row.astype(np.int64), c.col.astype(np.int64), c.data.astype(np.float32)


def cuda_devices() -> list:
    import torch
    return [f"cuda:{i}" for i in range(torch.cuda.device_count())]


def _topk_rows(St, k: int, chunk: int):
    """Row-wise top-k of a contiguous (B, n) tensor; n must be a multiple of `chunk` (or chunk=0).

    Two stages: top-k inside each chunk of `chunk` columns, then top-k over the B x (n/chunk*k)
    survivors. torch.topk is much faster on many short rows than on a few 3M-long rows.
    """
    import torch
    B, n = St.shape
    if not chunk or n <= chunk:
        return torch.topk(St, min(k, n), dim=1)
    m = n // chunk
    v1, i1 = torch.topk(St.view(B, m, chunk), min(k, chunk), dim=2)          # (B, m, k)
    i1 = i1 + (torch.arange(m, device=St.device) * chunk).view(1, m, 1)
    v1, i1 = v1.reshape(B, -1), i1.reshape(B, -1)
    v2, j = torch.topk(v1, min(k, v1.shape[1]), dim=1)
    return v2, torch.gather(i1, 1, j)


def topk_sparse_torch(q: sp.csr_matrix, p: sp.csr_matrix, k: int, devices=("cuda:0",),
                      mem_gb: float = 5.0, max_batch: int = 2048, topk_chunk: int = 4096):
    """Exact cosine top-k as P(sparse, N x V) @ Qb^T(dense, V x B), batched over queries.

    The vocabulary is compacted to features present in the pool (others cannot score).
    The (N x B) score block is transposed to contiguous (B x N) before top-k: top-k along the
    strided dim was 3.6x slower on a T4 (Kaggle micro-benchmark, notebook 99). P is padded
    with empty rows to a multiple of `topk_chunk` for the two-stage top-k; padded rows score 0
    and are dropped with the other zero scores.
    B is chosen so that two N x B blocks + the V x B query block fit in `mem_gb` per device.
    With several devices (Kaggle T4 x2), P is replicated and batches are split across devices
    in threads (CUDA kernels release the GIL).
    """
    import warnings
    from concurrent.futures import ThreadPoolExecutor
    import torch
    e = np.array([], dtype=np.int64)
    used = np.unique(p.indices)
    if len(used) == 0 or q.shape[0] == 0:
        return e, e, np.array([], dtype=np.float32)
    p_c = p[:, used].tocsr()
    q_c = q[:, used].tocsr()
    n, v = p_c.shape
    n_pad = n if not topk_chunk else -(-n // topk_chunk) * topk_chunk
    indptr = np.concatenate([p_c.indptr, np.full(n_pad - n, p_c.indptr[-1])]).astype(np.int64)
    k = min(k, n)
    bsz = int(max(16, min(max_batch, mem_gb * 1e9 / (4 * (2 * n_pad + v)))))
    starts = list(range(0, q_c.shape[0], bsz))

    def work(dev, my_starts):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "sparse CSR support is in beta"
            P = torch.sparse_csr_tensor(torch.from_numpy(indptr),
                                        torch.from_numpy(p_c.indices.astype(np.int64)),
                                        torch.from_numpy(p_c.data.astype(np.float32)),
                                        size=(n_pad, v), device=dev)
        rows, cols, vals = [], [], []
        for b0 in my_starts:
            qb = q_c[b0:b0 + bsz].tocoo()
            B = qb.shape[0]
            Qt = torch.zeros((v, B), dtype=torch.float32, device=dev)
            Qt[torch.from_numpy(qb.col.astype(np.int64)).to(dev),
               torch.from_numpy(qb.row.astype(np.int64)).to(dev)] = torch.from_numpy(qb.data).to(dev)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                S = torch.sparse.mm(P, Qt)                 # (n_pad, B)
            del Qt
            St = S.T.contiguous()                          # (B, n_pad)
            del S
            sc, ix = _topk_rows(St, k, topk_chunk)         # (B, k)
            del St
            sc, ix = sc.cpu().numpy(), ix.cpu().numpy()
            keep = (sc > 0) & (ix < n)
            r = np.broadcast_to(np.arange(B, dtype=np.int64)[:, None] + b0, sc.shape)
            rows.append(r[keep]); cols.append(ix[keep].astype(np.int64)); vals.append(sc[keep])
        del P
        if str(dev).startswith("cuda"):
            torch.cuda.empty_cache()
        return rows, cols, vals

    devices = list(devices) or ["cpu"]
    with ThreadPoolExecutor(len(devices)) as ex:
        parts = list(ex.map(work, devices, [starts[i::len(devices)] for i in range(len(devices))]))
    rows = [x for pr in parts for x in pr[0]]
    cols = [x for pr in parts for x in pr[1]]
    vals = [x for pr in parts for x in pr[2]]
    if not rows:
        return e, e, np.array([], dtype=np.float32)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals).astype(np.float32)


def topk_dense_torch(qe: np.ndarray, pe: np.ndarray, k: int, device: str = "cuda",
                     batch: int = 1024):
    """Exact inner-product top-k for L2-normalised dense embeddings (fp16 on GPU)."""
    import torch
    n = pe.shape[0]
    k = min(k, n)
    dt = torch.float16 if device.startswith("cuda") else torch.float32
    P = torch.from_numpy(pe).to(device=device, dtype=dt)
    rows, cols, vals = [], [], []
    for b0 in range(0, qe.shape[0], batch):
        Q = torch.from_numpy(qe[b0:b0 + batch]).to(device=device, dtype=dt)
        sc, ix = torch.topk(Q @ P.T, k, dim=1)
        B = Q.shape[0]
        rows.append(np.repeat(np.arange(B, dtype=np.int64) + b0, k))
        cols.append(ix.cpu().numpy().ravel().astype(np.int64))
        vals.append(sc.float().cpu().numpy().ravel())
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals).astype(np.float32)


# --------------------------------------------------------------- blockers ---

# Named pool subsets for targeted blockers. A blocker restricted to a small slice of the pool
# finds matches that a full-pool top-k ranks too low (dev run, 50k S1, on top of v1 production):
#   addr_empty : ~3% of the pool; 70% of the US misses have an empty pool address
#   name_native: pool names written in Indic scripts; most India S2 misses
NON_ASCII = r"[^\x00-\x7F]"
POOL_FILTERS = {
    "addr_empty": lambda: pl.col("addr_norm").fill_null("") == "",
    "name_native": lambda: pl.col("business_name").fill_null("").str.contains(NON_ASCII),
}


@dataclass
class TfidfKnnBlocker:
    name: str
    field: str                      # normalised column, or "a+b" to concatenate columns
    analyzer: str = "char_wb"       # "char_wb" | "char" | "word"
    ngram_range: tuple = (3, 3)
    top_k: int = 20                 # per (S1, pool source)
    max_df_ratio: float | None = None   # prune very common features (speed); None = exact
    engine: str = "auto"            # "auto" | "torch" | "cpu"
    devices: tuple | None = None    # torch devices; None = all visible GPUs (or cpu)
    mem_gb: float = 5.0             # per-device working memory for one query batch
    topk_chunk: int = 4096          # two-stage GPU top-k chunk (0 = single torch.topk)
    n_features: int = 2 ** 21
    pool_filter: str | None = None  # key of POOL_FILTERS: search only that slice of the pool

    def _resolve(self):
        engine = self.engine
        if engine == "auto":
            engine = "torch" if _cuda_available() else "cpu"
        devices = self.devices
        if engine == "torch" and devices is None:
            devices = tuple(cuda_devices()) or ("cpu",)
        return engine, devices

    def run(self, s1: pl.DataFrame, pool: pl.DataFrame, verbose=True) -> pl.DataFrame:
        t0 = time.time()
        engine, devices = self._resolve()
        if self.pool_filter:
            pool = pool.filter(POOL_FILTERS[self.pool_filter]())
        out = []
        for country, src, q_df, p_df in _iter_country_src(s1, pool):
            t1 = time.time()
            qc = hash_texts(_texts(q_df, self.field), self.analyzer, self.ngram_range, self.n_features)
            pc = hash_texts(_texts(p_df, self.field), self.analyzer, self.ngram_range, self.n_features)
            t2 = time.time()
            q, p = tfidf_pair(qc, pc, max_df_ratio=self.max_df_ratio)
            del qc, pc
            t3 = time.time()
            if engine == "torch":
                qi, pi, sc = topk_sparse_torch(q, p, self.top_k, devices=devices, mem_gb=self.mem_gb,
                                               topk_chunk=self.topk_chunk)
            else:
                qi, pi, sc = topk_sparse_cpu(q, p, self.top_k)
            t4 = time.time()
            out.append(_pairs_frame(q_df, p_df, qi, pi, sc, src))
            if verbose:
                print(f"  [{self.name}] {country}/{src}: {q_df.height:,} x {p_df.height:,} "
                      f"(pool nnz/row {p.nnz / max(p.shape[0], 1):.1f}) -> {len(qi):,} pairs | "
                      f"hash {t2 - t1:.0f}s tfidf {t3 - t2:.0f}s topk {t4 - t3:.0f}s "
                      f"({(t4 - t3) / max(q_df.height, 1) * 1e3:.2f} ms/query) | total {time.time() - t0:.0f}s",
                      flush=True)
            del q, p
        res = _add_rank(pl.concat(out)) if out else _empty_pairs()
        if verbose:
            print(f"[{self.name}] {res.height:,} pairs in {time.time() - t0:.1f}s ({engine} {devices or ''})")
        return res.select(list(PAIR_SCHEMA))


@dataclass
class DenseEmbeddingBlocker:
    """Pretrained (or fine-tuned) sentence-transformer on raw 'name, address' text.

    Multilingual models see native-script names directly (no transliteration loss).
    Use an MIT/Apache-2.0 model (challenge rule), e.g.
    'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2' (Apache-2.0).
    """
    name: str
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    text_cols: tuple = ("business_name", "business_address")
    top_k: int = 20
    device: str = "cuda"
    batch_size: int = 512
    max_seq_length: int = 64
    _model = None

    def _encode(self, df: pl.DataFrame) -> np.ndarray:
        texts = df.select(pl.concat_str([pl.col(c).fill_null("") for c in self.text_cols],
                                        separator=", ").alias("t"))["t"].to_list()
        return self._model.encode(texts, batch_size=self.batch_size, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    def run(self, s1: pl.DataFrame, pool: pl.DataFrame, verbose=True) -> pl.DataFrame:
        from sentence_transformers import SentenceTransformer
        t0 = time.time()
        device = self.device if _cuda_available() else "cpu"
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=device)
            self._model.max_seq_length = self.max_seq_length
            if device.startswith("cuda"):
                self._model.half()
        out = []
        for country, src, q_df, p_df in _iter_country_src(s1, pool):
            qi, pi, sc = topk_dense_torch(self._encode(q_df), self._encode(p_df), self.top_k, device=device)
            out.append(_pairs_frame(q_df, p_df, qi, pi, sc, src))
            if verbose:
                print(f"  [{self.name}] {country}/{src} done ({time.time() - t0:.0f}s)", flush=True)
        res = _add_rank(pl.concat(out)) if out else _empty_pairs()
        if verbose:
            print(f"[{self.name}] {res.height:,} pairs in {time.time() - t0:.1f}s")
        return res.select(list(PAIR_SCHEMA))


# ------------------------------------------------------ key-join blocking ---
#
# Inverted-index blocking as polars joins. Only keys that are rare in the pool
# (df <= max_df) are used, so the join stays small. Specificity comes from
# compound keys, which fits this data: names come from a small synthetic
# vocabulary (about 40% of pool names repeat), so single name tokens are weak.

_NUM_RX = re.compile(r"^\d+[a-z]?$")


def _cross_batches(fn):
    """Wrap a python (a, b) -> list[str] function as a polars struct expression."""
    def expr(col_a: str, col_b: str) -> pl.Expr:
        def batch(s):
            a = s.struct.field("a").to_list()
            b = s.struct.field("b").to_list()
            return pl.Series([fn(x or "", y or "") for x, y in zip(a, b)], dtype=pl.List(pl.Utf8))
        return pl.struct(pl.col(col_a).alias("a"), pl.col(col_b).alias("b")).map_batches(
            batch, return_dtype=pl.List(pl.Utf8))
    return expr


def _nums(addr: str, n: int = 3) -> list:
    out = []
    for t in addr.split(" "):
        if _NUM_RX.match(t) and t not in out:
            out.append(t)
            if len(out) == n:
                break
    return out


def _key_addr_bigrams(_, addr: str) -> list:
    t = [x for x in addr.split(" ") if x]
    return list({f"{a}_{b}" for a, b in zip(t, t[1:])})


def _key_num_x_word(_, addr: str) -> list:
    words = {x for x in addr.split(" ") if len(x) >= 3 and x.isalpha()}
    return [f"{n}|{w}" for n in _nums(addr) for w in words]


def _key_name_x_num(name: str, addr: str) -> list:
    toks = {x for x in name.split(" ") if len(x) >= 3}
    return [f"{t}|{n}" for t in toks for n in _nums(addr)]


def _key_name_pairs(name: str, _) -> list:
    t = sorted({x for x in name.split(" ") if len(x) >= 2})[:6]
    return [f"{a}+{b}" for i, a in enumerate(t) for b in t[i + 1:]] or t


def _key_name_exact(name: str, _) -> list:
    t = " ".join(sorted(x for x in name.split(" ") if x))
    return [t] if t else []


KEY_FUNCS = {
    "addr_bigrams": _key_addr_bigrams,     # reads addr
    "num_x_word": _key_num_x_word,         # reads addr
    "name_x_num": _key_name_x_num,         # reads name + addr
    "name_pairs": _key_name_pairs,         # reads name
    "name_exact": _key_name_exact,         # reads name (sorted tokens)
}


@dataclass
class KeyJoinBlocker:
    """Candidate = pool record sharing >= 1 rare key; score = sum of IDF of shared keys."""
    name: str
    key_func: str                  # one of KEY_FUNCS
    name_col: str = "name_core"
    addr_col: str = "addr_norm"
    top_k: int = 10                # per (S1, pool source)
    max_df: int = 50               # drop keys in more than this many pool records (per country)
    chunk: int = 100_000           # S1 rows per join chunk

    def keys(self, df: pl.DataFrame) -> pl.DataFrame:
        f = _cross_batches(KEY_FUNCS[self.key_func])(self.name_col, self.addr_col)
        return (df.select("entity_id", "country", f.alias("key"))
                  .explode("key").drop_nulls("key").filter(pl.col("key") != "").unique())

    def run(self, s1: pl.DataFrame, pool: pl.DataFrame, verbose=True) -> pl.DataFrame:
        t0 = time.time()
        cols = ["entity_id", "country", self.name_col, self.addr_col]
        pk = self.keys(pool.select(cols)).join(pool.select("entity_id", "src"), on="entity_id")
        n_pool = pool.group_by("country").agg(pl.len().alias("n"))
        dfk = (pk.group_by("country", "key").agg(pl.len().alias("df"))
                 .filter(pl.col("df") <= self.max_df)
                 .join(n_pool, on="country")
                 .with_columns((pl.col("n") / pl.col("df")).log().cast(pl.Float32).alias("idf"))
                 .select("country", "key", "idf"))
        pk = (pk.join(dfk.select("country", "key"), on=["country", "key"], how="semi")
                .rename({"entity_id": "cand_id"}))
        qk_all = (self.keys(s1.select(cols)).join(dfk, on=["country", "key"])
                      .rename({"entity_id": "source1_entity_id"}))
        ids = s1["entity_id"]
        out = []
        for i in range(0, s1.height, self.chunk):
            qk = qk_all.join(pl.DataFrame({"source1_entity_id": ids.slice(i, self.chunk)}),
                             on="source1_entity_id", how="semi")
            pairs = (qk.join(pk, on=["country", "key"])
                       .group_by("source1_entity_id", "cand_id", "src")
                       .agg(pl.col("idf").sum().alias("score")))
            out.append(_add_rank(pairs).filter(pl.col("rank") <= self.top_k))
        res = pl.concat(out) if out else _empty_pairs()
        res = res.select(pl.col("source1_entity_id"), pl.col("cand_id"), pl.col("src"),
                         pl.col("score").cast(pl.Float32), pl.col("rank").cast(pl.Int16))
        if verbose:
            print(f"[{self.name}] {res.height:,} pairs in {time.time() - t0:.1f}s")
        return res


# ------------------------------------------------------- combine / budget ---

def label_pairs(pairs: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """Add binary `label` using list-form truth (source1_entity_id, matches)."""
    pos = (truth.select("source1_entity_id", pl.col("matches").alias("cand_id"))
                .explode("cand_id").drop_nulls().with_columns(pl.lit(1, pl.Int8).alias("label")))
    return (pairs.join(pos, on=["source1_entity_id", "cand_id"], how="left")
                 .with_columns(pl.col("label").fill_null(0).cast(pl.Int8)))


def build_wide(results: dict, budgets: dict | None = None) -> pl.DataFrame:
    """Full outer union of blocker outputs.

    Columns: source1_entity_id, cand_id, src, and per blocker `<name>_score` and
    `<name>_rank` (null when that blocker did not propose the pair). With
    `budgets` = {name: k}, only rank <= k is kept from each blocker; k = 0 drops it.
    """
    wide = None
    for name, df in results.items():
        k = None if budgets is None else budgets.get(name, 0)
        if k is not None and k <= 0:
            continue
        d = df if k is None else df.filter(pl.col("rank") <= k)
        d = d.select("source1_entity_id", "cand_id", "src",
                     pl.col("score").alias(f"{name}_score"), pl.col("rank").alias(f"{name}_rank"))
        wide = d if wide is None else wide.join(d, on=["source1_entity_id", "cand_id", "src"],
                                                how="full", coalesce=True)
    if wide is None:
        return pl.DataFrame(schema={"source1_entity_id": pl.Utf8, "cand_id": pl.Utf8, "src": pl.Utf8})
    return wide


def apply_budgets(wide: pl.DataFrame, budgets: dict) -> pl.DataFrame:
    """Keep rows proposed by at least one blocker within its budget."""
    conds = [pl.col(f"{n}_rank") <= k for n, k in budgets.items() if k > 0]
    if not conds:
        return wide.head(0)
    return wide.filter(pl.any_horizontal([c.fill_null(False) for c in conds]))


def budget_stats(wide_labeled: pl.DataFrame, budgets: dict, n_true: int, n_s1: int) -> dict:
    kept = apply_budgets(wide_labeled, budgets)
    return {"pair_recall": kept["label"].sum() / max(n_true, 1),
            "cands_per_s1": kept.height / max(n_s1, 1)}


def select_budgets(wide_labeled: pl.DataFrame, names: list, n_true: int, n_s1: int,
                   max_cands_per_s1: float, levels=(1, 2, 3, 5, 8, 10, 15, 20, 30, 50),
                   verbose=True) -> tuple[dict, list]:
    """Greedy: repeatedly raise the blocker budget with the best recall gain per added candidate.

    `wide_labeled`: build_wide(results) (no budgets) + label column.
    Returns (budgets, history).
    """
    budgets = {n: 0 for n in names}
    cur = {"pair_recall": 0.0, "cands_per_s1": 0.0}
    history = []
    while True:
        best = None
        for n in names:
            nxt = [l for l in levels if l > budgets[n]]
            if not nxt:
                continue
            trial = {**budgets, n: nxt[0]}
            st = budget_stats(wide_labeled, trial, n_true, n_s1)
            if st["cands_per_s1"] > max_cands_per_s1:
                continue
            gain = (st["pair_recall"] - cur["pair_recall"]) / max(st["cands_per_s1"] - cur["cands_per_s1"], 1e-6)
            if best is None or gain > best[0]:
                best = (gain, trial, st)
        if best is None or best[0] <= 0:
            break
        _, budgets, cur = best
        history.append({**budgets, **cur})
        if verbose:
            print(f"recall={cur['pair_recall']:.4f} cands/S1={cur['cands_per_s1']:.1f} {budgets}")
    return budgets, history


def candidate_lists(pairs: pl.DataFrame, s1_ids) -> pl.DataFrame:
    """Long/wide pairs -> one row per S1 with a `candidates` list (empty if none)."""
    from .io import pairs_to_lists
    return pairs_to_lists(pairs, s1_ids, id_col="cand_id", out="candidates")


def run_blockers(blockers, s1, pool, verbose=True) -> dict:
    """{blocker.name: long pairs frame}."""
    return {b.name: b.run(s1, pool, verbose=verbose) for b in blockers}


# --------------------------------------------------------------- pipeline ---

BLOCKER_TYPES = {c.__name__: c for c in (TfidfKnnBlocker, DenseEmbeddingBlocker, KeyJoinBlocker)}
_TUPLE_FIELDS = ("ngram_range", "text_cols", "devices")


def blocker_to_dict(b) -> dict:
    from dataclasses import asdict
    return {"type": type(b).__name__, **asdict(b)}


def blocker_from_dict(d: dict):
    d = dict(d)
    cls = BLOCKER_TYPES[d.pop("type")]
    for f in _TUPLE_FIELDS:
        if isinstance(d.get(f), list):
            d[f] = tuple(d[f])
    return cls(**d)


@dataclass
class BlockingPipeline:
    """Chosen blockers + per-blocker budget (top-k per pool source).

    run() gives the same result as build_wide + apply_budgets on the dev runs, because
    each blocker is run with top_k = its budget. It processes one country at a time:
    blockers already work per country (IDF fitted per country), so the output is
    identical and peak memory stays bounded.
    """
    blockers: list
    budgets: dict

    def active(self):
        from dataclasses import replace
        return [replace(b, top_k=self.budgets[b.name]) for b in self.blockers
                if self.budgets.get(b.name, 0) > 0]

    def run(self, s1: pl.DataFrame, pool: pl.DataFrame, out_path=None, verbose=True) -> pl.DataFrame:
        parts = []
        for country in sorted(s1["country"].unique().to_list()):
            s1_c = s1.filter(pl.col("country") == country)
            pool_c = pool.filter(pl.col("country") == country)
            t0 = time.time()
            res = run_blockers(self.active(), s1_c, pool_c, verbose=verbose)
            wide = build_wide(res)
            if verbose:
                print(f"== {country}: {s1_c.height:,} S1 -> {wide.height:,} candidate pairs "
                      f"({wide.height / max(s1_c.height, 1):.1f}/S1) in {time.time() - t0:.0f}s", flush=True)
            parts.append(wide)
            del res
        wide = pl.concat(parts, how="diagonal_relaxed") if parts else build_wide({})
        if out_path is not None:
            wide.write_parquet(out_path)
        return wide

    def to_dict(self) -> dict:
        return {"blockers": [blocker_to_dict(b) for b in self.blockers], "budgets": self.budgets}

    def save(self, path):
        import json
        from pathlib import Path
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path):
        import json
        from pathlib import Path
        d = json.loads(Path(path).read_text())
        return cls([blocker_from_dict(b) for b in d["blockers"]], d["budgets"])


# ------------------------------------------------------------ v1 defaults ---

def default_blockers_v1(top_k: int = 50, use_dense: bool = False, use_keyjoin: bool = False,
                        char_max_df: float | None = None):
    """The v1 blocker bank evaluated in notebook 03.

    Key-join blockers are off by default: building keys for the full 10M-record pool ran
    Kaggle out of RAM (30 GB) in the first run. They need a chunked, memory-safe rewrite.
    """
    bank = [
        TfidfKnnBlocker("addr_word", "addr_norm", "word", (1, 1), top_k),
        TfidfKnnBlocker("addr_char", "addr_norm", "char_wb", (3, 3), top_k, max_df_ratio=char_max_df),
        TfidfKnnBlocker("name_char", "name_core", "char_wb", (3, 3), top_k, max_df_ratio=char_max_df),
        TfidfKnnBlocker("name_skel", "name_skel", "char_wb", (2, 3), top_k, max_df_ratio=char_max_df),
        TfidfKnnBlocker("nameaddr_char", "name_core+addr_norm", "char_wb", (3, 3), top_k,
                        max_df_ratio=char_max_df),
    ]
    bank += targeted_blockers_v2(top_k)
    if use_keyjoin:
        bank += [KeyJoinBlocker("key_addr_bigram", "addr_bigrams", top_k=min(top_k, 20), max_df=50),
                 KeyJoinBlocker("key_name_x_num", "name_x_num", top_k=min(top_k, 20), max_df=50)]
    if use_dense:
        bank.append(DenseEmbeddingBlocker("dense_minilm", top_k=top_k))
    return bank


def targeted_blockers_v2(top_k: int = 10):
    """Blockers on small pool slices (see POOL_FILTERS); cheap because the pool is small."""
    return [
        TfidfKnnBlocker("noaddr_name_char", "name_core", "char_wb", (3, 3), top_k, pool_filter="addr_empty"),
        TfidfKnnBlocker("native_skeladdr", "name_skel+addr_norm", "char_wb", (3, 3), top_k,
                        pool_filter="name_native"),
    ]


# Chosen from the first Kaggle dev run (50k S1 queries vs the full pool):
#   nameaddr_char@10 + addr_word@5 + name_char@3 -> pair recall 0.963, oracle F0.5 0.987,
#   27.9 candidates/S1 (all five TF-IDF blockers at 30 cands/S1: 0.965 / 0.9875).
# No n-gram pruning: on Kaggle (03 v2) pruning at 2% cost ~1.2pt pair recall (0.951 vs 0.963)
# and saved no time, because GPU time is dominated by top-k selection, not the sparse product.
PRODUCTION_BUDGETS_V1 = {"nameaddr_char": 10, "addr_word": 5, "name_char": 3}
PRODUCTION_CHAR_MAX_DF = None


def production_pipeline_v1(char_max_df: float | None = PRODUCTION_CHAR_MAX_DF) -> "BlockingPipeline":
    bank = [b for b in default_blockers_v1(char_max_df=char_max_df) if b.name in PRODUCTION_BUDGETS_V1]
    return BlockingPipeline(bank, dict(PRODUCTION_BUDGETS_V1))


# v2 = v1 + targeted blockers. Local re-run of the 03 dev sample (50k S1, v1 normalisation):
#   v1 production               recall 0.9633, 27.9 cands/S1
#   + noaddr_name_char@3        +0.52 pt recall, +4.0 cands/S1
#   + native_skeladdr@3         +0.37 pt recall, +4.0 cands/S1
# Raising nameaddr_char 10 -> 15 instead gives only +0.35 pt for +9.5 cands/S1.
PRODUCTION_BUDGETS_V2 = {**PRODUCTION_BUDGETS_V1, "noaddr_name_char": 3, "native_skeladdr": 3}


def production_pipeline_v2() -> "BlockingPipeline":
    bank = [b for b in default_blockers_v1() if b.name in PRODUCTION_BUDGETS_V2]
    return BlockingPipeline(bank, dict(PRODUCTION_BUDGETS_V2))


# v4 add-ons (validation, on top of v2 candidates):
#   native_skelnum@5  : India native-script names + shortened addresses ("No.87, Bangalore") ->
#                       name skeleton + address NUMBERS only: +0.30 pt pair recall, +3.6 cands/S1
#   noaddr_name_skel@3: empty-address pool, skeleton variant: +0.11 pt, +3.4 cands/S1
def addon_blockers_v4():
    return [
        TfidfKnnBlocker("native_skelnum", "name_skel+addr_num", "char_wb", (2, 3), 5, pool_filter="name_native"),
        TfidfKnnBlocker("noaddr_name_skel", "name_skel", "char_wb", (2, 3), 3, pool_filter="addr_empty"),
    ]


def production_pipeline_v4() -> "BlockingPipeline":
    """v2 pipeline + v4 add-ons (used to re-block France with normalisation v3)."""
    bank = [b for b in default_blockers_v1() if b.name in PRODUCTION_BUDGETS_V2] + addon_blockers_v4()
    return BlockingPipeline(bank, {**PRODUCTION_BUDGETS_V2, **{b.name: b.top_k for b in addon_blockers_v4()}})
