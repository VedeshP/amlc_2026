from _nbbuild import build, SETUP

cells = [
("md", "# 99 · GPU micro-benchmark of `ber.blocking.topk_sparse_torch` (per-query cost vs top-k chunk)"),
("code", SETUP),
("code", r'''
import torch, scipy.sparse as sp
from ber.blocking import topk_sparse_torch, cuda_devices
from sklearn.preprocessing import normalize
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
rng = np.random.default_rng(0)
def rand_csr(rows, v, nnz_row):
    indptr = np.arange(0, rows * nnz_row + 1, nnz_row)
    cols = rng.zipf(1.3, rows * nnz_row) % v          # skewed like real n-grams
    m = sp.csr_matrix((rng.random(rows * nnz_row, dtype=np.float32), cols, indptr), shape=(rows, v))
    m.sum_duplicates()
    return normalize(m).astype(np.float32).tocsr()
P = rand_csr(3_000_000, 300_000, 40)
Q = rand_csr(20_000, 300_000, 40)
devs = cuda_devices() or ["cpu"]
for chunk in (0, 1024, 4096, 16384):
    t = time.time()
    qi, pi, sc = topk_sparse_torch(Q, P, 10, devices=devs, topk_chunk=chunk)
    dt = time.time() - t
    print(f"chunk={chunk:>6}: {dt:6.1f}s for {Q.shape[0]:,} queries -> {dt / Q.shape[0] * 1e3:.3f} ms/query  ({len(qi):,} pairs)", flush=True)
'''),
]
build("99_gpu_bench.ipynb", cells)
