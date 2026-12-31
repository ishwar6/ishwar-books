"""Part 11: the DeepSelect scan-filter-compact top-k, in plain Python, to count the work.

This is the pseudocode of docs/DeepSelect-deep-dive.md (github.com/deepseek-ai/DeepSelect), not the CUDA kernel.
It checks the answer against a full sort and counts W, the number of elements that all the small top-k calls
receive, next to the bound (1 + k/B2) * L * H_m of the same document. Run: python part11_topk.py
"""
import math
import numpy as np
from common import Log, save

log = Log('part11_topk')


def small_topk(vals, idx, k):
    """Stand-in for RadixSelectTopK: keep the k largest of a short list."""
    if len(vals) <= k:
        return vals, idx
    keep = np.argpartition(vals, len(vals) - k)[len(vals) - k:]
    return vals[keep], idx[keep]


def deepselect(x, k, B, B2, rng):
    N = len(x)
    m = math.ceil(N / B)
    cand_v, cand_i = np.empty(0, x.dtype), np.empty(0, np.int64)
    T = -np.inf
    appended, W, calls = 0, 0, 0
    for block in rng.permutation(m):
        lo, hi = block * B, min((block + 1) * B, N)
        seg = x[lo:hi]
        hit = np.nonzero(seg > T)[0]
        appended += len(hit)
        cand_v = np.concatenate([cand_v, seg[hit]])
        cand_i = np.concatenate([cand_i, hit + lo])
        if len(cand_v) >= k + B2:
            W += len(cand_v); calls += 1
            cand_v, cand_i = small_topk(cand_v, cand_i, k)
            T = cand_v.min()
    W += len(cand_v); calls += 1
    cand_v, cand_i = small_topk(cand_v, cand_i, k)
    return cand_i, appended, W, calls, m


def bound(N, k, B, B2):
    m = math.ceil(N / B)
    H = sum(1 / i for i in range(1, m + 1))
    L = k + B + B2
    return (1 + k / B2) * L * H, H, L, m


rows = []
log('The toy of the article: 12 numbers, k = 2, B = 4, B2 = 2, blocks in the order 0, 1, 2')
toy = np.array([5, 1, 9, 3, 2, 8, 4, 7, 6, 0, 10, 2], dtype=np.float64)
class Fixed:
    def permutation(self, m): return np.arange(m)
idx, a, W, calls, m = deepselect(toy, 2, 4, 2, Fixed())
log(f'  kept values {sorted(toy[idx].tolist(), reverse=True)}  appended A = {a}  W = {W}  small top-k calls = {calls}')
b, H, L, m = bound(12, 2, 4, 2)
log(f'  bound: m = {m}, L = {L}, H_m = {H:.4f}, (1 + k/B2) * L * H_m = {b:.2f}')

log('')
log('Random scores (float32, standard normal), k = 512, B = B2 = 1024, 20 random block orders each')
log(f'{"N":>10} {"m":>6} {"mean A":>9} {"mean W":>9} {"max W":>8} {"bound":>9} {"W / N":>8}')
for N in (65_536, 250_000, 1_000_000):
    As, Ws = [], []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(N).astype(np.float32)
        idx, a, W, calls, m = deepselect(x, 512, 1024, 1024, rng)
        truth = np.argpartition(x, N - 512)[N - 512:]
        assert set(idx.tolist()) == set(truth.tolist()), 'wrong top-k'
        As.append(a); Ws.append(W)
    b, H, L, m = bound(N, 512, 1024, 1024)
    log(f'{N:>10,} {m:>6} {np.mean(As):>9,.0f} {np.mean(Ws):>9,.0f} {max(Ws):>8,} {b:>9,.0f} {np.mean(Ws) / N:>8.2%}')
    rows.append(dict(N=N, m=m, mean_A=float(np.mean(As)), mean_W=float(np.mean(Ws)), max_W=int(max(Ws)), bound=b, H=H, L=L))

log('')
log('A sorted input (the worst order for a scan from left to right), N = 250,000, same settings')
x = np.arange(250_000, dtype=np.float32)
idx, a, W, calls, m = deepselect(x, 512, 1024, 1024, Fixed())
log(f'  blocks in file order: A = {a:,}  W = {W:,}')
Ws = []
for seed in range(20):
    idx, a, W, calls, m = deepselect(x, 512, 1024, 1024, np.random.default_rng(seed))
    Ws.append(W)
log(f'  blocks in random order: mean W = {np.mean(Ws):,.0f}  max W = {max(Ws):,}')
rows.append(dict(sorted_random_mean_W=float(np.mean(Ws)), sorted_random_max_W=int(max(Ws))))
save('part11_topk', rows)
