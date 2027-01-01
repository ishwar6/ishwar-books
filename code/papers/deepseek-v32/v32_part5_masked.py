"""Part 5c: two ways to run the same sparse attention, timed on a laptop.
masked: compute ALL scores as the old dense attention does, hide the tokens that were not picked.
sparse: fetch only the k picked keys and values of each query.
The answers are the same. Which is faster depends on the length. Random numbers, 8 heads, keys of 32 numbers, k = 64.
Both ways get the picks for free here: in V3.2 both also pay for the indexer."""
import statistics, time
import torch
from common import Log, heavy, save

log = Log('v32_part5_masked')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0)
H, D, K = 8, 32, 64
sync = torch.mps.synchronize if DEV == 'mps' else (lambda: None)


def masked(q, k, v, picks):
    """q, k, v: (H, L, D), picks: (L, K). Dense attention, the rest hidden."""
    hide = torch.ones(q.shape[1], k.shape[1], dtype=torch.bool, device=q.device).scatter_(1, picks, False)
    a = (q @ k.transpose(1, 2) / D ** 0.5).masked_fill_(hide, -torch.inf).softmax(-1)
    return a @ v


def sparse(q, k, v, picks):
    """Fetch the K picked rows for each query first, then attend only to them."""
    kk, vv = k[:, picks], v[:, picks]                                   # (H, L, K, D)
    a = (kk @ q.unsqueeze(-1)).squeeze(-1).div(D ** 0.5).softmax(-1)    # (H, L, K)
    return (a.unsqueeze(2) @ vv).squeeze(2)


def clock(f, runs=9):
    for _ in range(3):
        f()
    sync(); ts = []
    for _ in range(runs):
        t = time.perf_counter(); f(); sync(); ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


rows = []
with heavy('v32 part5 masked'), torch.no_grad():
    log(f'one layer, all tokens of a prompt at once, {H} heads, k = {K}, on {DEV} (median of 9 runs, ms)')
    log(f'{"tokens":>7} {"masked":>9} {"sparse":>9}   {"faster way":<12} {"largest difference":>18}')
    for L in (256, 512, 1024, 2048, 4096, 8192):
        q, k, v = (torch.randn(H, L, D, device=DEV) for _ in range(3))
        picks = torch.rand(L, L, device=DEV).topk(K, -1).indices
        a, b = clock(lambda: masked(q, k, v, picks)), clock(lambda: sparse(q, k, v, picks))
        gap = (masked(q, k, v, picks) - sparse(q, k, v, picks)).abs().max().item()
        log(f'{L:>7,} {a:>9.2f} {b:>9.2f}   {"masked" if a < b else "sparse":<12} {gap:>18.0e}')
        rows.append([L, a, b, gap])
save('v32_part5_masked', {'rows': rows})
