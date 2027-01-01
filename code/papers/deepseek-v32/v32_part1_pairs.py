"""Part 1a: count the pairs that full attention compares, and time full attention as the text doubles."""
import math, time
import torch
from common import Log, heavy, save

log = Log('v32_part1_pairs')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0)
out = {}


def count_pairs():
    log('== How many pairs does full attention compare? ==')
    log(f'{"tokens":>8} {"full attention":>16} {"read 2,048 each":>16} {"ratio":>7}')
    out['pairs'] = []
    for L in (1024, 4096, 16384, 65536, 131072):
        full = L * (L + 1) // 2                                  # token 1 reads 1, token 2 reads 2, ...
        few = sum(min(t, 2048) for t in range(1, L + 1))         # never more than 2,048
        out['pairs'].append([L, full, few])
        log(f'{L:>8,} {full:>16,} {few:>16,} {full / few:>6.1f}x')


def full_attention(q, k, v):
    """q, k, v: (L, d). Every token reads every earlier token and itself."""
    L, d = q.shape
    scores = q @ k.T / math.sqrt(d)                              # (L, L): one score for each pair
    later = torch.ones(L, L, dtype=torch.bool, device=q.device).triu(1)
    return scores.masked_fill(later, -torch.inf).softmax(-1) @ v  # (L, d)


def time_attention():
    log()
    log(f'== Time full attention, one head of size 64, on {DEV} ==')
    sync = torch.mps.synchronize if DEV == 'mps' else (lambda: None)
    out['time'], last = [], None
    for L in (2048, 4096, 8192, 16384):
        q, k, v = (torch.randn(L, 64, device=DEV) for _ in range(3))
        best = 1e9
        for _ in range(8):                                       # keep the fastest run
            sync(); t = time.perf_counter()
            full_attention(q, k, v); sync()
            best = min(best, time.perf_counter() - t)
        log(f'{L:>7,} tokens: {best * 1000:>8.2f} ms' + (f'   {best / last:.1f}x the line above' if last else ''))
        out['time'].append([L, best * 1000]); last = best


count_pairs()
with heavy('v32 part1'):        # alone, so that no other job disturbs the clock
    time_attention()
save('v32_part1_pairs', out)
