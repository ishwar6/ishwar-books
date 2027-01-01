"""FlashAttention, by hand and measured: softmax over two blocks, attention block by block, and PyTorch's own version against the written-out one.
Usage: python part1_flash.py   (writes results/part1_flash.json; Apple M5 Pro, CPU and GPU of the same chip)"""
import json, math, resource, subprocess, sys, time
import torch
import torch.nn.functional as F


def written_out(q, k, v):
    T = q.shape[-2]
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1), float('-inf'))
    return torch.softmax(s, -1) @ v


def in_blocks(q, k, v, B):
    """The same answer for all rows, B keys at a time. Kept for each row: the largest score m, the sum l, the answer so far o."""
    T, d = q.shape
    m = torch.full((T, 1), float('-inf'), dtype=q.dtype); l = torch.zeros(T, 1, dtype=q.dtype); o = torch.zeros(T, v.shape[1], dtype=q.dtype)
    for j in range(0, T, B):
        s = q @ k[j:j + B].T / math.sqrt(d)
        s = s.masked_fill(torch.arange(T)[:, None] < torch.arange(j, min(T, j + B)), float('-inf'))
        new = torch.maximum(m, s.max(-1, keepdim=True).values)
        p = torch.exp(s - new); old = torch.exp(m - new)                     # the old sums shrink when a larger score appears
        o, l, m = old * o + p @ v[j:j + B], old * l + p.sum(-1, keepdim=True), new
    return o / l


def one(kind, device, n, h=8, d=64, back=False, reps=5):
    """Run in its own process, so that the peak memory belongs to this case alone."""
    torch.manual_seed(0); q, k, v = (torch.randn(1, h, n, d, device=device, requires_grad=back) for _ in range(3))
    f = written_out if kind == 'written' else lambda *a: F.scaled_dot_product_attention(*a, is_causal=True)
    wait = torch.mps.synchronize if device == 'mps' else lambda: None
    def step():
        z = f(q, k, v)
        if back: z.sum().backward()
    w = f(q[:, :, :64], k[:, :, :64], v[:, :, :64]); wait(); del w
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; ts = []
    for _ in range(reps): wait(); t = time.perf_counter(); step(); wait(); ts.append(time.perf_counter() - t)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({'kind': kind, 'device': device, 'n': n, 'back': back, 'ms': sorted(ts)[reps // 2] * 1000, 'extra_MB': (after - before) / 2**20}))


if sys.argv[1:2] == ['one']: one(sys.argv[2], sys.argv[3], int(sys.argv[4]), back=sys.argv[5] == '1'); sys.exit()

OUT = {}
# 1. softmax over two blocks: cat and sat, then mat and it (the worked example of the series, after the division by 2)
s = [2., 0., 1., 0.]; V = [[10., 0.], [0., 0.], [0., 10.], [0., 0.]]
m, l, o = -math.inf, 0., [0., 0.]; steps = []
for j in (0, 2):
    new = max(m, *s[j:j + 2]); old = math.exp(m - new) if l else 0.
    p = [math.exp(x - new) for x in s[j:j + 2]]
    o = [old * o[c] + sum(p[i] * V[j + i][c] for i in (0, 1)) for c in (0, 1)]; l = old * l + sum(p); m = new
    steps.append({'m': m, 'shrink_old': old, 'p': p, 'l': l, 'o': o[:]})
OUT['hand'] = {'steps': steps, 'answer': [x / l for x in o], 'whole': [sum(math.exp(a) * b[c] for a, b in zip(s, V)) / sum(map(math.exp, s)) for c in (0, 1)]}
print('1.', json.dumps(OUT['hand']))

# 2. the same in code, against the ordinary calculation
torch.manual_seed(0); q, k, v = (torch.randn(1000, 64, dtype=torch.float64) for _ in range(3))
OUT['blocks_error'] = {B: (in_blocks(q, k, v, B) - written_out(q, k, v)).abs().max().item() for B in (64, 256)}
print('2. attention in blocks against the written-out version, largest difference:', OUT['blocks_error'])

# 3. the count of memory accesses (numbers moved, fixed factors left out)
OUT['count'] = [{'N': N, 'd': 64, 'M': 50_000, 'standard': N * 64 + N * N, 'flash': N * N * 64 * 64 / 50_000} for N in (1024, 4096, 16384)]
for c in OUT['count']: print('3.', c, 'ratio', round(c['standard'] / c['flash'], 1))

# 4. measured: 8 heads of 64 numbers, 32-bit numbers, causal mask, median of 5
OUT['torch'] = torch.__version__; OUT['runs'] = []
for dev in ('cpu', 'mps'):
    for back in ((False, True) if dev == 'cpu' else (False,)):
        for n in (1024, 2048, 4096, 8192):
            for kind in ('written', 'pytorch'):
                r = json.loads(subprocess.run([sys.executable, __file__, 'one', kind, dev, str(n), str(int(back))], capture_output=True, text=True, check=True).stdout.splitlines()[-1])
                OUT['runs'].append(r); print('4.', r, flush=True)
json.dump(OUT, open('results/part1_flash.json', 'w'), indent=1)
