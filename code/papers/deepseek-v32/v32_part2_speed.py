"""Part 2b: the work for ONE new token in ONE layer, with the real sizes of DeepSeek-V3.2 and random numbers.
Sizes from DeepSeek's config_671B_v3.2.json: 128 attention heads, a cache entry of 512 + 64 = 576 numbers for each token,
64 indexer heads of 128 numbers, and 2,048 tokens kept.
Usage: python v32_part2_speed.py [--saved]   (--saved prints the saved times again, without a new measurement)"""
import json, os, statistics, sys, time
import torch
from common import RESULTS, Log, heavy, save

log = Log('v32_part2_speed')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0)
H, DC, HI, DI, TOP = 128, 576, 64, 128, 2048
sync = torch.mps.synchronize if DEV == 'mps' else (lambda: None)

log(f'multiply-adds to read one earlier token:  {2 * H * DC - H * 64:>8,}')   # score with 576, then add up 512 value numbers
log(f'multiply-adds to score one earlier token: {HI * DI:>8,}')
log(f'reading costs {(2 * H * DC - H * 64) / (HI * DI):.0f} times more')


def read(q, c):
    """Full attention of one token. q: (H, 576), c: (tokens, 576) -> (H, 512)"""
    a = (q @ c.T / DC ** 0.5).softmax(-1)
    return a @ c[:, :512]


def score(qi, w, ki):
    """Equation 1 for one token. qi: (64, 128), w: (64,), ki: (tokens, 128) -> (tokens,)"""
    return w @ torch.relu(qi @ ki.T)


def clock(f, runs=25):
    for _ in range(5):
        f()
    sync(); ts = []
    for _ in range(runs):
        t = time.perf_counter(); f(); sync(); ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


def head():
    log()
    log(f'one new token, one layer, on {DEV} (median of 25 runs, ms)')
    log(f'{"tokens":>8} {"read all":>9} | {"score all":>9} {"est. pick+read":>16} {"together":>9} | {"faster":>7}')


def line(L, full, s, both):
    log(f'{L:>8,} {full:>9.2f} | {s:>9.2f} {both - s:>16.2f} {both:>9.2f} | {full / both:>6.1f}x')


def foot():
    log('est. pick+read = together minus score all; it was not timed alone')


if '--saved' in sys.argv:
    head()
    for r in json.load(open(os.path.join(RESULTS, 'v32_part2_speed.json')))['rows']:
        line(*r)
    foot()
    sys.exit()
rows = []
with heavy('v32 part2 speed'):
    head()
    for L in (8192, 32768, 131072):
        c, ki = torch.randn(L, DC, device=DEV), torch.randn(L, DI, device=DEV)
        q, qi, w = torch.randn(H, DC, device=DEV), torch.randn(HI, DI, device=DEV), torch.randn(HI, device=DEV)
        full = clock(lambda: read(q, c))
        s = clock(lambda: score(qi, w, ki))
        both = clock(lambda: read(q, c[score(qi, w, ki).topk(TOP).indices]))
        line(L, full, s, both)
        rows.append([L, full, s, both])
    foot()
save('v32_part2_speed', {'rows': rows})
