"""Every worked example, every number of our own runs and the shared numbers on the six pages of group 8."""
import json, math, re, subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
J = lambda n: json.load(open(HERE / 'results' / f'{n}.json'))
near = lambda a, b, t=0.006: np.allclose(a, b, atol=t)
SLUGS = ['vision-and-language', 'text', 'other-data', 'why-it-is-good', 'why-it-is-bad', 'what-is-missing']
PAGE = {s: (HERE / 'pages' / f'jepa-{s}.md').read_text() for s in SLUGS}
has = lambda s, *t: [(_ for _ in ()).throw(AssertionError((s, x))) for x in t if x not in PAGE[s]]

# ---- vision and language: InfoNCE by hand ----
assert near([math.exp(1.8), math.exp(.2), math.exp(1.8) / (math.exp(1.8) + math.exp(.2)), math.log(2)], [6.05, 1.22, .832, .693])
assert near(360 / 126, 2.857, .001)
has('vision-and-language', '0.832', '0.184', '**0.222**', '2.85', '3.3B', '12.8B')

assert near([24576 * 1e5 / 1e9, 12288 * 6e4 / 1e9, 12288 * 1e4 / 1e9, (24576 * 1e5 + 12288 * 7e4) / 1e9], [2.46, .74, .12, 3.32])

# ---- text ----
assert near(.05 / 22, .0023, 1e-4) and .003 > .05 / 22
has('text', '82.7', '82.5', '78 of 114', '17 of 19', '57%')
sq = lambda g, t: np.mean([(g - v) ** 2 for v in t])
assert near([sq(1, (.9, 1.1)), sq(0, (1, -1))], [.01, 1], 1e-9)
assert near([1.68 * math.sqrt(2), 2.5 / 2.38], [2.38, 1.05]) and near(.5 * math.erfc(2.5 / 2.376 / math.sqrt(2)), .147, .001)
out = (HERE / 'results/g8_seeds_stdout.txt').read_text()
for line in re.search(r'```\n(seeds .*?)```', PAGE['text'], re.S)[1].strip().split('\n'):
    assert line.strip() in out, line
src = (HERE / 'g8_seeds.py').read_text()
for line in re.search(r'```python\n(.*?)```', PAGE['text'], re.S)[1].rstrip().split('\n'):
    assert line in src, line

# ---- other data ----
cells = [v for r in J('g8_papers')['forecast'].values() for v in r]
assert len(cells) == 49 and sum(v > 0 for v in cells) == 24 and sum(v < 0 for v in cells) == 25 and (max(cells), min(cells)) == (12.31, -15.54)
F = J('g8_papers')['forecast']
assert sum(v > 0 for v in F['STGCN']) == 5 and len(F['STGCN']) == 6 and all(v < 0 for v in F['ASTGCN'])
assert near([(56 - 30) / 56, (56 - 19.25) / 56, (210 - 77) / 210], [.46, .66, .63]) and 32 + 70 + 13 == 115
assert near([(.388 - .271) / .388, (.921 - .873) / .921], [.30, .05]) and near(1 - .3, .7)

# ---- good ----
assert near(79.19 * .872, 69.1, .06) and near(1.07 / 5, .21) and 240 / 16 == 15
src, out = (HERE / 'g8_noise.py').read_text(), (HERE / 'results/g8_noise_stdout.txt').read_text()
for line in re.search(r'```python\n(.*?)```', PAGE['why-it-is-good'], re.S)[1].rstrip().split('\n'):
    assert line in src, line
for line in re.search(r'```\n(clutter is new.*?)```', PAGE['why-it-is-good'], re.S)[1].strip().split('\n'):
    assert line.strip() in out, line
same = {r['clutter']: r for r in J('g8_noise')['shared']}
assert near([same[.5]['rebuild'], same[1.]['rebuild'], same[.5]['predict'], same[1.]['predict']], [.92, .49, 0, 0])

# ---- what if ----
seen, n, e = np.array([.6, 1.5]), np.array([0, 2]), np.array([2, 0])
assert near(seen - n, [.6, -.5], 1e-9) and near(seen + e - n, [2.6, -.5], 1e-9) and near(np.hypot(*(np.array([2.9, -.1]) - (seen + e - n))), .5, 1e-9)

# 8 of 10 tries: exact 95% interval
cdf = lambda k, p: sum(math.comb(10, i) * p ** i * (1 - p) ** (10 - i) for i in range(k + 1))
grid = np.linspace(0, 1, 10001)
assert near([min(p for p in grid if 1 - cdf(7, p) >= .025), max(p for p in grid if cdf(8, p) >= .025)], [.44, .97], .006)

# ---- one account: the same number wherever a claim returns ----
for t in ('97.2%', '90.2%', '98.3%', '46.1%', '77.3', '75.3', '50.7', '66.9', '40.7', '73.7', '68.6', '56.1%', '16 seconds'): has('why-it-is-good', t)
has('why-it-is-bad', '77.3', '85.5', '88.4', '0.642', '24.4', '47.9', '55.9', '40% and 41%', '2% of scenes', '87.1%', '9.9%')
has('what-is-missing', '18% to 73%', '75%', '73.5%', '72.9%', '15% to 63%', '0.014', 'Varaku')
has('other-data', '5.97', '8.15', '57.55%', '24 of 49'); has('why-it-is-good', '5.97', '8.15', '57.55%'); has('why-it-is-bad', '24 cells', 'hurt in 25', '33.8', '31 points', '55%', '199 of 200')

# ---- the numbers that the 3D scenes show ----
js = '''import * as M from "./src/three/jepa/maths8.ts"
console.log(JSON.stringify({clock: M.covered("clock", 6), meaning: M.covered("meaning", 6), one: Math.max(...M.gains("none", 1)), ten: Math.max(...M.gains("none", 10)), real: M.gains("real", 10)[M.HELPS], top: M.top(M.gains("real", 10)) === M.HELPS, top1: M.top(M.gains("real", 1)) === M.HELPS,
  left: ["rebuild", "predict", "same"].map(M.signalLeft), got: ["near", "far", "flags"].map(M.arrived), gap: M.gap(M.WAY[0], M.WAY[20]) / M.STRIDE, steps: M.WAY.length - 1, what: M.WHAT_IF, truth: [M.TRUTH("same"), M.TRUTH("other")]}))'''
code = subprocess.run(['npx', 'esbuild', '--bundle', '--platform=node', '--log-level=error', '--loader=ts'], input=js, capture_output=True, text=True, cwd=HERE.parents[1])
assert not code.returncode, code.stderr
s = json.loads(subprocess.run(['node', '-'], input=code.stdout, capture_output=True, text=True, check=True).stdout)
assert (s['clock'], s['meaning']) == (4, 6) and near([s['one'], s['ten'], s['real']], [3.47, 1.02, 3.22]) and s['top'] and not s['top1']
assert near(s['left'], [.08, .99, .06]) and s['got'] == [True, False, True] and near(s['gap'], 3, .2) and s['steps'] == 20
assert near(s['what'], [2.6, -.5], 1e-9) and near(s['truth'], [[2.6, -.5], [2.9, -.1]], 1e-9)

# ---- maps and cards ----
maps, cards = (json.load(open(HERE / f'{n}_g8.json')) for n in ('maps', 'cards'))
assert list(maps) == list(cards) == ['jepa-' + s for s in SLUGS]
for v in maps.values(): assert 4 <= len(v['branches']) <= 6 and all(2 <= len(b['n']) <= 4 and all(len(n) < 55 for n in b['n']) for b in v['branches'])
for v in cards.values(): assert 3 <= len(v) <= 4 and all(len(c['a'].split()) < 40 and '$' not in c['q'] + c['a'] for c in v)
print('test_g8: all good')
