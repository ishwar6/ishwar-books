"""Every worked example and every number of our own runs on the five pages of group 1."""
import json, math, os, subprocess
from pathlib import Path
import numpy as np
from common import RESULTS
from g1_errors import formula

J = lambda n: json.load(open(os.path.join(RESULTS, n + '.json')))
B, E = J('g1_blur'), J('g1_errors')
near = lambda a, b, t=0.006: np.allclose(a, b, atol=t)

# ---- predict the meaning ----
D = lambda a, b: sum((x - y) ** 2 for x, y in zip(a, b))
assert [D((6, 1), t) for t in ((6, 1), (5, .5), (4, 0))] == [0, 1.25, 5] and 224 * 224 * 3 == 150528 and (2 + 4 * .5, .5) == (4, .5)

# ---- why not pixels ----
sq = lambda c, p=.5: p * (1 - c) ** 2 + (1 - p) * (1 + c) ** 2
assert [sq(c) for c in (-1, 0, 1)] == [2, 1, 2] and near(.7 - .3, .4)
assert near([.9 ** 2 + 9 * .1 ** 2, .9 + 9 * .1], [.90, 1.80], 1e-9)
risk = lambda c, p: p * abs(1 - c) + (1 - p) * abs(1 + c)
assert near(risk(1.1, .7) - risk(1, .7), .1, 1e-9) and min(np.arange(-1, 1.01, .05), key=lambda c: risk(c, .7)) > .99      # the median of the 70% world is exactly 1
for A, Y in ((.5, .5), (.9, .9), (.2, -1.3)):      # the average from the two bell curves, and from the average noise
    u, (up, lo) = math.sqrt(A) * Y / (1 - A), [math.exp(-(Y - s * math.sqrt(A)) ** 2 / (2 * (1 - A))) for s in (1, -1)]
    clean, noise = (up - lo) / (up + lo), sum(w * (Y - s * math.sqrt(A)) / math.sqrt(1 - A) for w, s in ((up, 1), (lo, -1))) / (up + lo)
    assert near([up / lo, math.tanh(u), (Y - math.sqrt(1 - A) * noise) / math.sqrt(A)], [math.exp(2 * u), clean, clean], 1e-9)
tanh = lambda a, y: math.tanh(math.sqrt(a) * y / (1 - a)) if a < 1 else 1
assert near([tanh(0, .5), tanh(.5, .5), tanh(.9, .9)], [0, .61, 1]) and near(math.sqrt(.5) * .5 / .5, .707, .0005) and near(math.sqrt(.9) * .9 / .1, 8.54)
who = lambda w, l: [r for r in B[w] if r['learner'] == l]
assert near([r['mean'] for r in who('0.5', 'squared error')], 0) and near([r['mean'] for r in who('0.7', 'squared error')], .4, .01)
assert near([r['mean'] for r in who('0.7', 'absolute error')], .97) and len({round(r['mean'], 2) for r in who('0.5', 'absolute error')}) == 3
assert near(max(r['between'] for w in ('0.5', '0.7') for r in who(w, 'diffusion')), .0064, 1e-6) and not any(B['real balls between -0.5 and 0.5'])
assert all(r['spread'] < .01 for w in ('0.5', '0.7') for r in who(w, 'squared error')) and all(1.98 < r['sq'] / q['sq'] < 2.04 for w in ('0.5', '0.7') for r, q in zip(who(w, 'diffusion'), who(w, 'squared error')))
for w, var in (('0.5', 1.0025), ('0.7', .8425)):
    assert near([r['sq'] for r in who(w, 'diffusion')], 2 * var, .03)

# ---- the plan ----
cost = lambda a: (2 * a - 3) ** 2 + a * a
a, seen = 0., []
for _ in range(4):
    seen.append((round(a, 3), round(cost(a), 4), round(2 * (2 * a - 3) + a, 3))); a -= .1 * (2 * (2 * a - 3) + a)
assert seen == [(0, 9, -6), (.6, 3.6, -3), (.9, 2.25, -1.5), (1.05, 1.9125, -.75)] and near(cost(1.2), 1.8, 1e-9) and near(2 * (2.4 - 3) + 1.2, 0, 1e-9)
last = lambda a: (.6 + a - 3) ** 2 + .5 * a * a
assert near([last(1.2), last(1.6)], [2.16, 1.92], 1e-9) and min(np.arange(0, 3, .01), key=last) == 1.6 and len(str(2 ** 60)) == 19

assert all(near(a - .1 * (2 * (2 * a - 3) + a), .5 * a + .6, 1e-9) for a in (0, .6, 2)) and near(3 * 1.6 - 4.8, 0, 1e-9) and 64 + 6 * 1024 == 6208

# ---- 1992 ----
x, y = np.array([1, -1, 1, -1]), np.array([1, -1, 1, 1])
assert (x + y).var() == 2.75 and (x - y).var() == .75 and near(.5 * math.log(2.75 / .75), .65) and near(.5 * math.log((.5 * (x + y)).var() / (.5 * (x - y)).var()), .65)

# ---- the debate ----
assert near([.99 ** n for n in (2, 69, 100)], [.9801, .5, .37]) and round(.99 ** 1000, 5) == .00004 and round(math.log(.5) / math.log(.999)) == 693
assert near(.2 / .21, .952, .0005) and near(.99 ** 90, .40)
assert near(.99 ** 90 * .999 ** 910, .16) and round(100 * .99 ** 1000, 3) == .004
for key, e, r, want in (('0.01_0', .01, 0, (.364, .00002)), ('0.001_0', .001, 0, (.905, .368)), ('0.01_0.01', .01, .01, (.565, .499)), ('0.01_0.2', .01, .2, (.952, .953))):
    c = dict(zip(E[key]['n'], E[key]['counted']))
    assert near([c[100], c[1000]], want, .0008), (key, c[100], c[1000])
    assert all(near(c[n], formula(e, r, n), .01) for n in c)
p = 1.
for _ in range(300): p = p * .99 + (1 - p) * .2
assert near(p, formula(.01, .2, 300), 1e-9)
assert near(16000 * 3600, 5.76e7, 1) and near(5.76 * 2, 11.52, 1e-9) and 1.152e15 / 2e13 > 50 and near(875000 / 1e5 / 8, 1.09) and near(2 * 1.09, 2.2, .03)

# ---- the numbers that the 3D scenes show ----
root = Path(__file__).resolve().parents[2]
js = '''import * as m from "./src/three/jepa/maths1.ts"
console.log(JSON.stringify({d: ["on", "slow", "stop"].map(m.distance), fell: m.fellAt("once"), safe: m.fellAt("again"), miss: m.miss("again"), side: m.ROUTE.again[6][1],
  gap: [m.gapOf(m.LEARNED.vary[0]), m.gapOf(m.LEARNED.vary[6]), m.gapOf(m.LEARNED.agree[6])], spread: [m.spreadOf(m.LEARNED.vary[6]), m.spreadOf(m.LEARNED.agree[6])],
  right: [m.stillRight("never", 10), m.stillRight("often", 10)], clean: [m.neverWrong("never", 10), m.neverWrong("often", 10)], share: m.shareRight(m.answers("many", 6)), mid: m.between("many", 6), one: [m.between("square", 0), m.between("abs", 0)], parts: m.parts("stop"), chance: m.chance(0.01, 0.2, 1000)}))'''
code = subprocess.run(['npx', 'esbuild', '--bundle', '--platform=node', '--log-level=error', '--loader=ts'], input=js, capture_output=True, text=True, cwd=root)
assert not code.returncode, code.stderr
s = json.loads(subprocess.run(['node', '-'], input=code.stdout, capture_output=True, text=True, check=True).stdout)
assert s['d'] == [0, 1.25, 5] and s['fell'] == 3 and s['safe'] == -1 and near([s['miss'], s['side']], .24, 1e-6)
assert s['gap'][0] / s['gap'][1] > 3.8 and s['gap'][2] < .001 and s['spread'][0] > .6 and s['spread'][1] < .01
assert s['right'] == [5, 36] and s['clean'][0] == 5 and s['clean'][1] < 18, s['clean']
assert near(s['share'], .69) and near(s['mid'], .00445, 1e-6) and s['one'] == [1, 0] and s['parts'] == [4, 1] and near(s['chance'], .952)
print('test_g1: all good')
