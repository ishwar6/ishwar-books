"""Asserts for every worked example and every printed number of our own runs on the pages of group 3. Run: python code/jepa/test_g3.py"""
import json, math, os
import numpy as np
import torch
from g3_sigreg_code import epps_pulley, exact, sigreg
HERE = os.path.dirname(os.path.abspath(__file__))
res = lambda n: json.load(open(os.path.join(HERE, f'results/{n}.json')))
page = lambda s: open(os.path.join(HERE, f'pages/{s}.md')).read()
near = lambda a, b, tol=5e-3: abs(a - b) <= tol or (_ for _ in ()).throw(AssertionError(f'{a} is not near {b}'))

# ---- jepa-why-a-gaussian
near(100 / 110, .91); near(190 / 200, .95); near(10 / 20, .5)
near(1 / 100 + 1 / 100, .020, 1e-9); near(1 / 190 + 1 / 10, .105, 5e-4); near((1 / 190 + 1 / 10) / .02, 5.3, .05)
g = res('g3_gaussian')
near(g['round']['keeps'][0], .910, 6e-4); near(g['stretched']['keeps'][0], .950, 6e-4); near(g['stretched']['keeps'][1], .499, 6e-4)
near(g['round']['var'], .0200, 6e-5); near(g['stretched']['var'], .1054, 6e-5)
near(g['round']['pred'], .0200, 6e-5); near(g['stretched']['pred'], .0196, 6e-5)
near(g['hand']['bias'], -.0295, 6e-5); near(.09 / 3, .030, 1e-9)
for c, want in (('round', (.025, .025)), ('stretched', (.016, .037))):
    for a, b in zip(g[c]['ridge_pred'], want): near(a, b, 6e-4)
near(g['wavy']['two humps']['total'], 20.1, .05); near(g['wavy']['Gaussian']['total'], 21.4, .05)
L = g['knn']['laws']
for law, small, big in (('Gaussian', .99, .70), ('logistic', 1.09, .79), ('Laplace', 1.85, .94), ('flat box', 4.33, .54)):
    near(L[law]['ratio'][0], small); near(L[law]['ratio'][3], big)
x = np.linspace(-30, 30, 2_000_001); dx = x[1] - x[0]; s = math.sqrt(3) / math.pi      # Fisher information by integration
for logp, J in ((-x ** 2 / 2, 1), (-np.abs(x) / s - 2 * np.log1p(np.exp(-np.abs(x) / s)), math.pi ** 2 / 9), (-math.sqrt(2) * np.abs(x), 2)):
    p = np.exp(logp); p /= p.sum() * dx
    near((p * x * x).sum() * dx, 1, 1e-3); near((p * np.gradient(logp, dx) ** 2).sum() * dx, J, 2e-3)
near(.9 * .9, .81, 1e-9)

# ---- jepa-sigreg
q = res('g3_sigreg')
near((1 + 2 * math.cos(1)) / 3, .6935, 6e-5); near(math.exp(-.5), .6065, 6e-5); near(math.exp(-2), .14); near(.6935 - .6065, .087, 6e-5)
half = lambda f: 2 * 3 * (f(1) + f(2) + f(3) / 2)
gap = lambda t: math.exp(-t * t / 2) * ((1 + 2 * math.cos(t)) / 3 - math.exp(-t * t / 2)) ** 2
near(gap(1), .00459, 6e-6); near(gap(2), .00085, 6e-6); near(gap(3), .00127, 6e-6); near(half(gap), .036, 6e-4)
flat = lambda t: math.exp(-t * t / 2) * (1 - math.exp(-t * t / 2)) ** 2
near(half(flat), 1.20, 5e-3); near(half(flat) / half(gap), 33, .5)
near(float(epps_pulley(torch.tensor([[-1.], [0.], [1.]]), 3., 4)), half(gap), 1e-6)
near(q['spread']['ep_fine'], .035, 5e-4); near(q['collapsed']['ep_fine'], 1.227, 5e-4); near(3 * exact(0), 1.227, 5e-4)
near(math.sqrt(2 * math.pi) * (1 - 1 / math.sqrt(3)), 1.06); near(exact(0), .41); near(512 * exact(0), 209, .6); near(exact(1), 0, 1e-12)
for s_ in (.25, .5, 1.5):          # the closed form against a fine grid on ideal points of N(0, s^2)
    ideal = s_ * torch.distributions.Normal(0., 1.).icdf((torch.arange(200001, dtype=torch.float64) + .5) / 200001)
    t = np.linspace(0, 8, 1601); w = np.exp(-t * t / 2); cf = np.array([float(torch.cos(ideal * v).mean()) for v in t[::16]])
    near(2 * np.trapz((cf - w[::16]) ** 2 * w[::16], t[::16]), exact(s_), 2e-4)
want = {'Gaussian': (1.08, .30), 'two lumps': (7.34, .21), 'X shape': (9.88, .34), 'ring': (18.91, .15), 'line': (51.38, 1.32), 'Gaussian, half size': (78.20, 12.53), 'one point': (205.85, 24.75)}
for k, (a, b) in want.items(): near(q['clouds'][k]['sigreg'], a, 6e-3); near(q['clouds'][k]['vicreg'], b, 6e-3)
end = lambda n, l: [r for r in q['runs'] if r['start'] == n and r['loss'] == l and r['step'] == 3000]
k4 = [r['kurt'] for n in ('X', 'ring', 'clump') for r in end(n, 'SIGReg')]; assert len(k4) == 9 and 7.65 < min(k4) and max(k4) < 7.95
assert all(3.99 < r['kurt'] < 4.04 for r in end('clump', 'VICReg')); line = end('line', 'SIGReg')
near(min(r['kurt'] for r in line), 11.8, .05); near(max(r['kurt'] for r in line), 19.2, .05); near(max(r['far'] for r in line), 9.7, .05)
near(max(r['far'] for r in q['runs'] if r['start'] == 'line' and r['loss'] == 'SIGReg' and r['step']), 9.8, .05)
near(17 * 512 * 512 / 1e6, 4.5, .05)
t = np.linspace(0, 3, 17); near(2 * np.trapz((1 - np.exp(-t * t)) * np.exp(-t * t / 2), t), 1.05)

# ---- jepa-lejepa-tested
near(.95 * .25 + .05 * 1.06, .29); near(5.2 / .2905, 18, .2); near(256 * exact(0), 105, .5); near(.05 * 256 * exact(0), 5.2, .05)
near(2 * 16 / (48 * 66), .0101, 6e-5); near(2 / 256, .0078, 6e-5); near(2 / 1024, .0020, 6e-5)
lim = res('g3_limits'); seen = {(r['n'], r['slices']): r['seen'] for r in lim['lost']}
near(seen[256, 256]['60'], .11, 6e-3); assert all(v['32'] >= .99 for v in seen.values())
for r, a, b in zip(lim['push'], (.05, .49, 4.7, 10.2), (.125, .124, .113, .063)): near(r['sigreg'], a, .05); near(r['std'], b, 6e-4)
near(.05 + .15 * .01, .0515, 1e-9); near((1 - .6) / 2, .20, 1e-9); near(seen[256, 1024]['60'], .21, 6e-3); near(seen[256, 256]['48'], .89, 6e-3)
full = {r['t']: r for r in lim['full']}; near(full[0]['many'], .1005, 6e-5); near(full[.1]['many'], .1019, 6e-5); assert full[.4]['two'] < full[0]['two']
for r in lim['wall']: near(r['loss'], r['formula'], 2e-3); near(r['acc'], .8 if r['t'] else .5, 2e-3)
u = np.array([-1, 0, 1]); C = np.cov(np.stack([u, abs(u)]), bias=True); near(C[0, 0], 2 / 3, 1e-9); near(C[1, 1], 2 / 9, 1e-9); near(C[0, 1], 0, 1e-9)
tr = res('g3_train'); last = {a: [r[-1] for r in v] for a, v in tr['runs'].items()}; first = [r[0]['knn'] for v in tr['runs'].values() for r in v]
assert all(len(v) == 3 for v in last.values()) and len(last) == 6, 'training not finished'
mean = lambda a, f: float(np.mean([r[f] for r in last[a]]))
text = page('jepa-lejepa-tested'); near(float(np.mean([r['agree'] for r in last['lambda 0']])) * 1e6, 7.3, .05)
names = {'lambda 0': '0', 'lambda 0.002': '0.002', 'lambda 0.02': '0.02', 'lambda 0.2': '0.2', 'lambda 0.8': '0.8', 'late': '0, then 0.02'}
for a, n in names.items():         # the printed table, row by row
    k = [r['knn'] for r in last[a]]
    row = f'| {n} | {np.mean(k):.1f} | {min(k):.1f} to {max(k):.1f} | {mean(a, "std_z"):.3f} | {mean(a, "rank_z"):.0f} | {mean(a, "rank_h"):.0f} |'
    assert row in text, 'missing row: ' + row

near(float(np.mean([r['std_z'] for v in tr['runs']['late'] for r in v if r['step'] == 500])), .006, 6e-4); near(mean('late', 'std_z'), .99)

# ---- jepa-start-here
start = page('jepa-start-here')
near(mean('lambda 0', 'knn'), 26, .5); near(float(np.mean(first)), 29, .6); near(tr['pixels'], 38.8, .05); near(mean('lambda 0', 'std_z'), .004, 5e-4); near(mean('lambda 0', 'rank_z'), 61, .5)
from math import comb
up = lambda p: sum(comb(10, i) * p ** i * (1 - p) ** (10 - i) for i in range(8, 11)); down = lambda p: sum(comb(10, i) * p ** i * (1 - p) ** (10 - i) for i in range(0, 9))
near(up(.444), .025, 5e-4); near(down(.975), .025, 5e-4)
down50 = lambda p: sum(comb(50, i) * p ** i * (1 - p) ** (50 - i) for i in range(0, 41)); up50 = lambda p: sum(comb(50, i) * p ** i * (1 - p) ** (50 - i) for i in range(40, 51))
near(up50(.6628), .025, 5e-4); near(down50(.8997), .025, 5e-4); assert (64 // 2) * (256 // 16) ** 2 == 8192
near(float(np.mean([v[0]['std_z'] for v in tr['runs']['lambda 0']])), .07, 5e-3)
near(.3e9 * 2 / 1e9, .6, 1e-9); near(18.03e6 * 4 / 1e6, 72, .2); near(13136247974 / 1e9, 13.1, .05); near(3425937909 / 1e9, 3.4, .05)
print('all checks passed')
