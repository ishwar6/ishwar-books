"""Asserts for the worked examples and for every number of our own runs on pages 5 to 10.
run: ~/.venvs/attn/bin/python code/jepa/test_g2.py"""
import json, math, os, re, statistics as st
import numpy as np
import torch
from common import HERE, RESULTS
from g2_teacher import fixed, solve
from g2_toy import vicreg
res = lambda n: json.load(open(os.path.join(RESULTS, f'{n}.json')))
page = lambda s: open(os.path.join(HERE, f'pages/{s}.md')).read()
n = 0
def ok(a, b, tol=6e-3):
    global n; n += 1
    assert np.allclose(a, b, atol=tol, rtol=0), (a, b)
def has(slug, *texts):
    global n
    for t in texts: n += 1; assert t in page(slug), (slug, t)

H = res('g2_hand')
# ---------- page 5
y = np.array([-2, -1, 0, 1, 2.])
ok((y**2)**2, [16, 1, 0, 1, 16]); ok((y**2 - 1)**2, [9, 0, 1, 0, 9]); ok((y**2 - 4)**2, [0, 9, 16, 9, 0]); ok(10 * (y**2 - 1)**2 + 5, [95, 5, 15, 5, 95])
sq = lambda g: .5 * (g + 1)**2 + .5 * (g - 1)**2
ok([sq(0), sq(1)], [1, 2]); ok(4 * .4 * (.16 - 1), -1.344, 1e-9)
v, walk = .4, []
for _ in range(8): v -= .1 * 4 * v * (v * v - 1); walk.append(f'{v:.3f}')
has('jepa-energy', ' '.join(walk)); ok(H['roll_from_0.4'][1:], [float(w) for w in walk], 1e-3)
assert int(64 * math.log10(256)) == 154; ok((6 - 4)**2 + (1 - 0)**2, 5)
# ---------- page 6
assert int(192 * math.log10(256)) == 462
soft = lambda e, b=1: np.exp(-b * np.array(e, float)) / np.exp(-b * np.array(e, float)).sum()
E1 = [9, 0, 1, 0, 9]
ok(np.exp(-np.array(E1, float)).sum(), 2.368, 5e-4); ok(soft(E1)[1:4], [.422, .155, .422], 6e-4); ok(soft(E1, 5)[1:4], [.498, .003, .498], 6e-4); ok(soft(E1, .1), [.11, .27, .24, .27, .11])
ok([[min((a + 1)**2, (a - 1)**2) for a in (-1, 0, 1, 2)]], [[0, 1, 0, 1]])
F = lambda e, b: -np.log(np.exp(-b * np.array(e, float)).sum()) / b
ok([F([1, 2], 1), F([1, 2], 3), F([1, 1], 1), F([1, 1], 3), F([1, 1], 10)], [.687, .984, .307, .769, .931], 6e-4); ok(F([1, 2], 10), .99999, 1e-5)
for b in (1, 3, 10): assert 1 - math.log(2) / b - 1e-12 <= F([1, 2], b) <= 1
P = soft([1, 2, 3]); g = np.array([1, 0, 0]) - P; e2 = np.array([1, 2, 3.]) - .5 * g
ok(P, [.665, .245, .090], 6e-4); ok(g, [.335, -.245, -.090], 6e-4); ok(e2, [.833, 2.122, 3.045], 6e-4); ok(soft(e2), [.722, .199, .079], 6e-4); ok([-math.log(P[0]), -math.log(soft(e2)[0])], [.408, .326], 6e-4)
# the formula of the slope against a numerical slope
L = lambda e: e[0] + math.log(np.exp(-np.array(e)).sum())
ok([(L(np.array([1, 2, 3.]) + 1e-6 * np.eye(3)[k]) - L(np.array([1, 2, 3.]))) / 1e-6 for k in range(3)], g, 1e-5)
ok([math.log(1 + math.exp(-d)) for d in (1, 5)], [.313, .0067], 5e-4); ok(math.log(1 + math.exp(-10)), .00005, 6e-6)
z = np.linspace(0, 2 * np.pi, 100001); ring = lambda a, b: ((a - 2 * np.cos(z))**2 + (b - np.sin(z))**2).min()
ok([ring(3, 0), ring(2, 0), ring(0, 0)], [1, 0, 1], 1e-6)
ok(.69315 / 10, 1 - F([1, 1], 10)); ok((2 - 1)**2, 1); ok((4 - 1)**2, 9); ok(F([1, 2], 10), .999995, 1e-6)
v = 2.01                                                         # at x = 4 the step 0.1 is too large (limit 1 / 16), and 0.05 is fine
for _ in range(4): v -= .1 * 4 * v * (v * v - 4)
assert abs(v - 2) > .2
v = 2.01
for _ in range(40): v -= .05 * 4 * v * (v * v - 4)
ok(v, 2, 1e-3)
# ---------- page 7
d = res('g2_energy'); ep = {r['epoch']: k for k, r in enumerate(d['energy'][0])}
m = lambda kind, e, q: st.mean(r[ep[e]][q] for r in d[kind])
for e, row in {0: (4.58, 4.51, .865), 5: (.069, .329, .045), 300: (.025, .141, .033), 700: (.024, .077, .084), 1500: (.014, .024, .258)}.items():
    ok([m('energy', e, q) for q in ('data', 'everywhere', 'error')], row, 6e-3 if e == 0 else 6e-4)
e5 = [r[ep[1500]]['error'] for r in d['energy']]; ok([min(e5), max(e5)], [.09, .40])
assert all(round(r[-1]['error'], 3) == .002 for r in d['square']) and len(d['energy']) == 5; ok(.2**2 + (1 - .4)**2, .40)
cloud = {'square': [[1, 1], [1, -1], [-1, 1], [-1, -1]], 'line': [[1, 1], [1, 1], [-1, -1], [-1, -1]]}
cloud = {k: np.array(v, float) for k, v in cloud.items()}; cloud['speck'] = .001 * cloud['square']; cloud['slim'] = cloud['square'] * [1.5, .5]
def rank(v): p = np.array(v, float) / np.sum(v); p = p[p > 1e-12]; return math.exp(-(p * np.log(p)).sum())
sv = {k: np.linalg.svd(c, compute_uv=False) for k, c in cloud.items()}
ok([cloud['square'].std(0, ddof=1)[0], cloud['line'].std(0, ddof=1)[0]], 1.1547, 1e-3); ok(cloud['speck'].std(0, ddof=1)[0], .00115, 1e-5)
ok(sv['square'], [2, 2]); ok(sv['line'], [2.83, 0]); ok(sv['speck'], [.002, .002], 1e-6); ok(sv['slim'], [3, 1])
ok([rank(sv[k]) for k in ('square', 'line', 'speck', 'slim')], [2, 1, 2, 1.75]); ok((9 + 1)**2 / 82, 1.22); ok(rank([100, 1]), 1.06); ok(rank(np.sqrt([1.01, 2])), 1.97); ok([100 / 101, 1 / 101], [.990, .010], 6e-4)
T = res('g2_toy'); a = lambda arm, q, k=-1: st.mean(r[k][q] for r in T[arm]); assert all(len(v) == 5 for v in T.values())
table = {('agree', 0): (.36, .16, 7.41, 7.17, 1.1, .19), ('agree', -1): (0, .0003, 7.22, 7.94, 1.3, 0), ('no_cov', -1): (.95, 1.14, 1.16, 1.70, 6.0, .58), ('vicreg', -1): (4.02, 1.05, 5.15, 5.19, 4.5, .62),
         ('no_inv', -1): (.12, 1.17, 7.99, 5.38, .2, .35), ('pred_ema', -1): (.59, 3.23, 5.82, 6.26, 3.0, .94)}
for (arm, k), row in table.items():
    for q, t in zip(('loss', 'std', 'rank', 'lidar', 'alpha', 'r2'), row): ok(a(arm, q, k), t, .051 if q == 'alpha' else 5.1e-3)
assert a('agree', 'loss') < 1e-5 and a('agree', 'std') < .0004
best = lambda q, f: f(((a(x, q, k), x, k) for x, k in table))[1:]
assert best('loss', min) == ('agree', -1) and best('lidar', max) == ('agree', -1) and best('rank', max) == ('no_inv', -1)
assert [x[1:] for x in sorted((abs(a(x, 'alpha', k) - 1), x, k) for x, k in table)][:2] == [('agree', 0), ('agree', -1)]
st4 = [r['step'] for r in T['pred_ema'][0]].index(400); ok([a('pred_ema', 'loss', st4), a('pred_ema', 'r2', st4)], [.14, .93])
# the outside review: the probe does not depend on the size; what hides in small directions; dust; the top ratio of LiDAR
for arm, k, v in (('untrained', 0, 4.87), ('agree', -1, 4.67), ('no_cov', -1, 1.0), ('vicreg', -1, 4.54), ('no_inv', -1, 7.90), ('pred_ema', -1, 3.01)): ok(a('agree' if k == 0 else arm, 'part', k), v)
assert all(1 / r[-1]['part'] > .999 for r in T['no_cov']); ok(a('no_cov', 'r2_first'), .25); ok(a('no_inv', 'dust'), .81); ok([a('agree', 'lidar_top'), a('vicreg', 'lidar_top')], [.4, 770], .5); ok(a('agree', 'lidar_top'), .4, .05)
speck2, line3 = [[r[-1] for r in T['weak_var'] if (r[-1]['std'] < .01) == w] for w in (True, False)]; assert (len(speck2), len(line3)) == (2, 3)
ok([st.mean(r[q] for r in speck2) for q in ('std', 'rank', 'r2')], [.0003, 7.48, -.02]); ok([st.mean(r[q] for r in line3) for q in ('std', 'rank', 'r2')], [.30, 1.04, .24]); ok([min(r['r2'] for r in line3), max(r['r2'] for r in line3)], [.19, .29])
g = np.linspace(-1, 1, 201); oracle = np.mean([np.abs(g - x * x).min() for x in np.linspace(-1, 1, 101)]); ok(oracle, .002, 1e-4)
# ---------- page 8
ok([-math.log(math.e / (math.e + 2)), math.log(3), math.log(8191)], [.551, 1.099, 9.01], 1.1e-3)
def nce(t): s = np.exp(np.array([1, .8, 0]) / t); return s / s.sum()
ok(nce(1), [.457, .374, .168], 6e-4); ok(nce(.1), [.881, .119, .00004], 6e-4); ok([nce(1)[1] / nce(1)[1:].sum(), nce(.1)[1] / nce(.1)[1:].sum()], [.69, .9997], 6e-3)
c0, h = np.array([1, .8, 0]), 1e-6; f = lambda c: -math.log(np.exp(c[0] / .1) / np.exp(c / .1).sum())      # the slopes at temperature 0.1
ok([(f(c0 + h * np.eye(3)[k]) - f(c0)) / h for k in range(3)], [-(1 - nce(.1)[0]) / .1, nce(.1)[1] / .1, nce(.1)[2] / .1], 1e-3)
k2 = [r['step'] for r in T['infonce'][0]].index(200); ok([a('infonce', 'r2', k2), a('infonce', 'r2'), a('infonce', 'loss', k2), a('infonce', 'loss')], [.97, .48, 3.42, 2.78])
S = np.exp(np.array([[2, 0], [1, 0.]])); ok(S / S.sum(1, keepdims=True), [[.88, .12], [.73, .27]]); Q = S.copy(); ok(S, [[7.39, 1], [2.72, 1]])
for k in range(3): Q = Q / Q.sum(0); Q = Q / Q.sum(1, keepdims=True)
r = math.sqrt(math.e); ok(r, 1.649, 1e-3); ok(Q[0, 0], .6224, 1e-4); ok(r / (1 + r), .622, 6e-4); assert round(Q[0, 0], 4) in (.6224, .6225) and abs(Q[0, 0] - r / (1 + r)) < 2e-4
sm = lambda v: np.exp(v) / np.exp(v).sum(); ok([sm(np.array([-1, 0.]))[0], sm(np.array([1, 0.]))[0]], [.27, .73]); ok([math.log(65536), math.log(4096)], [11.1, 8.3], .03)
D = res('g2_dino'); q = lambda w, k: st.mean(r[k] for r in D[w]); ok([q('both', 'entropy'), q('both', 'mean_entropy'), q('sharpening only', 'entropy'), q('sharpening only', 'mean_entropy'), q('centering only', 'entropy')], [.03, .84, .005, .13, 1])
assert sum(r['used'] == 1 for r in D['sharpening only']) == 2
assert {r['used'] for r in D['both']} == {12, 13, 14} and {r['used'] for r in D['sharpening only']} == {1, 3, 4}
# ---------- page 9
ball = torch.tensor([[1, .6], [1, -.2], [-1, .2], [-1, -.6]]); moved = ball + torch.tensor([.3, 0])
ok(vicreg(ball, moved, 1, 0, 0).item(), .09, 1e-6); ok(vicreg(ball, moved, 0, 1, 0).item() / 2, .242, 6e-4); ok(vicreg(ball, moved, 0, 0, 1).item() / 2, .071, 6e-4)
ok([vicreg(ball, moved, 25, 25, 1).item(), vicreg(ball, moved, 0, 25, 0).item(), vicreg(ball, moved, 0, 0, 1).item()], [14.48, 12.09, .14])
for k, row in dict(square=(0, 0), line=(0, 1.78), speck=(.99, 0)).items(): b = torch.tensor(cloud[k]); ok([vicreg(b, b, 0, 1, 0).item() / 2, vicreg(b, b, 0, 0, 1).item() / 2], row)
for arm, row in dict(vicreg=(1.05, 5.15, .62, .51, .71), no_cov=(1.14, 1.16, .58, .53, .62), no_var=(.0003, 7.22, 0, -.02, .02), no_inv=(1.17, 7.99, .35, .30, .38)).items():
    r2 = [r[-1]['r2'] for r in T[arm]]; ok([a(arm, 'std'), a(arm, 'rank'), st.mean(r2), min(r2), max(r2)], row, 5.1e-3)
r2 = [r[0]['r2'] for r in T['agree']]; ok([min(r2), max(r2)], [.17, .21])
rest = lambda lam, mu, rho: min(((2 * lam * rho * s * s + 2 * mu * (1 - s)), s) for s in np.linspace(0, 1, 100001))[1]
ok([rest(1, 1, .5), rest(1, 1, .8), rest(10, 1, .8)], [1, .625, .0625], 1e-4)
def barlow(Z): u = Z / np.sqrt((Z**2).sum(0)); C = u.T @ u; return C[0, 1], ((1 - np.diag(C))**2).sum() + .005 * 2 * C[0, 1]**2
ok(barlow(cloud['line']), [1, .01], 1e-9); ok(barlow(cloud['speck']), [0, 0], 1e-9); ok(barlow(ball.numpy().astype(float)), [.447, .002], 6e-4); ok(8192 * 8191 * .005, 335503, .5)
par = np.array([[-1, 1], [0, -2], [1, 1.]]); ok([*par.std(0, ddof=1), (par[:, 0] * par[:, 1]).sum() / 2], [1, 1.73, 0]); ok(3 * par[:, 0]**2 - 2, par[:, 1])
# ---------- page 10
ok([math.log(.5) / math.log(m) for m in (.9, .99, .996, .999, .9999)], [6.6, 69, 173, 693, 6931], .5)
for eta, f, e in ((0, (0, .8), (.8, .8)), (.05, (.054, .746), (.746, 0)), (.1, (.117, .683), (.683, 0)), (.19, (.311, .489), (.489, 0)), (.21, None, (0, 0))):
    if f: ok(fixed(eta), f, 6e-4)
    else: assert fixed(eta) is None
    ok([solve(p, eta=eta, time=4000 if eta == 0 else 400)[0] for p in (.5, .03)], e, 6e-4)
ok([.25 * .375, 2 * .5 * .25 * .375], [.094, .094], 6e-4); ok(1.25 - 1 / 1.25, .45)
O = res('g2_teacher'); ok(O['off']['both parts'], [.25, .46, .62, .64, .64]); ok(O['off']['no predictor'], [.25, .09, .02, .002, .00001], 2.1e-3); ok(O['off']['no stop-gradient'], [.25, .03, .001, .00001, 0], 1e-3)
ok([.25 * math.exp(-.5 * t) for t in (2, 5, 10, 20)], O['off']['no predictor'][1:], 1e-5)
for arm, s, r in (('agree', .0003, 0), ('sg_only', .0003, 0), ('pred_only', .0007, 0), ('pred_sg', 5.8, .73), ('pred_ema', 3.2, .94), ('ema_only', .027, .84)): ok(a(arm, 'std'), s, .05 if s > 1 else 6e-4); ok(a(arm, 'r2'), r)
ok([solve(.03, eta=.1)[0], solve(.03, s=.25, eta=.1)[0]], [0, .683], 6e-4); ok(solve(.5, eta=.2, time=4000)[0], .4, 1e-3)
slow = (-(1.25 + .05) + math.sqrt((1.25 + .05)**2 - 4 * .05 * .25)) / 2; ok([math.log(2) / (-2 * slow), math.log(2) / .5], [36, 1.4], .3)
w, tw = .5, .5                                                   # the two equations of the slow copy alone, in small steps, against the solver
for _ in range(20000): w, tw = w + .001 * (tw - 1.25 * w), tw + .001 * .05 * (w - tw)
ok(w * w, O['off']['slow copy, no predictor'][-1], 1e-3)
ok(st.mean(r[1]['std'] for r in O['slow']['0.99']) / st.mean(r[0]['std'] for r in O['slow']['0.99']), .21)
r2 = [r[-1]['r2'] for r in O['slow']['0.999']]; ok([min(r2), max(r2)], [.95, .98]); assert len(r2) == 3
# the same training, with and without the stop-gradient, if there is no predictor: same direction, half the size
t1, t2 = torch.randn(5, 3, requires_grad=True), torch.randn(5, 3)
full = torch.autograd.grad((t1 - t2).square().sum(1).mean(), t1)[0]; half = torch.autograd.grad(((t1 - t2).square().sum(1).mean() + (t2 - t1.detach()).square().sum(1).mean()) / 2, t1)[0]
ok(half.numpy(), full.numpy() / 2, 1e-6)
print(f'{n} checks passed')
