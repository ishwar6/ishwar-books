"""Every worked number of group 9 (pages 37 to 40), calculated again and compared with the text."""
import json, math, os, re, subprocess
import numpy as np
from common import RESULTS
HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda n: json.load(open(os.path.join(RESULTS, n + '.json')))
near = lambda a, b, t=.0051: np.allclose(a, b, atol=t)
text = lambda slug: open(os.path.join(HERE, 'pages', slug + '.md')).read()
def says(slug, *parts):
    page = text(slug)
    for p in parts: assert p in page, (slug, p)
L, A = J('g9_learning'), J('g9_acting')

# ---- 37: again from the table of the page
g, s = np.array([[1, 1], [1, 0], [-1, 0], [-1, -1.]]), np.array([[1, .5], [1, -.5], [-1, .5], [-1, -.5]])
E = ((g[:, None] - s[None]) ** 2).sum(-1); P = np.exp(-E); P /= P.sum(1, keepdims=True); own = -np.log(np.diag(P))
assert near(E[0], [.25, 2.25, 4.25, 6.25], 1e-9) and near(E[1], [.25, .25, 4.25, 4.25], 1e-9) and near(P[0], [.865, .117, .016, .002], .0006) and near(P[1, 1], .491, .0005)
assert near(own[:2], [.145, .711], .0005) and near(own.mean(), .428, .0005) and near(.25 - own[0], .105, .0005) and near(1 - P[0, 0], .135, .0005)
e = np.exp(-np.array([1, 0, 5, 4.])); assert near(e[1] / e.sum(), .718, .0005) and near(-math.log(e[1] / e.sum()), .331, .0005)
inv = np.diag(E).mean(); C = [np.cov(x.T) for x in (g, s)]; sd = [np.sqrt(np.diag(c) + 1e-4) for c in C]; var = [np.maximum(0, 1 - x).mean() for x in sd]; cov = [c[0, 1] ** 2 for c in C]
assert near(sd[0], [1.155, .816], .0006) and near(sd[1][1], .577, .0005) and near(var, [.092, .211], .0005) and near(cov, [.444, 0], .0005)
assert near(25 * inv + 25 * sum(var) + sum(cov), 14.27) and near(25 * sum(var), 7.58) and near(50 * (1 - .01), 49.5, 1e-9)
c = (g.T @ s) / np.outer(np.linalg.norm(g, axis=0), np.linalg.norm(s, axis=0)); assert near(c, [[1, 0], [.707, .707]], .0005) and near(((1 - np.diag(c)) ** 2).sum() + .005 * (c[0, 1] ** 2 + c[1, 0] ** 2), .088, .0005)
assert near(.996 / .004, 249, 1e-9) and near(L['ema']['lag'], 249, .01) and near(.99 / .01, 99, 1e-9)
a, b = (g ** 2).mean(0), (g * s).mean(0); assert near(a, [1, .5], 1e-9) and near(b, [1, .25], 1e-9) and near(b ** 2 / 4 / a, [.25, .031], .0005) and near(.1 ** 2 / .4, .025, 1e-9)
rest = lambda a, b, n: [(b - math.sqrt(b * b - 4 * a * n)) / 2 / a, (b + math.sqrt(b * b - 4 * a * n)) / 2 / a]
assert near(rest(.5, .25, .02), [.1, .4], 1e-9) and near(rest(1, 1, .1)[1], .887, .0005) and L['linear']['number 2']['ends']['0.1'][0] < 1e-9 and near(L['linear']['number 1']['ends']['0.1'], .887, .0005)
mu = np.linalg.eigvalsh(g.T @ g); assert near(mu, [.76, 5.24]) and near(mu / (mu + 1), [.43, .84]) and near((1 / mu).sum(), 1.5, 1e-9) and near((1 / (mu / 4)).sum(), 6, 1e-9) and near(4 / ((mu / 4).sum()), 2.67) and near(2 / 3, .67)
bell = lambda t: math.exp(-t * t / 2)
rows = [(t, math.cos(t), bell(t), (math.cos(t) - bell(t)) ** 2 * bell(t)) for t in range(4)]
assert near([r[3] for r in rows], [0, .0027, .0412, .0111], .00006) and near(rows[1][3] + rows[2][3] + rows[3][3] / 2, .0494, .0001) and near(8 * .0494, .40)
t = np.linspace(-12, 12, 200001); w = np.exp(-t * t / 2); dt = t[1] - t[0]
area = lambda f: float((f * dt).sum())
assert near(area((1 - w) ** 2 * w), .409, .0005) and near(math.sqrt(2 * math.pi) * (1 - 2 / math.sqrt(2) + 1 / math.sqrt(3)), .409, .0005) and near(area((1 - w) * w * t * t), 1.62, .0005)
assert near(L['ep']['all'], [.38, .26]) and near(L['ep']['fair'], 1.06) and near(L['ep']['hand'], [.40, .16]) and near(L['ep']['collapsed_hand'], 1.6)
assert near(.95 * .03125 + .05 * np.mean(L['ep']['all']), .046, .0005) and near(L['lejepa']['collapsed'], .080, .0005) and near(L['lejepa']['collapsed256'], 5.15) and .18 < L['ep']['fair4_above'] < .22 and near(L['ep']['collapsed'] / 4, .402, .0005) and near(math.log(7), 1.946, .0005)
n = (s - s.mean(1, keepdims=True)) / np.abs(s[:, :1] - s[:, 1:]) * 2; r = np.abs(g - n); assert near(n[0], [1, -1], 1e-9) and near(np.where(r < 1, r * r / 2, r - .5).mean(), .5, 1e-9) and 4 * inv == 1
says('jepa-the-maths-of-learning', '**0.25**, **0.43**, **14.27**, **0.088** and **0.046**', '249 steps', '0.409\\,N')

fixed = [min((1 - c) ** 2 + (z - e) ** 2 for z in np.linspace(-3, 3, 601)) for c, e in s]; assert near(fixed, [0, 0, 4, 4], 1e-4)      # a free z on number 2 alone
# the landscape of the scene (TypeScript) against the same numbers
js = "import * as m from '%s/../../src/three/jepa/maths9.ts';const r=['agree','infonce','vicreg','lejepa','many'];console.log(JSON.stringify({loss:r.map(x=>[m.loss(x,1,1),m.loss(x,0,0)]),end:r.map(x=>m.knobs(x,m.STEPS)),plan:['cem','mppi','slope'].map(h=>m.ends(m.round(h,m.ROUNDS).mean))}))" % HERE
scene = json.loads(subprocess.run(['node', '--experimental-strip-types', '--input-type=module', '-e', js], capture_output=True, text=True, check=True).stdout)
assert near(scene['loss'][0], [.25, 0]) and near(scene['loss'][1], [.428, 1.386], .0006) and near(scene['loss'][2], [14.27, 49.5]) and near(scene['loss'][3], [.046, .080], .0006) and near(scene['loss'][4][1], 5.15)
assert [e[1] < .05 for e in scene['end']] == [True, False, False, True, False] and all(abs(x - 2) < .2 for x in scene['plan'])

# ---- 38: the cart
f = np.array([1, 1, .4]); grid = np.linspace(0, 1.5, 1501)
assert near(grid[np.argmin([np.abs(f - c).mean() for c in grid])], 1, .001) and near(grid[np.argmin([((f - c) ** 2).mean() for c in grid])], .8, .001)
assert near([np.abs(f - 1).mean(), np.abs(f - .8).mean(), ((f - 1) ** 2).mean(), ((f - .8) ** 2).mean()], [.2, .267, .12, .08], .0005) and near((3 + .4) / 4, .85, 1e-9)
assert near([A['losses'][k] for k in ('tf', 'roll', 'sum')], [.2, .4, .6], 1e-9) and A['action']['without'] == [1, 1, 1]
assert near([A['grow'][k][5] for k in ('0.9', '1', '1.1')], [.82, 1, 1.22]) and near([A['grow'][k][10] for k in ('0.9', '1', '1.1')], [1.30, 2, 3.19]) and near(A['grow_formula']['1.1'], A['grow']['1.1'][5], 1e-9)
plans = np.array([[1, 1], [2, 1], [.5, 1], [1, 0], [0, 0.]]); En = (.8 * plans.sum(1) - 2) ** 2; al = (.8 * plans[:, 0] - 2) ** 2 + En
assert near(En, [.16, .16, .64, 1.44, 4], 1e-9) and near(al, [1.6, .32, 3.2, 2.88, 8], 1e-9)
v = np.exp(-En / .5); free = -.5 * math.log(v.sum()); v /= v.sum(); m = v @ plans
assert near(v, [.406, .406, .156, .031, .0002], .0006) and near(v[4], .0002, .00002) and near(m, [1.33, .97]) and near(.8 * m.sum(), 1.84) and near((.8 * m.sum() - 2) ** 2, .026, .0005) and near(free, -.290, .0005) and near(v @ En + .5 * (v * np.log(v)).sum(), free, 1e-9)
assert near(A['plans']['cem_mean'], [1.5, 1], 1e-9) and near(A['plans']['cem_sd'], [.5, 0], 1e-9) and near(A['plans']['cem_world'], 2.5, 1e-9)
assert near([e for _, e in A['grad']][:3], [.95, .23, .05]) and near(A['grad'][0][0], [.64, .64], 1e-9) and near(1 - .4 * .64 * 2, .49)
assert near(A['mpc']['0.8, 2'][:5], [2, .75, .28, .11, .04]) and near(A['mpc']['0.4, 1'][:4], [2, -3, 4.5, -6.75], 1e-9) and near(1 - 1 / 1.5, 1 / 3, 1e-9)
assert near([A['lewm'][k] for k in ('ep1', 'ep0', 'loss1', 'loss0')], [.033, 1.206, .043, .121], .0006) and near(A['lewm']['best'], .876, .0005)
d2 = lambda x, r=1: 2 * r * r * (1 - math.cos(x / r))
assert near([d2(5), d2(4), d2(3), d2(1)], [1.43, 3.31, 3.98, .92]) and near(2 * math.sin(.5), .959, .0005) and near(10 * math.sin(.5), 4.79) and near(A['bend']['cov'], [[.5, 0], [0, .5]], 1e-6)
assert near(d2(6), .08) and near(math.sqrt(d2(6)), .28) and all(A['walk'][f'goal 5, look {k}'] == [-1, 1] for k in (1, 2, 3, 4)) and A['walk']['goal 5, look 5'] == [5, 5] == A['walk']['goal 5, look 1, sub-goal 3']
assert all(d2(5 - k - 1, 2) < d2(5 - k, 2) for k in range(-1, 5))          # the wider circle of the exercise
assert 3 ** 6 == 729 and 7 ** 2 + 2 * 27 == 103 and 4 ** 16 == 4294967296 and 25 ** 4 + 4 * 4 ** 4 == 391649
# ---- 39 and 40: every number that they repeat stands on its own page
for slug, parts in {
    'predict-the-meaning': ['66.9%', '40.7%'], 'where-it-came-from': ['January 1992'], 'vicreg': ['25, 25 and 1'], 'collapse': ['RankMe'], 'push-apart-or-balance': [r'\\ln(2N - 1)'],
    'sigreg': ['1.06', '0.41 times its size'], 'lejepa-tested': ['77.1% and 78.5%', '0.05', 'from 26% to 47%', 'guards the projector'], 'i-jepa': ['67.3% against 56.1%', '15% to 20%', 'about a quarter', '0.996'],
    'i-jepa-results': ['79.3%', '0.7 points'], 'train-your-own': ['48.7%', '41.1%'], 'v-jepa': ['52%'], 'v-jepa-2': ['77.3%', '50.7%'], 'intuitive-physics': ['98%', '99.8%', '64.6%'],
    'robots': ['62 hours', '16 seconds', '0 of 50'], 'leworldmodel': ['96% on Push-T', '84% for near goals and 14%'], 'train-a-world-model': ['136 numbers'], 'good-prediction-bad-plan': ['0.37 pixels', '27%', '73%'],
    'hierarchy': ['18.0%', '73.3%', 'a closed loop on a real robot'], 'other-data': ['24 of 49 cells and raised it in 25'], 'why-it-is-good': ['97.2%', 'one damage left aside'], 'the-debate': ['0.952', 'r/(r+e)']}.items():
    says('jepa-' + slug, *[p.replace('\\\\', '\\') for p in parts])
assert near(.2 / .21, .952, .0005)
print('group 9: all numbers agree')
