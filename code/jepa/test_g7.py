"""Every worked example and every number of our own runs on the four pages of group 7."""
import json, math, os, re
from common import RESULTS
HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda n: json.load(open(os.path.join(RESULTS, n + '.json')))
page = lambda s: open(f'{HERE}/pages/jepa-{s}.md').read()
near = lambda a, b, t: abs(a - b) <= t
mean = lambda v: sum(v) / len(v)

# ---- LeWorldModel ----
assert 224 * 224 * 3 == 150528 and (224 // 14) ** 2 == 256 and 300 * 30 * 5 == 45000 and near(.1**2 + .2**2, .05, 1e-9)
T = math.sqrt(2 * math.pi) * (1 - 2 / math.sqrt(2) + 1 / math.sqrt(3)); n = 200000
num = sum(math.exp(-x * x / 2) * (1 - math.exp(-x * x / 2))**2 for x in (-12 + 24 * k / n for k in range(n))) * 24 / n
knots = [3 * k / 16 for k in range(17)]; rule = lambda f: 2 * 3 / 16 * sum(f(t) * (.5 if t in (0, 3) else 1) for t in knots)          # the sum in the released code
c = rule(lambda t: math.exp(-t * t / 2) * (1 - math.exp(-t * t / 2))**2); one = rule(lambda t: math.exp(-t * t / 2) * (1 - math.exp(-t * t)))
assert near(T, .409, .0005) and near(num, T, 1e-4) and near(c, .402, .0005) and near(c * 128, 51.5, .05) and near(.09 * 51.5, 4.6, .05)
assert near(one, 1.05, .005) and near(.09 * one, .1, .01) and near(.09 * (c * 128 - one), 4.5, .05)          # `one`: what a truly Gaussian batch costs on average
assert 42 / 50 == .84 and 47 / 50 == .94 and round(47 / .98) == 48

# ---- the grid ----
g = J('g7_grid'); m = g['main']; u2 = 12 / 63
assert near(math.sqrt(u2), .436, .0005) and near(u2, .1905, .0001) and near(.5 * 7 / 8 / 8 * u2, .0104, .00005) and near(.0104 / 4, .0026, 1e-9)
assert near(m['alone']['loss'], 4e-8, 5e-9) and near(m['sigreg']['loss'], .015, .0005) and m['sigreg']['loss'] / m['alone']['loss'] > 300000
assert round(m['alone']['success'], 1) == 4.8 and m['sigreg']['lowest'] == 100 and round(m['shuffled']['success'], 1) == 5.8
assert round(g['random']['success'], 1) == 11.8 and round(g['true']['success']) == 100
assert round(m['sigreg']['readable'], 2) == .99 and round(m['alone']['readable'], 2) == .03 == round(m['shuffled']['readable'], 2)
t = {r['updates']: r for r in g['time']}; assert round(t[200]['success']) == 68 and round(t[200]['lowest']) == 15 and t[200]['highest'] == 100 and round(t[200]['long'], 3) == .004
assert round(g['double']['success']) == 14 and sum(v > 10 for v in g['double']['each']) == 1 and sum(v == 100 for v in t[200]['each']) == 3 and [round(r['success']) for r in g['start']] == [5, 66, 68, 59]
assert all(83.5 < r['success'] <= 100 for r in g['start_sigreg']) and round(min(r['success'] for r in g['start_sigreg'])) == 84
q = {r['updates']: r for r in g['time_sigreg']}; assert [round(q[k]['success']) for k in (200, 800, 1600)] == [58, 100, 100] and near(m['shuffled']['loss'], 1.6, .05) and round(m['sigreg']['long'], 2) == .95
l = {r['lam']: r for r in g['lam']}; assert round(l[.2]['success']) == 87 and round(l[.5]['success']) == 67
assert near(l[.01]['long'], .90, .005) and near(l[.01]['short'], .89, .005) and near(.0104 * .80, .0083, .00005) and near(l[.01]['loss'], .0084, .00005)
assert g['setting']['walls'] == 32 and g['setting']['experiences'] == 256 and g['setting']['pairs'] == 4032 and 64 * 2 + 4 * 2 == 136

# ---- the horseshoe, the block, the range ----
H = [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0)]; d = [math.hypot(*p) for p in H]
assert len(set(H)) == 6 and d[5] == 1 and near(d[4], 1.41, .005) and near(d[3], 2.24, .005) and near(1 / math.sqrt(5), .45, .005)
r = J('g7_range'); w = {x['H']: x for x in r['rows']}
assert round(w[1]['other']) == 24 and round(w[10]['other']) == 63 and w[25]['other'] == 100 and all(x['walk'] == 100 == x['same'] for x in r['rows']) and r['squares'] == 211

# ---- two rooms: every number in the tables comes from the three seeds ----
o = J('g7_rooms'); S = {n: [o['runs'][f'{n}_{s}'] for s in range(3)] for n in ('alone32', 'sigreg32', 'sigreg4')}; text = page('good-prediction-bad-plan')
row = lambda name: [[float(v) for v in re.findall(r'-?\d+\.?\d*', c)] for c in re.search(r'^\| ' + re.escape(name) + r' \|(.*)\|$', text, re.M)[1].split('|')]
for name, k in (('Prediction alone, 32 numbers', 'alone32'), ('With SIGReg, 32 numbers', 'sigreg32'), ('With SIGReg, 4 numbers', 'sigreg4')):
    c = row(name); R = S[k]
    assert near(c[0][0], mean([x['probe_px'] for x in R]), .0051) and near(c[1][0], mean([x['straight'][0] for x in R]), .51) and near(c[2][0], mean([x['straight'][1] for x in R]), .51), name
for name, k, rank, way in (('32 numbers, straight line', 'sigreg32', 'rank_all', 'straight'), ('32 numbers, along the cloud', 'sigreg32', 'along_rank', 'along'), ('4 numbers, straight line', 'sigreg4', 'rank_all', 'straight'), ('4 numbers, along the cloud', 'sigreg4', 'along_rank', 'along')):
    c = row(name); R = S[k]
    assert near(c[0][0], mean([x[rank] for x in R]), .0051) and near(c[1][0], mean([x[way][0] for x in R]), .51) and near(c[2][0], mean([x[way][1] for x in R]), .51), name
pg = page('train-a-world-model'); R = S['sigreg32']; A = S['alone32']; ten = lambda R: mean([x['ahead']['10']['px'] for x in R])
for v in (f"**{mean([x['loss'] for x in A]):.2g}** | {mean([x['loss'] for x in R]):.2g}", f"{mean([x['spread'] for x in A]):.3f} | {mean([x['spread'] for x in R]):.3f}", f"{ten(A):.1f} px | **{ten(R):.1f} px**"): assert v in pg, v
assert round(100 * S['sigreg4'][2]['missing']) == 49
assert [round(x['along'][1]) for x in S['sigreg4']] == [49, 49, 6] and [round(mean([x['along'][k] for x in A])) for k in (0, 1)] == [19, 3] and f"{ten(S['sigreg4']):.1f} pixels" in text
tr = o['true'].values(); assert round(mean([x['random'][0] for x in tr])) == 11 and round(mean([x['random'][1] for x in tr])) == 2 and round(mean([x['line10'][0] for x in tr])) == 94 and round(mean([x['line10'][1] for x in tr])) == 55

# ---- the count of the plans ----
ends = {(0, 0)}
for _ in range(4): ends = {(x + a, y + b) for x, y in ends for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))}
assert len(ends) == 25 and 4**16 == 4294967296 and 25**4 == 390625 and 4 * 4**4 == 1024 and 25**4 + 1024 == 391649 and round(4**16 / 391649) == 10966
assert 2 * 40 + 2 * 4 + 5 * 4 == 108 and 17 * 17 == 289
assert 23 * 5 * 8 == 920 and 23 * 5 == 115 and 5 * 4 == 20 and 5 * 20 == 100 and near(73.3 / 18, 4.07, .01)
# all 16-step walks end on 289 different places
E = {(0, 0)}
for _ in range(16): E = {(x + a, y + b) for x, y in E for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))}
assert len(E) == 289
print('group 7: all numbers agree')
