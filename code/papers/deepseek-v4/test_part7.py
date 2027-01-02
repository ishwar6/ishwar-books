"""Checks each equation and number of Part 7 from scratch. Usage: python test_part7.py"""
import json, math, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part7.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
load = lambda n: json.load(open(os.path.join(H, 'results', f'v4_part7_{n}.json')))
F, C = (3.4445, -4.7750, 2.0315), (2, -1.5, .5); f = lambda x, a, b, c: a * x + b * x ** 3 + c * x ** 5
# lines 4 to 6 of Algorithm 1
m = .95 * 2 + 1; assert abs(m - 2.9) < 1e-12 and abs(.95 * m + 1 - 3.755) < 1e-12; says('= 2.9$$', '= 3.755$$')
assert abs(math.sqrt(2 / 4) - .707) < 1e-3
rng = np.random.default_rng(0)
for n, k in ((2, 2), (30, 70), (64, 16)):
    U, _, V = np.linalg.svd(rng.normal(size=(n, k)), full_matrices=False); O = U @ V; assert abs(np.sqrt((O ** 2).mean()) - 1 / math.sqrt(max(n, k))) < 1e-9 and abs(np.sqrt(((O * math.sqrt(max(n, k)) * .18) ** 2).mean()) - .18) < 1e-9
# equation 28 on a whole matrix changes only the singular values, as the page says
M = rng.normal(size=(6, 9)); M /= np.linalg.norm(M); U, S, V = np.linalg.svd(M, full_matrices=False); G = M @ M.T
for c in (F, C): assert np.allclose(c[0] * M + c[1] * G @ M + c[2] * G @ G @ M, (U * f(S, *c)) @ V)
X = M.copy()
for k in range(10): G = X @ X.T; c = F if k < 8 else C; X = c[0] * X + c[1] * G @ X + c[2] * G @ G @ X
assert np.abs(X - U @ V).max() < .01
# by hand
a = f(.1, *F); assert f'{a:.4f}' == '0.3397' and f'{f(a, *F):.3f}' == '0.992' and round(3.4445 ** 8, -2) == 19800; says('= 0.3397$$', '$$0.992$$', 'almost 20,000')
assert abs(f(1, *F) - .701) < 1e-9 and f(1, *C) == 1 and 2 - 4.5 + 2.5 == 0; says('= 0.701$$')
x = f(.7, *C); assert (f'{x:.3f}', f'{f(x, *C):.3f}', f'{f(.9, *C):.4f}') == ('0.970', '1.000', '1.0017'); says('0.970, and then 1.000', '= 1.0017$$')
v = np.linspace(.7, 1.2024, 2000); assert .68 < f(v, *F).min() and f(np.linspace(0, 1.2, 2000), *F).max() < 1.21
# AdamW: without the correction for the start at 0, the first step would be 0.447 and not 1
assert f'{.1 / math.sqrt(.05):.3f}' == '0.447' and abs((.1 / .1) / math.sqrt(.05 / .05) - 1) < 1e-12; says('first corrects them for that')
# the short SVD: the shapes on the page, for the matrix that we measured
n, k = 896 // 32, 4864 // 32; U, S, Vt = np.linalg.svd(rng.normal(size=(n, k)), full_matrices=False); assert U.shape == (n, n) and Vt.T.shape == (k, n) and len(S) == min(n, k); says(r'$$V$$ is $$m \times r$$')
# a circle of radius 1: the longest and the shortest distance from the centre are the singular values
a = np.linspace(0, 2 * np.pi, 3601); d = np.linalg.norm(np.diag([3, .5]) @ np.array([np.cos(a), np.sin(a)]), axis=0); assert abs(d.max() - 3) < 1e-9 and abs(d.min() - .5) < 1e-9
# the runs
d = load('schulz'); g = lambda k: d[k]
assert [f'{v:.4f}' for v in g('at the start')[:3]] == ['0.0022', '0.0107', '0.5640'] and g('after the 2 calm steps')[3] == 1 and f"{g('after the 8 fast steps')[3]:.0%}" == '2%' and f"{g('10 fast steps, no calm ones')[3]:.1%}" == '0.8%'
says('0.0107', '0.564', '2%', '0.8%'); b = g('8 + 2, in 16-bit numbers'); assert b[3] == 1 and max(1 - b[0], b[2] - 1) < .0035; says('about 0.31%', 'between about 0.682 and 1.134'); assert f'{max(1 - b[0], b[2] - 1):.2%}' == '0.31%' and [f'{v:.3f}' for v in (g('after the 8 fast steps')[0], g('after the 8 fast steps')[2])] == ['0.682', '1.134']
# the control: ten calm steps are enough on this gradient, but not for a much quieter direction; and no plan is exact
def run(x, *plan):
    for c in plan: x = f(x, *c)
    return x
S = np.array(d['start']); ok = lambda v: (abs(v - 1) < .01).mean(); assert ok(run(S, *[C] * 10)) == 1 == g('10 calm steps, no fast ones')[3] and f'{1 - ok(run(S, *[C] * 9)):.0%}' == '6%'; says('ten calm steps also bring every value', 'nine would leave 6%')
H2 = [F] * 8 + [C] * 2; assert (f'{run(.001, *[C] * 10):.2f}', f'{run(.001, *H2):.2f}', f'{run(1e-6, *H2):.2f}', run(0, *H2)) == ('0.81', '1.00', '0.08', 0) and abs(run(1e-4, *H2) - 1) < .01; assert (f'{run(1e-4, *H2):.3f}', f'{run(1e-4, *[F] * 8):.2f}') == ('1.002', '1.20'); says('ends at about 1.002', 'only 0.81', 'reach 1.00', 'reaches only 0.08', 'exact 0 stays 0')
assert abs(.18 * math.sqrt((np.array(d['end']) ** 2).mean()) - .18) < 1e-4 and f'{.00027 * .18:.5f}' == '0.00005'; says(r'\approx 0.00005$$')
# BF16: 8 bits of fraction with the hidden one, so the step between 0.25 and 0.5 is 1/512
lo = math.floor(.3 * 512) / 512; assert (lo, lo + 1 / 512) == (.298828125, .30078125) and abs((.3 - lo) * 512 - .6) < 1e-9; says('0.298828125 and 0.30078125', 'chance of 60%')
r = load('train')['best']; e = {k: [c[-1] for c in r[k]['runs']] for k in r}; A, B = (sum(e[k]) / 3 for k in ('AdamW', 'Muon'))
assert (f'{A:.3f}', f'{B:.3f}') == ('1.722', '1.549') and max(e['Muon']) < min(e['AdamW']) and r['Muon']['lr'] == .006; says('1.722', '1.549')
import inspect, v4_part7_train as tr; src = inspect.getsource(tr.train); assert "3e-3 if how == 'Muon' else lr" in src; says('fixed peak rate of 0.003', 'four peak rates', 'We chose them on the same piece of text')
rate = lambda t: 3e-3 * min(1, (t + 1) / 50) * (1 if t < 300 else max(.1, 2 * (1 - t / 600))); assert [round(rate(t), 9) for t in (0, 49, 299, 599)] == [6e-5, 3e-3, 3e-3, 3e-4] and 'max(.1, 2 * (1 - t / STEPS))' in src   # only the peak is fixed
import torch; from v4_part7_schulz import schulz; Z = torch.zeros(3, 5); assert torch.equal(schulz(Z), Z); says('our code returns 0')   # the old script gave nan
T = torch.randn(3, 5); assert torch.equal(T / T.norm(), T / T.norm().clamp_min(1e-30))   # and nothing else changed
n = sum(p.numel() for p in tr.LM().parameters()); assert 1.8e6 < n < 2e6; says('under two million weights')
mu = [sum(c) / 3 for c in zip(*r['Muon']['runs'])]; assert mu[3] < A < mu[2]; says('At 400 steps, Muon was already below')
assert f'{S.min():.4f}' == '0.0022' and f'{run(S, *[C] * 9).min():.2f}' == '0.85' and S.min() * 2 ** 9 > 1; says('starts at 0.0022', 'lift it only to 0.85'); assert 'at most doubles' not in s     # doubling alone would be enough: the steps slow down
print('part 7: all equations and numbers hold')
