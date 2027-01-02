"""Checks each equation and number of Part 12 from scratch. Usage: python test_part12.py"""
import json, math, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part12.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
load = lambda n: json.load(open(os.path.join(H, 'results', f'v4_part12_{n}.json')))
M = [0, .5, 1, 1.5, 2, 3, 4, 6]; assert M == sorted({0, .5} | {m * 2.0 ** e for e in (0, 1, 2) for m in (1, 1.5)}); near = lambda v: math.copysign(min(M, key=lambda m: abs(m - abs(v))), v)
for w, d, m, b in ((.9, 3.6, 4, 1.0), (-.31, -1.24, -1, -.25), (.12, .48, .5, .125), (.05, .2, 0, 0)):
    assert abs(w * 4 - d) < 1e-12 and near(w * 4) == m and m / 4 == b; says('| ' + ' | '.join(f'{v:g}'.replace('-', '−') if v != 1.0 else '1.0' for v in (w, d, m, b)) + ' |')
assert .9 / 6 > 1 / 8 and .9 / 6 <= 1 / 4
# the limit between FP4 and FP8, from the formats
from v4_part12_fp4 import FP8, fits
assert max(FP8) == 448 and min(v for v in FP8 if v) == 2 ** -9 and 6 * 2 ** 6 == 384 and 768 > 448 and .5 * 2 ** -8 == 2 ** -9 and fits(14) and not fits(15) and 2 ** 14 == 16384; says('= 384$$', '= 16{,}384$$', 'this FP8 is 448', '0.9 / 6 = 0.15')
f = load('fp4'); assert f['blocks'] == 19152 and 2 ** f['worst'] == 64 and f['exact'] and f['ok'] == 1 and f'{f["err"]:.0%}' == '12%'; says('19,152 blocks', 'more than 64 times', 'error of 12%')
share = lambda a, b: a / (a + b); assert f'{share(.5 * .9, .5 * .5):.0%}' == '64%' and abs(share(.4, .1) - .8) < 1e-12; says(r'\approx 64\%', r'= 80\%$$')
# the law of the lengths: start again until an answer survives, and compare with p(L) exp(-hL)
rng = np.random.default_rng(1); L = np.array([500, 2000, 5000]); p = np.array([.3, .4, .3]); h = 1 / 2000; out = []
while len(out) < 100_000: x = rng.choice(3, 100_000, p=p); out += x[rng.exponential(1 / h, len(x)) >= L[x]].tolist()
want = p * np.exp(-h * L); assert np.abs(np.bincount(out) / len(out) - want / want.sum()).max() < .01
d = load('plug'); t, n, e = d['no stops'], d['start again, new answer'], d['start again, same dice']
assert (round(t[0]), round(n[0]), round(e[2])) == (1365, 941, 3465) and (f'{t[1]:.1%}', f'{n[1]:.1%}', f'{e[2] / t[2]:.1f}') == ('8.4%', '1.9%', '2.5') and e[0] == t[0]
says('from 1,365 to 941', 'from 8.4% to 1.9%', '3,465 tokens per answer on average', '2.5 times the average', '2.5 times the work on average')
T, W = d['hist']['true'], d['hist']['new']; assert len(T) == 16 and abs(sum(T) - 1) < 1e-9 and abs(sum(W) - 1) < 1e-9                  # no answer is left out of the chart
assert abs(sum(T[6:]) - t[1]) < 1e-9 and abs(sum(W[6:]) - n[1]) < 1e-9                                         # the chart and the table come from the same run
x = np.clip(np.exp(np.random.default_rng(2).normal(np.log(1000), .8, 2_000_000)), 1, 8000); g = np.exp(-x / 2000); assert abs((x * g).sum() / g.sum() - n[0]) < 6 and abs((2000 * (1 / g - 1)).mean() - e[2]) < 60     # the formulas, with other dice
fig = json.load(open(os.path.join(H, 'results', 'figs_part12.json')))['lengths']; assert min(W) > 0 and f'{100 * W[-1]:.3f}' == '0.015' and 'fresh answer: 0.015' in fig and ': 0.0<' not in fig     # a small share is not shown as zero
g = np.random.default_rng(3); q = g.random(200_000) * 2000; assert abs((q > 1000).mean() - .5) < .01 and abs((g.exponential(2000, 200_000) > 1000).mean() - math.exp(-.5)) < .01; says('exponential distribution')     # stops like a clock would give another chance
assert 'mean tokens computed per answer' in open(os.path.join(H, 'results', 'v4_part12_plug_stdout.txt')).read()
print('part 12: all equations and numbers hold')
