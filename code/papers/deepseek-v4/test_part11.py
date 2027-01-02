"""Checks each equation and number of Part 11 from scratch. Usage: python test_part11.py"""
import json, math, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part11.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
def never(*w):
    for x in w: assert x not in s, f'an old mistake is back: {x}'
kl = lambda p, q: sum(a * math.log(a / b) for a, b in zip(p, q))
p, q = (.5, .3, .2), (.7, .2, .1); L = [math.log(a / b) for a, b in zip(p, q)]
assert [f'{v:.3f}' for v in L] == ['-0.336', '0.405', '0.693'] and [f'{a * v:.3f}' for a, v in zip(p, L)] == ['-0.168', '0.122', '0.139'] and f'{kl(p, q):.3f}' == '0.092'
says('| −0.336 | −0.168 |', '| 0.405 | 0.122 |', '| 0.693 | 0.139 |', r'-0.16824 + 0.12164 + 0.13863 = 0.09203$$', 'would give 0.093')
assert [f'{a * v:.5f}' for a, v in zip(p, L)] == ['-0.16824', '0.12164', '0.13863'] and f'{kl(p, q):.5f}' == '0.09203' and f'{-.168 + .122 + .139:.3f}' == '0.093'
assert f'{kl(q, p):.3f}' == '0.085' and sum(b * math.log(a / b) for a, b in zip(p, q)) < 0; says('forward KL, and here it gives 0.085')      # both places must be swapped
assert abs(.6 * .1 + .4 * .2 - .14) < 1e-12; says(r'0.6 \times 0.10 + 0.4 \times 0.20 = 0.14')
assert [f'{a * (v - kl(p, q)):.3f}' for a, v in zip(p, L)] == ['-0.214', '0.094', '0.120']; says('(-0.336 - 0.092) = -0.214$$', '"dog" it is 0.094 and for "bird" 0.120'); assert kl(p, p) == 0
a, b = .5 * math.log(2), .5 * math.log(.5 / .75); assert (f'{a:.3f}', f'{b:.3f}', f'{a + b:.3f}') == ('0.347', '-0.203', '0.144'); says('0.347 - 0.203 = 0.144$$')
rng = np.random.default_rng(0)
for _ in range(200): x, y = rng.dirichlet(np.ones(9)), rng.dirichlet(np.ones(9)); assert kl(x, y) >= 0
# the slope of the KL for each word score, against a numerical one; and the one-word estimate is right on average
soft = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum(); z = rng.normal(size=9); y = rng.dirichlet(np.ones(9)); x = soft(z); g = np.log(x / y); full = x * (g - kl(x, y)); I = np.eye(9)
num = [(kl(soft(z + 1e-5 * e), y) - kl(soft(z - 1e-5 * e), y)) / 2e-5 for e in I]; assert np.allclose(full, num, atol=1e-7) and np.allclose(sum(x[v] * g[v] * (I[v] - x) for v in range(9)), full)
d = json.load(open(os.path.join(H, 'results', 'v4_part11_kl.json')))
assert [f'{d[k]:.3f}' for k in ('kl', 'one', 'spread', 'slope', 'err')] == ['0.319', '0.318', '0.627', '0.183', '0.615'] and 3 < d['err'] / d['slope'] < 3.5 and 1.9 < d['spread'] / d['kl'] < 2.1
says('0.319 and 0.318', 'is 0.627 on average', 'average length of 0.183', 'Its average over all places is 0.615', '45% of the tries', '45% of the estimates', '726 places')
assert d['n'] == 726 and f"{d['neg']:.0%}" == '45%' and f"{d['err'] / d['slope']:.2f}" == '3.36'; assert round(129280 / 7168) == 18; says(r'\approx 18$$'); assert 4 * 7168 == 28672 and f'{129280 / 28672:.1f}' == '4.5'; says(r'28{,}672 \approx 4.5$$')
# the guess of the gradient from the one word "bird", and its average over all words
guess = lambda y: [L[y] * ((v == y) - p[v]) for v in range(3)]; assert [f'{v:.3f}' for v in guess(2)] == ['-0.347', '-0.208', '0.555']; says('(0 - 0.5) = -0.347$$', '"dog" it is −0.208', '(1 - 0.2) = 0.555$$', '−0.214, 0.094 and 0.120')
assert np.allclose(sum(p[y] * np.array(guess(y)) for y in range(3)), [a * (v - kl(p, q)) for a, v in zip(p, L)])
assert kl((1 - 1e-12, 1e-12), (.01, .99)) > 4.6; says('the gap can still be large')                # a word left out adds nothing itself, but the gap is large
for f in ('part11.md', 'results/figs_part11.json', 'results/v4_part11_kl_stdout.txt'): assert 'typical error' not in open(os.path.join(H, f)).read(), f
never('It is mild with words', 'off by 0.627', 'mostly noise', 'knows what its teachers know', 'at one place, measured', 'Nothing is lost')
print('part 11: all equations and numbers hold')
