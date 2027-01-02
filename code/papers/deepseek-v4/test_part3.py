"""Checks each equation and number of Part 3 from scratch. Usage: python test_part3.py"""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part3.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
assert round(1.05 ** 122) == 385; says(r'\approx 385', 'almost 400 times')
# equation 1, by hand
B, A, C, X = np.array([[.8, .2], [.2, .8]]), np.array([.5, .5]), np.array([1, .5]), np.array([10., 2])
mix, inp = B @ X, A @ X; new = mix + C * (inp / 2)
assert np.allclose(mix, [8.4, 3.6]) and inp == 6 and np.allclose(new, [11.4, 5.1]); says('= 8.4$$', '= 3.6$$', '= 6$$', '= 11.4$$', '= 5.1$$')
assert mix.sum() == X.sum() == 12 and X @ X == 104 and abs(mix @ mix - 83.52) < 1e-9; says('= 104$$', '= 83.52$$')
# equation 2: no growth, and closed under multiplication, on random allowed matrices
from v4_part3_real import sinkhorn
rng = np.random.default_rng(1); P = np.eye(4)
for _ in range(122):
    M = sinkhorn(rng.standard_normal((4, 4)), 500); x = rng.standard_normal(4); y = M @ x
    assert (y ** 2 <= M @ x ** 2 + 1e-12).all() and y @ y <= x @ x + 1e-9 and np.linalg.norm(M, 2) <= 1 + 1e-9
    P = M @ P
assert np.allclose(P.sum(0), 1) and np.allclose(P.sum(1), 1) and (P >= 0).all()
# right columns alone are not enough: 40% of the small jug goes into the large one
Q = np.array([[1, .4], [0, .6]]); q = Q @ X; assert np.allclose(q, [10.8, 1.2]) and np.allclose(Q.sum(0), 1) and np.isclose(Q.sum(1)[0], 1.4) and np.isclose(q @ q, 118.08); says('10.8 and 1.2', 'adds up to 1.4', '118.08')
says('$$1 + 0 = 1$$', '$$0.4 + 0.6 = 1$$'); bad = np.array([[1, .4], [.1, .1]]); assert np.allclose(bad @ X, q) and not np.allclose(bad.sum(0), 1)   # 12 cups after one pouring do not prove the rule
# the full update can still grow: equal copies, and a layer that adds 5% to each of them
z = np.ones(2)
for _ in range(122): z = B @ z + np.ones(2) * .05 * (A @ z)
assert np.allclose(z, 1.05 ** 122) and np.array([.5, .5]) @ np.array([1, -1]) == 0
assert 4 * 7168 == 28672 and 16 + 4 + 4 == 24 and 61 * 2 == 122 and 43 * 2 == 86; says('28{,}672', '= 24$$', '122 of these steps', '43 blocks and 86 steps')
# equations 3 to 7
assert abs(.1 * 2 + 1.5 - 1.7) < 1e-12 and 2 * (1 / (1 + np.exp(0))) == 1; says('= 1.7$$')
# equation 8, by hand
M = np.array([[3., 1], [1, 1]]); c = M / M.sum(0); assert np.allclose(c, [[.75, .5], [.25, .5]]); says(r'0.75 & 0.5 \\ 0.25 & 0.5')
r = c / c.sum(1, keepdims=True); assert np.allclose(r, [[.6, .4], [.333, .667]], atol=5e-4); says(r'0.6 & 0.4 \\ 0.333 & 0.667')
assert np.allclose(r.sum(0), [.933, 1.067], atol=5e-4); says('0.933 and 1.067')
c2 = r / r.sum(0); r2 = c2 / c2.sum(1, keepdims=True)
assert np.allclose(c2, [[.643, .375], [.357, .625]], atol=5e-4) and np.allclose(r2, [[.632, .368], [.364, .636]], atol=5e-4) and np.allclose(r2.sum(0), [.995, 1.005], atol=5e-4)
says('0.643 and 0.375', '0.632 and 0.368', '0.364 and 0.636', '0.995 and 1.005')
f = sinkhorn(np.log(M), 20); assert np.allclose(f, [[.634, .366], [.366, .634]], atol=5e-4); says('holds 0.634', 'are 0.366')
# DeepSeek's code, written again from kernel.py and hc_post in model.py: the stored matrix has the OLD copy first
def kernel(s, eps=1e-6):
    c = np.exp(s - s.max(-1, keepdims=True)); c = c / c.sum(-1, keepdims=True) + eps; c = c / (c.sum(-2, keepdims=True) + eps)
    for _ in range(19): c = c / (c.sum(-1, keepdims=True) + eps); c = c / (c.sum(-2, keepdims=True) + eps)
    return c
hc_post = lambda comb, old: (comb[:, :, None] * old[:, None, :]).sum(0)
d = json.load(open(os.path.join(H, 'results', 'v4_part3_real.json'))); old = rng.standard_normal((4, 5))
assert np.allclose(np.array(d['B']) @ old, hc_post(kernel(np.array(d['S'])), old)), 'B of equation 1 is not what the code of DeepSeek applies'
# one column sum can move away from 1 in a round (first matrix of V4-Flash), while the largest error of the matrix falls. The order of the product matters.
from v4_part3_real import fetch, deepseek
W = fetch(); S = [np.array(W[f'layers.{l}.hc_{w}_base'])[8:].reshape(4, 4) for l in range(43) for w in ('attn', 'ffn')]
c1, c2 = (deepseek(S[0], k).sum(0) for k in (1, 2)); assert abs(c2[2] - 1) > abs(c1[2] - 1) and abs(c2 - 1).max() < abs(c1 - 1).max(); says('a single sum can move away')
P = R = np.eye(4)
for b in map(deepseek, S): P, R = b @ P, R @ b
assert [f'{x:.3f}' for x in (np.linalg.norm(P, 2), np.linalg.norm(R, 2))] == ['1.002', '1.022']; says('$$B_l P$$', '$$P = B_3 B_2 B_1$$')
def stacks(noise):   # v4_part3_stack.py, free matrices only
    g, out = np.random.default_rng(0), []
    for _ in range(200):
        P = np.eye(4)
        for _ in range(122): P = (np.eye(4) + noise * g.standard_normal((4, 4))) @ P
        out.append(np.linalg.norm(P, 2))
    return np.array(out)
lo, hi = stacks(.1), stacks(.11); assert np.median(hi) > np.median(lo) and (hi < lo).sum() == 9; says('a single stack can also grow less')
q0 = 1e-6; assert q0 / (q0 + 1e-6) == .5; says('usually close to 1, not exactly 1')   # RMSNorm with the small number of the code
# the runs
d = json.load(open(os.path.join(H, 'results', 'v4_part3_stack.json'))); assert f"{d['median'][-1]:.1f}" == '8.5' and round(d['worst'][-1]) == 175 and max(d['tied']) < 1.0001; says('median of the stretch was 8.5', 'largest was 175')
d = json.load(open(os.path.join(H, 'results', 'v4_part3_real.json')))
assert f"{d['stay']:.1%}" == '97.3%' and f"{min(d['own']):.1%}" == '62.7%' and f"{d['err']:.1%}" == '7.6%' and f"{d['norm']:.4f}" == '1.0176'; says('97.3%', '62.7%', 'still 7.6% away', '1.0176')
n, t, hi, lo = d['rows'][-1]; assert n == 86 and f'{t:.3f}' == '1.002' and (f'{lo:.0%}', f'{hi:.0%}') == ('18%', '41%'); says('was 1.002', 'between 18% and 41%')
m = open(os.path.join(H, 'maps_3.json')).read()
for x in ('97.3%', '18% to 41%', 'stretch of 8.5'): assert x in m, f'the map does not say: {x}'
assert np.allclose(np.array([[.5, .5], [.9, .1]]).sum(0), [1.4, .6]); says('1.4 and 0.6')
print('part 3: all equations and numbers hold')
