"""Checks source part 3: the hand examples and formulas are calculated again, and every number of a run must be on the page.
Usage: python test_o3.py [another copy of part3.md]"""
import re, sys
from o3_common import *
SRC = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'part3.md')).read()
P = [' '.join(p.split()) for p in SRC.split('<!--PAGE')]
assert len(P) == 5 and '<<' not in SRC, 'pages or an open place'
N = 0


def near(a, b, tol=1e-3):
    global N; N += 1
    assert np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0), (a, b)


def on(page, *texts):
    global N
    for t in texts:
        N += 1; assert t in P[page], f'not on page {page + 1}: {t!r}'


n = lambda v, d=3: f'{v:.{d}f}'.rstrip('0').rstrip('.').replace('-', '−') if d else f'{v:.0f}'

# ---- 1 LARS and LAMB
for w, g, a, b, st, sh in (((3, 4), (.3, .4), 5, .5, .05, '1%'), ((.06, .08), (6, 8), .1, 10, 1, '1,000%')):
    near(np.linalg.norm(w), a); near(np.linalg.norm(g), b); near(.1 * b, st); near(st / a * 100, float(sh.replace(',', '')[:-1]))
on(0, '| (3, 4) | 5 | (0.3, 0.4) | 0.5 | 0.05 | 1% |', '| (0.06, 0.08) | 0.1 | (6, 8) | 10 | 1 | 1,000% |', '5 / 0.5 = 10', '0.1 / 10 = 0.01')
w = np.array(START)
for t in range(1, 4):
    g = grad(w); new = w - .1 * np.abs(w) * np.sign(g)
    on(0, f'| {t} | {n(w[0])} | {n(g[0])} | {n(new[0] - w[0])} | {n(w[1])} | {n(g[1])} | {n(new[1] - w[1])} | ({n(new[0])}, {n(new[1])}) | {f(new):.2f} |'); w = new
torch.manual_seed(0); A, B = torch.randn(4, 5), torch.randn(4, 5)
W, s = [A.clone()], {}; lars(W, [B], s, .01); near((W[0] - A).norm(), .01 * A.norm(), 1e-5); near(F.cosine_similarity((W[0] - A).flatten(), -B.flatten(), 0), 1)
W, s = [A.clone()], {}; lamb(W, [B], s, .01, wd=.1); near((W[0] - A).norm(), .01 * A.norm(), 1e-5)
W = [torch.zeros(3, 3)]; lars(W, [torch.ones(3, 3)], {}, .1); near(W[0].abs().sum(), 0)
near(.01 * 20, .2); on(0, '0.01 \\times 20 = 0.2')

# ---- 2 Adafactor and 8-bit Adam
V = np.array([[4., 8.], [1., 3.]]); R = V.sum(1)[:, None] * V.sum(0)[None] / V.sum()
near(R, [[3.75, 8.25], [1.25, 2.75]]); near(R.sum(1), V.sum(1)); near(R.sum(0), V.sum(0)); on(1, '12 \\times 5 / 16 = 3.75')
a, b = np.array([1., 2, 5]), np.array([3., .5]); T = a[:, None] * b; near(T.sum(1)[:, None] * T.sum(0) / T.sum(), T)
near(7 * 8, 56); near(7 * 2, 14); near(4096 * 2, 8192); near(4096 ** 2, 16777216); on(1, '7 \\times 8 = 56', '8,192 numbers and not 16,777,216', 'need 14 GB', '6 \\times 4 / 8 = 3')
w, v = 5.0, 0.0; ref = [torch.tensor([5.0])]; st = {}
for t, g in ((1, 2.), (2, 2.), (3, 10.)):
    c = t ** -.8; v = (1 - c) * v + c * g * g; u = g / v ** .5; k = u / max(1, u); d = .1 * w * k
    row = f'| {t} | {g:.0f} | {n(c)} | {n(v, 1)} | {n(u, 2)} | {n(k, 2)} | {n(d)} | {n(w - d)} |'; on(1, row); w -= d
    adafactor(ref, [torch.tensor([g])], st, .1); near(ref[0].item(), w, 1e-4)
on(1, 'counts for 57%', 'for 42%', '51% too long', '0.9 / 127 = 0.0071'); near(.9 / 127, .0071, 1e-4); near(.001 / (.9 / 127), 1 / 7, .01)
x = torch.tensor([.9, -.3, .02, .001]); near(unpack(pack(x, linear_codes()), linear_codes(), x.shape)[3], 0); assert unpack(pack(x, dynamic_codes()), dynamic_codes(), x.shape)[3] > 0
assert len(dynamic_codes()) <= 256 and len(dynamic_codes(False)) <= 256 and len(linear_codes()) <= 256

# ---- 3 Lion
assert -3 + 4 == 1; near((-3 + 4) / 4, .25); on(2, '(-3 + 4)/4 = +0.25')
w, m = np.array(START), np.zeros(2)
for t in range(1, 4):
    g = grad(w); mix = .9 * m + .1 * g; m = .99 * m + .01 * g; w = w - .5 * np.sign(mix)
    on(2, f'| {t} | ({n(g[0])}, {n(g[1])}) | ({n(mix[0], 2)}, {n(mix[1], 2)}) | (+, +) | ({n(w[0])}, {n(w[1])}) | ({n(m[0])}, {n(m[1])}) | {n(f(w))} |')
L = load('o3_sign')
assert min(f(p) for p in L['valley'][31:]) > .1
W = [torch.tensor([3.0])]; lion(W, [torch.tensor([-1.0])], {}, .1, wd=.5); near(W[0], 3 - .1 * (-1 + 1.5)); near(1 / .5, 2)
on(2, *(f'{100 * v:.0f}%' for M, v, q in L['votes'] if M in (1, 27)), *(f'{100 * q:.0f}%' for M, v, q in L['votes'] if M == 27))

# ---- 4 Sophia
x = .3; g, h = x ** 3 - x, 3 * x * x - 1; near([g, h, -g / h], [-.273, -.73, -.374]); on(3, '-0.273', '-0.73', '-0.374')
w = np.array(START); H = np.array([1., 20.]); places = [w]
for _ in range(5): w = w - 2 * np.clip(grad(w) / (2 * H), -1, 1); places.append(w)
near(places, [[10, 1], [8, 0], [6, 0], [4, 0], [2, 0], [0, 0]]); on(3, '−1 | (8, 0) |', '| 0 | (6, 0) |', '| 0 | (4, 0) |')
H2 = np.array([[1, 2], [2, 20]]); near([u * (H2 @ u) for u in (np.array([1, 1]), np.array([1, -1]))], [[3, 22], [-1, 18]]); on(3, '(3, 22) | (3, 22)', '(−1, −18) | (−1, 18)')
p, x = .8, 2; near([(p - 1) * x, p * x, p * (p - 1) * x + (1 - p) * p * x, p * ((p - 1) * x) ** 2 + (1 - p) * (p * x) ** 2, p * (1 - p) * x * x], [-.4, 1.6, 0, .64, .64]); on(3, '1.6 = 0', '2.56 = 0.64', '4 = 0.64')
torch.manual_seed(0); X, W0 = torch.randn(40, 3, dtype=torch.float64), torch.randn(3, 4, dtype=torch.float64)       # B g^2 with the model's own labels against the exact diagonal
full = torch.autograd.functional.hessian(lambda q: F.cross_entropy(X @ q, torch.zeros(40, dtype=torch.long)), W0).reshape(12, 12).diagonal()
pr = (X @ W0).softmax(-1); y = torch.multinomial(pr, 20000, replacement=True).T; gb = torch.einsum('bi,dbj->dij', X, pr[None] - F.one_hot(y, 4)) / 40
near(((40 * gb ** 2).mean(0).flatten() / full - 1).abs().max(), 0, .05)
W, s = [torch.tensor([.3])], {}; sophia(W, [torch.tensor([-.273])], s, .1, h_new=[torch.tensor([-.73])]); near(W[0], .4)

# ---- 5 SAM
w = np.array(START)
for t in range(1, 4):
    g = grad(w); up = w + .5 * g / np.linalg.norm(g); q = grad(up); new = w - .05 * q; z = lambda a: '(' + ', '.join(n(v) for v in a) + ')'
    row = '| ' + ' | '.join([str(t), z(g), z(up), z(q), z(new), f'{f(new):.2f}']) + ' |'
    assert re.sub(r'(\.\d*?)0+(?=[,)])', r'\1', row) in re.sub(r'(\.\d*?)0+(?=[,)])', r'\1', P[4]), row; N += 1; w = new
on(4, '22.36', '(0.224, 0.447)'); near(np.hypot(10, 20), 22.36, .01)
for rho, k, want in ((0, 200, 1.73), (.5, 50, .33), (.5, 200, 0)):
    w = np.array([1., 2.]); gf = lambda a: np.array([(1 + a[1] ** 2) * a[0], a[1] * a[0] ** 2])
    for _ in range(k): g = gf(w); w = w - .1 * gf(w + rho * g / (np.linalg.norm(g) + 1e-12))
    near(w[1], want, .006); on(4, f'{want:.2f}')
near(1 + 1.732 ** 2, 4, .01); near(.1 * np.array([3, 4]) / 5, [.06, .08])

# ---- the runs: every value that the text needs, from the result files
from o3_numbers import numbers
for page, text in numbers(): on(page, text)
print(N, 'checks pass')
