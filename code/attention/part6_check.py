"""Tests every equation and every worked number of the maths pages of the attention series (part6.md).
One line for each check. A check compares two independent ways to get a number (a formula against autograd, a closed form
against a loop, a number in the text against a calculation). Needs numpy and torch. Takes a few seconds on a CPU.
    python part6_check.py | tee results/part6_check_stdout.txt      (also writes results/part6_check.json)"""
import json, math, os, sys
import numpy as np, torch
torch.set_default_dtype(torch.float64); torch.manual_seed(0); rng = np.random.default_rng(0)
HERE = os.path.dirname(os.path.abspath(__file__))
N, BAD, OUT = [0], [], {}


def page(t): print(f'\n== {t}')


def ok(name, got, want, tol=1e-9, show=None):
    """The largest difference between two results must be at most tol. tol 0.5e-2 means: right to two printed places."""
    g, w = (np.asarray(x.detach() if torch.is_tensor(x) else x, float) for x in (got, want))
    diff = float(np.max(np.abs(g - w))) if g.size else 0.0
    good = g.shape == w.shape and diff <= tol
    N[0] += 1; OUT[name] = {'ok': bool(good), 'max_diff': diff, 'got': np.round(g, 6).tolist() if g.size < 20 else None}
    if not good: BAD.append(name)
    val = show or (np.array2string(np.round(g, 4), separator=', ').replace('\n', '') if g.size < 10 else f'{g.shape} numbers')
    print(f"{'ok  ' if good else 'FAIL'} {name}: {val}   (diff {diff:.1e})")


T = torch.tensor
def softmax(s, tau=1.0): e = np.exp((np.asarray(s, float) - np.max(s)) / tau); return e / e.sum(-1, keepdims=True)
def lse(s, tau=1.0): return tau * math.log(np.exp(np.asarray(s, float) / tau).sum())
def H(a): a = np.asarray(a, float); a = a[a > 0]; return float(-(a * np.log(a)).sum())
def KL(p, q): p, q = np.asarray(p, float), np.asarray(q, float); return float((p * np.log(p / q)).sum())
r2, r3 = .5e-2 + 1e-9, .5e-3 + 1e-9

# ------------------------------------------------------------------------------------------------ page 1
page('1. Scores and softmax')
q, k = np.array([1., 0]), np.array([2., 2])
ok('dot product as a sum', q @ k, 2); ok('length of (2, 2)', np.linalg.norm(k), 2.83, r2)
ok('length x length x cos 45', np.linalg.norm(q) * np.linalg.norm(k) * math.cos(math.pi / 4), q @ k)
a, b = rng.normal(size=5), rng.normal(size=5)
ok('|a-b|^2 = |a|^2 + |b|^2 - 2 a.b', ((a - b) ** 2).sum(), a @ a + b @ b - 2 * a @ b)
ok('row (1, 2) times matrix [2 0; 0 1]', np.array([1, 2]) @ np.array([[2, 0], [0, 1]]), [2, 2])
K = np.array([[1, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1], [0, 0, 0, 0.]]); V = np.array([[10, 0], [0, 0], [0, 10], [0, 0.]])
Q = np.array([[2, 2, 0, 0], [0, 1, 0, 2.]])
ok('Q K^T for the two queries', Q @ K.T, [[4, 0, 2, 0], [1, 0, 2, 0]])
ok('every entry of Q K^T is one dot product', Q @ K.T, [[q_ @ k_ for k_ in K] for q_ in Q])
g = Q[0] @ K.T / 2; A = softmax(g)
ok('scores of "it" after the division', g, [2, 0, 1, 0]); ok('shares of "it"', A, [.61, .08, .22, .08], r2); ok('total before dividing', np.exp(g).sum(), 12.11, r2)
ok('result of "it"', A @ V, [6.1, 2.2], .05)
ok('softmax adds to 1', np.array([softmax(x).sum() for x in rng.normal(size=(50, 9)) * 9]), np.ones(50))
ok('a shift of 100 changes nothing', softmax([102, 100, 101, 100]), A)
ok('ratio of two shares = e^(gap)', A[0] / A[2], math.e)
for tau, want in ((.5, [.85, .02, .12, .02]), (1, [.61, .08, .22, .08]), (4, [.33, .20, .26, .20])): ok(f'temperature {tau}', softmax(g, tau), want, r2)
ok('temperature 0.01 is the maximum', softmax(g, .01), [1, 0, 0, 0]); ok('temperature 1e6 is flat', softmax(g, 1e6), [.25] * 4, 1e-6)
ok('entropy of (1/2, 1/2) is ln 2', H([.5, .5]), .693, r3); ok('entropy of "it"', H(A), 1.05, r2); ok('effective words', math.exp(H(A)), 2.85, r2)
ok('largest entropy is ln n', H([.25] * 4), math.log(4))
ok('KL by hand', KL([.5, .5], [.25, .75]), .144, r3); ok('KL of equal lists', KL(A, A), 0)
p = np.array([.5, .125]); ok('perplexity by hand', math.exp(-np.log(p).mean()), 4); ok('bits per word by hand', -np.log2(p).mean(), 2)
ok('perplexity = 2^bits', 2 ** (-np.log2(p).mean()), 4)
ok('lse of 2, 0, 1, 0', lse(g), 2.49, r2)
for tau in (.1, 1, 3): ok(f'max <= smooth max <= max + tau ln n, tau {tau}', float(max(g) <= lse(g, tau) <= max(g) + tau * math.log(4)), 1)
x = T(g, requires_grad=True); torch.logsumexp(x, 0).backward(); ok('gradient of lse = softmax (autograd)', x.grad, A)
rnd = [softmax(rng.normal(size=4) * 2) for _ in range(2000)]
ok('mean score + entropy = lse - KL', [u @ g + H(u) for u in rnd], [lse(g) - KL(u, A) for u in rnd])
ok('so softmax gives the most', A @ g + H(A), lse(g))
ok('best of 2,000 other lists stays below', float(max(u @ g + H(u) for u in rnd) < lse(g)), 1)
s2 = softmax([1, 0]); ok('two words, scores 1 and 0', s2, [.731, .269], r3)
J = torch.autograd.functional.jacobian(lambda s: torch.softmax(s, -1), T([1., 0.]))
ok('Jacobian, two words (autograd)', J, np.diag(s2) - np.outer(s2, s2)); ok('its four numbers', J, [[.197, -.197], [-.197, .197]], r3)
s = T(rng.normal(size=7)); a7 = torch.softmax(s, 0)
ok('a_i (delta_ij - a_j), 7 words (autograd)', torch.autograd.functional.jacobian(lambda s: torch.softmax(s, -1), s), torch.diag(a7) - torch.outer(a7, a7))
ok('slopes of the shares of "it" for a push on "cat"', (np.diag(softmax(g)) - np.outer(softmax(g), softmax(g)))[:, 0], [.238, -.050, -.137, -.050], r3); ok('rows of the Jacobian add to 0', (np.diag(s2) - np.outer(s2, s2)).sum(1), [0, 0]); ok('push of 0.1 moves the first share by', softmax([1.1, 0])[0] - s2[0], .0192, .5e-4)
inf = -np.inf; ok('mask by hand', softmax(np.array([0, 0, inf, inf])), [.5, .5, 0, 0]); ok('a score of 0 does not hide', softmax([0, 0, 0, 0]), [.25] * 4)
full = np.array([.2, .5, .3]); logs = np.log(full) + np.array([0, inf, 0]); ok('hide B: shares 0.4 and 0.6', softmax(logs), [.4, 0, .6])
S_ = rng.normal(size=9); keep = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1], bool); m = np.where(keep, 0, inf); fa = softmax(S_)
ok('masked softmax = full shares / kept total', softmax(S_ + m), np.where(keep, fa, 0) / fa[keep].sum())
sink = np.r_[.9, rng.dirichlet(np.ones(9)) * .1]; ok('cut off a word with 90%: every other share grows 10 times', softmax(np.r_[-np.inf, np.log(sink[1:])])[1:] / sink[1:], np.full(9, 10.))
ok('the 2014 score by hand', np.r_[np.tanh([1, 0]), softmax(np.tanh([1, 0])), softmax(np.tanh([1, 0])) @ np.eye(2)], [.76, 0, .68, .32, .68, .32], r2)
W = 3; M = np.array([[0 if 0 <= i - j < W else -1 for j in range(1, 9)] for i in range(1, 9)]); ok('window of 3: word 7 sees words', np.where(M[6] == 0)[0] + 1, [5, 6, 7])

# ------------------------------------------------------------------------------------------------ page 2
page('2. Scaling and gradients')
ok('mean and variance of -1, 1', [np.mean([-1, 1]), np.var([-1, 1])], [0, 1])
u, v = rng.normal(size=2_000_000), rng.normal(size=2_000_000); ok('variance of one product, 2 million draws', np.var(u * v), 1, .01)
for d in (16, 64, 256):
    z = (rng.normal(size=(40000, d)) * rng.normal(size=(40000, d))).sum(1); ok(f'variance of q.k for d = {d}, over d', np.var(z) / d, 1, .04)
ok('all 16 cases of d = 2 with numbers -1 and 1', np.var([a * c + b * e for a in (-1, 1) for b in (-1, 1) for c in (-1, 1) for e in (-1, 1)]), 2)
P1 = json.load(open(os.path.join(HERE, 'results/part1.json')))['scaling']
ok('measured spreads in the table', [P1[str(d)]['dot_std'] for d in (16, 64, 256, 1024)], [4, 8, 16, 32], .05)
ok('measured top shares without the division', [P1[str(d)]['max_weight_raw'] for d in (16, 64, 256, 1024)], [.576, .796, .896, .950], r3)
ok('measured top shares with it', [P1[str(d)]['max_weight_scaled'] for d in (16, 64, 256, 1024)], [.107, .108, .107, .108], r3)
ok('variance of q.k / sqrt(d)', np.var((rng.normal(size=(40000, 64)) * rng.normal(size=(40000, 64))).sum(1) / 8), 1, .04)
for a_, w in ((.5, .25), (.95, .0475), (.999, .001)): ok(f'slope a(1-a) at {a_}', a_ * (1 - a_), w, 1e-5)
for c, w, sl in ((1, .731, .197), (4, .982, .018), (16, .99999989, 1.1e-7)):
    a_ = softmax([c, 0])[0]; ok(f'gap {c}: larger share and slope', [a_, a_ * (1 - a_)], [w, sl], r3 if c < 16 else 1e-8)
# the 2 x 2 example
X = T([[1., 0], [1, 1]], requires_grad=True); Ws = [T(w, requires_grad=True) for w in ([[1., 0], [0, 1]], [[1., 0], [-1, 1]], [[2., 0], [-2, 4]], [[1., 0], [1, 1]])]
Yb = T([[1., 0], [0, 1]])


def layer(X, WQ, WK, WV, WO, mask=None):
    Q, K, V = X @ WQ, X @ WK, X @ WV; G = Q @ K.T / math.sqrt(K.shape[1])
    if mask is not None: G = G + mask
    A = torch.softmax(G, -1); Z = A @ V
    return dict(Q=Q, K=K, V=V, G=G, A=A, Z=Z, Y=Z @ WO)


def back(c, X, Ws, Yb):
    """The backward pass of the page, written by hand."""
    WQ, WK, WV, WO = Ws; d = c['K'].shape[1]; g = {}
    g['WO'] = c['Z'].T @ Yb; g['Z'] = Yb @ WO.T
    g['A'] = g['Z'] @ c['V'].T; g['V'] = c['A'].T @ g['Z']
    g['G'] = c['A'] * (g['A'] - (c['A'] * g['A']).sum(-1, keepdim=True))
    g['Q'] = g['G'] @ c['K'] / math.sqrt(d); g['K'] = g['G'].T @ c['Q'] / math.sqrt(d)
    g['WQ'], g['WK'], g['WV'] = (X.T @ g[n] for n in 'QKV')
    g['X'] = g['Q'] @ WQ.T + g['K'] @ WK.T + g['V'] @ WV.T
    return g


def auto(c, X, Ws, Yb):
    L = (Yb * c['Y']).sum(); names = ['WQ', 'WK', 'WV', 'WO', 'X', 'Q', 'K', 'V', 'G', 'A', 'Z']
    return dict(zip(names, torch.autograd.grad(L, [*Ws, X, *(c[n] for n in names[5:])])))


c = layer(X, *Ws); mine, real = back(c, X, Ws, Yb), auto(c, X, Ws, Yb)
with torch.no_grad():
    want = dict(Q=[[1, 0], [1, 1]], K=[[1, 0], [0, 1]], V=[[2, 0], [0, 4]], G=[[.707, 0], [.707, .707]], A=[[.670, .330], [.5, .5]], Z=[[1.340, 1.321], [1, 2]], Y=[[2.660, 1.321], [3, 2]])
    for n, w in want.items(): ok(f'forward {n}', c[n], w, r3)
    wb = dict(Z=[[1, 1], [0, 1]], WO=[[1.340, 1], [1.321, 2]], A=[[2, 4], [0, 4]], V=[[.670, 1.170], [.330, .830]], G=[[-.442, .442], [-1, 1]], Q=[[-.313, .313], [-.707, .707]], K=[[-1.020, -.707], [1.020, .707]], WQ=[[-1.020, 1.020], [-.707, .707]], WK=[[0, 0], [1.020, .707]], WV=[[1, 2], [.330, .830]], X=[[.007, 3.965], [.973, 3.055]])
    for n, w in wb.items(): ok(f'backward {n}: page = autograd', mine[n], real[n]); ok(f'backward {n}: printed numbers', mine[n], w, r3)
L0 = (Yb * c['Y']).sum().item(); step = [w - .01 * mine[n] for w, n in zip(Ws, ('WQ', 'WK', 'WV', 'WO'))]
L1 = (Yb * layer(X, *step)['Y']).sum().item(); ok('the loss of the example', L0, 4.660, r3); ok('one step of 0.01 on all four matrices lowers it', L1, 4.473, r3)
ok('change = minus 0.01 x sum of squared gradients, to first order', L1 - L0, -.01 * sum((mine[n] ** 2).sum().item() for n in ('WQ', 'WK', 'WV', 'WO')), .004)
mask = T([[0., -math.inf], [0, 0]]); cm = layer(X, *Ws, mask); gm, rm = back(cm, X, Ws, Yb), auto(cm, X, Ws, Yb)
ok('with the causal mask: gradient of the scores', gm['G'], [[0, 0], [-1, 1]]); ok('with the mask: W_Q, page = autograd', gm['WQ'], rm['WQ'])
ok('with the mask: W_Q numbers', gm['WQ'], [[-.707, .707], [-.707, .707]], r3)
# a random layer, many heads, shared key/value heads, gate, residual
n, D, Hq, Hkv, d = 6, 12, 4, 2, 3
Xr = torch.randn(n, D, requires_grad=True); WQ = [torch.randn(D, d, requires_grad=True) for _ in range(Hq)]; WK = [torch.randn(D, d, requires_grad=True) for _ in range(Hkv)]
WV = [torch.randn(D, d, requires_grad=True) for _ in range(Hkv)]; WO = torch.randn(Hq * d, D, requires_grad=True); Yr = torch.randn(n, D); cm = torch.triu(torch.full((n, n), -math.inf), 1)
I = torch.eye(d); cs = [layer(Xr, WQ[h], WK[h // (Hq // Hkv)], WV[h // (Hq // Hkv)], I, cm) for h in range(Hq)]
Y = Xr + torch.cat([c['Z'] for c in cs], 1) @ WO; real = torch.autograd.grad((Yr * Y).sum(), [Xr, *WQ, *WK, *WV, WO])
Zb = Yr @ WO.T; gs = [back(c, Xr, (WQ[h], WK[h // 2], WV[h // 2], I), Zb[:, h * d:h * d + d]) for h, c in enumerate(cs)]
ok('many heads + residual: gradient of X = Ybar + sum over heads', Yr + sum(g['X'] for g in gs), real[0])
ok('shared keys (GQA): gradients of the heads of a group add up', torch.stack([gs[0]['WK'] + gs[1]['WK'], gs[2]['WK'] + gs[3]['WK']]), torch.stack(real[1 + Hq:1 + Hq + Hkv]))
ok('many heads: gradient of every W_Q', torch.stack([g['WQ'] for g in gs]), torch.stack(real[1:1 + Hq]))
ok('score gradient of every row adds to 0', gs[0]['G'].sum(1), np.zeros(n)); ok('hidden cells get gradient 0', gs[0]['G'][np.triu_indices(n, 1)], np.zeros(15))
A_, B_ = torch.randn(3, 4, requires_grad=True), torch.randn(4, 2, requires_grad=True); Cb = torch.randn(3, 2); ga, gb = torch.autograd.grad((Cb * (A_ @ B_)).sum(), [A_, B_])
ok('rule for a product C = AB, left factor', ga, Cb @ B_.T); ok('rule for a product C = AB, right factor', gb, A_.T @ Cb)
ok('join two heads by hand', np.array([2, 3]) @ np.array([[1, 1], [1, -1]]), [5, -1]); ok('add the answer', np.array([1, 2]) + np.array([5, -1]), [6, 1]); ok('add the answer, first page', np.array([1, 2]) + np.array([6.1, 2.2]), [7.1, 4.2])
ok('numbers per head', 512 / 8, 64); ok('the gate by hand', np.array([4, -2]) * np.array([.95, .05]), [3.8, -.1])
z, t = torch.randn(5, requires_grad=True), torch.randn(5, requires_grad=True); yb = torch.randn(5); gz, gt = torch.autograd.grad((yb * z * torch.sigmoid(t)).sum(), [z, t]); sg = torch.sigmoid(t)
ok('gradient through the gate, output side', gz, yb * sg); ok('gradient through the gate, gate side', gt, yb * z * sg * (1 - sg))
ga = np.array([.95, .05]); ok('signal of the gate by hand', np.array([4, -2]) * ga * (1 - ga), [.19, -.095])
ok('ln x <= x - 1 on 0.001 to 20', max(math.log(x) - x + 1 for x in np.linspace(.001, 20, 5001)) <= 1e-12, True); ok('KL is never below 0, 2,000 random pairs', min(KL(rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))) for _ in range(2000)) >= 0, True)
ok('sigmoid = softmax over (t, 0)', torch.sigmoid(T(.7)), softmax([.7, 0])[0])

# ------------------------------------------------------------------------------------------------ page 3
page('3. Position')
R = lambda t: np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); deg = math.pi / 180
pos = lambda t, th: np.array([math.sin(th * t), math.cos(th * t)])
ok('word + place by hand', np.array([.8, -1.2]) + np.array([.1, .5]), [.9, -.7])
ok('a shift of a wave pair is one fixed matrix', [R(-.3 * 5) @ pos(t, .3) for t in range(9)], [pos(t + 5, .3) for t in range(9)])
ok('wave pair at t = 1 and 3, step 30 degrees', [*pos(1, 30 * deg), *pos(3, 30 * deg)], [.5, .87, 1, 0], r2)
ok('p_i . p_j = cos of the distance', pos(9, .3) @ pos(4, .3), math.cos(.3 * 5))
ok('turn (1, 0) by 30 and 90 degrees', [R(30 * deg) @ [1, 0], R(90 * deg) @ [1, 0]], [[.87, .5], [0, 1]], r2)
ok('a turn keeps length: R^T R = I', R(1.1).T @ R(1.1), np.eye(2)); ok('two turns add their angles', R(.4) @ R(1.1), R(1.5)); ok('R_i^T R_j = R_(j-i)', R(.3 * 7).T @ R(.3 * 2), R(.3 * (2 - 7)))
q, k = rng.normal(size=2), rng.normal(size=2)
ok('RoPE score depends on the distance only', (R(.3 * 9) @ q) @ (R(.3 * 7) @ k), (R(.3 * 109) @ q) @ (R(.3 * 107) @ k)); ok('RoPE score = q . R_(j-i) k', (R(.3 * 9) @ q) @ (R(.3 * 7) @ k), q @ R(.3 * (7 - 9)) @ k)
ok('places 1 and 3, and 7 and 9: score', [(R(3 * 30 * deg) @ [1, 0]) @ (R(1 * 30 * deg) @ [1, 0]), (R(9 * 30 * deg) @ [1, 0]) @ (R(7 * 30 * deg) @ [1, 0])], [.5, .5])
zq, zk = complex(*q), complex(*k); ok('complex form: Re(q conj(k) e^(i(i-j)theta))', (zq * zk.conjugate() * np.exp(1j * .3 * 2)).real, (R(.3 * 9) @ q) @ (R(.3 * 7) @ k))
ok('complex number times e^(i 30 deg)', [(np.exp(1j * 30 * deg)).real, (np.exp(1j * 30 * deg)).imag], [.87, .5], r2)
ok('real part of a conj(b) is the dot product', (zq * zk.conjugate()).real, q @ k)
th = lambda d, base=1e4: base ** (-2 * np.arange(d // 2) / d)
ok('pair 33 of 64, base 10,000: words for one round', 2 * math.pi * 10000 ** (64 / 128), 628, .5); ok('angles for d = 4', th(4), [1, .01]); ok('100 places apart, second pair, in degrees', 100 * .01 / deg, 57.3, .05)


def rope(x, t, angles): x = np.asarray(x).reshape(-1, 2); return np.concatenate([R(t * a) @ p for a, p in zip(angles, x)])
q, k = rng.normal(size=128), rng.normal(size=128)
ok('RoPE on 128 numbers: only the distance counts', rope(q, 900, th(128)) @ rope(k, 870, th(128)), rope(q, 30, th(128)) @ rope(k, 0, th(128)))
lam = 2 * math.pi / th(128); ok('wavelengths of pair 1 and pair 64, d = 128', [lam[0], lam[-1]], [6.28, 54410], 1); ok('base 1,000,000: longest wavelength in millions', 2 * math.pi / th(128, 1e6)[-1] / 1e6, 5.06, r2); ok('divided by 8: in millions', 8 * 2 * math.pi / th(128, 1e6)[-1] / 1e6, 40.5, .05)
ok('turns of the slowest pair in 131,072 places', 131072 / lam[-1], 2.41, r2)
kap, n0 = 4, 2048; t4 = th(4)
ok('position interpolation: stretch places = shrink angles', (100 / kap) * t4, 100 * (t4 / kap)); ok('interpolation, d = 4', t4 / kap, [.25, .0025])
b2 = 1e4 * kap ** (4 / (4 - 2)); ok('NTK base, d = 4', b2, 160000); ok('NTK angles, d = 4', th(4, b2), [1, .0025])
for d in (64, 128): r_ = np.arange(d // 2); ok(f'NTK: pair r shrinks by kappa^(2(r-1)/(d-2)), d = {d}', th(d, 1e4 * kap ** (d / (d - 2))), th(d) * kap ** (-2 * r_ / (d - 2)))
turns = n0 * t4 / (2 * math.pi); ramp = np.clip((turns - 1) / (32 - 1), 0, 1); yarn = (1 - ramp) * t4 / kap + ramp * t4
ok('turns inside 2,048 places', turns, [325.95, 3.26], r2); ok('YaRN ramp', ramp, [1, .073], r3); ok('YaRN angles', yarn, [1, .00305], .5e-5); ok('YaRN factor for 4 times and 8 times', [.1 * math.log(4) + 1, .1 * math.log(8) + 1], [1.139, 1.208], r3)
d, kap8 = 128, 8; tt = n0 * th(d) / (2 * math.pi); rr = np.clip((tt - 1) / 31, 0, 1)
ok('d = 128, trained on 2,048: pairs kept, mixed, stretched', [(rr == 1).sum(), ((rr > 0) & (rr < 1)).sum(), (rr == 0).sum()], [17, 24, 23])
dist, mu = np.arange(3), .5; s = rng.normal(size=3); ok('ALiBi = shares times e^(-mu distance), then divide', softmax(s - mu * dist), softmax(s) * np.exp(-mu * dist) / (softmax(s) * np.exp(-mu * dist)).sum())
ok('ALiBi by hand: factors', np.exp(-mu * dist), [1, .607, .368], r3); ok('ALiBi by hand: shares', softmax(-mu * dist), [.506, .307, .186], r3); ok('ALiBi: half after this distance', math.log(2) / mu, 1.39, r2)
ok('ALiBi slopes for 8 heads', [2 ** (-8 * h / 8) for h in range(1, 9)], [1 / 2 ** h for h in range(1, 9)]); ok('half distance of the last head', math.log(2) * 256, 177, .5)
WUK = np.array([[1, 0], [1, 1.]]); c1, q1 = np.array([2, 1.]), np.array([1, 2.])
Ri, Rj = R(.5 * 3), R(.5 * 1); true = (Ri @ q1) @ (Rj @ (WUK.T @ c1)); ok('clash: the matrix in the middle', true, q1 @ Ri.T @ Rj @ WUK.T @ c1); ok('clash: R and W do not commute, largest difference', np.abs(Rj @ WUK.T - WUK.T @ Rj).max() > .1, True); ok('closed notes, no turn', (WUK @ q1) @ c1, 5)
OUT['clash_gap'] = abs(true - 5)
sc = (np.array([5, 9]) + 1) / 2; ok('two notes: scores', sc, [3, 5]); a2 = softmax(sc); ok('two notes: shares', a2, [.12, .88], r2); mix = a2 @ np.array([[2, 1], [0, 3.]]); ok('two notes: mix', mix, [.24, 2.76], r2); ok('two notes: open once', mix @ [1, 2], 5.76, r2)

# ------------------------------------------------------------------------------------------------ page 4
page('4. Memory and low rank')
KiB, GiB = 1024, 2 ** 30
ok('toy, 8 heads of 4: MHA, GQA 2, MQA', [2 * 8 * 4 * 2, 2 * 2 * 4 * 2, 2 * 1 * 4 * 2], [128, 32, 16]); ok('toy, 2 heads of 4', 2 * 1 * 2 * 4 * 2, 32)
per = {'Llama 2 7B': 2 * 32 * 32 * 128 * 2, 'Llama 3.1 8B': 2 * 32 * 8 * 128 * 2, 'DeepSeek-V3': 61 * (512 + 64) * 2, 'Falcon 7B': 2 * 32 * 1 * 64 * 2}
ok('KiB per token: Llama 2 7B, Llama 3.1 8B, DeepSeek-V3, Falcon 7B', [v / KiB for v in per.values()], [512, 128, 68.625, 8]); ok('Llama 2 7B, 4,096 tokens, GiB', per['Llama 2 7B'] * 4096 / GiB, 2)
full = 61 * 128 * (192 + 128) * 2; ok('DeepSeek-V3 with full keys and values', full, 4997120); ok('times smaller, KiB', [full / per['DeepSeek-V3'], full / KiB], [71.1, 4880], .05); once = 61 * (128 * 256 + 64) * 2; ok('position key stored once: KiB, times', [once / KiB, once / per['DeepSeek-V3']], [3912, 57], .5)
ok('groups of GQA with the bytes of MLA', (4 + .5) / 2, 2.25); ok('pair of each head, 8 heads, 2 pairs', [h // 4 for h in range(8)], [0, 0, 0, 0, 1, 1, 1, 1])
Wg = rng.normal(size=(4, 5)); mean = Wg.mean(0); ok('the mean is the closest shared matrix (gradient is 0)', 2 * (4 * mean - Wg.sum(0)), np.zeros(5)); ok('mean of 0.2 and 0.6', np.mean([.2, .6]), .4)
cost = lambda w: ((Wg - w) ** 2).sum(); ok('moving away from the mean costs g |step|^2', cost(mean + .3) - cost(mean), 4 * 5 * .09)
ok('step time, 30 chats: cache GB, seconds, part cache', [30 * 2 * GiB / 1e9, (14 + 30 * 2 * GiB / 1e9) / 3350, 30 * 2 * GiB / 1e9 / (14 + 30 * 2 * GiB / 1e9)], [64.4, .0234, .821], .05)
g27 = lambda n, Lg, Ll, w=1024: 2 * 16 * 128 * 2 * (Lg * n + Ll * min(n, w)) / GiB
ok('mixed layers, toy: stored tokens', [1 * 16 + 5 * min(16, 4), 6 * 16], [36, 96]); ok('Gemma 3 27B at 131,072 tokens: GiB mixed, all global, ratio', [g27(131072, 10, 52), g27(131072, 62, 0), g27(131072, 62, 0) / g27(131072, 10, 52)], [10.41, 62, 5.96], r2); ok('its limit', 62 / 10, 6.2)
qn = lambda n: (12 * 2 * 2 * 256 * n * 2, 36 * 32 * 128 * 128 * 2); a_, b_ = qn(262144); ok('Qwen3-Next: lists GiB, memories MiB', [a_ / GiB, b_ / 2 ** 20], [6, 36]); ok('list and memory of one layer are equal at', 32 * 128 * 128 * 2 / (2 * 2 * 256 * 2), 512); ok('window of 4,096, 131,072 bytes per token: GiB', 131072 * 4096 / GiB, .5)
ok('ring: token 9 of a window of 4', 9 % 4, 1)
M = np.array([[3., 0], [4, 5]]); U, s, Vt = np.linalg.svd(M); ok('singular values of [3 0; 4 5], squared', s ** 2, [45, 5]); ok('M^T M', M.T @ M, [[25, 20], [20, 25]]); ok('its two directions', [M.T @ M @ [1, 1], M.T @ M @ [1, -1]], [[45, 45], [5, -5]])
one = s[0] * np.outer(U[:, 0], Vt[0]); ok('best matrix of rank 1', one, [[1.5, 1.5], [4.5, 4.5]]); ok('squared error = the dropped singular value squared', ((M - one) ** 2).sum(), 5); ok('part kept', 45 / 50, .9); ok('notes and shared row', np.outer([1.5, 4.5], [1, 1]), one)
best = min(((M - np.outer(a := M @ (v := np.array([math.cos(t), math.sin(t)])), v)) ** 2).sum() for t in np.linspace(0, math.pi, 20001)); ok('no other direction does better (20,001 tried)', best, 5, 1e-6)
Mr = rng.normal(size=(40, 24)); u, s, vt = np.linalg.svd(Mr, full_matrices=False); ok('Eckart-Young on a 40 x 24 matrix, rank 7', ((Mr - (u[:, :7] * s[:7]) @ vt[:7]) ** 2).sum(), (s[7:] ** 2).sum()); ok('squared size = sum of squared singular values', (Mr ** 2).sum(), (s ** 2).sum())
B1, B2 = rng.normal(size=(30, 5)), rng.normal(size=(5, 20)); ok('rank of a product through 5 numbers', np.linalg.matrix_rank(B1 @ B2), 5)
lr = json.load(open(os.path.join(HERE, 'results/part6_lowrank.json'))); ok('GPT-2 perplexity: full, notes of 768, 512, 256, 128, 64', [lr['full'], *[lr['ppl'][lr['ranks'].index(r)] for r in (768, 512, 256, 128, 64)]], [40.03, 40.03, 42.19, 48.09, 75.92, 100.72], r2)
ok('GPT-2: squared size kept, first book', [lr['energy_mean'][lr['ranks'].index(r)] for r in (64, 128, 256, 512)], [.868, .921, .966, .995], r3) if isinstance(lr['energy_mean'], list) else None; ok('TransMLA, Table 4, 8K: speedup on three GPUs', [832.69 / 85.80, 1118.18 / 218.51, 870.15 / 216.66], [9.7, 5.1, 4.0], .05)
ux2 = lambda a: 45 * a * a + 5 * (1 - a * a); ok('size kept along a mixed direction', [((M @ (a * np.array([1, 1]) + math.sqrt(1 - a * a) * np.array([1, -1])) / math.sqrt(2)) ** 2).sum() for a in (.3, .8)], [ux2(.3), ux2(.8)])
c1, W1, W2 = np.array([2, 1.]), np.array([[1, 0], [1, 1.]]), np.array([[0, 1], [2, 0.]]); ok('one note, two keys', [c1 @ W1, c1 @ W2], [[3, 1], [2, 2]]); ok('absorption by hand, both sides', [q1 @ (W1.T @ c1), (W1 @ q1) @ c1], [5, 5]); ok('the changed query', W1 @ q1, [1, 3])
C, Wk, Wv, qq = rng.normal(size=(50, 6)), rng.normal(size=(6, 9)), rng.normal(size=(6, 4)), rng.normal(size=9); ok('absorption, 50 random notes', qq @ (C @ Wk).T, (Wk @ qq) @ C.T); sh = softmax(rng.normal(size=50)); ok('values: mix the notes first, open once', sh @ (C @ Wv), (sh @ C) @ Wv); ok('mix by hand', .5 * np.array([2, 1]) + .5 * np.array([0, 3]), [1, 2])

page('5. Work and sparse attention')
ok('1 + 2 + ... + n', [sum(range(1, n + 1)) for n in (8, 16, 1000)], [n * (n + 1) / 2 for n in (8, 16, 1000)]); ok('for 8 and 16 words', [8 * 9 / 2, 16 * 17 / 2], [36, 136])
win = lambda n, w: sum(min(i, w) for i in range(1, n + 1)); ok('window: loop = formula', [win(n, w) for n, w in ((8, 3), (16, 3), (999, 64))], [w * (w + 1) / 2 + (n - w) * w for n, w in ((8, 3), (16, 3), (999, 64))]); ok('window of 3 for 8 and 16 words', [win(8, 3), win(16, 3)], [21, 45])
n = 131072; P = n * (n + 1) // 2; w = 1024; Pw = w * (w + 1) // 2 + (n - w) * w; ok('pairs at 131,072: full, window of 1,024, ratio', [P, Pw], [8590000128, 133693952]); ok('ratio', P / Pw, 64.3, .05)
ok('work, small case', [4 * 4 * 36, 4 * 4 * 21], [576, 336]); ok('work, d = 128, 131,072 words: trillion, billion', [2 * 128 * n ** 2 / 1e12, 4 * 128 * n * w / 1e9], [4.4, 68.7], .05)
lay = lambda n, D: (2 * n * n * D / 1e6, 4 * n * D * D / 1e6); ok('one layer, D = 512, in millions: 1,000 and 2,000 words', [*lay(1000, 512), *lay(2000, 512)], [1024, 1048.6, 4096, 2097.2], .05); ok('the two parts are equal at n = 2D', lay(1024, 512)[0], lay(1024, 512)[1]); ok('one step, 1,000 words, D = 512: millions', [(2 * 1000 * 512) / 1e6, 4 * 512 ** 2 / 1e6], [1.02, 1.05], r2)
pw = lambda n, D: D * n * (n + 1); ok('grid without its hidden half: pairs and matrices are equal at 4D - 1', pw(4 * 512 - 1, 512), 4 * (4 * 512 - 1) * 512 ** 2)
ok('reach of 3 layers, window 3; Mistral', [3 * 2 + 1, 32 * 4095 + 1], [7, 131041])
r = np.eye(20, dtype=bool); B = np.array([[0 <= i - j < 4 for j in range(20)] for i in range(20)])
reach = []
for _ in range(5): r = (B.astype(int) @ r.astype(int)) > 0; reach.append(int(r[-1].sum()))
ok('reach counted through 1 to 5 layers, window 4', reach, [L * 3 + 1 for L in range(1, 6)])
ok('Gemma 3 27B, comparisons in billions: mixed, all full, ratio', [(10 * P + 52 * Pw) / 1e9, 62 * P / 1e9, 62 * P / (10 * P + 52 * Pw)], [92.9, 532.6, 5.7], .05)
idx = lambda w: [max(0, 2) * 1 + max(0, -3) * w, max(0, -1) + max(0, 1) * w, 3 + 2 * w]; ok('index scores of A, B, C', idx(.5), [2, .5, 4]); ok('second weight negative: C', idx(-.5)[2], 2)
ok('target from two heads', (np.array([.8, .2]) + np.array([.4, .6])) / 2, [.6, .4]); ok('loss of the indexer on A and C', KL([.4, .6], softmax([2, 4])), .254, r3); ok('its softmax', softmax([2, 4]), [.12, .88], r2); ok('caught by A and C', .5 + .2, .7)
ce, ci, kk = 128 * 576, 64 * 128, 2048; ok('multiplications per pair: large, indexer, ratio', [ce, ci, ce / ci], [73728, 8192, 9])
ex = lambda n: ci * n * (n + 1) // 2 + ce * win2(n); win2 = lambda n: kk * (kk + 1) // 2 + (n - kk) * kk if n >= kk else n * (n + 1) // 2
ok('whole text of 131,072: dense, indexer, large (x 1e13), ratio', [P * ce / 1e13, P * ci / 1e13, win2(n) * ce / 1e13, P * ce / ex(n)], [63.3, 7.04, 1.96, 7.04], .05)
ok('one new word at 131,072: billions, ratio', [ce * n / 1e9, (ci * n + ce * kk) / 1e9, ce * n / (ci * n + ce * kk)], [9.66, 1.22, 7.89], r2); ok('one new word at 1,000: millions', [ce * 1000 / 1e6, (ci + ce) * 1000 / 1e6], [73.7, 81.9], .05)
be = next(m for m in range(kk, 10000) if ci * m + ce * min(m, kk) < ce * m); ok('one new word: pays from the first n above', be - 1, kk * ce / (ce - ci)); ok('that is', kk * 9 / 8, 2304)
bt = next(m for m in range(kk, 10000) if ex(m) < ce * m * (m + 1) // 2); ok('whole text: pays from about 1.5 k', bt, 1.5 * kk, 2); OUT['whole_text_breakeven'] = bt; print('     first length at which the whole text is cheaper:', bt)
ok('scout minus dense, whole text, 3,071 and 3,072 words', [ex(m) - ce * m * (m + 1) // 2 for m in (3071, 3072)], [25165824, -25165824])
ok('the gain can never pass', ce / ci, 9); pr = 128 * 192; ok('prompt, dense rebuilds its keys: 1e14, gain', [P * pr / 1e14, P * pr / ex(n)], [2.11, 2.35], r2)
s = rng.normal(size=12) * 400; vv = rng.normal(size=(12, 3)); m_, l_, o_ = -math.inf, 0., np.zeros(3)
for a in range(0, 12, 4):
    sb, vb = s[a:a + 4], vv[a:a + 4]; nm = max(m_, sb.max()); e = np.exp(sb - nm); o_ = o_ * math.exp(m_ - nm) + e @ vb; l_ = l_ * math.exp(m_ - nm) + e.sum(); m_ = nm
ok('softmax in blocks of 4, scores up to hundreds', o_ / l_, softmax(s) @ vv)
ok('blocks by hand: first block (m, l, o)', [2, 1 + math.exp(-2), 10], [2, 1.135, 10], r3); l2, o2 = 1 + math.exp(-1), np.array([10, 0.]) ; ok('second block (m, l, o)', [1, l2], [1, 1.368], r3)
L_ = 1.1353353 + math.exp(-1) * l2; ok('joined: l, and the answer of "it"', [L_, 10 / L_, 10 * math.exp(-1) / L_], [1.639, 6.10, 2.25], r2); ok('numbers kept for each query: 2 + d_v', 2 + 2, 4)

ok('grid of a 4,096-word prompt, 32 heads, 2 bytes: GiB', 32 * 4096 ** 2 * 2 / GiB, 1)
ok('one new word at 2,304: both sides, millions', [ce * 2304 / 1e6, (ci * 2304 + ce * kk) / 1e6], [169.9, 169.9], .05); ok('scout and large together, whole text, 1e13', ex(n) / 1e13, 9.0, .05)

# ------------------------------------------------------------------------------------------------ page 6
page('6. Linear memory')
phi = lambda x: np.where(x > 0, x + 1, np.exp(np.minimum(x, 0)))
ok('phi(2), phi(-2)', phi(np.array([2., -2])), [3, .135], r3); ok('softmax and linear answers', [softmax([0, 1]) @ [3, 6], (2 * 3 + 4 * 6) / 6], [5.19, 5], r2); ok('brackets with numbers', (2 * 3) * 4, 2 * (3 * 4))
Qm, Km, Vm = rng.normal(size=(30, 5)), rng.normal(size=(30, 5)), rng.normal(size=(30, 3)); ok('(QK^T)V = Q(K^T V)', (Qm @ Km.T) @ Vm, Qm @ (Km.T @ Vm)); ok('multiplications, 1,000 words, 16 and 16: millions', [2 * 1000 ** 2 * 16 / 1e6, 2 * 1000 * 16 * 16 / 1e6], [32, .512])
S, z, out = np.zeros((3, 5)), np.zeros(5), []
for t in range(30): S += np.outer(Vm[t], phi(Km[t])); z += phi(Km[t]); out.append(S @ phi(Qm[t]) / (z @ phi(Qm[t])))
Gm = np.tril(phi(Qm) @ phi(Km).T); ok('memory step by step = the whole grid', out, Gm @ Vm / Gm.sum(1, keepdims=True)); ok('memory by hand', [3 * np.array([2, 1]) + 6 * np.array([1, 2]), [3, 3]], [[12, 15], [3, 3]]); ok('its answer', 27 / 6, 4.5)
kk2 = lambda a, b: np.array([a[0] ** 2, a[1] ** 2, math.sqrt(2) * a[0] * a[1]]) @ np.array([b[0] ** 2, b[1] ** 2, math.sqrt(2) * b[0] * b[1]]); ok('kernel (q.k)^2 = dot product of three features', kk2([1, 2], [3, 1]), 25)
e_, d_ = 2_000_000, 4; w_ = rng.normal(size=(e_, d_)); qx, kx = np.array([.3, -.2, .1, .4]), np.array([.1, .5, -.3, .2]); ok('e^(q.k) as a mean over random features, 2 million draws', np.mean(np.exp(w_ @ qx - qx @ qx / 2) * np.exp(w_ @ kx - kx @ kx / 2)), math.exp(qx @ kx), 5e-3)
kA, kB = np.array([1, 0.]), np.array([.6, .8]); S = 10 * kA + 5 * kB; ok('two facts added: ask for A', S @ kA, 13); Ks, Vs = rng.normal(size=(6, 5)), rng.normal(size=(6, 3)); S = Vs.T @ Ks; i = 2; ok('read = own fact + crosstalk', S @ Ks[i], Vs[i] * (Ks[i] @ Ks[i]) + sum(Vs[j] * (Ks[j] @ Ks[i]) for j in range(6) if j != i))
ux = rng.normal(size=(400000, 64)); ux /= np.linalg.norm(ux, axis=1, keepdims=True); ok('mean of (k.k\')^2 for random unit keys, times d', 64 * np.mean((ux[:200000] * ux[200000:]).sum(1) ** 2), 1, .02)
ok('predicted error for 16 and 64 facts, d = 64', [math.sqrt(15 / 64), math.sqrt(63 / 64)], [.48, .99], r2); cap = json.load(open(os.path.join(HERE, 'results/part4.json')))['capacity']; ok('measured', [cap['linear'][cap['n'].index(n)] for n in (16, 64)], [.49, 1.0], r2)
ok('adding x = 1, then x = 5', 1 + 5, 6); ok('delta rule by hand, beta 1 and 0.5', [1 + 1 * (5 - 1), 1 + .5 * (5 - 1)], [5, 3])
S = T(rng.normal(size=(3, 5)), requires_grad=True); kv, vv = T(rng.normal(size=5)), T(rng.normal(size=3)); g, = torch.autograd.grad(.5 * ((vv - S @ kv) ** 2).sum(), S); ok('slope of half |v - Sk|^2 (autograd)', g, torch.outer(S.detach() @ kv - vv, kv))
S0, kv, vv = S.detach().numpy(), kv.numpy(), vv.numpy(); kv = kv / np.linalg.norm(kv); be_ = .7; S1 = S0 + be_ * np.outer(vv - S0 @ kv, kv); ok('delta rule = S(I - beta k k^T) + beta v k^T', S1, S0 @ (np.eye(5) - be_ * np.outer(kv, kv)) + be_ * np.outer(vv, kv)); ok('after the step the gap is (1 - beta) of the old gap', vv - S1 @ kv, (1 - be_) * (vv - S0 @ kv)); long = 2 * kv; ok('key of length 2: correction 4 times too large', (S0 + np.outer(vv - S0 @ long, long)) @ long - S0 @ long, 4 * (vv - S0 @ long))
perp = rng.normal(size=5); perp -= perp @ kv * kv; ok('a key at a right angle is not touched', S1 @ perp, S0 @ perp); Pj = np.eye(5) - np.outer(kv, kv); ok('I - k k^T twice = once (a projection)', Pj @ Pj, Pj); ok('its eigenvalues', np.sort(np.linalg.eigvalsh(np.eye(5) - be_ * np.outer(kv, kv))), [1 - be_, 1, 1, 1, 1]); ok('beta = 2 is a mirror: length kept', np.linalg.norm((np.eye(5) - 2 * np.outer(kv, kv)) @ S0[0]), np.linalg.norm(S0[0]))
Sx = 10 * kA; Sx = Sx + (5 - Sx @ kB) * kB; ok('correct A = 10, B = 5: answers', [Sx @ kA, Sx @ kB], [9.4, 5]); ok('I - k k^T for k = (0.6, 0.8)', np.eye(2) - np.outer(kB, kB), [[.64, -.48], [-.48, .36]])
Qo = np.linalg.qr(rng.normal(size=(6, 6)))[0]; Vo = rng.normal(size=(6, 3)); S = np.zeros((3, 6))
for kk_, v_ in zip(Qo, Vo): S += np.outer(v_ - S @ kk_, kk_)
ok('6 keys at right angles in 6 numbers: all recalled', S @ Qo.T, Vo.T)
Kl = rng.normal(size=(4, 6)); Kl /= np.linalg.norm(Kl, axis=1, keepdims=True); Vl = rng.normal(size=(4, 3)); S = np.zeros((3, 6)); err = []
for it in range(400):
    for kk_, v_ in zip(Kl, Vl): S += np.outer(v_ - S @ kk_, kk_)
    if it in (0, 9, 399): err.append(np.abs(S @ Kl.T - Vl.T).max())
ok('4 overlapping keys in 6 numbers: exact after many rounds', err[-1], 0, 1e-8, show=f'largest error after 1, 10, 400 rounds: {err[0]:.3f}, {err[1]:.3f}, {err[2]:.1e}')
S0t = T(rng.normal(size=(3, 5))); kt, vt = T(kv), T(vv)
for nm, tgt in (('adding', vt), ('delta rule', .7 * (vt - S0t @ kt))):
    Sv = (S0t + torch.outer(tgt, kt)).requires_grad_(); g, = torch.autograd.grad(((Sv - S0t) ** 2).sum() - 2 * (Sv @ kt) @ tgt, Sv); ok(f'small search: the slope is 0 at the result of {nm}', g, torch.zeros(3, 5))
al = .9; ok('forget gate: loop = sum with powers', __import__('functools').reduce(lambda s, v: al * s + v, [3., 1, 4, 1, 5]), sum(al ** (4 - i) * v for i, v in enumerate([3., 1, 4, 1, 5])))
ok('0.9^10, 0.9^50, 0.999^500', [.9 ** 10, .9 ** 50, .999 ** 500], [.35, .005, .61], r2); ok('half-life for 0.9, 0.99, 0.999', [math.log(2) / -math.log(x) for x in (.9, .99, .999)], [6.6, 69, 693], .5); ok('sum of 1 + a + a^2 + ...', [sum(x ** i for i in range(40000)) for x in (.9, .99, .999)], [10, 100, 1000])
am = .99; ok('forgetting: squared leaks of older facts add to a^2 / (1 - a^2)', sum(am ** (2 * m) for m in range(1, 5000)), am ** 2 / (1 - am ** 2)); ok('error of the newest fact, 0.99, d = 64', math.sqrt(am ** 2 / (1 - am ** 2) / 64), .88, r2)
uk = ux[:300000].reshape(300, 1000, 64); uv = rng.normal(size=(300, 1000, 32)) / math.sqrt(32); wt = am ** np.arange(999, -1, -1); cr = np.einsum('ab,abc->ac', wt[:-1] * np.einsum('abc,ac->ab', uk[:, :-1], uk[:, -1]), uv[:, :-1]); ok('measured with 300 memories of 1,000 random facts', math.sqrt((cr ** 2).sum(1).mean()), .88, .04)
ok('gated step by hand', [.5 * 4 * (1 - .5) + .5 * 10, (.5 * 4) + .5 * (10 - .5 * 4)], [6, 6])
Sg = al * S0; ok('Gated DeltaNet: forget then correct = one formula', Sg + be_ * np.outer(vv - Sg @ kv, kv), al * S0 @ (np.eye(5) - be_ * np.outer(kv, kv)) + be_ * np.outer(vv, kv))
sp = lambda x: math.log1p(math.exp(x)); ok('gate from softplus at -4 and 3', [sp(-4), math.exp(-sp(-4)), sp(3), math.exp(-sp(3))], [.018, .98, 3.05, .05], r2); ok('with e^A = 1 the gate is a sigmoid', [math.exp(-sp(x)) for x in (-4, 0, 3)], [1 / (1 + math.exp(x)) for x in (-4, 0, 3)])
Da = np.array([.9, .1]); Sk = np.array([10., 10]) * Da; ok('KDA: one gate for each channel', Sk, [9, 1]); ok('KDA: then correct with key (1, 0), value 5, beta 0.5', Sk + .5 * (5 - Sk[0]) * np.array([1, 0]), [7, 1]); ok('S Diag(a) scales columns', S0 @ np.diag(np.arange(5.)), S0 * np.arange(5.))
lam_, dt, u_, s0 = .5, .8, 3., 2.; steps = 400000; x_ = s0
for _ in range(steps): x_ += dt / steps * (-lam_ * x_ + u_)
ok('s\' = -a s + u, solved in small steps = closed form', math.exp(-lam_ * dt) * s0 + (1 - math.exp(-lam_ * dt)) / lam_ * u_, x_, 1e-5); ok('its numbers', [math.exp(-.4), (1 - math.exp(-.4)) / .5, x_], [.670, .659, 3.319], r3)
Ac = -np.eye(3) * .4 + rng.normal(size=(3, 3)) * .2; Bc, xs = rng.normal(size=(3, 1)), rng.normal(size=3); dl = .6; w, Pm = np.linalg.eig(Ac); eA = (Pm * np.exp(dl * w) @ np.linalg.inv(Pm)).real; st = xs.copy()
for _ in range(20000):
    f = lambda y: Ac @ y + Bc[:, 0] * 1.3; h = dl / 20000; k1 = f(st); st = st + h * f(st + h / 2 * k1)
ok('matrix form of the step (zero-order hold)', eA @ xs + np.linalg.inv(Ac) @ (eA - np.eye(3)) @ Bc[:, 0] * 1.3, st, 1e-8)

# the three scenes
sh3 = [softmax([2, 1, 0], t) for t in (.25, 1, 5)]; ok('scene: shares for the scores 2, 1, 0 at 0.25, 1 and 5', sh3, [[.982, .018, .000], [.665, .245, .090], [.402, .329, .269]], r3); ok('scene: e to the entropy', [math.exp(H(x)) for x in sh3], [1.10, 2.30, 2.96], r2)
pos = lambda i: np.array([math.sin(i * math.pi / 6), math.cos(i * math.pi / 6)]); dg = [(np.array([1, 0]) + pos(j + 2)) @ (np.array([1, 0]) + pos(j)) for j in range(10)]; ok('scene: added waves, 2 places apart, lowest and highest score', [min(dg), max(dg)], [-.23, 3.23], r2)

print(f'\n{N[0]} checks, {N[0] - len(BAD)} ok, {len(BAD)} failed' + (': ' + '; '.join(BAD) if BAD else ''))
json.dump({'checks': N[0], 'failed': BAD, 'results': OUT}, open(os.path.join(HERE, 'results/part6_check.json'), 'w'), indent=1, default=float)
sys.exit(bool(BAD))
