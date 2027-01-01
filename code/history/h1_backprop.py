"""Backpropagation by hand: first the two-weight example of the page, then a small network that learns XOR."""
import numpy as np
from h1_common import Log, save
log = Log('h1_backprop')
x, w1, w2, t, eta = 1, 2, 3, 5, 0.05
h = w1 * x; y = w2 * h; L = (y - t) ** 2; loss0 = L
g1, g2 = 2 * (y - t) * w2 * x, 2 * (y - t) * h
log('== Two weights'); log(f'forward : h = {h}, y = {y}, loss = {L}'); log(f'backward: dL/dw1 = {g1}, dL/dw2 = {g2}')
n1, n2 = w1 - eta * g1, w2 - eta * g2
log(f'new weights {n1:.2f} and {n2:.2f}: y = {n1 * n2 * x:.2f}, loss = {(n1 * n2 * x - t) ** 2:.4f}')
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float); T = np.array([[0], [1], [1], [0]], float)
sig = lambda z: 1 / (1 + np.exp(-z))


def grads(p):
    W, b, V, c = p; H = sig(X @ W + b); Y = sig(H @ V + c); dY = 2 * (Y - T) * Y * (1 - Y) / 4; dH = (dY @ V.T) * H * (1 - H)
    return ((Y - T) ** 2).mean(), [X.T @ dH, dH.sum(0), H.T @ dY, dY.sum(0)], H, Y


def init(seed, k=2):
    r = np.random.default_rng(seed); return [r.normal(0, 1, (2, k)), r.normal(0, 1, k), r.normal(0, 1, (k, 1)), r.normal(0, 1, 1)]


p = init(3); L0, G, _, _ = grads(p); gap = 0
for a, g in zip(p, G):
    for i in np.ndindex(a.shape):
        o = a[i]; a[i] = o + 1e-5; up = grads(p)[0]; a[i] = o - 1e-5; dn = grads(p)[0]; a[i] = o; gap = max(gap, abs((up - dn) / 2e-5 - g[i]))
log(f'\n== XOR with two hidden neurons (9 weights and biases)'); log(f'backpropagation against a nudge of each weight: largest gap {gap:.0e}')
solved, show = 0, None
for s in range(100):
    p = init(s); hist = []
    for n in range(5001):
        L, G, H, Y = grads(p)
        if n % 50 == 0: hist.append(float(L))
        for a, g in zip(p, G): a -= 5 * g
    ok = bool((np.abs(Y - T) < .5).all()); solved += ok
    if ok and show is None: show = dict(seed=s, hist=hist, H=H.round(2).tolist(), Y=Y.round(3).ravel().tolist())
log(f'first run that works (seed {show["seed"]}): loss ' + ' -> '.join(f'{show["hist"][i]:.4f}' for i in (0, 10, 20, 100)) + ' after 0, 500, 1,000, 5,000 steps')
for a, hh, yy in zip(X.astype(int).tolist(), show['H'], show['Y']): log(f'  input {a}  hidden {hh[0]:.2f} {hh[1]:.2f}  output {yy:.3f}')
log(f'{solved} of 100 random starts learn XOR within 5,000 steps')
save('h1_backprop', dict(hand=[h, y, loss0, g1, g2, round(n1, 2), round(n2, 2), round(n1 * n2, 2), round((n1 * n2 - t) ** 2, 4)], gap=gap, solved=solved, **show))
