"""The learning rule of 1958 on two jobs: the AND table, and cards marked on the left or on the right (the public demonstration of July 1958)."""
import numpy as np
from h1_common import Log, save
log = Log('h1_perceptron')


def step(z): return 1 if z > 0 else 0


log('== 1. AND, all weights start at 0, learning rate 1')
X, T = [(0, 0), (0, 1), (1, 0), (1, 1)], [0, 0, 0, 1]
w, b, rounds = [0, 0], 0, []
for r in range(1, 20):
    wrong = 0
    for x, t in zip(X, T):
        e = t - step(w[0] * x[0] + w[1] * x[1] + b)
        wrong += e != 0
        w = [w[0] + e * x[0], w[1] + e * x[1]]; b += e
    rounds.append([r, wrong, *w, b])
    log(f'round {r}: {wrong} mistakes   w1 = {w[0]:>2}  w2 = {w[1]:>2}  b = {b:>2}')
    if not wrong: break
log('check:', '  '.join(f'{x} -> {step(w[0]*x[0]+w[1]*x[1]+b)}' for x in X))

log('\n== 2. Cards of 20 x 20 dots with one 4 x 4 mark, left half or right half')
N, runs, curve = 20, 200, np.zeros(101)
rng = np.random.default_rng(1958)


def card():
    right = int(rng.integers(2)); c = np.zeros((N, N)); r = rng.integers(N - 3)
    k = rng.integers(7) + (10 if right else 0); c[r:r + 4, k:k + 4] = 1     # the mark stays inside its half
    return c.ravel(), right


test = [card() for _ in range(1000)]
TX, TY = np.array([c for c, _ in test]), np.array([y for _, y in test])
acc = np.zeros((runs, 101)); first = None
for s in range(runs):
    w, b = np.zeros(N * N), 0.0
    for n in range(101):
        acc[s, n] = ((TX @ w + b > 0).astype(int) == TY).mean()
        x, t = card(); e = t - step(x @ w + b); w = w + e * x; b += e
    if s == 0: first = w.reshape(N, N)
m = acc.mean(0)
for n in (0, 5, 10, 25, 50, 100):
    log(f'after {n:>3} cards: {m[n]:.1%} of 1,000 new cards right')
log(f'(mean of {runs} perceptrons, each with its own random cards)')
save('h1_perceptron', dict(and_rounds=rounds, acc=[round(float(v), 4) for v in m], lo=[round(float(v), 4) for v in np.quantile(acc, .1, 0)],
                           hi=[round(float(v), 4) for v in np.quantile(acc, .9, 0)], weights=first.astype(int).tolist()))
