"""Sophia: divide by the curvature, and never trust it too far.
1. the valley by hand   2. two ways to measure curvature without the full matrix   3. a letter model."""
from o3_common import *
log, R = Log('o3_curve'), {}

log('== the valley. Curvature is 1 for x and 20 for y. Sophia: lr 2, gamma 2, no averages: 2 clip(g / (2 h), 1)')
R['valley'] = {}
for n, fn, k in (('GD 0.09', lambda w, g, t, s: w - 0.09 * g, 3), ('Newton', lambda w, g, t, s: w - g / np.array([1., 20.]), 1), ('Sophia', lambda w, g, t, s: w - 2 * np.clip(g / np.array([1., 20.]) / 2, -1, 1), 8)):
    P = run(fn, k); R['valley'][n] = P.tolist(); log(f'{n:<8}' + '  '.join(f'({p[0]:.2f}, {p[1]:.2f})' for p in P[1:]) + f'   loss {f(P[-1]):.3g}')

log('\n== curvature from random signs: H = [[1, 2], [2, 20]], the diagonal is (1, 20)')
H = np.array([[1., 2.], [2., 20.]]); rng = np.random.default_rng(0); R['hutch'] = []
for n in (1, 10, 100, 10000):
    u = rng.standard_normal((n, 2)); e = (u * (u @ H)).mean(0); R['hutch'].append((n, *e)); log(f'{n:>6} draws: ({e[0]:.2f}, {e[1]:.2f})')

log('\n== a hillside: loss = x^4/4 - x^2/2, start x = 0.3, where the curvature is negative. Lowest points: -1 and 1')
g, h = (lambda x: x ** 3 - x), (lambda x: 3 * x * x - 1); R['hill'] = {}
for n, fn in (('Newton', lambda x: x - g(x) / h(x)), ('Sophia', lambda x: x - 0.3 * np.clip(g(x) / max(0.5 * h(x), 1e-12), -1, 1))):
    X = [0.3]
    for _ in range(6): X.append(float(fn(X[-1])))
    R['hill'][n] = X; log(f'{n:<8}' + '  '.join(f'{x:.3f}' for x in X))

log('\n== letter model, 400 steps, 5 learning rates on 2 seeds, then 3 new seeds')
R['AdamW'] = tune('AdamW', adam, [1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2], log, wd=0.1)      # the same runs as in o3_memory.py
for gam in (0.01, 0.05):
    n = f'Sophia-G, gamma {gam}'; R[n] = o = tune(n, sophia, [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3], log, curvature=True, gamma=gam, wd=0.1)
    log(f'{"":<22} weights that the clip leaves alone: {100 * np.mean(o["free"][:50]):.0f}% in steps 1 to 50, {100 * np.mean(o["free"][-50:]):.0f}% in the last 50')
save('o3_curve', R)
