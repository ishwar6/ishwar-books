"""Rebuild the numbers, or predict across two views? Both methods may keep only 2 of 20 numbers.

World: 2 numbers are the signal and 18 are clutter. Two views of the same thing share the signal.
Rebuild keeps the 2 directions with the most variance (PCA, the best linear autoencoder).
Predict keeps the 2 directions in which one view tells most about the other (CCA, the best linear joint embedding)."""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "3"); os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
from common import Log, save

log = Log('g8_noise')
N, SIG, CLUT = 4000, 2, 18


def world(rng, clutter, shared):
    """`shared`: is the clutter the same in both views, like a background that never changes?"""
    s = rng.normal(0, 1, (N, SIG))
    n1 = rng.normal(0, clutter, (N, CLUT))
    n2 = n1.copy() if shared else rng.normal(0, clutter, (N, CLUT))
    mix = np.linalg.qr(rng.normal(size=(SIG + CLUT,) * 2))[0]      # hide which number is which
    small = lambda: 0.3 * rng.normal(size=(N, SIG))                # the signal itself is seen with a little error
    return s, n1, np.c_[s + small(), n1] @ mix, np.c_[s + small(), n2] @ mix


def rebuild(x, y):
    w, v = np.linalg.eigh(np.cov(x.T))
    return x @ v[:, -2:]


def predict(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    w, v = np.linalg.eigh(x.T @ x / N)
    white = v / np.sqrt(w) @ v.T
    wy, vy = np.linalg.eigh(y.T @ y / N)
    u, _, _ = np.linalg.svd(white @ (x.T @ y / N) @ (vy / np.sqrt(wy) @ vy.T))
    return x @ white @ u[:, :2]


def read(z, target):
    """R2 of a linear probe: 1 = the target can be read, 0 = it is gone."""
    a, b = np.c_[z, np.ones(N)][:N // 2], np.c_[z, np.ones(N)][N // 2:]
    w = np.linalg.lstsq(a, target[:N // 2], rcond=None)[0]
    t = target[N // 2:]
    return max(0.0, 1 - ((b @ w - t) ** 2).sum() / ((t - t.mean(0)) ** 2).sum())


out = {'levels': [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], 'seeds': 5}
for name, shared in (('fresh', False), ('shared', True)):
    log(f'clutter {"is the same in both views" if shared else "is new in every view"}: how well can the signal be read (R2)?')
    log('clutter size | rebuild | predict')
    rows = []
    for c in out['levels']:
        r = []
        for seed in range(5):
            s, n1, x, y = world(np.random.default_rng(seed), c, shared)
            r.append([read(rebuild(x, y), s), read(predict(x, y), s)])
        m, sd = np.mean(r, 0), np.std(r, 0)
        rows.append({'clutter': c, 'rebuild': m[0], 'predict': m[1], 'rebuild_sd': sd[0], 'predict_sd': sd[1]})
        log(f'{c:12.2f} | {m[0]:4.2f} ±{sd[0]:.2f} | {m[1]:4.2f} ±{sd[1]:.2f}')
    out[name] = rows

log('now the thing we want is one strong number that is new in every view, like a small bleed in one scan (clutter size 3)')
r = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    s = rng.normal(0, 1, (N, SIG)); spot = rng.normal(0, 3, (N, 1)); other = rng.normal(0, 3, (N, 1))
    mix = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    e = lambda: 0.3 * rng.normal(size=(N, SIG))
    x, y = np.c_[s + e(), spot] @ mix, np.c_[s + e(), other] @ mix
    r.append([read(rebuild(x, y), spot), read(predict(x, y), spot)])
m, sd = np.mean(r, 0), np.std(r, 0)
out['spot'] = {'rebuild': m[0], 'predict': m[1], 'rebuild_sd': sd[0], 'predict_sd': sd[1]}
log(f'read the spot: rebuild {m[0]:.2f} ±{sd[0]:.2f}, predict {m[1]:.2f} ±{sd[1]:.2f}')
save('g8_noise', out)
