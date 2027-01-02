"""Why a round cloud? Checks for the page jepa-why-a-gaussian. Simulation with numpy, about 20 seconds on a CPU.

1. A linear probe on a round and on a stretched cloud with the same total variance: bias (ridge) and variance (least squares).
2. What the variance result does not say: the prediction error on new points of the same cloud.
3. A k-NN probe in one dimension: the squared bias for four laws with variance 1, against the formula of the paper.
"""
import numpy as np
from common import Log, save

log, out, rng = Log('g3_gaussian'), {}, np.random.default_rng(0)
N, SIGMA, RIDGE, REPEATS = 100, 1.0, 10.0, 20000
CLOUDS = {'round': (1.0, 1.0), 'stretched': (1.9, 0.1)}


def design(var):
    """N points in 2-D with mean 0 whose Z'Z is exactly N * diag(var): the hand example, without sampling noise in the cloud."""
    z = rng.standard_normal((N, 2)); q, _ = np.linalg.qr(z - z.mean(0))
    return q * np.sqrt(N * np.array(var))


log(f'1. LINEAR PROBE: {N} labelled points, noise {SIGMA}, weight decay {RIDGE:.0f}, {REPEATS} label sets')
log(f'{"cloud":<11}{"eigenvalues of ZTZ":<20}{"task along":<12}{"ridge keeps":<13}{"bias":<8}')
for name, var in CLOUDS.items():
    Z, lam = design(var), N * np.array(var)
    r = out[name] = dict(eig=lam.tolist(), bias=[], keeps=[])
    for axis in (0, 1):
        beta = np.eye(2)[axis]
        y = (Z @ beta)[:, None] + SIGMA * rng.standard_normal((N, REPEATS))
        fit = np.linalg.solve(Z.T @ Z + RIDGE * np.eye(2), Z.T @ y)
        keeps = float(fit[axis].mean()); bias = float(np.linalg.norm(fit.mean(1) - beta))
        r['keeps'].append(keeps); r['bias'].append(bias)
        log(f'{name:<11}{str(lam.round(1).tolist()):<20}{"axis " + str(axis + 1):<12}{keeps:<13.3f}{bias:<8.3f}')
log('')
log(f'{"cloud":<11}{"variance of the weights":<26}{"formula":<10}{"error on new points":<21}{"formula 2/N":<10}')
for name, var in CLOUDS.items():
    Z, beta = design(var), np.array([1.0, 1.0])
    y = (Z @ beta)[:, None] + SIGMA * rng.standard_normal((N, REPEATS))
    fit = np.linalg.lstsq(Z, y, rcond=None)[0]
    total = float(fit.var(1).sum()); formula = SIGMA ** 2 * sum(1 / (N * v) for v in var)
    new = rng.standard_normal((REPEATS, 2)) * np.sqrt(var)          # one new point of the same cloud for each probe
    err = float((((fit.T - beta) * new).sum(1) ** 2).mean())
    ridge = [sum(v * ((RIDGE * (a == j)) ** 2 + SIGMA ** 2 * N * v) / (N * v + RIDGE) ** 2 for a, v in enumerate(var)) for j in (0, 1)]
    out[name].update(var=total, var_formula=formula, pred=err, ridge_pred=ridge)
    log(f'{name:<11}{total:<26.4f}{formula:<10.4f}{err:<21.4f}{2 / N:<10.4f}')

for name in CLOUDS: log(f'{name:<11}with weight decay {RIDGE:.0f}, error on new points by formula: task along axis 1 {out[name]["ridge_pred"][0]:.4f}, axis 2 {out[name]["ridge_pred"][1]:.4f}')

log('')
log('2. NEIGHBOURS WITHIN A RADIUS r, ONE DIMENSION: task y = z, every law has variance 1')
g = np.linspace(-12, 12, 2_400_001); dx = g[1] - g[0]
s = np.sqrt(3) / np.pi
LAWS = {'Gaussian': np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi),
        'logistic': np.exp(-np.abs(g) / s) / (s * (1 + np.exp(-np.abs(g) / s)) ** 2),
        'Laplace': np.exp(-np.sqrt(2) * np.abs(g)) / np.sqrt(2),
        'flat box': (np.abs(g) <= np.sqrt(3)) / (2 * np.sqrt(3))}
RADII = [0.1, 0.2, 0.4, 0.8]
FISHER = {'Gaussian': 1.0, 'logistic': np.pi ** 2 / 9, 'Laplace': 2.0, 'flat box': None}


def squared_bias(p, r):
    """Integral of bias(q)^2 p(q): the mean of z over the neighbours within r, minus q."""
    k = int(round(r / dx)); c0 = np.concatenate([[0], np.cumsum(p)]); c1 = np.concatenate([[0], np.cumsum(p * g)])
    lo, hi = np.clip(np.arange(len(g)) - k, 0, len(g)), np.clip(np.arange(len(g)) + k + 1, 0, len(g))
    mass = c0[hi] - c0[lo]
    bias = np.where(mass > 1e-9, (c1[hi] - c1[lo]) / np.maximum(mass, 1e-300) - g, 0)
    return float((bias ** 2 * p).sum() * dx)


out['knn'] = dict(radii=RADII, laws={})
log(f'{"law":<11}{"Fisher J":<10}' + ''.join(f'r = {r:<8}' for r in RADII) + '  (squared bias divided by r^4 / 9)')
for name, p in LAWS.items():
    assert abs((p * g * g).sum() * dx - 1) < 2e-3, name
    row = [squared_bias(p, r) / (r ** 4 / 9) for r in RADII]
    out['knn']['laws'][name] = dict(J=FISHER[name], ratio=row)
    log(f'{name:<11}{"none" if FISHER[name] is None else format(FISHER[name], ".3f"):<10}' + ''.join(f'{v:<12.3f}' for v in row))
i = int(np.argmin(np.abs(g - 1))); k = int(round(0.3 / dx)); w = slice(i - k, i + k + 1)
out['hand'] = dict(q=1, r=0.3, bias=float((LAWS['Gaussian'][w] * g[w]).sum() / LAWS['Gaussian'][w].sum() - 1), formula=-0.3 ** 2 / 3)
log('')
log(f'One question at q = 1, radius 0.3, Gaussian: bias {out["hand"]["bias"]:.4f}, formula r^2/3 * slope of log p = {out["hand"]["formula"]:.4f}')

# a task with a bend: slope sqrt(2) cos(U + 12 sin x) with a random U. Mean 0 and the same average size everywhere, so the theorem's prior holds.
two = (np.exp(-(g - .5 ** .5) ** 2) + np.exp(-(g + .5 ** .5) ** 2)) / (2 * np.sqrt(np.pi))      # two humps, variance 1
out['wavy'] = {}
log('\n3. A WAVY TASK: squared bias / (r^4 / 9) for a tiny radius = J + 36 * mean of cos(x)^2')
for name, p in (('Gaussian', LAWS['Gaussian']), ('two humps', two)):
    J = float((np.gradient(p, dx) ** 2 / np.maximum(p, 1e-300)).sum() * dx); bend = float(36 * (np.cos(g) ** 2 * p).sum() * dx)
    out['wavy'][name] = dict(J=J, total=J + bend); log(f'{name:<11}J = {J:.3f}   with the bend {J + bend:.2f}')
save('g3_gaussian', out)
