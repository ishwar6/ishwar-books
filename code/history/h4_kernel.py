"""The kernel trick on a ring of points: a support vector machine trained from scratch (the dual problem, solved one pair at a time).
40 points in the middle (+1), 80 points in a ring (-1). First with the plain dot product, then with the kernel (a.b)^2."""
import numpy as np
from h4_common import Log, save
log = Log('h4_kernel'); rng = np.random.default_rng(0)
r = np.concatenate([rng.uniform(0, 1, 40), rng.uniform(1.6, 2.4, 80)]); a = rng.uniform(0, 2 * np.pi, 120)
X = np.stack([r * np.cos(a), r * np.sin(a)], 1); s = np.array([1] * 40 + [-1] * 80)


def svm(K, C=10.0, tol=1e-6, steps=200_000):
    """SMO: again and again take the two examples that break the rules most, and move their multipliers together."""
    al, g = np.zeros(len(s)), -np.ones(len(s))            # g = gradient of 1/2 a'Qa - sum(a), with Q = s s' K
    Q = np.outer(s, s) * K
    for _ in range(steps):
        v = -s * g; up = ((s > 0) & (al < C)) | ((s < 0) & (al > 0)); low = ((s > 0) & (al > 0)) | ((s < 0) & (al < C))
        i = np.where(up)[0][v[up].argmax()]; j = np.where(low)[0][v[low].argmin()]
        if v[i] - v[j] < tol: break
        d = (v[i] - v[j]) / max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        d = min(d, C - al[i] if s[i] > 0 else al[i], al[j] if s[j] > 0 else C - al[j])
        al[i] += s[i] * d; al[j] -= s[j] * d; g += d * (Q[:, i] * s[i] - Q[:, j] * s[j])
    return al, (v[i] + v[j]) / 2, v[i] - v[j]


log('120 points in a plane: 40 in the middle, 80 in a ring around them')
R = {}
for name, K in (('plain dot product a.b', X @ X.T), ('kernel (a.b)^2', (X @ X.T) ** 2)):
    al, b, gap = svm(K); f = (al * s) @ K + b; pred = np.where(f >= 0, 1, -1); sv = al > 1e-6
    log(''); log(f'== {name}'); log(f'right: {int((pred == s).sum())} of 120, support vectors: {int(sv.sum())}, called +1: {int((pred > 0).sum())}   (largest rule still broken: {gap:.1e})')
    R[name] = [int((pred == s).sum()), int(sv.sum())]
lift = lambda p: np.stack([p[:, 0] ** 2, np.sqrt(2) * p[:, 0] * p[:, 1], p[:, 1] ** 2], 1)
w = (al * s) @ lift(X); log(f'the border in the lifted space: {w[0]:+.2f} x1^2 {w[1]:+.2f} sqrt(2) x1 x2 {w[2]:+.2f} x2^2 {b:+.2f} = 0')
p, q = np.array([[1.0, 2.0]]), np.array([[3.0, 1.0]])
m = s * f; log(f'margins: the support vectors {m[sv].min():.3f} to {m[sv].max():.3f}, the nearest other point {m[~sv].min():.3f}')
log(''); log('== why it works: two points, a = (1, 2) and b = (3, 1)')
log(f'kernel in the plane:          (1*3 + 2*1)^2 = {((p @ q.T) ** 2).item():.0f}')
log(f'lifted to three numbers:      a -> {np.round(lift(p)[0], 3)}, b -> {np.round(lift(q)[0], 3)}')
log(f'dot product of the lifted:    {(lift(p) @ lift(q).T).item():.0f}')
save('h4_kernel', dict(R=R, w=w.tolist(), b=float(b), X=X.tolist(), s=s.tolist(), sv=[int(i) for i in np.where(sv)[0]]))
