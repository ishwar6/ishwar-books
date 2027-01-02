"""Page 37, the maths of learning: every worked number of the page, from one batch of four balls with two looks.
Run: ~/.venvs/attn/bin/python code/jepa/g9_learning.py   (a second, CPU, numpy only)"""
import math
import numpy as np
from common import Log, save
say, R = Log('g9_learning'), {}

G = np.array([[1, 1], [1, 0], [-1, 0], [-1, -1.]])               # the guesses: look one, balls A to D
S = np.array([[1, .5], [1, -.5], [-1, .5], [-1, -.5]])           # the targets: look two
N, d = G.shape
T17 = np.linspace(0, 3, 17)
trap = getattr(np, "trapezoid", None) or np.trapz

# ---- 1 to 4: energy, Gibbs, free energy, InfoNCE
E = ((G[:, None] - S[None]) ** 2).sum(-1)                         # row: a guess, column: a target
P = np.exp(-E); P /= P.sum(1, keepdims=True)
F = -np.log(np.exp(-E).sum(1))                                   # free energy of all four candidates, beta = 1
nce = np.diag(E) - F
R['energies'], R['gibbs'], R['free'], R['nce'] = E.tolist(), P.tolist(), F.tolist(), nce.tolist()
R['nce_mean'], R['nce_collapsed'] = nce.mean(), math.log(N)
say('energies\n', E); say('Gibbs shares\n', P.round(4)); say('free energy', F.round(3), ' InfoNCE', nce.round(3), 'mean', round(nce.mean(), 3), ' collapsed', round(math.log(N), 3))
z = [-.5, .5]                                                    # a latent variable that moves the second number
Fz = np.array([[min(((g + [0, k] - s) ** 2).sum() for k in z) for s in S] for g in G])
R['latent'] = Fz.tolist(); say('free energy with z = -1/2 or +1/2\n', Fz)

# ---- 5 to 8: VICReg and Barlow Twins
inv = ((G - S) ** 2).sum(1).mean()
std = lambda X: X.std(0, ddof=1)
var = lambda X: np.maximum(0, 1 - np.sqrt(X.var(0, ddof=1) + 1e-4)).mean()
def cov(X):
    C = np.cov(X.T); return C, (C ** 2).sum() / d - (np.diag(C) ** 2).sum() / d
R['vicreg'] = dict(inv=inv, std=[std(G).tolist(), std(S).tolist()], var=[var(G), var(S)], C=[cov(G)[0].tolist(), cov(S)[0].tolist()], cov=[cov(G)[1], cov(S)[1]])
parts = [25 * inv, 25 * (var(G) + var(S)), cov(G)[1] + cov(S)[1]]
R['vicreg']['parts'], R['vicreg']['loss'] = parts, sum(parts)
B = (G.T @ S) / np.sqrt(np.outer((G ** 2).sum(0), (S ** 2).sum(0)))
bt = [((1 - np.diag(B)) ** 2).sum(), .005 * ((B ** 2).sum() - (np.diag(B) ** 2).sum())]
R['barlow'] = dict(C=B.tolist(), parts=bt, loss=sum(bt))
say('invariance', inv, ' std', std(G).round(3), std(S).round(3), ' var', round(var(G), 4), round(var(S), 4), ' cov', round(cov(G)[1], 4), round(cov(S)[1], 4))
say('VICReg', np.round(parts, 3), '=', round(sum(parts), 2)); say('Barlow\n', B.round(3), np.round(bt, 4), '=', round(sum(bt), 4))

# ---- 9: the slow copy. A student that walks by v each step is followed at a distance of v m / (1 - m)
m = .996; lag = 0
for _ in range(5000): lag = m * (lag + 1)
R['ema'] = dict(lag=lag, formula=m / (1 - m), half=math.log(.5) / math.log(m)); say('lag of the copy in steps', round(lag, 1), ' half-life', round(R['ema']['half'], 1))

# ---- 10: one linear layer and one predictor for each number. a = mean of x1^2, b = mean of x1 x2, c = mean of x2^2
R['linear'] = {}
def run(a, b, c, eta, p=1., w=1., dt=.01, steps=40000, predictor=True, sg=True):
    for _ in range(steps):
        r = a * p - b
        dp = -(w * w * r) - eta * p if predictor else 0
        dw = -(p * w * r) - eta * w if sg else -w * (a * p * p - 2 * b * p + c) - eta * w
        p, w = p + dt * dp, w + dt * dw
    return p, w
for j in range(2):
    a, b, c = (G[:, j] ** 2).mean(), (G[:, j] * S[:, j]).mean(), (S[:, j] ** 2).mean()
    at = lambda eta: [(b + k * math.sqrt(b * b - 4 * a * eta)) / (2 * a) for k in (-1, 1)] if b * b >= 4 * a * eta else None
    q = R['linear'][f'number {j + 1}'] = dict(a=a, b=b, c=c, best=b / a, cliff=b * b / (4 * a), rest={str(e): at(e) for e in (0, .02, .1)},
        ends={str(e): run(a, b, c, e) for e in (0, .02, .1)}, no_predictor_rate=2 * (b - a), no_sg_rate=-2 * (c - b * b / a))
    say(f'number {j + 1}:', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in q.items()})

# ---- 11: why round. Ridge with gamma = 1, and the trace that appears twice
A = G.T @ G
lam = np.linalg.eigvalsh(A)
round_ = np.trace(A) / d
Sig = A / N
R['round'] = dict(strengths=lam.tolist(), learned=(lam / (lam + 1)).tolist(), round_learned=round_ / (round_ + 1), shake=np.trace(np.linalg.inv(A)), round_shake=d / round_,
                  trace_inv=np.trace(np.linalg.inv(Sig)), bound=d * d / np.trace(Sig))
say('strengths', lam.round(3), 'learned', (lam / (lam + 1)).round(3), 'round', R['round']['round_learned'], ' weights shake', R['round']['shake'], 'against', round(R['round']['round_shake'], 3), ' trace of the inverse covariance', R['round']['trace_inv'], '>=', round(R['round']['bound'], 3))

# ---- 12 and 13: average arrows and SIGReg
bell = lambda t: np.exp(-t * t / 2)
def ep(x, t=T17):
    gap = (np.cos(np.outer(x, t)).mean(0) - bell(t)) ** 2 + np.sin(np.outer(x, t)).mean(0) ** 2
    return 2 * len(x) * trap(gap * bell(t), t)
four = np.arange(4.)
R['arrows'] = {f'number {j + 1}': [float(np.cos(t * G[:, j]).mean()) for t in four] for j in range(2)}
def sigreg(X, K=3600):
    ang = np.arange(K) * math.pi / K
    return float(np.mean([ep(X @ [math.cos(a), math.sin(a)]) for a in ang]))
R['ep'] = dict(hand=[ep(G[:, j], four) for j in range(2)], code=[ep(G[:, j]) for j in range(2)], collapsed_hand=ep(np.zeros(4), four), collapsed=ep(np.zeros(4)),
               exact_factor=math.sqrt(2 * math.pi) * (1 - math.sqrt(2) + 1 / math.sqrt(3)), fair=math.sqrt(2 * math.pi) * (1 - 1 / math.sqrt(3)), all=[sigreg(G), sigreg(S)])
say('average arrow at t = 0, 1, 2, 3', {k: np.round(v, 4).tolist() for k, v in R['arrows'].items()}); say('Epps-Pulley', {k: np.round(v, 4).tolist() for k, v in R['ep'].items()})
k = math.sqrt(2 * math.pi) * (1 - 2 ** -1.5) * 2                  # the push near a collapse: k N delta
dl = 1e-3; R['push'] = dict(k=k, test=(ep(np.array([dl, -dl] * 2), np.linspace(0, 12, 4001)) - ep(np.zeros(4), np.linspace(0, 12, 4001))) / (-.5 * dl * dl * 4)); say('push near zero:', round(k, 2), '= measured', round(R['push']['test'], 2))

# ---- 14: LeJEPA with two views, lambda = 0.05
V = np.stack([G, S]); mu = V.mean(0)
agree = ((V - mu) ** 2).sum(-1).mean() / d
sig = np.mean(R['ep']['all'])
R['lejepa'] = dict(agree=agree, sigreg=sig, loss=.95 * agree + .05 * sig, collapsed=.05 * R['ep']['collapsed'], collapsed256=.05 * 64 * R['ep']['collapsed'])
rng = np.random.default_rng(0); R['ep']['fair4_above'] = float(np.mean([ep(rng.standard_normal(4)) > R['ep']['collapsed'] for _ in range(20000)])); say('fair samples of four points that score above the collapse:', round(R['ep']['fair4_above'], 3))
say('LeJEPA', {k: round(v, 4) for k, v in R['lejepa'].items()})

# ---- 15: I-JEPA. The four balls play the four patches of one block
norm = (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
e = np.abs(G - norm); smooth = np.where(e < 1, e * e / 2, e - .5)
R['ijepa'] = dict(paper=((G - S) ** 2).sum(), targets=norm.tolist(), errors=e.tolist(), cost=smooth.tolist(), code=smooth.mean()); say('I-JEPA: paper', R['ijepa']['paper'], ' normalised targets', norm.tolist(), ' code', R['ijepa']['code'])
save('g9_learning', R)
