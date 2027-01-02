"""Every worked example of pages 5 to 10, calculated. Nothing is trained here.
run: ~/.venvs/attn/bin/python code/jepa/g2_hand.py      writes results/g2_hand.json and g2_hand_stdout.txt"""
import numpy as np
from common import Log, save
log, R = Log('g2_hand'), {}
def put(k, v):
    v = np.round(np.asarray(v, float), 6).tolist(); R[k] = v; log(f'{k:34s} {v}')
ln, e = np.log, np.exp
def lse(E, b): return -ln(e(-b * np.asarray(E, float)).sum()) / b
def soft(x): x = np.asarray(x, float); x = e(x - x.max()); return x / x.sum()
def rank(v): p = np.asarray(v, float) / np.sum(v); p = p[p > 0]; return e(-(p * ln(p)).sum())

log('--- page 5: E(x, y) = (y^2 - x)^2')
Y = np.array([-2, -1, 0, 1, 2.])
for x in (0, 1, 4): put(f'energy_x{x}', (Y ** 2 - x) ** 2)
put('mean_answer_x1', [(0 ** 2 - 1) ** 2])
y, path = .4, [.4]                                       # inference by gradient: dE/dy = 4 y (y^2 - x)
for _ in range(8): y -= .1 * 4 * y * (y * y - 1); path.append(y)
put('roll_from_0.4', path); put('roll_energy', [(v * v - 1) ** 2 for v in path])

log('--- page 6')
E1 = (Y ** 2 - 1) ** 2
for b in (.1, 1, 5): put(f'gibbs_x1_beta{b}', soft(-b * E1))
put('Z_x1', [e(-E1).sum()])
put('F_12', [lse([1, 2], b) for b in (1, 3, 10)]); put('F_11', [lse([1, 1], b) for b in (1, 3, 10)])
E = np.array([1, 2, 3.]); P = soft(-E); g = np.array([1, 0, 0]) - P; E2 = E - .5 * g
put('nll_P', P); put('nll_loss', [E[0] + ln(e(-E).sum())]); put('nll_grad', g); put('nll_E_after', E2); put('nll_P_after', soft(-E2)); put('nll_loss_after', [E2[0] + ln(e(-E2).sum())])
def ellipse(y, r=(2, 1), n=200001): z = np.linspace(0, 2 * np.pi, n); return ((y[0] - r[0] * np.sin(z)) ** 2 + (y[1] - r[1] * np.cos(z)) ** 2).min()
put('ellipse_F', [ellipse(p) for p in ((3, 0), (2, 0), (0, 0), (0, 3))])
put('pixels_grid', [256 ** 2, 3 * 8 * 8 * np.log10(256)])  # two grey pixels; log10 of the number of 8x8 colour pictures

log('--- page 7: three batches of four points')
sq = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1.]]); line = np.array([[1, 1], [1, 1], [-1, -1], [-1, -1.]]); speck = .001 * sq; slim = sq * [1.5, .5]
for n, Z in (('square', sq), ('line', line), ('speck', speck), ('slim', slim)):
    Z = Z - Z.mean(0); s = np.linalg.svd(Z, compute_uv=False); lam = s ** 2
    put(f'{n}_std', Z.std(0, ddof=1)); put(f'{n}_singular', s); put(f'{n}_rankme', [rank(np.maximum(s, 1e-15))]); put(f'{n}_part', [lam.sum() ** 2 / (lam ** 2).sum()])
put('lidar_ratios', [1 / .01, 1 / 1]); put('lidar', [rank([100, 1])]); put('lidar_rankme', [rank(np.sqrt([1.01, 2]))])
put('alpha', [-(ln(1 / 4) - ln(1)) / (ln(4) - ln(1)), -(ln(1 / 16)) / ln(4)])
put('pair_loss_constant', [0])

log('--- page 8')
put('nce_pos1_neg00', [-ln(e(1) / (e(1) + 2))]); put('nce_collapsed', [ln(3)]); put('nce_shares', soft([1, 0, 0]))
for t in (1, .1): s = np.array([1, .8, 0]) / t; q = soft(s); put(f'nce_hard_tau{t}', [-ln(q[0]), *q, q[1] / (q[1] + q[2])])
put('simclr_collapsed_4096', [ln(2 * 4096 - 1)])
put('moco_collapsed', [ln(65537)])
S = np.array([[2, 0], [1, 0.]]); Q = e(S)                 # rows: images, columns: prototypes, epsilon = 1
put('swav_plain', np.stack([soft(r) for r in S]))
for _ in range(50): Q = Q / Q.sum(0) ; Q = Q / Q.sum(1, keepdims=True)
put('swav_balanced', Q)
Q3 = e(S)
for _ in range(3): Q3 = Q3 / Q3.sum(0); Q3 = Q3 / Q3.sum(1, keepdims=True)
put('swav_three_rounds', Q3)
L = np.array([[4, 0], [6, 0.]]); put('dino_plain', np.stack([soft(r) for r in L])); put('dino_center', L - L.mean(0)); put('dino_center_soft', np.stack([soft(r) for r in L - L.mean(0)])); put('dino_sharp', np.stack([soft(r / .1) for r in L - L.mean(0)]))

log('--- page 9')
def terms(Z):
    Z = Z - Z.mean(0); d = Z.shape[1]; C = Z.T @ Z / (len(Z) - 1); S = np.sqrt(np.diag(C) + 1e-4)
    return [np.maximum(0, 1 - S).mean(), ((C - np.diag(np.diag(C))) ** 2).sum() / d, *S, C[0, 1]]
for n, Z in (('square', sq), ('line', line), ('speck', speck)): put(f'vic_{n}', terms(Z))
mix = np.array([[1, .6], [1, -.2], [-1, .2], [-1, -.6]]); put('vic_mix', terms(mix)); v, c = terms(mix)[:2]
put('vic_mix_total', [25 * .09, 25 * 2 * v, 2 * c, 25 * .09 + 50 * v + 2 * c])
def barlow(Z, lam=.005): Z = Z - Z.mean(0); n = Z / np.sqrt((Z ** 2).sum(0)); C = n.T @ n; return [*C.flatten(), ((1 - np.diag(C)) ** 2).sum(), lam * ((C - np.diag(np.diag(C))) ** 2).sum()]
for n, Z in (('square', sq), ('line', line), ('speck', speck), ('mix', mix)): put(f'barlow_{n}', barlow(Z))
put('barlow_pairs_8192', [8192 * 8191, .005 * 8192 * 8191])
put('scale_rest', [min(1, 1 / (2 * r)) for r in (.1, .5, .8)])
for s in (.5, .8): put(f'scale_loss_{s}', [2 * .8 * s * s + 2 * max(0, 1 - s)])
put('scale_loss_0_.625_1', [2 * .8 * s * s + 2 * max(0, 1 - s) for s in (0, .625, 1)])
par = np.array([[-1, 1], [0, -2], [1, 1.]]); put('parabola_cov', [(par[:, 0] * par[:, 1]).sum() / 2])
save('g2_hand', R)
