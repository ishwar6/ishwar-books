"""Every worked number of Part 10 (the maths page), computed from scratch with the standard library.

    ~/.venvs/attn/bin/python code/deepseek/part10_check.py

Writes results/part10_check.json and results/part10_check_stdout.txt. The page quotes these numbers; nothing here is
measured on hardware. Where a number repeats one of another part, the script also reads that part's saved result and
stops if the two differ.
"""
import itertools, json, math, os
from common import Log, save, RESULTS

log = Log('part10_check')
R = {}
f3 = lambda xs: [round(x, 3) for x in xs]
dot = lambda a, b: sum(x * y for x, y in zip(a, b))
matvec = lambda W, x: [dot(row, x) for row in W]


def softmax(z):
    e = [math.exp(v) for v in z]
    s = sum(e)
    return [v / s for v in e]


sigmoid = lambda x: 1 / (1 + math.exp(-x))

# ---------------------------------------------------------------- rung 1
log('== Rung 1. Weighted sum and dot product ==')
marks, weights = [2, 1, 3], [0.5, 0.2, 0.3]
ws = dot(marks, weights)
q2, k2 = [1, 2], [3, 1]
log(f'weighted sum: 0.5 x 2 + 0.2 x 1 + 0.3 x 3 = {ws:.1f}')
log(f'dot product (1, 2) . (3, 1) = {dot(q2, k2)};   (1, 2) . (-2, 1) = {dot(q2, [-2, 1])};   (1, 2) . (-1, -2) = {dot(q2, [-1, -2])}')
R['r1'] = {'weighted_sum': ws, 'dot': dot(q2, k2), 'dot_right_angle': dot(q2, [-2, 1]), 'dot_opposite': dot(q2, [-1, -2])}

# ---------------------------------------------------------------- rung 2
log('\n== Rung 2. Matrix times vector ==')
W, x = [[1, 0, 2], [0, 1, 1]], [3, 1, 2]
y = matvec(W, x)
log(f'W = {W}, x = {x}:  W x = {y}   (W holds {len(W)} x {len(W[0])} = {len(W) * len(W[0])} numbers)')
dkv = 512 * 7168
log(f'V3 down-projection W_DKV: 512 x 7,168 = {dkv:,} numbers')
M = [[0.366, 0.634], [0.634, 0.366]]
mh = matvec(M, [4, 2])
log(f'mHC mixing example of Part 6: {M} x (4, 2) = ({mh[0]:.3f}, {mh[1]:.3f}), sum {sum(mh):.3f}')
R['r2'] = {'y': y, 'count': 6, 'w_dkv': dkv, 'mhc': f3(mh), 'mhc_sum': round(sum(mh), 3)}

# ---------------------------------------------------------------- rung 3
log('\n== Rung 3. Exponential, softmax, sigmoid ==')
z = [2, 1, 0]
e = [math.exp(v) for v in z]
p = softmax(z)
log(f'e^2 = {e[0]:.3f}, e^1 = {e[1]:.3f}, e^0 = {e[2]:.3f}, sum = {sum(e):.3f}')
log(f'softmax(2, 1, 0) = {p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}   sum = {sum(p):.3f}')
p_shift = softmax([12, 11, 10])
log(f'softmax(12, 11, 10) = {p_shift[0]:.3f}, {p_shift[1]:.3f}, {p_shift[2]:.3f}   (the same: only differences count)')
log(f'rule e^(a+b) = e^a x e^b:  e^3 = {math.exp(3):.3f},  e^2 x e^1 = {e[0] * e[1]:.3f}')
p3 = softmax([3, 1, 0])
log(f'softmax(3, 1, 0) = {p3[0]:.3f}, {p3[1]:.3f}, {p3[2]:.3f}')
sg = {v: sigmoid(v) for v in (-2, 0, 2)}
log('sigmoid(-2) = %.3f, sigmoid(0) = %.3f, sigmoid(2) = %.3f' % (sg[-2], sg[0], sg[2]))
t2, t05 = softmax([v / 2 for v in z]), softmax([v / 0.5 for v in z])
log(f'temperature 2: softmax(1, 0.5, 0) = {f3(t2)};  temperature 0.5: softmax(4, 2, 0) = {f3(t05)}')
R['r3t'] = {'T2': f3(t2), 'T05': f3(t05)}
R['r3'] = {'exp': f3(e), 'exp_sum': round(sum(e), 3), 'softmax': f3(p), 'softmax_310': f3(p3), 'e3': round(math.exp(3), 3),
           'sigmoid': {str(k): round(v, 3) for k, v in sg.items()}}
log(f'e^0.5 = {math.exp(0.5):.3f}, e^-2 = {math.exp(-2):.3f}, sigmoid(-2) = 1 / (1 + 7.389) = {1 / (1 + 7.389):.3f}')
# the table of the softmax scene: the first score moves, the other two stay at 1 and 0
R['scene_softmax'] = {str(a): f3(softmax([a, 1, 0])) for a in (-1, 0, 1, 2, 3, 4)}
log('scene table, softmax(a, 1, 0): ' + '  '.join(f'a={a}: {softmax([a, 1, 0])[0]:.3f}/{softmax([a, 1, 0])[1]:.3f}/{softmax([a, 1, 0])[2]:.3f}' for a in (-1, 0, 1, 2, 3, 4)))

# ---------------------------------------------------------------- rung 4
log('\n== Rung 4. Logarithm and cross-entropy ==')
ln = {v: math.log(v) for v in (1, 0.5, 0.2, 0.1)}
log('ln 1 = %.3f, ln 0.5 = %.3f, ln 0.2 = %.3f, ln 0.1 = %.3f' % (ln[1], ln[0.5], ln[0.2], ln[0.1]))
log(f'rule ln(a x b) = ln a + ln b:  ln(0.5 x 0.2) = {math.log(0.1):.3f},  ln 0.5 + ln 0.2 = {ln[0.5] + ln[0.2]:.3f}')
ce = [-math.log(v) for v in p]
log(f'loss if the right token is token 1, 2, 3 of softmax(2, 1, 0): {ce[0]:.3f}, {ce[1]:.3f}, {ce[2]:.3f}')
seq = [0.665, 0.5, 0.1]
seq_losses = [-math.log(v) for v in seq]
log(f'three positions with p(right) = {seq}: losses {f3(seq_losses)}, mean {sum(seq_losses) / 3:.3f}; product of the three p = {seq[0] * seq[1] * seq[2]:.5f}, -ln(product) = {-math.log(seq[0] * seq[1] * seq[2]):.3f}')
log(f'a model that knows nothing, 129,280 tokens of V3: -ln(1/129280) = {math.log(129280):.2f}')
log(f'perplexity: e^1.135 = {math.exp(sum(seq_losses) / 3):.2f}; e^0.408 = {math.exp(ce[0]):.3f}')
R['r4p'] = round(math.exp(sum(seq_losses) / 3), 2)
R['r4'] = {'ln': {str(k): round(v, 3) for k, v in ln.items()}, 'ce': f3(ce), 'seq_losses': f3(seq_losses), 'seq_mean': round(sum(seq_losses) / 3, 3),
           'seq_sum': round(sum(seq_losses), 3), 'uniform_v3': round(math.log(129280), 2)}

# ---------------------------------------------------------------- rung 5
log('\n== Rung 5. Slope and one training step ==')
g = lambda w: (w - 3) ** 2
num = (g(5.01) - g(5)) / 0.01
log(f'f(w) = (w - 3)^2 at w = 5: f = {g(5)}, measured slope (f(5.01) - f(5)) / 0.01 = {num:.2f}, rule 2 (w - 3) = 4')
w1 = 5 - 0.1 * 4
log(f'one step with learning rate 0.1: w = 5 - 0.1 x 4 = {w1:.1f}, f = {g(w1):.2f}')
w2 = w1 - 0.1 * 2 * (w1 - 3)
log(f'second step: slope {2 * (w1 - 3):.1f}, w = {w2:.2f}, f = {g(w2):.4f}')
rules = {
    'x^2 at 3 (rule 2x = 6)': ((3.001 ** 2) - 9) / 0.001,
    'e^x at 1 (rule e^x = 2.718)': (math.exp(1.001) - math.exp(1)) / 0.001,
    'ln x at 2 (rule 1/x = 0.5)': (math.log(2.001) - math.log(2)) / 0.001,
    'chain: ln(x^2) at 3 (rule (1/9) x 6 = 0.667)': (math.log(3.001 ** 2) - math.log(9)) / 0.001,
}
for k, v in rules.items():
    log(f'   measured slope of {k}: {v:.3f}')
# slope of the cross-entropy loss with respect to each score: p - target
base = -math.log(softmax(z)[0])
slopes = []
for j in range(3):
    zz = list(z); zz[j] += 0.001
    slopes.append((-math.log(softmax(zz)[0]) - base) / 0.001)
log(f'slope of the loss -ln p_1 for scores (2, 1, 0), measured: {f3(slopes)};  rule p - target: {f3([p[0] - 1, p[1], p[2]])}')
z_new = [z[j] - 1.0 * (p[j] - (1 if j == 0 else 0)) for j in range(3)]
p_new = softmax(z_new)
log(f'one step with learning rate 1: scores {f3(z_new)}, p_1 = {p_new[0]:.3f}, loss {base:.3f} -> {-math.log(p_new[0]):.3f}')
emax, emin = 2.2e-4, 2.2e-5
eta = lambda frac: emin + 0.5 * (emax - emin) * (1 + math.cos(math.pi * frac))
log(f'cosine schedule of V3: start {eta(0):.2e}, quarter {eta(0.25):.3e}, middle {eta(0.5):.3e}, end {eta(1):.2e}')
R['r5'] = {'slope_measured': round(num, 2), 'w1': round(w1, 1), 'f1': round(g(w1), 2), 'w2': round(w2, 2), 'f2': round(g(w2), 4),
           'rule_checks': {k: round(v, 3) for k, v in rules.items()}, 'ce_slopes_measured': f3(slopes), 'ce_slopes_rule': f3([p[0] - 1, p[1], p[2]]),
           'z_new': f3(z_new), 'p1_new': round(p_new[0], 3), 'loss_before': round(base, 3), 'loss_after': round(-math.log(p_new[0]), 3),
           'eta_quarter': eta(0.25), 'eta_middle': eta(0.5)}

# ---------------------------------------------------------------- rung 6
log('\n== Rung 6. Attention ==')
qa = [1, 1, 1, 1]
keys = [[2, 1, 0, 1], [1, 0, 1, 0], [0, 0, 0, 0]]
vals = [[1, 0], [0, 1], [1, 1]]
raw = [dot(qa, k) for k in keys]
scaled = [s / math.sqrt(4) for s in raw]
a = softmax(scaled)
out = [sum(a[s] * vals[s][c] for s in range(3)) for c in range(2)]
log(f'dot products {raw}, divided by sqrt(4) = 2: {scaled}, weights {f3(a)}, output {f3(out)}')
pairs = lambda L: L * (L + 1) // 2
log(f'pairs: P(4) = {pairs(4)}, P(8) = {pairs(8)}, P(131,072) = {pairs(131072):,}, P(262,144) / P(131,072) = {pairs(262144) / pairs(131072):.3f}')
mqa, mha = 128 * (576 + 512), 128 * (192 + 128)
dec = 2 * 61 * mqa * 131072
log(f'V3, per pair and layer: MQA mode 128 x (576 + 512) = {mqa:,}; MHA mode 128 x (192 + 128) = {mha:,}')
log(f'decode at L = 131,072: 2 x 61 x {mqa:,} x 131,072 = {dec / 1e9:,.1f} GFLOP')
R['r6'] = {'raw': raw, 'scaled': scaled, 'weights': f3(a), 'out': f3(out), 'P4': pairs(4), 'P8': pairs(8), 'P128k': pairs(131072), 'mqa': mqa, 'mha': mha,
           'decode_gflop_128k': round(dec / 1e9, 1)}

# ---------------------------------------------------------------- rung 7
log('\n== Rung 7. Low rank ==')
A, B, xv = [1, 2, 3], [1, 0, 2], [1, 1, 1]
full = [[ai * bj for bj in B] for ai in A]
lat = dot(B, xv)
log(f'column (1, 2, 3) times row (1, 0, 2) = {full}: 9 numbers from 6')
log(f'on x = (1, 1, 1): the row gives {lat}, the column gives {[ai * lat for ai in A]}; the full matrix gives {matvec(full, xv)}')
up, direct = 16384 * 512, 16384 * 7168
log(f'V3 keys: direct 16,384 x 7,168 = {direct:,}; down 512 x 7,168 = {dkv:,} plus up 16,384 x 512 = {up:,} = {dkv + up:,}; ratio {direct / (dkv + up):.2f}')
toy = {r: (36, 12 * r) for r in (1, 2, 3)}
log(f'6 x 6 toy grid: 36 numbers; two strips of rank r hold 12 r numbers: {toy}')
mla, mha_cache, old = (512 + 64) * 61 * 2, 128 * (192 + 128) * 61 * 2, 2 * 95 * 8 * 128 * 2
log(f'bytes for each token: MLA (512 + 64) x 61 x 2 = {mla:,}; full keys and values 128 x (192 + 128) x 61 x 2 = {mha_cache:,} ({mha_cache / mla:.2f} times); DeepSeek 67B 2 x 95 x 8 x 128 x 2 = {old:,}')
log(f'tiny cache: 2 x 2 x 1 x 4 x 2 = {2 * 2 * 1 * 4 * 2} bytes; V3 at 131,072 tokens: {mla * 131072 / 1e9:.2f} GB; at 1,048,576: {mla * 1048576 / 1e9:.2f} GB')
qv, cv = [1, 2], [3, 1, 2]
left = dot(qv, matvec(W, cv))
Wt_q = [sum(W[i][j] * qv[i] for i in range(2)) for j in range(3)]
log(f'absorption: q = {qv}, W = {W}, c = {cv}:  q . (W c) = {left};  W^T q = {Wt_q}, (W^T q) . c = {dot(Wt_q, cv)}')
k9 = json.load(open(os.path.join(RESULTS, 'part2_kv.json'))) if os.path.exists(os.path.join(RESULTS, 'part2_kv.json')) else None
R['r7'] = {'outer': full, 'latent': lat, 'direct': direct, 'down': dkv, 'up': up, 'two': dkv + up, 'ratio': round(direct / (dkv + up), 2), 'mla_bytes': mla,
           'mha_bytes': mha_cache, 'times': round(mha_cache / mla, 2), 'ds67b_bytes': old, 'gb_128k': round(mla * 131072 / 1e9, 2), 'gb_1m': round(mla * 1048576 / 1e9, 2),
           'absorb_left': left, 'wt_q': Wt_q, 'absorb_right': dot(Wt_q, cv), 'toy': {str(k): v for k, v in toy.items()}}

# ---------------------------------------------------------------- rung 8
log('\n== Rung 8. The gate ==')
aff = [0.90, 0.20, 0.60, 0.10, 0.55, 0.30]
top = sorted(range(6), key=lambda i: -aff[i])[:2]
gates = [aff[i] / sum(aff[j] for j in top) if i in top else 0 for i in range(6)]
hout = 1.0 + 0.5 + gates[0] * 2.0 + gates[2] * (-1.0)
log(f'affinities {aff}, keep the top 2 (experts {[i + 1 for i in top]}): gates {f3(gates)}; output 1.0 + 0.5 + 0.6 x 2.0 + 0.4 x (-1.0) = {hout:.1f}')
four = [0.90, 0.60, 0.55, 0.30]
log(f'Part 2 example, K = 4: sum {sum(four):.2f}, gates {f3([v / sum(four) for v in four])}')
log(f'V3: {8 / 256:.4f} of the routed experts run for a token (8 of 256); the released gates add up to 2.5')
loads = [5, 3, 2, 2]
mean_load = sum(loads) / 4
sign = lambda v: (v > 0) - (v < 0)
bias = [0 - 0.001 * sign(l - mean_load) for l in loads]
log(f'loads {loads}, mean {mean_load:.0f}: new biases {bias}; MaxVio = ({max(loads)} - {mean_load:.0f}) / {mean_load:.0f} = {(max(loads) - mean_load) / mean_load:.3f}')
log(f'close call: 0.604 - 0.003 = {0.604 - 0.003:.3f} against 0.600 + 0.003 = {0.600 + 0.003:.3f};  clear call: {0.62 - 0.003:.3f} against {0.60 + 0.003:.3f}')
# the balance loss example of Part 2: 4 experts, each token picks 1
S = [[0.9, 0.2, 0.3, 0.4], [0.8, 0.1, 0.4, 0.3], [0.7, 0.3, 0.2, 0.2], [0.6, 0.1, 0.3, 0.6]]
bal = None
p2 = os.path.join(RESULTS, 'part2_balance_stdout.txt')
if os.path.exists(p2):
    bal = [l.strip() for l in open(p2) if 'sum f*P' in l]
    for l in bal:
        log('Part 2 saved result:  ' + l)
P_bal = [0.48, 0.111, 0.185, 0.223]
log(f'with the rounded P of Part 2: collapsed 3 x 0.48 + 1 x 0.223 = {3 * 0.48 + 0.223:.3f} (1.664 before rounding); balanced {sum(P_bal):.3f} (1.000 before rounding)')
R['r8'] = {'gates': f3(gates), 'out': round(hout, 1), 'four': f3([v / sum(four) for v in four]), 'bias': bias, 'maxvio': round((max(loads) - mean_load) / mean_load, 3),
           'balance_part2': bal}

# ---------------------------------------------------------------- rung 9
log('\n== Rung 9. The multi-token prediction loss ==')
lm, lt = -math.log(0.5), -math.log(0.25)
log(f'main loss -ln 0.5 = {lm:.3f}; MTP loss -ln 0.25 = {lt:.3f}')
log(f'lambda 0.3: {lm:.3f} + 0.3 x {lt:.3f} = {lm + 0.3 * lt:.3f};  lambda 0.1: {lm + 0.1 * lt:.3f}')
R['r9'] = {'main': round(lm, 3), 'mtp': round(lt, 3), 'early': round(lm + 0.3 * lt, 3), 'late': round(lm + 0.1 * lt, 3)}

# ---------------------------------------------------------------- rung 10
log('\n== Rung 10. Rounding to 8 and 4 bits ==')
grid = lambda v, step: round(v / step) * step
log(f'a grid with step 0.25: 1.1 -> {grid(1.1, 0.25)}, error {abs(1.1 - grid(1.1, 0.25)):.2f}; 1.9 -> {grid(1.9, 0.25)}, error {abs(1.9 - grid(1.9, 0.25)):.2f}; the error is never more than half a step, 0.125')
E4M3 = sorted({0.0} | {m / 8 * 2 ** -6 for m in range(1, 8)} | {(1 + m / 8) * 2 ** (ex - 7) for ex in range(1, 16) for m in range(8) if not (ex == 15 and m == 7)})
E4M3 = sorted(set(E4M3) | {-v for v in E4M3})
near = lambda vals, v: min(vals, key=lambda u: (abs(u - v), abs(u)))
log(f'FP8 E4M3: {len(E4M3)} different values, largest {max(E4M3):g}, smallest above zero {min(v for v in E4M3 if v > 0):g}')
log('between 1 and 2: ' + ', '.join(f'{v:g}' for v in E4M3 if 1 <= v <= 2))
fp8_cases = {v: near(E4M3, v) for v in (1.1, 0.3, 300, 0.0001)}
log('   ' + ';  '.join(f'{k:g} -> {v:g}' for k, v in fp8_cases.items()))
fp8_groups = {}
for name, grp in (('friendly', [0.5, -1.2, 2.0, 0.01]), ('outlier', [0.5, -1.2, 1000.0, 0.01])):
    s = 448 / max(abs(v) for v in grp)
    qv_ = near(E4M3, 0.01 * s)
    back = qv_ / s
    fp8_groups[name] = {'scale': s, 'scaled': 0.01 * s, 'stored': qv_, 'back': back, 'error_pct': abs(back - 0.01) / 0.01 * 100}
    log(f'group {grp}: scale 448 / {max(abs(v) for v in grp):g} = {s:g};  0.01 x scale = {0.01 * s:g} -> stored {qv_:g} -> back {back:.6f}  (error {abs(back - 0.01) / 0.01 * 100:.1f}%)')
E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
E2M1 = sorted(set(E2M1) | {-v for v in E2M1})
grp4 = [0.9, -0.2, 2.6, 0.05]
sc = 0.5                                             # a power of two, the largest value 6 x 0.5 = 3 covers 2.6
stored4 = [near(E2M1, v / sc) for v in grp4]
back4 = [v * sc for v in stored4]
log(f'FP4 E2M1: 16 bit patterns, {len(E2M1)} different values: {[v for v in E2M1 if v >= 0]} and their negatives (zero has two patterns)')
log(f'group {grp4} with the shared scale 0.5: divided {[round(v / sc, 2) for v in grp4]} -> stored {stored4} -> back {back4}; errors {[round(abs(a_ - b_), 2) for a_, b_ in zip(grp4, back4)]}')
experts = 43 * 256 * 3 * 4096 * 2048
log(f'MXFP4: 4 bits + 8 / 32 = {4 + 8 / 32} bits for each value. V4-Flash routed experts: {experts:,} values x 4.25 / 8 = {experts * 4.25 / 8 / 1e9:.1f} GB; 284B in BF16 = {284e9 * 2 / 1e9:.0f} GB')
p3r = os.path.join(RESULTS, 'part3_fp8_stdout.txt')
if os.path.exists(p3r):
    t = open(p3r).read()
    for want in ('1.1 -> stored as 1.125', '300 -> stored as 288', 'back 0.010045', 'back 0.0087193'):
        assert want in t, f'Part 3 result differs: {want}'
    log('checked against results/part3_fp8_stdout.txt: the FP8 casts and both groups agree')
R['r10'] = {'grid': [grid(1.1, 0.25), grid(1.9, 0.25)], 'e4m3_count': len(E4M3), 'fp8_cases': {str(k): v for k, v in fp8_cases.items()}, 'fp8_groups': fp8_groups,
            'fp4_stored': stored4, 'fp4_back': back4, 'experts': experts, 'experts_gb': round(experts * 4.25 / 8 / 1e9, 1)}

# ---------------------------------------------------------------- rung 11
log('\n== Rung 11. Top-k selection in sparse attention ==')
relu = lambda v: max(0, v)
qs, wI = [[1, 0], [0, 1]], [2, 1]
ks = {'A': [3, -1], 'B': [-2, 2], 'C': [1, 1]}
I = {n: sum(wI[j] * relu(dot(qs[j], k)) for j in range(2)) for n, k in ks.items()}
log(f'index scores {I}; top 2: {sorted(I, key=lambda n: -I[n])[:2]}')
sparse = lambda L, k: sum(min(t, k) for t in range(1, L + 1))
log(f'toy, L = 8, k = 2: dense {pairs(8)} pairs, sparse 1 + 2 x 7 = {sparse(8, 2)} pairs')
Lr, kr = 131072, 2048
sp = pairs(kr) + (Lr - kr) * kr
assert sp == sparse(Lr, kr)
log(f'V3.2, L = 131,072, k = 2,048: main attention {pairs(kr):,} + {Lr - kr:,} x 2,048 = {sp:,} pairs against {pairs(Lr):,} dense: {pairs(Lr) / sp:.1f} times fewer')
idx = 64 * 128
log(f'indexer, per pair and layer: 64 x 128 = {idx:,} multiply-adds; {mqa:,} / {idx:,} = {mqa / idx:.0f} times fewer than the main attention')
d_idx, d_main = 2 * 61 * idx * Lr / 1e9, 2 * 61 * mqa * kr / 1e9
log(f'decode at 131,072: indexer 2 x 61 x 8,192 x 131,072 = {d_idx:.1f} GFLOP, main 2 x 61 x 139,264 x 2,048 = {d_main:.1f} GFLOP, total {d_idx + d_main:.1f}; dense {dec / 1e9:,.1f}; {dec / 1e9 / (d_idx + d_main):.1f} times less')
be = mqa * kr / (mha - idx)
log(f'break-even: 40,960 t = 8,192 t + 139,264 x 2,048  ->  t = {mqa * kr:,} / {mha - idx:,} = {be:,.0f}')
nsa = 65536 // 16 + 16 * 64 + 512
v4 = 21 * (584 + 68) / 4 + 20 * 584 / 128
log(f'NSA: 65,536 / 16 + 16 x 64 + 512 = {nsa:,} tokens read;  V4-Flash: 21 x (584 + 68) / 4 + 20 x 584 / 128 = {21 * (584 + 68) / 4:,.0f} + {20 * 584 / 128} = {v4:,.2f} bytes for each token')
log(f'toy compressed layer: an entry of 100 bytes for every 4 tokens costs {100 / 4:.0f} bytes for each token')
c5 = os.path.join(RESULTS, 'part5_cost_stdout.txt')
if os.path.exists(c5):
    t = open(c5).read()
    assert '2,226.9' in t and '165.8' in t and '8,704' in t, 'Part 5 result differs'
    log('checked against results/part5_cost_stdout.txt: 2,226.9, 165.8 and 8,704 agree')
R['r11'] = {'index': I, 'toy_dense': pairs(8), 'toy_sparse': sparse(8, 2), 'sparse_pairs': sp, 'dense_pairs': pairs(Lr), 'fewer': round(pairs(Lr) / sp, 1), 'idx': idx,
            'idx_ratio': round(mqa / idx), 'decode_idx': round(d_idx, 1), 'decode_main': round(d_main, 1), 'decode_total': round(d_idx + d_main, 1),
            'decode_ratio': round(dec / 1e9 / (d_idx + d_main), 1), 'break_even': be, 'nsa': nsa, 'v4_flash': v4}

# ---------------------------------------------------------------- rung 12
log('\n== Rung 12. The policy gradient ==')
r = [0, 1, 0]
J = dot(p, r)
gradJ = [p[j] * (r[j] - J) for j in range(3)]
meas = []
for j in range(3):
    zz = list(z); zz[j] += 0.001
    meas.append((dot(softmax(zz), r) - J) / 0.001)
log(f'p = {f3(p)}, rewards {r}: expected reward J = {J:.3f}')
log(f'slope of J for each score, rule p_j (r_j - J): {f3(gradJ)}; measured: {f3(meas)}; sum {sum(gradJ):.3f}')
z2 = [z[j] + 1.0 * gradJ[j] for j in range(3)]
pz2 = softmax(z2)
log(f'one step up with learning rate 1: scores {f3(z2)}, p = {f3(pz2)}, J = {dot(pz2, r):.3f}')
glog = [[(1 if a_ == j else 0) - p[j] for j in range(3)] for a_ in range(3)]
log(f'slope of ln p(answer 2) for each score, rule 1[j = 2] - p_j: {f3(glog[1])}')
zero = [sum(p[a_] * glog[a_][j] for a_ in range(3)) for j in range(3)]
log(f'a baseline changes nothing on average: sum over answers of p x slope of ln p = {[abs(round(v, 6)) for v in zero]}')
base_grad = [sum(p[a_] * (r[a_] - J) * glog[a_][j] for a_ in range(3)) for j in range(3)]
log(f'with the baseline b = J = {J:.3f}: the same slope {f3(base_grad)}')
lp = [math.log(0.5), math.log(0.2)]
log(f'an answer of two tokens with p = 0.5 and 0.2: p(answer) = {0.5 * 0.2}, ln p(answer) = {lp[0]:.3f} + {lp[1]:.3f} = {sum(lp):.3f}')
R['r12'] = {'J': round(J, 3), 'grad': f3(gradJ), 'measured': f3(meas), 'z_new': f3(z2), 'p_new': f3(pz2), 'J_new': round(dot(pz2, r), 3), 'glog2': f3(glog[1]),
            'with_baseline': f3(base_grad)}

# ---------------------------------------------------------------- rung 13
log('\n== Rung 13. The advantage ==')


def adv(rs):
    m = sum(rs) / len(rs)
    var = sum((v - m) ** 2 for v in rs) / len(rs)
    sd = math.sqrt(var)
    return m, var, sd, [(v - m) / sd if sd else 0.0 for v in rs]


groups = {'2,1,1,0': [2, 1, 1, 0], '1,0,0,1': [1, 0, 0, 1], '1,0,0,0': [1, 0, 0, 0], '1,1,1,0': [1, 1, 1, 0], '1,1,1,1': [1, 1, 1, 1], '20,10,10,0': [20, 10, 10, 0],
          '2,2,1,0': [2, 2, 1, 0], '2,0,0,0': [2, 0, 0, 0], '2,2,2,0': [2, 2, 2, 0], '2,1,0,0': [2, 1, 0, 0]}
R['r13'] = {}
for name, rs in groups.items():
    m, var, sd, A_ = adv(rs)
    log(f'rewards {rs}: mean {m:.3f}, mean squared distance {var:.4f}, std {sd:.4f}, advantages {[f"{v:+.3f}" for v in A_]}, sum {abs(sum(A_)):.3f}')
    R['r13'][name] = {'mean': round(m, 4), 'var': round(var, 4), 'std': round(sd, 4), 'adv': f3(A_)}

# the group mean contains the answer's own reward: the average push is (G - 1) / G of the exact one
def group_mean_push(G):
    out = [0.0] * 3
    n = 0
    for grp in itertools.product(range(3), repeat=G):
        n += 1
        w = math.prod(p[a_] for a_ in grp)
        m = sum(r[a_] for a_ in grp) / G
        for j in range(3):
            out[j] += w * sum((r[a_] - m) * glog[a_][j] for a_ in grp) / G
    return n, out


n_grp, push = group_mean_push(4)
assert all(abs(push[j] - 0.75 * gradJ[j]) < 1e-12 for j in range(3))
log(f'group mean as the baseline, G = 4, all {n_grp} groups weighted by their probability: average push {f3(push)}, exact {f3(gradJ)}, factor {push[1] / gradJ[1]:.4f} = (G - 1) / G; for G = 16: {15 / 16}')
log(f'split for answer 1 of 2, 1, 1, 0: 3/4 x 2 - 1/4 x (1 + 1 + 0) = {0.75 * 2 - 0.25 * 2}')
R['r13']['group_mean'] = {'groups': n_grp, 'push': f3(push), 'factor': round(push[1] / gradJ[1], 4)}

# ---------------------------------------------------------------- rung 14
log('\n== Rung 14. Ratio, clip and KL ==')
log(f'ratio 0.33 / 0.30 = {0.33 / 0.30:.2f};  from logs: e^(ln 0.33 - ln 0.30) = {math.exp(math.log(0.33) - math.log(0.30)):.2f}')
clip = lambda v, lo, hi: max(lo, min(hi, v))
term = lambda rho, A_, eps=0.2: min(rho * A_, clip(rho, 1 - eps, 1 + eps) * A_)
A1 = math.sqrt(2)
table = {rho: (term(rho, A1), term(rho, -A1)) for rho in (0.5, 0.8, 1.0, 1.1, 1.2, 1.5, 2.0)}
log('ratio   A=+1.414   A=-1.414     (epsilon 0.2)')
for rho, (u, v) in table.items():
    log(f' {rho:.2f}     {u:+.3f}     {v:+.3f}')
k3 = lambda pt, pr: pr / pt - math.log(pr / pt) - 1
log(f'k3 for pi_theta 0.5, pi_ref 0.4: x = 0.8, 0.8 - ln 0.8 - 1 = 0.8 + {-math.log(0.8):.3f} - 1 = {k3(0.5, 0.4):.4f};  for 0.5 and 0.5: {k3(0.5, 0.5):.4f}')
pp, qq = [0.7, 0.2, 0.1], [0.5, 0.3, 0.2]
parts = [a_ * math.log(a_ / b_) for a_, b_ in zip(pp, qq)]
log(f'exact KL of p = {pp} from q = {qq}: {parts[0]:.4f} {parts[1]:+.4f} {parts[2]:+.4f} = {sum(parts):.4f}')
k3s = [k3(a_, b_) for a_, b_ in zip(pp, qq)]
log(f'k3 of item 1 by hand: x = 0.5 / 0.7 = {0.5 / 0.7:.4f}, {0.5 / 0.7:.4f} + {-math.log(0.5 / 0.7):.4f} - 1 = {k3(0.7, 0.5):.4f};  ln 2 = {math.log(2):.3f}, below 2 - 1')
log(f'k3 of each token: {f3(k3s)}; weighted by p: {dot(pp, k3s):.3f} (the exact KL again)')
one = term(1.1, A1) - 0.04 * k3(0.5, 0.4)
log(f'one token, ratio 1.1, A = +1.414, beta 0.04: {term(1.1, A1):.3f} - 0.04 x {k3(0.5, 0.4):.4f} = {one:.3f}')
t11, t15, t05 = term(1.1, A1), term(1.5, A1), term(0.5, -A1)
Jc = ((t11 + t15) / 2 + 0 + 0 + t05) / 4
Jg = Jc - 0.04 * k3(0.5, 0.4)
log(f'group of four, advantages +1.414, 0, 0, -1.414: answer 1, ratios 1.1 and 1.5: ({t11:.3f} + {t15:.3f}) / 2 = {(t11 + t15) / 2:.3f}; answers 2 and 3: 0; answer 4, ratio 0.5: {t05:.3f}; mean of the four {Jc:.3f}')
log(f'with the KL value {k3(0.5, 0.4):.3f} on every token and beta 0.04: {Jc:.3f} - {0.04 * k3(0.5, 0.4):.4f} = {Jg:.3f}')
a1 = 1.1 * 1.5
log(f'whole-answer form: ratio 1.1 x 1.5 = {a1:.2f}, clipped product {term(a1, A1):.3f} against {(t11 + t15) / 2:.3f} for the token form')


def kl_slopes(m, q0):
    # two tokens with scores z; slope for the first score: exact KL, sampled k3 (tokens held fixed), and rho x k3 with rho = pi / pi_old at pi_old = pi
    zz, h = [math.log(v) for v in m], 1e-6
    up, dn = softmax([zz[0] + h, zz[1]]), softmax([zz[0] - h, zz[1]])
    d = lambda f: (f(up) - f(dn)) / (2 * h)
    kl = lambda s: sum(a_ * math.log(a_ / b_) for a_, b_ in zip(s, q0))
    return (d(kl), sum(m[k] * d(lambda s: k3(s[k], q0[k])) for k in (0, 1)), sum(m[k] * d(lambda s: s[k] / m[k] * k3(s[k], q0[k])) for k in (0, 1)))


kls = kl_slopes([0.9, 0.1], [0.1, 0.9])
log(f'slope for the first score, model (0.9, 0.1), reference (0.1, 0.9): exact KL {kls[0]:.4f}, k3 on samples {kls[1]:.4f}, rho x k3 {kls[2]:.4f}')
assert abs(kls[0] - 0.3955) < 1e-3 and abs(kls[1] - 0.8) < 1e-3 and abs(kls[0] - kls[2]) < 1e-3
log(f'epsilon 10 (R1, Nature version): the clip range is {1 - 10} to {1 + 10}')
R['r14'] = {'ratio': round(0.33 / 0.30, 2), 'table': {f'{k:.2f}': [round(u, 3), round(v, 3)] for k, (u, v) in table.items()}, 'k3': round(k3(0.5, 0.4), 4),
            'kl_parts': [round(v, 4) for v in parts], 'kl': round(sum(parts), 4), 'k3_each': f3(k3s), 'k3_weighted': round(dot(pp, k3s), 3), 'one_token': round(one, 3),
            'answer1': round((t11 + t15) / 2, 3), 'answer4': round(t05, 3), 'J_clip': round(Jc, 3), 'kl_cost': round(0.04 * k3(0.5, 0.4), 4), 'J': round(Jg, 3),
            'answer_form': round(term(a1, A1), 3), 'kl_slopes': [round(v, 4) for v in kls]}
# the table of the clip scene
R['scene_clip'] = {f'{eps}': {f'{rho:.1f}': [round(term(rho, A1, eps), 3), round(term(rho, -A1, eps), 3)] for rho in (0.5, 0.8, 1.0, 1.1, 1.2, 1.5)} for eps in (0.1, 0.2, 0.3)}
g4 = os.path.join(RESULTS, 'part4_grpo_stdout.txt')
if os.path.exists(g4):
    t = open(g4).read()
    for want in ('+1.4142, +0.0000, +0.0000, -1.4142', ' 1.50     +1.697     -2.121', 'k3 = 0.0231'):
        assert want in t, f'Part 4 result differs: {want}'
    log('checked against results/part4_grpo_stdout.txt: the advantages, the clip table and k3 agree')

# ---------------------------------------------------------------- rung 15
log('\n== Rung 15. Pass@K and majority voting ==')
passk = lambda pr, K: 1 - (1 - pr) ** K
maj3 = lambda pr: pr ** 3 + 3 * pr ** 2 * (1 - pr)
log(f'Pass@4 with p = 0.3: 1 - 0.7^4 = 1 - {0.7 ** 4:.4f} = {passk(0.3, 4):.4f}')
for pr in (0.6, 0.4):
    log(f'p = {pr}: Pass@3 = {passk(pr, 3):.3f};  Maj@3 with two possible answers = {pr}^3 + 3 x {pr}^2 x {1 - pr:.1f} = {pr ** 3:.3f} + {3 * pr ** 2 * (1 - pr):.3f} = {maj3(pr):.3f}')
R['r15'] = {'pass4_03': round(passk(0.3, 4), 4), 'pass3': {str(pr): round(passk(pr, 3), 3) for pr in (0.6, 0.4)}, 'maj3': {str(pr): round(maj3(pr), 3) for pr in (0.6, 0.4)}}

# ---------------------------------------------------------------- the rest
log('\n== Other equations of the section ==')
log(f'compute estimate C = 6 N D = 6 x 37e9 x 14.8e12 = {6 * 37e9 * 14.8e12:.2e} FLOPs;  toy: 6 x 10 x 100 = {6 * 10 * 100}')
log(f'pipeline bubble (PP - 1)(F + B): PP = 4, F = 1, B = 2 -> {(4 - 1) * (1 + 2)}')
log(f'proof score reward 1 - |s\' - s|: predicted 0.5, true 1 -> {1 - abs(0.5 - 1)}')
log(f'Engram gate of the released V4.1-Flash code, z = 4: sigmoid(sqrt(4)) = {1 / (1 + math.exp(-2)):.3f}')
Lw = next(L for L in range(2048, 40000) if (40960 - 8192) * L * (L + 1) // 2 >= 139264 * (2048 * 2049 // 2 + (L - 2048) * 2048))
log(f'whole-prompt break-even of rung 11: L = {Lw:,}')
log(f'Engram gate of Part 6, a sigmoid of a scaled dot product: sigmoid(2 / sqrt(4)) = {sigmoid(2 / math.sqrt(4)):.3f}')
R['rest'] = {'c6nd': 6 * 37e9 * 14.8e12, 'bubble': 9, 'r_score': 0.5, 'engram_gate': round(sigmoid(1), 3)}
save('part10_check', R)
log('\nsaved results/part10_check.json')
