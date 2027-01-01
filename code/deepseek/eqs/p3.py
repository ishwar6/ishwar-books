"""Tests for the equations of code/deepseek/part3.md: the bill, the compute, the schedules, YaRN, the pipeline, FP8 and AdamW."""
import json, math
import numpy as np
import sympy as sp
import torch
from bench import eq, close, HERE

V3 = 'https://arxiv.org/abs/2412.19437'; YARN = 'https://arxiv.org/abs/2309.00071'; FP8 = 'https://arxiv.org/abs/2209.05433'
KAP = 'https://arxiv.org/abs/2001.08361'; SGDR = 'https://arxiv.org/abs/1608.03983'; ADAMW = 'https://arxiv.org/abs/1711.05101'
ZB = 'https://arxiv.org/abs/2401.10241'
ACT, TOK, HOURS = 37e9, 14.8e12, 2664e3


# ------------------------------------------------ the bill
@eq('gpu-hours', 'GPU hours from tokens', tex=[r'H = r \times D', r'H = 180\text{K} \times 14.8 = 2{,}664\text{K GPU hours}'],
    kind='count', source='Our letters for the sum in V3, Section 1 and Table 1', url=V3,
    matters='It turns the one measured rate of the report into the size of the whole run.', at='from-tokens-to-gpu-hours')
def _():
    close(10 * 3, 30); close(180 * 14.8, 2664); close(2664 + 119 + 5, 2788); close(2664 / 2788 * 100, 95.6, .05)


@eq('days', 'Days on the clock', tex=r'\text{days} = \frac{H}{G \times 24}', kind='count', source='Our letters; V3, Section 1', url=V3,
    matters='GPU hours do not say how long a run took; the number of GPUs does.', at='from-gpu-hours-to-days')
def _():
    left, days = 2664e3, 0                     # burn the hours day by day instead of dividing
    while left > 2048 * 24: left -= 2048 * 24; days += 1
    close(days + left / (2048 * 24), 54.2, .05)
    close(180e3 / 2048 / 24, 3.66, .005); close(2788e3 / 2048 / 24, 56.7, .05); close(24 / 8, 3)


@eq('dollars', 'The price of the run', tex=[r'\text{cost} = H \times p', r'\text{cost} = 2{,}788{,}000 \times \$2 = \$5{,}576{,}000'],
    kind='count', source='Our letters; V3, Table 1', url=V3, main=True,
    matters='It shows that the famous $5.576M is a measurement times an assumed price.', at='from-gpu-hours-to-dollars')
def _():
    close(30 * 2, 60); close(2788e3 * 2, 5576000); close(2788e3 * 4 / 1e6, 11.152)
    close(sum(round(h * 2 / 1e6, 3) for h in (2664e3, 119e3, 5e3)), 5.576)


@eq('tokens-per-gpu-hour', 'The rate turned round', tex=r'\text{tokens for each GPU hour} = \frac{10^{12}}{r}', kind='count',
    source='Our own; checked with Zhao et al. 2025, Table 4', url='https://arxiv.org/abs/2505.09343',
    matters='It gives a speed that a separate measurement of DeepSeek can confirm.', at='the-same-rate-turned-round')
def _():
    rate = 1e12 / 180e3 / 3600; close(rate, 1543, .5); close(1e12 / 10, 100e9)
    close(2048 * rate / 1e6, 3.16, .005); close(2048 * rate * 86400 / 1e9, 273.1, .05)
    step = 15360 * 4096 / (2048 * rate); close(step, 19.9, .05)
    assert abs(step / 19.926 - 1) < .002 and abs(2048 * rate * 86400 / 272.8e9 - 1) < .002      # the measured step and tokens a day
    close(2 / (1e12 / 180e3) * 1e6, .36)


class Num:
    """A number that counts the multiplies and adds done with it."""
    ops = 0
    def __init__(s, v): s.v = v
    def __mul__(a, b): Num.ops += 1; return Num(a.v * b.v)
    def __add__(a, b): Num.ops += 1; return Num(a.v + b.v)


@eq('six-n-d', 'The compute of training', tex=[r'C \approx 6 \, N \, D',
    r'C \approx 6 \times 37 \times 10^{9} \times 14.8 \times 10^{12} \approx 3.3 \times 10^{24} \text{ FLOPs}'],
    kind='paper', source='Kaplan et al. 2020, Section 2.1 (C = 6NBS)', url=KAP, main=True,
    matters='It checks the claimed GPU hours without trusting the report.', at='does-the-compute-add-up')
def _():
    def dots(A, B):                                        # a real matrix product, every operation counted
        out = []
        for row in A:
            for col in zip(*B):
                t = Num(0.)
                for a, b in zip(row, col): t = t + a * b
                out.append(t)
        return out
    def cost(A, B): Num.ops = 0; dots(A, B); return Num.ops
    M = lambda r, c: [[Num(1.5)] * c for _ in range(r)]
    fwd, inp, wt = cost(M(1, 2), M(2, 3)), cost(M(1, 3), M(3, 2)), cost(M(2, 1), M(1, 3))
    assert (fwd, inp, wt) == (12, 12, 12) and fwd + inp + wt == 6 * 6
    f, i, w = cost(M(1, 7), M(7, 5)), cost(M(1, 5), M(5, 7)), cost(M(7, 1), M(1, 5)); assert f + i + w == 6 * 35
    close(6 * ACT * TOK / 1e24, 3.3, .05); close(250e9 * TOK / 1e24, 3.7); close(250 - 6 * 37, 28); close(6e9 * 1e9 / 1e18, 6)


@eq('speed', 'The speed each GPU must reach', tex=r'\text{speed} = \frac{C}{H \times 3{,}600}', kind='count', source='Our own', url='',
    matters='A speed above the peak of the chip would show that the claim is impossible.', at='does-the-compute-add-up')
def _():
    sec = HOURS * 3600; close(sec / 1e9, 9.59, .005); close(6e18 / 360000 / 1e13, 1.7, .05)
    a, b = 6 * ACT * TOK / sec / 1e12, 250e9 * TOK / sec / 1e12; close(a, 343, .5); close(b, 386, .5)
    close(a / 1979 * 100, 17, .5); close(b / 1979 * 100, 19.5, .5); close(b / 989.5 * 100, 39, .5); close(385 / 989.5 * 100, 38.94, .05)


# ------------------------------------------------ the schedules
@eq('warm-up', 'The learning-rate warm-up', tex=r'\eta_n = \eta_{\max} \times \frac{n}{2{,}000}, \qquad n \le 2{,}000', kind='derived',
    source='Our formula for the words of V3, Section 4.2', url=V3,
    matters='Full-size steps from random weights go in badly measured directions.', at='the-schedule-learning-rate-and-batch-size')
def _():
    lr, inc = 0., 2.2e-4 / 2000
    for n in range(1, 2001):                               # the same amount is added at each step
        lr += inc
        assert abs(lr - 2.2e-4 * n / 2000) < 1e-15
        if n == 500: close(lr * 1e5, 5.5)
    close(lr * 1e4, 2.2)


@eq('cosine', 'The cosine decay of the learning rate',
    tex=r'\eta(t) = \eta_{\min} + \frac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos\frac{\pi t}{T_{d}}\right)',
    kind='paper', source='SGDR, Eq. 5; the numbers from V3, Section 4.2', url=SGDR,
    matters='It sets the size of every step for 4.3T of the 14.8T tokens.', at='the-schedule-learning-rate-and-batch-size')
def _():
    t, T, hi, lo = sp.symbols('t T hi lo', positive=True)
    f = lo + (hi - lo) * (1 + sp.cos(sp.pi * t / T)) / 2
    assert sp.simplify(f.subs(t, 0) - hi) == 0 and sp.simplify(f.subs(t, T) - lo) == 0
    d = sp.diff(f, t); assert d.subs(t, 0) == 0 and sp.simplify(d.subs(t, T)) == 0          # flat at both ends
    g = f.subs({hi: 2.2e-4, lo: 2.2e-5, T: 4.3}); close(float(g.subs(t, 2.15)) * 1e4, 1.21)
    v = [float(g.subs(t, x)) for x in np.linspace(0, 4.3, 60)]; assert all(a > b for a, b in zip(v, v[1:]))
    close(10 + 4.3 + .333 + .167, 14.8)


@eq('steps', 'Tokens in a step and number of steps',
    tex=r'\text{tokens in a step} = \text{batch size} \times \text{sequence length}, \qquad \text{steps} = \frac{\text{tokens}}{\text{tokens in a step}}',
    kind='count', source='Our own; batch and length from V3, Section 4.2', url=V3,
    matters='It gives the number of updates, which the report does not print.', at='the-schedule-learning-rate-and-batch-size')
def _():
    assert 15360 * 4096 == 62914560 and 80 / (2 * 4) == 10; close(14.331e12 / 62914560, 227785, .6)
    assert 1920 * 32768 == 480 * 131072 == 62914560; close(630e9 / 62.914560e9, 10, .05); close(209 / 62.91456, 3.32, .005)
    close(119 / (2 * .06291456), 946, .5); close(946 / 180, 5.3, .05)
    att = [3 * 61 * 128 * (192 + 128) * (L + 1) / 1e9 for L in (4096, 32768, 131072)]                     # causal scores, GFLOPs a token
    close((222 + (att[1] + att[2]) / 2) / (222 + att[0]), 3.3, .05)


@eq('ramp-steps', 'Steps while the batch grows',
    tex=r'\text{steps in the ramp} = \int_0^{D_r} \frac{dD}{L \, b(D)} = \frac{D_r}{L \, (b_1 - b_0)} \, \ln\frac{b_1}{b_0}',
    kind='derived', source='Our own; the straight ramp is our assumption', url='',
    matters='Small early batches cost more steps; ignoring them undercounts the run.', at='the-schedule-learning-rate-and-batch-size')
def _():
    closed = lambda D, L, a, b: D / (L * (b - a)) * math.log(b / a)
    def walk(D, L, a, b, tiny):                            # take steps one after another, each with the batch of that moment
        d = n = 0.
        while d < D: size = L * (a + (b - a) * d / D) * tiny; d += size; n += tiny
        return n - (d - D) / (L * b)
    close(walk(80, 4, 1, 2, 1e-4), 13.9, .05); close(closed(80, 4, 1, 2), 13.86, .005)
    close(closed(469e9, 4096, 3072, 15360), 14997, .6); close(walk(469e9, 4096, 3072, 15360, .1), 14997, 1)
    close((closed(469e9, 4096, 3072, 15360) + 227785) / 1000, 243, .5); close(469e9 / (4096 * 12288) * 1.6094, 14997, .6); w = 469e9 / 4 * (math.exp(2000 * 4096 * 12288 / 469e9) - 1)
    close(w / 14.8e12 * 100, .2, .05); close(walk(w, 4096, 3072, 3072 + 12288 * w / 469e9, .1), 2000, 1)


# ------------------------------------------------ YaRN
def released(s=40, dim=64, base=10000, L=4096, fast=32, slow=1):
    """precompute_freqs_cis of DeepSeek-V3/inference/model.py, the part that sets the speeds."""
    dim_at = lambda turns: dim * math.log(L / (turns * 2 * math.pi)) / (2 * math.log(base))
    low, high = max(math.floor(dim_at(fast)), 0), min(math.ceil(dim_at(slow)), dim - 1)
    f = 1 / base ** (np.arange(0, dim, 2) / dim); smooth = 1 - np.clip((np.arange(dim // 2) - low) / (high - low), 0, 1)
    return low, high, f, f / s * (1 - smooth) + f * smooth


@eq('rope-speeds', 'The speed of each pair and the length of its turn', tex=r'\theta_k = 10{,}000^{-2k/64}, \qquad \lambda_k = \frac{2\pi}{\theta_k}',
    kind='paper', source='YaRN, Section 2.1 and Eq. 8; base and size from the V3 config', url=YARN,
    matters='It shows which pairs a longer input takes to angles never seen in training.', at='which-rotations-yarn-slows-down')
def _():
    f = released()[2]
    for k in range(32): assert abs(10000 ** (-2 * k / 64) - f[k]) < 1e-12
    close(2 * math.pi / f[0], 6.3, .05); close(2 * math.pi / f[31], 47117, .5); close(2 * math.pi / f[16], 628.3, .05)
    z = np.exp(1j * f * 2 * math.pi / f); assert np.allclose(z, 1)            # after that many tokens each pair is back


@eq('turns', 'Turns of a pair in the training window', tex=r'r_k = \frac{L}{\lambda_k}', kind='paper', source='YaRN, Eq. 10', url=YARN,
    matters='A pair with less than one turn has met only a part of the circle.', at='which-rotations-yarn-slows-down')
def _():
    f = released()[2]
    turns = lambda k, n: np.abs(np.diff(np.unwrap(np.angle(np.exp(1j * f[k] * np.arange(n + 1)))))).sum() / (2 * math.pi)   # measured
    close(turns(0, 4096), 652, .5); close(turns(31, 4096), .087); close(turns(31, 131072), 2.78, .005); close(turns(16, 4096), 6.52, .005)


@eq('yarn-speeds', 'The slowed speeds of YaRN',
    tex=r"\gamma_k = \min\left(1, \max\left(0, \frac{r_k - \alpha}{\beta - \alpha}\right)\right), \qquad \theta'_k = (1 - \gamma_k) \frac{\theta_k}{s} + \gamma_k \, \theta_k",
    kind='paper', source='YaRN, Eq. 11 and 13; constants from V3, Section 4.3', url=YARN, main=True,
    matters='Without it, the slow pairs reach angles that the model never saw.', at='which-rotations-yarn-slows-down')
def _():
    low, high, f, code = released(); assert (low, high) == (10, 23)
    r = 4096 * f / (2 * math.pi); g = np.clip((r - 1) / 31, 0, 1); new = (1 - g) * f / 40 + g * f
    close(g[16], .178); close(new[16] * 1000, 1.99, .005); close(f[16] / new[16], 5.0, .05); close(f[16] / code[16], 1.8, .05)
    slow = f / code; assert sum(abs(slow - 1) < 1e-9) == 11 and sum(abs(slow - 40) < 1e-9) == 9 and sum((slow > 1.001) & (slow < 39.99)) == 12
    paper = f / new; assert np.array_equal(abs(slow - 1) < 1e-9, abs(paper - 1) < 1e-9) and np.array_equal(slow > 39.99, paper > 39.99)
    after = 131072 * code / (2 * math.pi); close(after[31], .07, .005)
    assert all(after[k] < r[k] for k in range(23, 32)) and all(131072 * f[k] / (2 * math.pi) > r[k] for k in range(23, 32))


@eq('yarn-code-ramp', 'The ramp of the released code', tex=r'\gamma^{\text{code}}_k = \min\left(1, \max\left(0, \frac{23 - k}{23 - 10}\right)\right)',
    kind='paper', source='DeepSeek-V3 code, inference/model.py, precompute_freqs_cis', url='https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py',
    matters='It is the ramp that the released model really uses, and it differs from the paper.', at='which-rotations-yarn-slows-down')
def _():
    low, high, f, code = released()
    for k in range(32): g = min(1, max(0, (23 - k) / (23 - 10))); close(((1 - g) / 40 + g) * f[k], code[k], 1e-12)
    close(7 / 13, .538); close(7 / 13 + 6 / 13 / 40, .55); close(1 / .55, 1.8, .05)


@eq('yarn-factor', 'The attention factor of YaRN', tex=r'\sqrt{t} = 0.1 \ln s + 1', kind='paper',
    source='V3, Section 4.3; YaRN, Eq. 15, writes the left side as the root of 1/t', url=V3,
    matters='Without it, attention over a long input gets flatter than in training.', at='sharper-scores-for-longer-inputs')
def _():
    m = lambda s: 1. if s <= 1 else .1 * math.log(s) + 1                       # yarn_get_mscale in the released code
    close(m(40), 1.369); close(m(40) ** 2, 1.874); close(m(1), 1); close(math.log(40), 3.689)
    q, k = np.array([1., 2.]), np.array([.5, -1.]); close((m(40) * q) @ (m(40) * k), m(40) ** 2 * (q @ k))
    def entropy(z): p = np.exp(z - z.max()); p /= p.sum(); return -(p * np.log(p)).sum()
    z = np.random.default_rng(0).normal(size=(50, 200)); assert all(entropy(x * 1.874) < entropy(x) for x in z)     # sharper
    share = lambda c: math.exp(c) / (1 + math.exp(c)); close(share(1) * 100, 73.1, .05); close(share(m(40) ** 2) * 100, 86.7, .05)


# ------------------------------------------------ the pipeline, by simulation
def play(prog, dur, need):
    """Each device does its list in order; a chunk waits for its inputs. Returns (total time, idle time of each device)."""
    S = len(prog); pc, free, busy, end = [0] * S, [0.] * S, [0.] * S, {}
    while any(pc[d] < len(prog[d]) for d in range(S)):
        moved = False
        for d in range(S):
            while pc[d] < len(prog[d]):
                names = prog[d][pc[d]][1]; dep = [x for n in names for x in need(n)]
                if any(x not in end for x in dep): break
                t = dur[prog[d][pc[d]][0]]; free[d] = max([free[d]] + [end[x] for x in dep]) + t; busy[d] += t
                for n in names: end[n] = free[d]
                pc[d] += 1; moved = True
        assert moved, 'stuck'
    return max(free), [max(free) - b for b in busy]


def one_way(S, split=False):
    def need(n):
        k, m, d = n
        if k == 'F': return [('F', m, d - 1)] if d else []
        if k == 'W': return [('B', m, d)]
        return [('B', m, d + 1), ('F', m, d)] if d < S - 1 else [('F', m, d)]
    return need


def order_1f1b(S, M, keep=None):
    """1F1B; with keep, the weight part W is its own chunk and device d holds keep(d) of them back for the end."""
    prog = []
    for d in range(S):
        f, late = min(S - d, M), []; o = [('F', [('F', m, d)]) for m in range(f)]
        for m in range(M):
            o.append(('B', [('B', m, d)]))
            if keep:
                late.append(m)
                if len(late) > keep(d): o.append(('W', [('W', late.pop(0), d)]))
            if f < M: o.append(('F', [('F', f, d)])); f += 1
        prog.append(o + [('W', [('W', m, d)]) for m in late])
    return prog


def gpipe(S, M): return [[('F', [('F', m, d)]) for m in range(M)] + [('B', [('B', m, d)]) for m in range(M)] for d in range(S)]


def two_ends(S, M, F, B):
    """Greedy: half of the micro-batches from each end, forward first. Plain chunks. Returns the idle time of each device."""
    place = lambda w, k: k if w == 0 else S - 1 - k
    todo = {(w, x, m, k) for w in (0, 1) for x in 'FB' for m in range(M // 2) for k in range(S)}
    dep = lambda w, x, m, k: ((w, 'F', m, k - 1) if k else None) if x == 'F' else ((w, 'B', m, k + 1) if k < S - 1 else (w, 'F', m, k))
    end, free, busy, t = {}, [0.] * S, [0.] * S, 0.
    while todo:
        for d in range(S):
            ready = [o for o in todo if free[d] <= t + 1e-9 and place(o[0], o[3]) == d and (dep(*o) is None or end.get(dep(*o), 9e9) <= t + 1e-9)]
            if ready:
                o = min(ready, key=lambda o: (o[1] == 'B', o[2], o[0])); n = F if o[1] == 'F' else B
                end[o] = free[d] = t + n; busy[d] += n; todo.discard(o)
        later = [e for e in list(end.values()) if e > t + 1e-9]
        if todo: t = min(later)
    return max(free), [max(free) - b for b in busy]


@eq('bubble-1f1b', 'The bubble of a one-way pipeline', tex=r'\text{bubble}_{\text{1F1B}} = (PP - 1)(F + B)', kind='paper',
    source='V3, Table 2; ZeroBubble, Table 2', url=V3, main=True,
    matters='Every GPU of the pipeline waits this long in every step.', at='the-bubble-problem')
def _():
    for S in (2, 4, 8, 16):
        for F, B in ((1, 2), (1, 1), (1.5, 2.25), (2, 1.25)):
            for order in (gpipe(S, 2 * S), order_1f1b(S, 2 * S)):
                for x in play(order, {'F': F, 'B': B}, one_way(S))[1]: close(x, (S - 1) * (F + B), 1e-9)
    span, idle = play(order_1f1b(4, 8), {'F': 1, 'B': 2}, one_way(4)); assert span == 33 and idle == [9.] * 4
    span, idle = play(gpipe(4, 8), {'F': 1, 'B': 2}, one_way(4)); assert span == 33 and idle == [9.] * 4


@eq('idle-share', 'The idle share of a pipeline',
    tex=r'\text{idle share} = \frac{\text{bubble}}{m(F + B) + \text{bubble}} = \frac{PP - 1}{m + PP - 1}', kind='derived',
    source='Our own, from the bubble rule', url='', matters='It says how many micro-batches a long pipeline needs.', at='the-bubble-problem')
def _():
    for S, m, share in ((4, 8, 27), (4, 80, 3.6), (16, 8, 65)):
        span, idle = play(order_1f1b(S, m), {'F': 1, 'B': 2}, one_way(S))
        close(idle[0] / span * 100, share, .5 if share > 5 else .05); close(idle[0] / span, (S - 1) / (m + S - 1), 1e-9)


@eq('overlap', 'Computing and sending at the same time', tex=r'T_{\text{in turn}} = C + N, \qquad T_{\text{overlapped}} = \max(C, N)', kind='derived',
    source='Our simple model of V3, Section 3.2.1', url=V3, main=True,
    matters='At a ratio of 1 to 1, it is the difference between half speed and full speed.', at='the-network-problem')
def _():
    def run(C, N, n):                                      # chunk i computes, then its result is sent; two separate units
        gpu = net = 0.
        for _ in range(n): gpu += C; net = max(net, gpu) + N
        return net
    for C, N in ((3, 3), (3, 6), (5, 2)):
        n = 20000; close(run(C, N, n) / n, max(C, N), 1e-3); assert run(C, N, 1) == C + N
    gpu = net = turn = 0
    for c in (1, 2, 1, 2): gpu += c; net = max(net, gpu) + c; turn += 2 * c
    assert (turn, net) == (12, 8)                          # the figure of the page


@eq('bubble-two-ends', 'The bubble with two ends, plain chunks', tex=r'\text{bubble}_{\text{two ends, plain}} = \left(\frac{PP}{2} - 1\right)(F + B)',
    kind='derived', source='Our own derivation; the idea of two directions is in V3, Section 3.2.1', url=V3,
    matters='Feeding both ends alone cuts the wait to less than half.', at='feeding-the-pipeline-from-both-ends')
def _():
    for S, M, span, idle in ((4, 8, 27, 3), (8, 20, 69, 9), (16, 32, 117, 21)):
        a, b = two_ends(S, M, 1, 2); assert a == span and b == [idle] * S and idle == (S / 2 - 1) * 3
    rng = np.random.default_rng(0)
    for _ in range(25):                                    # a lower bound for any times: no run of the toy is below it
        S, F, B = int(rng.choice([4, 6, 8])), *rng.uniform(.5, 3, 2)
        a, b = two_ends(S, 2 * S, F, B); assert min(b) >= (S / 2 - 1) * (F + B) - 1e-9


@eq('mirror-gradients', 'One gradient from two copies', tex=r'g = g_{\rightarrow} + g_{\leftarrow}', kind='paper',
    source='DeepSeek, the DualPipe example, check of the gradients', url='https://github.com/deepseek-ai/DualPipe/blob/main/examples/example_dualpipe.py',
    matters='Without it, the two copies drift apart into two different models.', at='feeding-the-pipeline-from-both-ends')
def _():
    rng = np.random.default_rng(12); x, y = rng.normal(size=(8, 3)), rng.normal(size=8); w = rng.normal(size=3)
    grad = lambda x, y, w: sum(2 * (a @ w - b) * a for a, b in zip(x, y))
    left, right = grad(x[:4], y[:4], w), grad(x[4:], y[4:], w); assert np.allclose(left + right, grad(x, y, w)) and not np.allclose(left, right)
    assert 2 + 6 == 8 and (2 + 6) / 2 == 4


def dualpipe(r, S, N):
    """The step list of DualPipe.step() in the released dualpipe.py for device r. Phase 0 enters at the near end."""
    h, n = S // 2, min(r, S - 1 - r); mid = r in (h - 1, h)
    o = ['F0'] * (2 * (h - n - 1)) + ['F0', 'F1'] * (n + 1) + ['O1', 'W', 'F1'] * (h - n - 1)
    for i in range(N // 2 - S + n + 1): o += (['F0', 'B1'] if i == 0 and mid else ['F0B1']) + ['F1B0']
    o += ['B1', 'F1B0'] * (h - n - 1); z = False
    for i in range(n + 1):
        half = i == (n + 1) // 2; z |= half and n % 2 == 1; o.append('O1' if z else 'B1'); z |= half and n % 2 == 0; o.append('O0' if z else 'B0')
    return o + ['W', 'O0'] * (h - n - 1) + ['W'] * (n + 1)


def replay(S, N, F, B, W, FB):
    prog = []
    for r in range(S):
        c, p = {}, []
        for x in dualpipe(r, S, N):
            names = []
            for k, ph in zip(x[::2], x[1::2]):
                key = ('F' if k == 'F' else 'B', int(ph) ^ (r >= S // 2)); c[key] = c.get(key, -1) + 1; names.append((*key, c[key], r))
            p.append((x if x == 'W' else 'FB' if len(x) == 4 else x[0], names))
        assert all(v == N // 2 - 1 for v in c.values()) and len(c) == 4 and sum(q == 'W' for q, _ in p) == sum(q == 'O' for q, _ in p)
        prog.append(p)
    def need(n):
        k, w, m, r = n; back, on = (r - 1, r + 1) if w == 0 else (r + 1, r - 1)
        if k == 'F': return [('F', w, m, back)] if 0 <= back < S else []
        return [('F', w, m, r)] + ([('B', w, m, on)] if 0 <= on < S else [])
    return play(prog, {'F': F, 'B': B, 'O': B - W, 'W': W, 'FB': FB}, need)


@eq('bubble-dualpipe', 'The three bubbles of Table 2',
    tex=r'\text{1F1B: } (PP-1)(F+B) \qquad \text{ZB1P: } (PP-1)(F+B-2W) \qquad \text{DualPipe: } \left(\frac{PP}{2}-1\right)(F\&B+B-3W)',
    kind='paper', source='V3, Table 2; ZB1P from ZeroBubble, Table 2', url=V3, main=True,
    matters='It shows what a split backward and two directions save, in the same units.', at='feeding-the-pipeline-from-both-ends')
def _():
    for S in (4, 8, 16):
        for F, B, W in ((1, 2, 1), (1, 2.3, 1), (1.2, 2.5, 1), (1, 2.5, .5)):
            for x in play(order_1f1b(S, 2 * S, keep=lambda d: d), {'F': F, 'B': B - W, 'W': W}, one_way(S))[1]: close(x, (S - 1) * (F + B - 2 * W), 1e-9)
        for N in (2 * S, 3 * S, 5 * S):
            for x in replay(S, N, 1, 2, 1, 3)[1]: close(x, (S / 2 - 1) * (3 + 2 - 3), 1e-9)
            close(max(replay(S, N, 1, 2, 1, 2)[1]), (S / 2 - 1) * (2 + 2 - 3), 1e-9)              # a faster overlapped pair, the busiest wait
    assert [(S - 1) * 3 for S in (4, 16)] == [9, 45] and [(S // 2 - 1) * 2 for S in (4, 16)] == [2, 14]
    assert max(abs(x - 3 * (3 + 2.5 - 3.6)) for x in replay(8, 20, 1, 2.5, 1.2, 3)[1]) > .5       # uneven times: the formula is not exact


@eq('memory', 'The model state on one GPU',
    tex=r'\text{bytes on a GPU} = P \times (2 + 4) + \frac{P_{\text{shared}} \times 8}{128} + \frac{P_{\text{expert}} \times 8}{2}', kind='derived',
    source='Our own; formats from V3, Section 3.3.3, layout from Section 3.2', url=V3,
    matters='It shows that a GPU can hold two stages, which DualPipe needs.', at='how-much-memory-does-the-model-state-take')
def _():
    d, h = 7168, 128                                       # count the weights from config.json
    mla = d * 1536 + 1536 + 1536 * h * 192 + d * 576 + 512 + 512 * h * 256 + h * 128 * d
    ex, gate, emb = 3 * d * 2048, 256 * d, 129280 * d
    shared = 61 * (mla + 2 * d) + 3 * 3 * d * 18432 + 58 * (ex + gate) + 2 * emb + d + (2 * d * d + 2 * d + mla + 2 * d + ex + gate + d)
    expert = 59 * 256 * ex; close(shared / 1e9, 17.45, .01); close(expert / 1e9, 665.2, .05); close((shared + expert) / 1e9 * 14 / 1e3, 9.6, .05)
    s, e = shared * 2 / 16, expert * 2 / 16 / 64; close(s / 1e9, 2.18, .005); close(e / 1e9, 1.30, .005)
    a, b, c = (s + e) * 6, s * 8 / 128, e * 8 / 2
    close(a / 1e9, 20.9, .05); close(b / 1e9, .14, .005); close(c / 1e9, 5.2, .05); close((a + b + c) / 1e9, 26.2, .05); close((a + (b + c) / 2) / 1e9, 23.6, .05)
    close(2 * emb * 6 / 1e9, 11.1, .05); close(1e9 * 14 / 1e9, 14); assert 2048 // 16 // 64 == 2 and 256 // 64 == 4


# ------------------------------------------------ FP8, by its bit patterns
def decode(byte):
    """The value of one E4M3 byte, from the encoding table: bias 7, S.1111.111 is NaN, exponent 0 has no leading 1."""
    S, E, M = byte >> 7, byte >> 3 & 15, byte & 7
    if E == 15 and M == 7: return math.nan
    return (-1) ** S * (2. ** (E - 7) * (1 + M / 8) if E else M * 2. ** -9)


CODES = [b for b in range(128) if not math.isnan(decode(b))]
def fp8(x):
    """Search all codes for the nearest value; a tie goes to the even code. Beyond the range: 448."""
    b = min(CODES, key=lambda c: (abs(decode(c) - abs(x)), c & 1)); return math.copysign(decode(b), x)
def torch_fp8(x): return torch.tensor(x, dtype=torch.float64).to(torch.float8_e4m3fn)


@eq('e4m3', 'The value of an FP8 byte', tex=r'x = (-1)^{S} \times 2^{E - 7} \times \left(1 + \frac{M}{8}\right)', kind='paper',
    source='FP8 Formats for Deep Learning, Table 1', url=FP8, main=True,
    matters='It fixes the few values that a byte can stand for, and so how far each number must move.', at='what-eight-bits-can-hold')
def _():
    real = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double().numpy()                 # every byte, decoded by torch
    for b in range(256): assert (math.isnan(decode(b)) and math.isnan(real[b])) or decode(b) == real[b]
    close(decode(0b01000100), 3); close(decode(0b01111110), 448); close(decode(0b00001000), 2 ** -6, 0)
    assert torch_fp8([3.]).view(torch.uint8).item() == 0b01000100
    assert sorted(v for v in map(decode, CODES) if v >= 256) == [256, 288, 320, 352, 384, 416, 448]
    assert [v for v in map(decode, CODES) if 1 <= v <= 2] == [1 + k / 8 for k in range(9)]
    for x, y in ((300, 288), (1.1, 1.125), (2.24, 2.25), (.3, .3125), (1e-4, 0), (.004, .00390625), (.00448, .00390625)):
        assert fp8(x) == y == torch_fp8([x]).double().item()


@eq('e4m3-small', 'The band below the smallest normal number',
    tex=r'x = (-1)^{S} \times 2^{-6} \times \frac{M}{8} = (-1)^{S} \times M \times 2^{-9}', kind='paper', source='FP8 Formats for Deep Learning, Table 1',
    url=FP8, matters='It gives zero a code and sets the size below which a number is lost.', at='what-eight-bits-can-hold')
def _():
    real = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double().numpy()
    for S in (0, 1):
        for M in range(8): assert real[S << 7 | M] == (-1) ** S * 2. ** -6 * M / 8 == (-1) ** S * M * 2. ** -9
    close(real[2], .0039, 5e-5); close(2 ** -9, .00195, 5e-6); assert real[8] - real[7] == 2. ** -9        # no jump into the normal band


@eq('fp8-error', 'The largest rounding error', tex=r'\frac{|\mathrm{fp8}(x) - x|}{|x|} \le \frac{1}{16} = 6.25\%', kind='derived',
    source='Our own, from the format', url='', matters='It says how coarse the arithmetic is, for small and large numbers alike.', at='rounding-a-number-by-hand')
def _():
    x = np.exp(np.random.default_rng(1).uniform(math.log(2 ** -6), math.log(448), 400000)); y = torch_fp8(x).double().numpy()
    e = abs(y - x) / x; assert .0587 < e.max() <= 1 / 17 + 1e-12 < 1 / 16
    close(abs(torch_fp8([1.0625]).double().item() - 1.0625) / 1.0625 * 100, 5.9, .05)
    tiny = abs(fp8(.0011) - .0011) / .0011; assert tiny > 1 / 16                                           # the bound needs a normal number


@eq('scale', 'Scale, round, scale back',
    tex=r'''s = \frac{448}{\max_{i \in G} |x_i|}, \qquad q_i = \mathrm{fp8}(s \, x_i), \qquad \hat{x}_i = \frac{q_i}{s}''', kind='paper',
    source='V3, Section 3.3.2, in words; the letters are ours', url=V3, main=True,
    matters='Without a scale, activations fall outside the narrow window of FP8.', at='why-one-scale-for-a-whole-tensor-breaks')
def _():
    for big, s, back, err in ((2., 224, .010045, .4), (1000., .448, .00872, 12.8)):
        g = [.5, -1.2, big, .01]; sc = 448 / max(map(abs, g)); close(sc, s); assert abs(fp8(sc * big)) == 448
        r = fp8(sc * .01) / sc; close(r, back, 5e-6); close(abs(r - .01) / .01 * 100, err, .05)


@eq('power-scale', 'A scale that is a power of two', tex=r's_2 = 2^{\lfloor \log_2 s \rfloor}', kind='derived',
    source='Our formula for "integral power of 2" in V3, Section 3.3.3', url=V3,
    matters='Such a scale changes only the exponent, so scaling adds no error of its own.', at='why-one-scale-for-a-whole-tensor-breaks')
def _():
    close(math.log2(.448), -1.16, .005); s2 = 2. ** math.floor(math.log2(.448)); assert s2 == .25 and fp8(1000 * s2) == 256 and 256 / s2 == 1024; close((1024 - 1000) / 1000 * 100, 2.4)
    for m in np.exp(np.random.default_rng(2).uniform(-20, 20, 2000)): t = m * 2. ** math.floor(math.log2(448 / m)); assert 224 * (1 - 1e-12) < t <= 448 * (1 + 1e-12)
    x = np.random.default_rng(3).normal(size=5000).astype(np.float32); assert np.array_equal(x * np.float32(.25) / np.float32(.25), x)
    assert not np.array_equal(x * np.float32(.448) / np.float32(.448), x)


@eq('scale-bytes', 'What the scales cost', tex=r'\text{bytes for each number} = 1 + \frac{4}{n}', kind='count',
    source='Our own; a 4-byte scale is our assumption', url='', matters='It shows why a group cannot be as small as one number.', at='what-the-scales-cost')
def _():
    x = np.zeros((128, 1024), np.int8); tile = np.zeros((128, 8), np.float32); block = np.zeros((1, 8), np.float32)
    close((x.nbytes + tile.nbytes) / x.size, 1.031); close(block.nbytes / x.nbytes * 100, .02, .005); assert 1 + 4 / 1 == 5


@eq('three-gemms', 'The three products of a linear layer', tex=r'Y = X W, \qquad G_X = G \, W^{\top}, \qquad G_W = X^{\top} G', kind='standard',
    source='Backpropagation; the names from V3, Section 3.3.1 and Figure 6', url=V3,
    matters='These products are almost all the arithmetic, so they are what FP8 speeds up.', at='the-three-products-of-a-linear-layer')
def _():
    rng = np.random.default_rng(4); X, W, C = rng.normal(size=(4, 3)), rng.normal(size=(3, 5)), rng.normal(size=(4, 5))
    loss = lambda X, W: (np.tanh(X @ W) * C).sum(); G = C / np.cosh(X @ W) ** 2
    def slope(f, A):
        out = np.zeros_like(A)
        for i in np.ndindex(*A.shape): D = np.zeros_like(A); D[i] = 1e-6; out[i] = (f(A + D) - f(A - D)) / 2e-6
        return out
    assert np.allclose(slope(lambda A: loss(A, W), X), G @ W.T, atol=1e-7) and np.allclose(slope(lambda A: loss(X, A), W), X.T @ G, atol=1e-7)
    X, W, G = np.array([[2, 3]]), np.array([[4], [5]]), np.array([[2]])
    assert (X @ W).item() == 23 and (G @ W.T).tolist() == [[8, 10]] and (X.T @ G).tolist() == [[4], [6]]


@eq('relative-error', 'The relative error of a list', tex=r'\text{error} = \frac{\lVert \hat{x} - x \rVert}{\lVert x \rVert}', kind='standard',
    source='The usual relative error in the Euclidean norm', url='https://en.wikipedia.org/wiki/Relative_change',
    matters='One number lets us compare the three ways to group the scales.', at='our-experiment-one-scale-against-small-groups')
def _():
    err = lambda a, b: math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b))) / math.sqrt(sum(q * q for q in b)); close(err([3, 5], [3, 4]) * 100, 20)
    x = np.random.default_rng(5).normal(size=(128, 1024)); t = x.reshape(128, 8, 128); s = 448 / abs(t).max(2, keepdims=True)      # tiles, a fresh matrix
    close(err((torch_fp8(t * s).double().numpy() / s).ravel(), x.ravel()) * 100, 2.57, .03)


@eq('row-error', 'The mean error of the rows', tex=r'\text{row error} = \frac{1}{R} \sum_{i=1}^{R} \frac{\lVert \hat{x}_i - x_i \rVert}{\lVert x_i \rVert}',
    kind='derived', source='Our own measure, as in part3_fp8.py', url='', matters='One error for the whole matrix would hide that the small rows are gone.',
    at='our-experiment-one-scale-against-small-groups')
def _():
    norm = np.linalg.norm; row = lambda a, b: np.mean([norm(p - q) / norm(q) for p, q in zip(a, b)])
    x, back = np.array([[100.], [1.]]), np.array([[100.], [0.]]); close(norm(back - x) / norm(x) * 100, 1, .005); close(row(back, x), .5)
    rng = np.random.default_rng(13); x = rng.normal(size=(128, 1024)) * 10 ** (-8 * rng.random((128, 1)))       # S = 8, one scale
    s = 448 / abs(x).max(); b = torch_fp8(x * s).double().numpy() / s; assert norm(b - x) / norm(x) < .03 and .2 < row(b, x) < .45


@eq('lost-to-zero', 'Which numbers become zero', tex=r'|x| < \frac{2^{-10} \times A}{448} = \frac{A}{458{,}752}', kind='derived',
    source='Our own, from the format and the scale', url='', matters='It predicts how much of a tensor one outlier erases.',
    at='our-experiment-one-scale-against-small-groups')
def _():
    assert 448 * 2 ** 10 == 458752
    assert fp8(.0039 * .25) == 0 < fp8(.0040 * .25) and fp8(.003 * .448) > 0                              # another scale, another limit
    for A in (1000., 1e5):
        cut = A / 458752; assert fp8(cut * .999 * 448 / A) == 0 and fp8(cut * 1.001 * 448 / A) > 0
    close(1000 / 458752, .0022, 5e-5); close(1e5 / 458752, .218)
    lost = math.erf(1e5 / 458752 / math.sqrt(2)) * 100; close(lost, 17.3, .05)
    saved = json.loads((HERE.parent / 'results/part3_fp8.json').read_text())['outlier_sweep'][-1]['tensor']['zero_pct']; close(saved, 17.28, .005); assert abs(saved - lost) < .3


# ------------------------------------------------ sums
def cut(x, bits=14):
    """Keep the top bits of a number and drop the rest."""
    if x == 0: return 0.
    u = 2. ** (math.floor(math.log2(abs(x))) - bits + 1); return math.trunc(x / u) * u


@eq('dot', 'The dot product', tex=r'y = \sum_{k=1}^{K} a_k \, b_k', kind='standard', source='Textbook definition',
    url='https://en.wikipedia.org/wiki/Dot_product', matters='Every output of a matrix product is such a sum, thousands of terms long.', at='the-second-problem-adding-up')
def _():
    a, b = np.random.default_rng(6).normal(size=(2, 4096)); t = 0.
    for p, q in zip(a, b): t += p * q
    close(t, (a[None] @ b[:, None]).item(), 1e-9); assert 4096 / 128 == 32
    r = 100.
    for _ in range(10): r = math.floor((r + .4))            # three digits
    assert r == 100; close(4 / 104 * 100, 3.8, .05)


@eq('one-addition', 'The loss in one narrow addition',
    tex=r'\text{loss in one addition} < 2^{e-13} \le \frac{|y|}{2^{13}} = \frac{|y|}{8{,}192}', kind='derived',
    source='Our own, for the 14 bits of V3, Section 3.3.2', url=V3,
    matters='The loss grows with the running sum, so long sums must be cut into pieces.', at='the-second-problem-adding-up')
def _():
    worst = 0
    for y in np.exp(np.random.default_rng(7).uniform(-5, 12, 100000)):
        loss, e = y - cut(y), math.floor(math.log2(y)); assert 0 <= loss < 2. ** (e - 13) <= y / 8192; worst = max(worst, loss / y)
    assert worst > .9 / 8192                                                                              # the bound is nearly reached
    assert cut(1000.) == 1000 == cut(1000.05) and cut(1000.07) == 1000.0625; close(100 / 8192, .012)


@eq('sum-error', 'The error of a sum, against its terms', tex=r'\text{error} = \frac{|\hat{y} - y|}{\sum_{k} |a_k \, b_k|}', kind='standard',
    source='The usual error measure for sums (compare Higham, Accuracy and Stability of Numerical Algorithms, Chapter 4)',
    url='https://epubs.siam.org/doi/book/10.1137/1.9780898718027', matters='Dividing by the result would explode when the terms cancel.', at='the-second-problem-adding-up')
def _():
    close(4 / (100 + 10 * .4) * 100, 3.8, .05); rng = np.random.default_rng(8); long, short = [], []
    for _ in range(150):                                   # a fresh, smaller run of the article's simulation
        p = torch_fp8(rng.normal(size=4096)).double().numpy() * torch_fp8(rng.normal(size=4096)).double().numpy(); a = b = 0.; tot = np.float32(0)
        for k, x in enumerate(p.tolist()):
            a, b = cut(a + x), cut(b + x)
            if k % 128 == 127: tot = np.float32(tot + b); b = 0.
        n = abs(p).sum(); long.append(abs(a - p.sum()) / n); short.append(abs(float(tot) - p.sum()) / n)
    close(np.mean(long) * 100, .0643, .012); close(np.mean(short) * 100, .0009, .0002); assert max(long) > 40 * max(short)


@eq('scaled-sum', 'A sum of pieces with their own scales',
    tex=r'\hat{y} = \sum_{g} \frac{\sum_{k \in g} q^{a}_{k} \, q^{b}_{k}}{s^{a}_{g} \, s^{b}_{g}}', kind='derived',
    source='Our equation for the words of V3, Section 3.3.2', url=V3, main=True,
    matters='Adding the pieces before scaling back gives a wrong answer.', at='why-128-fits-both-ideas')
def _():
    close(80 / 8 + 120 / 4, 40); rng = np.random.default_rng(9); right, wrong = [], []
    for _ in range(100):
        a, b = rng.normal(size=(2, 8, 128)) * np.exp(rng.normal(0, 2, (2, 8, 1))); y = (a * b).sum(); n = abs(a * b).sum()
        sa, sb = (448 / abs(v).max(1, keepdims=True) for v in (a, b)); qa, qb = (torch_fp8(v * s).double().numpy() for v, s in ((a, sa), (b, sb)))
        close((((a * sa) * (b * sb)).sum(1) / (sa * sb)[:, 0]).sum() / n, y / n, 1e-12)            # exact when nothing is rounded
        pieces = (qa * qb).sum(1); y2 = (pieces / (sa * sb)[:, 0]).sum(); y3 = pieces.sum() / (sa * sb).mean()
        right.append(abs(y2 - y) / n); wrong.append(abs(y3 - y) / n)
    assert max(right) < (17 / 16) ** 2 - 1 and np.median(wrong) > 10 * np.median(right)      # one shared scale is far worse


# ------------------------------------------------ AdamW and the wide weights
@eq('adamw-step', 'One step of AdamW', tex=r'\Delta w = -\eta \left( \frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda w \right)', kind='paper',
    source='AdamW, Algorithm 2, line 12, in the PyTorch form', url=ADAMW, matters='Its size is about the learning rate, whatever the size of the gradient.',
    at='the-adamw-step-and-why-master-weights-stay-wide')
def _():
    eta, b1, b2, lam = 2.2e-4, .9, .95, .1; rng = np.random.default_rng(10); grads = rng.normal(size=20)
    w = torch.tensor([.006], dtype=torch.float64, requires_grad=True); opt = torch.optim.AdamW([w], lr=eta, betas=(b1, b2), eps=1e-8, weight_decay=lam)
    x, m, v = .006, 0., 0.
    for t, g in enumerate(grads, 1):
        w.grad = torch.tensor([g], dtype=torch.float64); opt.step()
        m, v = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g * g; x += -eta * (m / (1 - b1 ** t) / (math.sqrt(v / (1 - b2 ** t)) + 1e-8) + lam * x)
        close(w.item(), x, 1e-15)
    for g in (2., 200.):                                   # a constant gradient: the averages are g and g squared, the fraction is 1
        m = v = 0.
        for t in range(1, 40):
            m, v = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g * g; close(m / (1 - b1 ** t), g, 1e-9); close(m / (1 - b1 ** t) / math.sqrt(v / (1 - b2 ** t)), 1, 1e-9)


@eq('lost-step', 'When a step rounds away', tex=r'|\Delta w| < \frac{\text{gap}}{2}', kind='derived', source='Our own, from rounding to the nearest number', url='',
    matters='With 16-bit master weights, the last steps of the run would change nothing.', at='the-adamw-step-and-why-master-weights-stay-wide')
def _():
    bf = lambda x: torch.tensor(x, dtype=torch.float64).to(torch.bfloat16)
    w = bf(.006); gap = (w.view(torch.int16) + 1).view(torch.bfloat16).double().item() - w.double().item()
    assert gap == 2. ** -15; close(gap, .0000305, 5e-8); close(gap / 2, .0000153, 5e-8); W = w.double().item(); close(W, .006012, 5e-7)
    for part, moves in ((.49, False), (.51, True)): assert (bf(W - part * gap).item() != w.item()) == moves
    assert bf(W - 7.3e-6).item() == w.item(); close(W - bf(W - 2.2e-4).item(), .0002136, 5e-8)
    f = torch.tensor(W, dtype=torch.float32); close(W - (f - 7.3e-6).item(), 7.3e-6, 5e-9)
    small = bf(.001); S = small.double().item(); close(2. ** -18, .0000038, 5e-8); assert bf(S - 7.3e-6).item() != small.item()
    keep = w.clone()
    for _ in range(1000): keep = bf(keep.double().item() - 7.3e-6)
    assert keep.item() == w.item()                         # a thousand late steps, and the 16-bit weight has not moved
