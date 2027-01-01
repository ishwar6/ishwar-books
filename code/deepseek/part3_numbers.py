"""Part 3: the arithmetic behind DeepSeek-V3's training run, from the numbers printed in the V3 report.

Every input number comes from the DeepSeek-V3 Technical Report (arXiv 2412.19437), the ISCA 2025 paper
(arXiv 2505.09343) or NVIDIA's H100 page; every output is DERIVED (our own arithmetic). It shows:
  1. the learning-rate and batch-size schedules over the 14.8T tokens (series for the figure)
  2. tokens per step, and about how many steps the run took (assumes the batch ramp is linear in tokens)
  3. the two context-extension phases in tokens, against the V3.1 model card
  4. checks of the cost paragraph (GPU hours, days on 2,048 GPUs, dollars)
  5. the 6ND compute estimate and the implied speed per GPU
  6. pipeline bubbles: the Table 2 formulas with toy numbers, a toy GPipe / 1F1B simulation, and a toy schedule
     that feeds micro-batches from both ends (plain chunks, no overlap, no split backward); then ZB1P and the step
     list of the released DualPipe code, replayed with the same toy times
  7. a rough memory budget per GPU under the parallelism plan
  8. FP8 E4M3 by hand: the value of a code, and four numbers rounded step by step (pure Python, no torch)
  9. YaRN: how much slower each pair of the RoPE key turns, by the paper's ramp and by the released code's ramp
  10. one small optimizer step on a BF16 and on an FP32 weight
Run: ~/.venvs/attn/bin/python part3_numbers.py  ->  results/part3_numbers_stdout.txt, results/part3_numbers.json
"""
import math
from common import Log, save

log = Log('part3_numbers')
OUT = {}
T = 1e12
SEQ = 4096                                     # pre-training sequence length (V3 p.22)

# ---------------- 1. schedules ----------------
LR_MAX, LR_MIN, LR_END = 2.2e-4, 2.2e-5, 7.3e-6


def lr_at(tok):
    """V3 p.22-23: constant 2.2e-4 to 10T; cosine to 2.2e-5 over 4.3T; 2.2e-5 for 333B; 7.3e-6 for 167B.
    (The 2K-step warm-up covers only the first few tens of billions of tokens; ignored here.)"""
    if tok <= 10 * T:
        return LR_MAX
    if tok <= 14.3 * T:
        f = (tok - 10 * T) / (4.3 * T)
        return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * f))
    if tok <= 14.633 * T:
        return LR_MIN
    return LR_END


def batch_at(tok):
    """V3 p.23: 3072 -> 15360 sequences over the first 469B tokens (shape not given; we assume linear), then 15360."""
    return 3072 + (15360 - 3072) * min(tok, 469e9) / 469e9


xs = [i * 0.05 * T for i in range(int(14.8 / 0.05) + 1)]
# the warm-up: 2,000 steps from 0; its length in tokens assumes the batch ramp is linear in tokens
WARM = 469e9 / 4 * (math.exp(2000 * 4096 * 12288 / 469e9) - 1)
OUT['lr'] = [[0.0, 0.0], [WARM / T, 2.2e-4]] + [[x / T, lr_at(x)] for x in xs if x > WARM]
OUT['warmup_tokens'] = WARM
OUT['batch'] = [[x / 1e9, batch_at(x)] for x in [i * 10e9 for i in range(0, 61)]]
log('1. Learning rate (V3 p.22-23)')
for t in [5, 10, 12.15, 14.3, 14.5, 14.7]:
    log(f'   at {t:>5} T tokens: {lr_at(t * T):.3e}')
log(f'   cosine midpoint check: 2.2e-5 + 0.5 x (2.2e-4 - 2.2e-5) x (1 + cos(pi/2)) = {LR_MIN + 0.5 * (LR_MAX - LR_MIN):.3e}')
log(f'   phases add up: 10 + 4.3 + 0.333 + 0.167 = {10 + 4.3 + 0.333 + 0.167:.1f} T tokens')

# ---------------- 2. tokens per step, number of steps ----------------
tps_max = 15360 * SEQ
tps_min = 3072 * SEQ
steps_ramp, tok, dt = 0.0, 0.0, 1e9
while tok < 469e9:
    steps_ramp += dt / (batch_at(tok + dt / 2) * SEQ)
    tok += dt
steps_rest = (14.8 * T - 469e9) / tps_max
log('')
log('2. Tokens per optimizer step')
log(f'   start: 3,072 x 4,096 = {tps_min:,} tokens   full: 15,360 x 4,096 = {tps_max:,} tokens')
log(f'   steps in the 469B-token ramp (linear ramp assumed): {steps_ramp:,.0f}')
log(f'   steps after the ramp: (14.8T - 469B) / {tps_max:,} = {steps_rest:,.0f}')
log(f'   total: about {steps_ramp + steps_rest:,.0f} steps')
OUT['steps'] = {'tps_min': tps_min, 'tps_max': tps_max, 'ramp': steps_ramp, 'rest': steps_rest}

# ---------------- 3. context extension ----------------
p1 = 1000 * 1920 * 32768
p2 = 1000 * 480 * 131072
log('')
log('3. Context extension (V3 p.23): two phases of 1,000 steps')
log(f'   phase 1: 1,000 steps x 1,920 sequences x 32,768 tokens  = {p1 / 1e9:.1f}B tokens')
log(f'   phase 2: 1,000 steps x   480 sequences x 131,072 tokens = {p2 / 1e9:.1f}B tokens')
log(f'   V3.1 card: 32K phase 630B tokens = {630e9 / p1:.1f} x;  128K phase 209B tokens = {209e9 / p2:.2f} x')
log(f'   YaRN attention factor sqrt(t) = 0.1 ln(40) + 1 = {0.1 * math.log(40) + 1:.4f}')
log(f'   the released inference code (model.py) multiplies the attention scores by its square: {(0.1 * math.log(40) + 1) ** 2:.4f}')
OUT['ctx'] = {'p1': p1, 'p2': p2}

# ---------------- 4. cost checks ----------------
G = 2048
log('')
log('4. The cost paragraph (V3 p.5), checked')
log(f'   180K GPU hours per trillion tokens x 14.8 = {180 * 14.8:,.0f}K GPU hours (paper: 2,664K)')
log(f'   180K GPU hours / 2,048 GPUs / 24 = {180e3 / G / 24:.2f} days per trillion tokens (paper: 3.7)')
for name, h in [('pre-training', 2664e3), ('context extension', 119e3), ('post-training', 5e3), ('total', 2788e3)]:
    log(f'   {name:<18} {h / 1e3:>6,.0f}K GPU hours = {h / G / 24:5.1f} days on 2,048 GPUs = ${h * 2 / 1e6:.3f}M at $2/hour')
ctx_tok = p1 + p2
log(f'   per trillion tokens: pre-training 180K hours; context extension {119e3 / (ctx_tok / T) / 1e3:,.0f}K hours '
    f'({119e3 / (ctx_tok / T) / 180e3:.1f} x more, longer sequences)')
OUT['cost'] = {'days_pre': 2664e3 / G / 24, 'days_total': 2788e3 / G / 24}

# 4b. the same numbers turned round: tokens per GPU hour, per GPU second, dollars per token
tok_h = T / 180e3
tok_s = tok_h / 3600
full = 15360 * SEQ
log('')
log('4b. The rate, turned round (DERIVED from "180K GPU hours per trillion tokens")')
log(f'   tokens per GPU hour: 1e12 / 180,000 = {tok_h:,.0f}')
log(f'   tokens per GPU second: {tok_h:,.0f} / 3,600 = {tok_s:,.0f}')
log(f'   whole cluster: 2,048 x {tok_s:,.2f} = {G * tok_s:,.0f} tokens per second, or {G * tok_s * 86400 / 1e9:.1f}B a day')
log(f'   one full step of {full:,} tokens: {full / (G * tok_s):.1f} seconds')
log(f'   at $2 per GPU hour: ${2 / (tok_h / 1e6):.2f} per million tokens, ${2 * 180e3:,.0f} per trillion tokens')
log(f'   context extension: {ctx_tok / 1e9:.1f}B tokens in 119K GPU hours = {ctx_tok / 119e3:,.0f} tokens per GPU hour')
log(f'   shares of the 2,788K GPU hours: pre-training {2664 / 2788:.1%}, context extension {119 / 2788:.1%}, '
    f'post-training {5 / 2788:.1%}')
log(f'   price check: 2,788,000 x $1 = ${2788e3 * 1 / 1e6:.3f}M;  x $2 = ${2788e3 * 2 / 1e6:.3f}M;  x $4 = ${2788e3 * 4 / 1e6:.3f}M')
OUT['rate'] = {'tok_per_gpu_hour': tok_h, 'tok_per_gpu_second': tok_s, 'cluster_tok_per_second': G * tok_s,
               'seconds_per_full_step': full / (G * tok_s), 'usd_per_million_tokens': 2 / (tok_h / 1e6),
               'ctx_tok_per_gpu_hour': ctx_tok / 119e3}

# ---------------- 5. 6ND ----------------
N_ACT, D = 37e9, 14.8e12
flops_6nd = 6 * N_ACT * D
flops_isca = 250e9 * D                         # ISCA 2025 p.4 Table 2: about 250 GFLOPS per token
secs = 2664e3 * 3600
log('')
log('5. Compute estimate (pre-training only)')
log(f'   6 x N x D = 6 x 37e9 x 14.8e12 = {flops_6nd:.3e} FLOPs')
log(f'   ISCA paper, 250 GFLOPs per token x 14.8e12 = {flops_isca:.3e} FLOPs')
log(f'   GPU-seconds: 2,664,000 x 3,600 = {secs:.4e}')
pk_bf16, pk_fp8 = 1979 / 2, 3958 / 2          # H100 SXM page lists these "with sparsity"; dense is half
for name, f in [('6ND', flops_6nd), ('ISCA', flops_isca)]:
    v = f / secs / 1e12
    log(f'   {name:<4}: {v:,.0f} TFLOPS per GPU on average = {v / pk_bf16:.0%} of dense BF16 peak ({pk_bf16:.0f}), '
        f'{v / pk_fp8:.0%} of dense FP8 peak ({pk_fp8:.0f})')
OUT['flops'] = {'6nd': flops_6nd, 'isca': flops_isca, 'tflops_6nd': flops_6nd / secs / 1e12,
                'tflops_isca': flops_isca / secs / 1e12}

# ---------------- 6. pipeline bubbles ----------------
log('')
log('6a. Bubble formulas of V3 Table 2 (p.13) with toy times F = 1, B = 2 (of which W = 1), F&B = F + B = 3')
PP, F, B, W, FB = 16, 1, 2, 1, 3
bub = {'1F1B': (PP - 1) * (F + B), 'ZB1P': (PP - 1) * (F + B - 2 * W), 'DualPipe': (PP / 2 - 1) * (FB + B - 3 * W)}
for k, v in bub.items():
    log(f'   {k:<9} PP = 16: bubble = {v:g} time units')
OUT['bubble_formulas'] = bub


def simulate(order, S, M, F=1, B=2):
    """Run each device's list of ops in order; an op starts when its device is free and its input has arrived."""
    end, free, busy = {}, [0.0] * S, [[] for _ in range(S)]
    todo = [list(o) for o in order]
    while any(todo):
        progressed = False
        for d in range(S):
            if not todo[d]:
                continue
            kind, m = todo[d][0]
            if kind == 'F':
                dep = ('F', m, d - 1) if d > 0 else None        # the first stage reads its input from data
            else:
                dep = ('B', m, d + 1) if d < S - 1 else ('F', m, d)
            if dep is not None and dep not in end:
                continue
            start = max(free[d], end[dep] if dep else 0.0)
            t = F if kind == 'F' else B
            end[(kind, m, d)] = start + t
            free[d] = start + t
            busy[d].append((kind, m, start, start + t))
            todo[d].pop(0)
            progressed = True
        assert progressed
    span = max(free)
    idle = sum(span - sum(e - s for _, _, s, e in busy[d]) for d in range(S)) / S
    return busy, span, idle


S, M = 4, 8
gpipe = [[('F', m) for m in range(M)] + [('B', m) for m in range(M)] for d in range(S)]
ofob = []
for d in range(S):
    w = min(S - d - 1, M)
    o = [('F', m) for m in range(w)]
    for i in range(M - w):
        o += [('F', w + i), ('B', i)]
    o += [('B', m) for m in range(M - w, M)]
    ofob.append(o)
log('')
log(f'6b. Toy simulation: {S} pipeline stages, {M} micro-batches, F = 1, B = 2')
sims = {}
for name, order in [('GPipe', gpipe), ('1F1B', ofob)]:
    busy, span, idle = simulate(order, S, M)
    sims[name] = {'busy': busy, 'span': span, 'idle': idle}
    log(f'   {name:<6} total time {span:g}, idle time per device {idle:g} = {idle / span:.0%} of the run '
        f'(formula (S-1)(F+B) = {(S - 1) * 3})')
log('   the difference between them is memory: at its peak, stage 0 holds activations of '
    f'{M} micro-batches in GPipe and {S} in 1F1B')
OUT['sim'] = sims


def simulate_two(S, MA, MB, F=1, B=2):
    """A toy schedule fed from both ends. Two copies of the model share the S devices: copy A runs left to right
    (its stage k is on device k), copy B runs right to left (its stage k is on device S-1-k). A device does one
    chunk at a time. Rule: when a device is free it starts a ready forward chunk, else a ready backward chunk,
    lowest micro-batch first. Plain chunks only: no overlap of F with B and no split backward, and it ignores
    activation memory. With MB = 0 it is a one-direction pipeline."""
    dev = {}
    for c, M in (('A', MA), ('B', MB)):
        for m in range(M):
            for k in range(S):
                dev[(c, 'F', m, k)] = dev[(c, 'B', m, k)] = k if c == 'A' else S - 1 - k

    def dep(o):
        c, kind, m, k = o
        if kind == 'F':
            return (c, 'F', m, k - 1) if k > 0 else None
        return (c, 'B', m, k + 1) if k < S - 1 else (c, 'F', m, k)

    end, free, busy, todo, t = {}, [0.0] * S, [[] for _ in range(S)], set(dev), 0.0
    while todo:
        for d in range(S):
            if free[d] > t:
                continue
            ready = [o for o in todo if dev[o] == d and (dep(o) is None or end.get(dep(o), math.inf) <= t)]
            if not ready:
                continue
            o = min(ready, key=lambda o: (o[1] != 'F', o[2], o[0]))
            dur = F if o[1] == 'F' else B
            end[o] = free[d] = t + dur
            busy[d].append((o[0], o[1], o[2], t, t + dur))
            todo.discard(o)
        t = min(e for e in list(end.values()) + free if e > t) if todo else t
    span = max(free)
    return busy, span, [span - sum(e - s for *_, s, e in busy[d]) for d in range(S)]


log('')
log('6c. Toy schedule fed from BOTH ends (plain chunks: no overlap, no split backward), F = 1, B = 2')
two = {}
for S2, MA, MB in [(4, 8, 0), (4, 4, 4), (8, 10, 10), (16, 16, 16)]:
    busy, span, idle = simulate_two(S2, MA, MB)
    assert len(set(idle)) == 1
    name = f'{S2} stages, {MA} + {MB} micro-batches'
    half = (S2 // 2 - 1) * 3 if MB else (S2 - 1) * 3
    log(f'   {name:<32} total time {span:g}, idle time per device {idle[0]:g} = {idle[0] / span:.0%} of the run '
        f'({"(S/2-1)(F+B)" if MB else "(S-1)(F+B)"} = {half})')
    if S2 == 4:
        peaks = []
        for d in range(S2):
            c = top = 0
            for _, x in sorted((o[4], 1 if o[1] == 'F' else -1) for o in busy[d]):
                c += x
                top = max(top, c)
            peaks.append(top)
        log(f'      most activations held at once on GPU 1 to 4: {", ".join(map(str, peaks))}')
    two[f'{S2}_{MA}_{MB}'] = {'busy': busy, 'span': span, 'idle': idle[0]}
log('   Table 2 formula for the full DualPipe with the same toy times, PP = 4: (4/2 - 1)(3 + 2 - 3) = 2')
OUT['sim_two'] = two

# 6d. the released DualPipe schedule and ZB1P, replayed with toy times
def dualpipe_steps(rank, S, N):
    """The eight steps of DualPipe.step() in github.com/deepseek-ai/DualPipe (dualpipe/dualpipe.py) for one GPU.
    Phase 0 is the direction that enters at the near end. F, B: full chunks. O: backward for input. W: backward for
    weights. FB: a forward and a backward chunk that run overlapped."""
    half, near = S // 2, min(rank, S - 1 - rank)
    middle, out = rank in (half - 1, half), []
    out += [('F', 0)] * ((half - near - 1) * 2)                                     # step 1
    out += [('F', 0), ('F', 1)] * (near + 1)                                        # step 2
    out += [('O', 1), ('W',), ('F', 1)] * (half - near - 1)                         # step 3
    for i in range(N // 2 - S + near + 1):                                          # step 4, the main part
        out += [('F', 0), ('B', 1)] if i == 0 and middle else [('FB', 0, 1)]
        out.append(('FB', 1, 0))
    out += [('B', 1), ('FB', 1, 0)] * (half - near - 1)                             # step 5
    zb = False
    for i in range(near + 1):                                                       # step 6
        zb = zb or (i == (near + 1) // 2 and near % 2 == 1)
        out.append(('O' if zb else 'B', 1))
        zb = zb or (i == (near + 1) // 2 and near % 2 == 0)
        out.append(('O' if zb else 'B', 0))
    out += [('W',), ('O', 0)] * (half - near - 1)                                   # step 7
    return out + [('W',)] * (near + 1)                                              # step 8


def replay_dualpipe(S, N, F=1, B=2, W=1, FB=3):
    """Run those lists. A chunk starts when its GPU is free and its input has arrived; sending takes no extra time.
    Returns the total time, the idle time of each GPU and the most micro-batches whose activations a GPU holds."""
    dur, prog = {'F': F, 'B': B, 'O': B - W, 'W': W, 'FB': FB}, [dualpipe_steps(r, S, N) for r in range(S)]
    pc, free, busy, end = [0] * S, [0.0] * S, [0.0] * S, {}
    count = [{'F': [0, 0], 'B': [0, 0]} for _ in range(S)]
    held_from = [{} for _ in range(S)]
    while any(pc[r] < len(prog[r]) for r in range(S)):
        moved = False
        for r in range(S):
            while pc[r] < len(prog[r]):
                o = prog[r][pc[r]]
                parts = [('F', o[1]), ('B', o[2])] if o[0] == 'FB' else [] if o[0] == 'W' else [('F' if o[0] == 'F' else 'B', o[1])]
                need, made = [], []
                for kind, phase in parts:
                    way = phase ^ (r >= S // 2)                                     # 0: left to right, 1: right to left
                    m, before, after = count[r][kind][way], (r - 1, r + 1)[way], (r + 1, r - 1)[way]
                    if kind == 'F' and 0 <= before < S:
                        need.append(('F', way, m, before))
                    if kind == 'B':
                        need.append(('B', way, m, after) if 0 <= after < S else ('F', way, m, r))
                    made.append((kind, way, m, r))
                if any(x not in end for x in need):
                    break
                start = max([free[r]] + [end[x] for x in need])
                free[r] = start + dur[o[0]]
                busy[r] += dur[o[0]]
                for x in made:
                    end[x] = free[r]
                    count[r][x[0]][x[1]] += 1
                    held_from[r].setdefault(x[1:3], []).append(start if x[0] == 'F' else free[r])
                pc[r] += 1
                moved = True
        assert moved, 'the schedule is stuck'
    held = [max(sum(a <= t < b for a, b in v.values()) for t in {a for a, _ in v.values()}) for v in held_from]
    assert all(count[r][k][w] == N // 2 for r in range(S) for k in 'FB' for w in (0, 1))
    return max(free), [max(free) - b for b in busy], max(held)


def zb1p(S, M, F=1, B=2, W=1):
    """1F1B with a split backward (ZeroBubble's ZB-H1): the weight parts of the last backwards wait and fill the end."""
    prog = []
    for d in range(S):
        f = min(S - d, M)
        o, late = [('F', m) for m in range(f)], []
        for m in range(M):
            o.append(('O', m))
            late.append(m)
            if len(late) > d:                       # GPU d keeps d weight parts back, one for each wait at the end
                o.append(('W', late.pop(0)))
            if f < M:
                o.append(('F', f))
                f += 1
        prog.append(o + [('W', m) for m in late])
    dur, end, free, busy, pc = {'F': F, 'O': B - W, 'W': W}, {}, [0.0] * S, [0.0] * S, [0] * S
    while any(pc[d] < len(prog[d]) for d in range(S)):
        moved = False
        for d in range(S):
            while pc[d] < len(prog[d]):
                k, m = prog[d][pc[d]]
                dep = {'F': ('F', m, d - 1) if d else None, 'O': ('O', m, d + 1) if d < S - 1 else ('F', m, d), 'W': ('O', m, d)}[k]
                if dep and dep not in end:
                    break
                end[(k, m, d)] = free[d] = max(free[d], end.get(dep, 0)) + dur[k]
                busy[d] += dur[k]
                pc[d] += 1
                moved = True
        assert moved, 'the schedule is stuck'
    return max(free), [max(free) - b for b in busy]


log('')
log('6d. The two split-backward schedules, replayed with F = 1, B = 2 (of which W = 1), F&B = 3')
OUT['replay'] = {}
for S3 in (4, 8, 16):
    zspan, zidle = zb1p(S3, 2 * S3)
    dspan, didle, held = replay_dualpipe(S3, 2 * S3)
    assert max(zidle) - min(zidle) < 1e-9 and max(didle) - min(didle) < 1e-9
    log(f'   {S3:>2} stages, {2 * S3} micro-batches: idle time per GPU  ZB1P {zidle[0]:g} (formula {(S3 - 1) * 1})   '
        f'DualPipe {didle[0]:g} (formula {(S3 // 2 - 1) * 2}), activations held {held}')
    OUT['replay'][S3] = {'zb1p': zidle[0], 'dualpipe': didle[0], 'held': held}

# ---------------- 7. memory per GPU ----------------
d, inter, moe_inter, vocab = 7168, 18432, 2048, 129280
mla = 187_107_328                              # MLA weights per layer (dossier 02, section 7, from the config)
expert = 3 * d * moe_inter                     # gate, up and down matrices of one expert
router = 256 * d
dense_ffn = 3 * d * inter
emb = vocab * d
non_routed = 61 * (mla + 2 * d) + 3 * dense_ffn + 58 * (expert + router) + 2 * emb + d
routed = 58 * 256 * expert
mtp_non = 2 * d + d * 2 * d + mla + 2 * d + expert + router + d
mtp_routed = 256 * expert
NR, RT = non_routed + mtp_non, routed + mtp_routed
log('')
log('7. Rough memory budget per GPU (DERIVED; our reading of the plan, not a number from the paper)')
log(f'   parameters outside the routed experts: {NR / 1e9:.1f}B   routed experts: {RT / 1e9:.1f}B   '
    f'(main model {(non_routed + routed) / 1e9:.1f}B + MTP module)')
share = 2 / 16                                  # DualPipe: each GPU holds 2 of the 16 pipeline stages
nr_gpu, rt_gpu = NR * share, RT * share / 64    # experts split 64 ways; the rest is copied on every GPU of a stage
dp_nr, dp_rt = 128, 2                           # 2,048 / 16 = 128 GPUs per stage; 128 / 64 = 2 copies of each expert
log(f'   per GPU: {nr_gpu / 1e9:.2f}B non-expert + {rt_gpu / 1e9:.2f}B routed-expert parameters '
    f'= {(nr_gpu + rt_gpu) / 1e9:.2f}B (4 routed experts per layer per GPU)')
wg = (nr_gpu + rt_gpu) * (2 + 4)                # BF16 weight + FP32 gradient on every GPU
opt = nr_gpu * 8 / dp_nr + rt_gpu * 8 / dp_rt   # FP32 master + two BF16 moments, sharded by ZeRO-1
noz = (nr_gpu + rt_gpu) * 8
log(f'   BF16 weights + FP32 gradients: {wg / 1e9:.1f} GB')
log(f'   FP32 master weights + BF16 Adam moments (8 bytes per parameter): {noz / 1e9:.1f} GB without sharing, '
    f'{opt / 1e9:.1f} GB with ZeRO-1')
log(f'   total for the model state: {(wg + opt) / 1e9:.1f} GB of 80 GB; the rest is for activations and buffers')
log(f'   the whole model state on ONE GPU would be {(NR + RT) * 14 / 1e12:.1f} TB')
OUT['mem'] = {'nr_gpu': nr_gpu, 'rt_gpu': rt_gpu, 'wg_gb': wg / 1e9, 'opt_gb': opt / 1e9, 'noz_gb': noz / 1e9}
# ---------------- 8. FP8 E4M3 by hand ----------------
def e4m3(x):
    """Round a positive number to the nearest FP8 E4M3 value (ties to even), with the steps written out."""
    if x >= 2.0 ** -6:
        e = math.floor(math.log2(x))
        frac = x / 2.0 ** e                     # between 1 and 2
        m = round((frac - 1) * 8)               # eighths above 1; Python rounds ties to even
        if m == 8:
            e, m = e + 1, 0
        v = 2.0 ** e * (1 + m / 8)
        return min(v, 448.0), f'2^{e} x (1 + {m}/8)' if v <= 448 else 'clamped to 448'
    m = round(x / 2.0 ** -9)                    # below 2^-6: plain steps of 2^-9
    return m * 2.0 ** -9, f'{m} x 2^-9'


log('')
log('8. FP8 E4M3 by hand: value = 2^(E-7) x (1 + M/8) for E = 1..15; below 2^-6 the steps are 2^-9')
log(f'   largest: E = 15, M = 6: 2^8 x (1 + 6/8) = {2.0 ** 8 * 1.75:g}   smallest normal: 2^-6 = {2.0 ** -6:g}   '
    f'smallest above zero: 2^-9 = {2.0 ** -9:g}')
hand = {}
for x in [300, 1.1, 2.24, 0.00448]:
    v, how = e4m3(x)
    log(f'   {x:>8g} -> {how} = {v:g}   (error {abs(v - x) / x:.1%})')
    hand[str(x)] = v
log(f'   0.01 with scale 224: 2.24 -> {hand["2.24"]:g} -> back {hand["2.24"] / 224:.6f} (error {abs(hand["2.24"] / 224 - 0.01) / 0.01:.1%})')
log(f'   0.01 with scale 0.448: 0.00448 -> {hand["0.00448"]:g} -> back {hand["0.00448"] / 0.448:.7f} '
    f'(error {abs(hand["0.00448"] / 0.448 - 0.01) / 0.01:.1%})')
OUT['fp8_hand'] = hand

# ---------------- 9. YaRN: the 32 rotation speeds of V3 ----------------
DIM, BASE, L0, SCALE, ALPHA, BETA = 64, 10000, 4096, 40, 1, 32   # config.json and V3 p.23
lo = math.floor(DIM * math.log(L0 / (BETA * 2 * math.pi)) / (2 * math.log(BASE)))
hi = math.ceil(DIM * math.log(L0 / (ALPHA * 2 * math.pi)) / (2 * math.log(BASE)))
log('')
log('9. YaRN on the 32 pairs of the RoPE key (a turn is one full rotation)')
log(f'   released code: pairs 0 to {lo} keep their speed, pairs {hi} to 31 turn 40 times slower, the rest are blended')
log('   pair   tokens for a turn   turns in 4,096   times slower: paper, code   turns at 131,072: before, after (code)')
OUT['yarn'] = {'low': lo, 'high': hi, 'pairs': {}}
for k in (0, 10, 16, 23, 31):
    th = BASE ** (-2 * k / DIM)
    lam, r = 2 * math.pi / th, L0 * th / (2 * math.pi)
    g = min(1, max(0, (r - ALPHA) / (BETA - ALPHA)))
    gc = 1 - min(1, max(0, (k - lo) / (hi - lo)))
    slow, slowc = 1 / ((1 - g) / SCALE + g), 1 / ((1 - gc) / SCALE + gc)
    log(f'   {k:>4} {lam:>19,.1f} {r:>16,.3f} {slow:>20.1f} {slowc:>6.1f} {131072 / lam:>26,.2f} {131072 / lam / slowc:>10,.2f}')
    OUT['yarn']['pairs'][k] = [lam, r, g, slow, slowc, 131072 / lam, 131072 / lam / slowc]


# ---------------- 10. a small update in BF16 and in FP32 ----------------
def to_bits(x, p):
    """Round to p significant bits (BF16 has 8, FP32 has 24), ties to even."""
    e = math.floor(math.log2(abs(x))) - p + 1
    return round(x / 2.0 ** e) * 2.0 ** e


log('')
log('10. One weight near 0.006 and one optimizer step: does the step survive the rounding?')
w0 = to_bits(0.006, 8)
log(f'   the BF16 number nearest to 0.006 is {w0:.6f}; the marks there are 2^-15 = {2.0 ** -15:.7f} apart')
for lr in (LR_MAX, LR_END):
    log(f'   a step of {lr:.7f}: a BF16 weight moves by {abs(to_bits(w0 - lr, 8) - w0):.7f}, an FP32 weight by {abs(to_bits(w0 - lr, 24) - w0):.7f}')
log(f'   power-of-two scale, largest number 1,000: 0.25 x 1,000 = 250 -> FP8 {e4m3(250.0)[0]:g} -> back {e4m3(250.0)[0] / 0.25:g}')
save('part3_numbers', OUT)
