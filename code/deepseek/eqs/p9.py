"""The equations of code/deepseek/part9.md (DeepInfer: the vote, the two KV pools, the expert balancer, DSpark's scheduler).
The code of DeepInfer is read at commit cdd32f0; nothing of it runs here.   ~/.venvs/attn/bin/python code/deepseek/eqs/bench.py p9"""
import itertools, json, math, pathlib
import numpy as np
from bench import eq, close

RES = pathlib.Path(__file__).resolve().parent.parent / 'results'
REPO = 'https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/'
DSPARK = 'https://arxiv.org/abs/2607.05147'
CFG = json.loads((RES / 'part6_configs/DeepSeek-V4.1-Flash.json').read_text())
CFG = CFG.get('text_config', CFG)


@eq('vote', 'Two questions answered with one smallest value', tex=r'''\text{ALL} = \min_g v_g, \qquad \text{ANY} = 1 - \min_g (1 - v_g)''',
    kind='derived', source='our formulas for the code of csrc/engine/scheduler.hpp, lines 353-364', url=REPO + 'csrc/engine/scheduler.hpp',
    matters='All GPUs must run the same kind of step, or the expert layers wait for a missing partner.',
    at='the-scheduler-never-mixes-prefill-and-decode')
def _():
    ALL, ANY = (lambda v: min(v)), (lambda v: 1 - min(1 - x for x in v))
    for G in range(1, 11):
        for v in itertools.product((0, 1), repeat=G):
            assert ALL(v) == int(all(v)) and ANY(v) == int(any(v))
            # the C++ lines: ANY sends (want ? 0 : 1) and tests == 0; ALL sends (want ? 1 : 0) and tests == 1
            assert (min(0 if w else 1 for w in v) == 0) == bool(ANY(v)) and (min(1 if w else 0 for w in v) == 1) == bool(ALL(v))
    assert (ALL((1, 0, 1)), ANY((1, 0, 1))) == (0, 1)
    def longest_wait(step=1):                    # one lonely request, counted from the last prefill step
        while not (step % 100 == 0): step += 1   # ALL points (every 70) fail: the other ranks have nothing
        return step
    assert longest_wait() == 100


@eq('token-bytes', 'Bytes of cache for each token of context', tex=r'''\text{bytes for each token} = \sum_{\ell \in \text{owners}} \frac{b_{\text{main}} + b_{\text{index}}}{r_\ell}''',
    kind='derived', source='our sum of the sizing rules in deepinfer/worker/cache_engine.py; total as in the V4.1 paper', url=REPO + 'deepinfer/worker/cache_engine.py',
    matters='This number decides how many tokens of context fit in the memory of one GPU.',
    at='the-size-of-one-token-as-an-equation', main=True)
def _():
    per = lambda owners, main, index: sum((main + index) / r for r in owners)
    close(per([2, 1], 6, 2), 12, 0)
    owners = [CFG['compress_ratios'][l] for l in CFG['kv_source_layer_ids']]; assert owners == [2, 2, 2, 1]
    main, index = 512 // 2 + 512 // 16, 128 // 2 + 128 // 32
    assert (main, index) == (288, 68); close(per(owners, main, index), 890, 0)
    block = sum((128 // r) * (main + index) for r in owners)       # count the entries of one block of 128 tokens
    close(block, 113920, 0); close(block / 128, 890, 0)
    al = math.lcm(128, main); size = -(-block // al) * al
    close(al, 1152, 0); close(size, 114048, 0); close(size / 128, 891, 0)
    close(131072 // 128, 1024, 0); close(1024 * size, 116785152, 0); close(1024 * size / 2 ** 20, 111.4, 0.05)
    close(40 * 528, 21120, 0); close(21120 / 890, 24, 0.5)


@eq('ring-size', 'The places in one sliding-window ring', tex=r'''n = w + b, \qquad b = 3k + 1''',
    kind='paper', source='DeepInfer, get_runtime_backtracking_tokens in deepinfer/environ.py, lines 232-235', url=REPO + 'deepinfer/environ.py',
    matters='With too few places, a wrong guess writes over a token that the window still needs.',
    at='the-other-half-of-the-bill-one-fixed-slot')
def _():
    b = lambda k: 3 * k + 1
    close(b(1), 4, 0); close(b(5), 16, 0); close(CFG['sliding_window'] + b(5), 144, 0)
    def survives(n, w, ahead):
        """Write 'ahead' unconfirmed tokens after 1,000 confirmed ones. Are the last w confirmed ones still in the ring?"""
        ring = [None] * n
        for t in range(1000 + ahead): ring[t % n] = t
        return all(ring[t % n] == t for t in range(1000 - w, 1000))
    for w, k in ((128, 5), (128, 3), (16, 1)):
        assert survives(w + b(k), w, b(k)) and not survives(w + b(k) - 1, w, b(k))


@eq('slot-size', 'The bytes of one state slot', tex=r'''\text{slot} = L \times n \times 528 + c''',
    kind='derived', source='our sum of the sizing rules in deepinfer/worker/cache_engine.py', url=REPO + 'deepinfer/worker/cache_engine.py',
    matters='The slot is paid for each running sequence, so it limits how many can run at once.',
    at='the-other-half-of-the-bill-one-fixed-slot')
def _():
    entry = np.zeros(512, np.int8).nbytes + np.zeros(16, np.int8).nbytes; close(entry, 528, 0)
    L, n = CFG['num_hidden_layers'] + 3, 144
    rings = np.zeros((L, n, entry), np.uint8).nbytes; close(rings, 3269376, 0)
    c = np.zeros((3, 2 + 16 - 1, 2, 512), np.float32).nbytes; close(c, 208896, 0)
    slot = -(-(rings + c) // 1056) * 1056
    close(slot, 3478464, 0); close(slot / 2 ** 20, 3.32, 0.005)
    big = -(-(L * (n + 128 + 140) * 528 + c) // 1056) * 1056; close(big / 2 ** 20, 9.12, 0.005)     # with decoder truncation
    close(20 * 134 * 528, 1415040, 0); close(20 * 144 * 528, 1520640, 0)
    slots = int(256 * 1.2) + 1; close(slots, 308, 0); close(2 * slots * slot / 2 ** 30, 2.00, 0.005)
    blocks = (100 * 2 ** 30 - 2 * slots * slot) // 114048
    close(blocks * 128 / 1e6, 118, 0.5); close(blocks * 128 / 256, 461000, 500)


@eq('expert-balance', 'How uneven the expert work is', tex=r'''\text{moe\_lb} = \frac{\max_g L_g}{\frac{1}{G} \sum_{g=1}^{G} L_g}''',
    kind='paper', source='DeepInfer, inference deployment Q&A ("slowest rank / mean")', url=REPO + 'doc/inference_deployment_qa.md',
    matters='Every GPU waits for the slowest one, so an uneven load costs time in every expert layer.',
    at='the-balancer-and-its-one-number', main=True)
def _():
    lb = lambda L: max(L) / (sum(L) / len(L))
    experts = [90, 10, 10, 20, 15, 15, 30, 10]
    before = [sum(experts[i:i + 2]) for i in range(0, 8, 2)]
    assert before == [100, 30, 30, 40]; close(lb(before), 2.0, 0)
    copies, place = [4, 1, 1, 1, 1, 1, 2, 1], [[0, 3, 7], [0, 6, 4], [0, 6, 1], [0, 5, 2]]
    assert all(sum(e in g for g in place) == c for e, c in enumerate(copies))
    after = [sum(experts[e] / copies[e] for e in g) for g in place]
    assert after == [52.5, 52.5, 47.5, 47.5]; close(lb(after), 1.05, 1e-12)
    steps = [experts, [80, 15, 10, 25, 10, 20, 35, 5], [100, 5, 15, 20, 10, 10, 30, 10]]
    loads = [[sum(s[e] / copies[e] for e in g) for g in place] for s in steps]
    close(sum(map(max, loads)) / sum(sum(l) / 4 for l in loads), 1.07, 0.005)
    cnt, order = [1] * 8, []                      # hand out the 4 spare slots greedily
    for _ in range(4):
        peak = [sum(max(s[e] / (cnt[e] + (e == i)) for e in range(8)) for s in steps) for i in range(8)]
        order.append(peak.index(min(peak))); cnt[order[-1]] += 1
    assert order == [0, 0, 6, 0] and cnt == copies
    r = np.random.default_rng(0)
    for _ in range(300):                          # 1 is the floor, G is the ceiling
        L = r.exponential(size=int(r.integers(1, 9))); assert 1 - 1e-12 <= lb(L) <= len(L) + 1e-12
    close(lb([0, 0, 7, 0]), 4, 0); close(384 / 64 + 1, 7, 0)


CONF = {'A': [.95, .93, .90, .88, .85], 'B': [.80, .60, .50, .40, .30], 'C': [.70, .50, .40, .30, .20], 'D': [.97, .95, .94, .92, .90]}
A = {r: list(np.cumprod(c)) for r, c in CONF.items()}
CURVE = [(4, 10.0), (8, 10.4), (12, 11.0), (16, 12.0), (20, 13.6), (24, 15.6)]
def ms(B): return next(t for size, t in CURVE if size >= B)


@eq('draft-survival', 'The chance that a guess is still alive', tex=r'''a_{r,j} = \prod_{i=1}^{j} c_{r,i}''',
    kind='paper', source='DSpark, Algorithm 1, line 2', url=DSPARK,
    matters='The check of a late guess is wasted as soon as an earlier guess is refused.',
    at='two-equations')
def _():
    table = {'A': (.95, .88, .80, .70, .59), 'B': (.80, .48, .24, .10, .03), 'C': (.70, .35, .14, .04, .01), 'D': (.97, .92, .87, .80, .72)}
    r = np.random.default_rng(1)
    for k in table:
        for got, want in zip(A[k], table[k]): close(got, want, 0.00501)
        alive = np.cumprod(r.random((200000, 5)) < np.array(CONF[k]), 1).mean(0)      # play the chain
        assert np.abs(alive - A[k]).max() < 0.005
    # the acceptance chance of one guess: the overlap of the two distributions
    close(min(1, .3 / .6), .5, 0)
    for _ in range(100):
        p, q = r.dirichlet(np.ones(6)), r.dirichlet(np.ones(6))
        over = np.minimum(p, q).sum()
        close((q * np.minimum(1, p / q)).sum(), over, 1e-12); close(over, 1 - np.abs(p - q).sum() / 2, 1e-12)   # DSpark, Eq. 8
        fix = np.maximum(0, p - q); fix = fix / fix.sum()                          # the replacement after a rejection
        assert np.abs(np.minimum(p, q) + (1 - over) * fix - p).max() < 1e-12       # the output follows p exactly


@eq('throughput', 'Expected tokens for each second, as a function of the checks', tex=r'''\Theta(B) = \tau(B) \cdot \mathrm{SPS}(B), \qquad \tau(B) = R + \sum_{\text{chosen } (r, j)} a_{r,j}''',
    kind='paper', source='DSpark, §3.2.2 and Algorithm 1, page 8', url=DSPARK,
    matters='To check every guess looks free, but on a busy server it takes places from other users.',
    at='two-equations', main=True)
def _():
    best = {}                                     # try ALL 6^4 ways to give each request 0 to 5 checks
    for ls in itertools.product(range(6), repeat=4):
        tau = 4 + sum(sum(A[r][:l]) for r, l in zip(A, ls)); B = 4 + sum(ls)
        best[B] = max(best.get(B, (0,)), (tau, ls))
    ranked = sorted((a for c in A.values() for a in c), reverse=True)
    for B, (tau, _) in best.items(): close(tau, 4 + sum(ranked[:B - 4]), 1e-9)      # the top of the list is the best choice
    rate = {B: tau / ms(B) for B, (tau, _) in best.items()}
    for B, want in zip((4, 8, 12, 16, 20, 24), (.400, .743, .998, 1.141, 1.096, .967)): close(rate[B], want, 0.00051)
    assert max(rate, key=rate.get) == 16 and best[16][1] == (5, 1, 1, 5)
    close(best[16][0], 13.69, 0.005); close(best[16][0] - 4, 9.69, 0.005); close(best[24][0], 15.08, 0.005)
    for r, want in (('A', 3.92), ('D', 4.27)): close(sum(A[r]), want, 0.005)
    close(1 - rate[24] / rate[16], 0.15, 0.005)
    B = 4                                         # the early stop of Algorithm 1 misses the peak
    while rate[B + 1] > rate[B]: B += 1
    assert B == 12; close(rate[13], 0.975)


@eq('chart-throughput', 'How the decode charts compute tokens for each second', tex=r'''\tau = 1 + k \cdot a, \qquad \text{tokens/s for each GPU} = \mathrm{SPS} \times R \times \tau''',
    kind='paper', source='DeepInfer, examples/README.md, line 179', url=REPO + 'examples/README.md',
    matters='The charts rest on an assumed 75% acceptance, so real traffic can give lower numbers.',
    at='what-deepseek-reports')
def _():
    tau = lambda k, a: 1 + k * a
    close(tau(2, .5), 2, 0); close(tau(3, .75), 3.25, 0)
    for c in CONF.values():                       # with a the mean survival, this is the exact average of a round
        exact = 1 + sum(n * math.prod(c[:n]) * (1 - (c[n] if n < 5 else 0)) for n in range(6))
        close(tau(5, np.mean(np.cumprod(c))), exact, 1e-12)
    assert tau(5, np.mean(CONF['B'])) > tau(5, np.mean(A['B'])) + 0.5          # with the mean of c it is too high
    close(108 / 3.25, 33, 0.5); close(33 * 256 * 3.25, 27500, 50)
