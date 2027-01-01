"""The equations of code/deepseek/part11.md: parallel tool calls, the DeepSelect bound, the folded indexer.
The top-k of the design note runs here in plain Python, and small inputs go through EVERY block order, with exact fractions."""
import itertools, math, random
from fractions import Fraction as Fr
import numpy as np
from bench import eq, close

NOTE = 'https://github.com/deepseek-ai/DeepSelect/blob/main/docs/DeepSelect-deep-dive.md'
LIN = 'https://arxiv.org/abs/2612.38694'
TOY = [5, 1, 9, 3, 2, 8, 4, 7, 6, 0, 10, 2]


def scan(x, k, B, B2, order):
    """Scan, filter, compact. Returns the top k, the list of A_i, W, R and the sizes of the inputs of the small top-k calls."""
    T, buf, Ai, calls, R = -math.inf, [], [], [], 0
    for b in order:
        new = [v for v in x[b * B:(b + 1) * B] if v > T]
        buf += new; Ai.append(len(new))
        assert len(buf) <= k + B + B2                      # L really is a limit on the buffer
        if len(buf) >= k + B2:
            calls.append(len(buf)); R += 1
            buf = sorted(buf, reverse=True)[:k]; T = buf[-1]
    calls.append(len(buf))
    return sorted(buf, reverse=True)[:k], Ai, sum(calls), R


def H(m): return sum(Fr(1, i) for i in range(1, m + 1))


def orders(x, k, B, B2):
    m = -(-len(x) // B)
    return m, [scan(x, k, B, B2, o) for o in itertools.permutations(range(m))]


def inputs(seed, n):
    """Random, tied, sorted and separated-block inputs, with a last block that may be short."""
    r = random.Random(seed)
    for t in range(n):
        B, B2, m = r.randint(1, 6), r.randint(1, 5), r.randint(1, 5)
        N = B * m - r.randint(0, B - 1); k = r.randint(1, min(4, N))
        x = [[r.random() for _ in range(N)], [r.randint(0, 3) for _ in range(N)], list(range(N)),
             [-(j // B) * 100 + j % B for j in range(N)]][t % 4]
        yield x, k, B, B2


@eq('parallel-calls', 'The time of a task with tool calls',
    tex=r'''T = R \times (t_{\text{start}} + t_{\text{tool}}) + C \times t_{\text{write}}''',
    kind='derived', source='Our own sum over the turns', url='',
    matters='Every round trip pays the start and the wait again, so many small turns are mostly waiting.',
    at='why-one-call-at-a-time-is-slow')
def _():
    def clock(turns, start, write, tool):                  # an event clock; turns = number of calls in each turn
        t = 0.0
        for c in turns:
            t += start
            for _ in range(c): t += write
            t = max(t + tool for _ in range(c))            # the calls of one turn run at the same time
        return t
    close(clock([1] * 6, 4, 1, 2), 42, 1e-9); close(clock([6], 4, 1, 2), 12, 1e-9)
    r = random.Random(1)
    for _ in range(300):
        turns = [r.randint(1, 5) for _ in range(r.randint(1, 6))]; a, b, c = (r.random() for _ in range(3))
        close(clock(turns, a, b, c), len(turns) * (a + c) + sum(turns) * b, 1e-9)


@eq('parallel-saving', 'The seconds that parallel calls save',
    tex=r'''T_{\text{one by one}} - T_{\text{parallel}} = (C - 1) \times (t_{\text{start}} + t_{\text{tool}})''',
    kind='derived', source='Our own subtraction of the two cases', url='',
    matters='The saving comes from the waits alone; a model that writes faster does not get more of it.',
    at='why-one-call-at-a-time-is-slow')
def _():
    r = random.Random(2)
    for _ in range(200):
        C, s, w, t = r.randint(1, 9), r.random(), r.random(), r.random()
        one = sum(s + w + t for _ in range(C)); par = s + sum(w for _ in range(C)) + t
        close(one - par, (C - 1) * (s + t), 1e-9)
    close(sum(4 + 1 + 2 for _ in range(6)) - (4 + 6 * 1 + 2), 30, 1e-9)


@eq('agent-cache-bill', 'The input bill of a 100-step agent (inline)', tex=[], kind='count',
    source='DeepSeek pricing page, read 1 January 2027', url='https://api-docs.deepseek.com/quick_start/pricing',
    matters='A hit costs one fiftieth of a miss, so the cache decides the price of an agent.', at='the-new-prices')
def _():
    hit, miss, step = 0.006, 0.30, 200_000
    bill = lambda misses: sum(step * (miss if i < misses else hit) / 1e6 for i in range(100))
    close(bill(100), 6.00, 1e-9); close(bill(0), 0.12, 1e-9); close(bill(1), 0.1788, 1e-9); close(miss / hit, 50, 1e-9)


@eq('entries-per-block', 'How many numbers enter from the i-th block',
    tex=r'''\mathbb{E}[A_i] \le \frac{L}{i}''',
    kind='paper', source='DeepSelect deep dive, "Expected Upper Bound"', url=NOTE,
    matters='It is the step that turns a random order into less and less work for each new block.', at='where-the-bound-comes-from')
def _():
    for x, k, B, B2 in inputs(3, 240):
        L = k + B + B2; m = -(-len(x) // B)
        for o in itertools.permutations(range(m)):           # step 1, for every number that enters in every order
            T, buf = -math.inf, []
            for i, b in enumerate(o):
                new = [v for v in x[b * B:(b + 1) * B] if v > T]
                seen = [v for c in o[:i + 1] for v in x[c * B:(c + 1) * B]]
                for v in new: assert sum(u >= v for u in seen) < L
                buf += new
                if len(buf) >= k + B2: buf = sorted(buf, reverse=True)[:k]; T = buf[-1]
        m, runs = orders(x, k, B, B2)
        for i in range(m): assert Fr(sum(r[1][i] for r in runs), len(runs)) <= Fr(L, i + 1)


@eq('entries-in-all', 'How many numbers enter in the whole scan',
    tex=r'''\mathbb{E}[A] \le \frac{L}{1} + \frac{L}{2} + \dots + \frac{L}{m} = L \, H_m''',
    kind='paper', source='DeepSelect deep dive, "Expected Upper Bound"', url=NOTE,
    matters='The count grows with the logarithm of the input length, not with the length.', at='where-the-bound-comes-from')
def _():
    for x, k, B, B2 in inputs(4, 240):
        m, runs = orders(x, k, B, B2)
        assert Fr(sum(sum(r[1]) for r in runs), len(runs)) <= (k + B + B2) * H(m)
    for m in (10, 977, 100_000): assert math.log(m) < float(sum(1 / i for i in range(1, m + 1))) <= 1 + math.log(m)
    close(sum(1 / i for i in range(1, 10**6 + 1)) - math.log(10**6), 0.577)
    close(sum(1 / i for i in range(977 + 1, 4 * 977 + 1)), 1.39, 5e-3)


@eq('w-from-a', 'From entries to work',
    tex=r'''W = A + k R \le \left(1 + \frac{k}{B_2}\right) A''',
    kind='paper', source='DeepSelect deep dive, "Expected Upper Bound"', url=NOTE,
    matters='A small trigger compacts too often and carries the same survivors again and again.', at='where-the-bound-comes-from')
def _():
    for x, k, B, B2 in inputs(5, 240):
        for _, Ai, W, R in orders(x, k, B, B2)[1]:
            A = sum(Ai)
            assert W == A + k * R and R * B2 <= A and W <= (1 + Fr(k, B2)) * A
    k, B2, N = 3, 2, 20_003                                 # nearly tight: sorted input, one number at a time
    _, Ai, W, R = scan(range(N), k, 1, B2, range(N))
    assert 0.999 < W / ((1 + k / B2) * sum(Ai)) <= 1


@eq('deepselect-bound', 'The bound on the work of the small top-k calls',
    tex=r'''\begin{gathered}
\mathbb{E}[W] \le \left(1 + \frac{k}{B_2}\right) L \, H_m \\
m = \left\lceil \frac{N}{B} \right\rceil, \quad L = k + B + B_2 \\
H_m = \sum_{i=1}^{m} \frac{1}{i}
\end{gathered}''',
    kind='paper', source='DeepSelect deep dive, the boxed bound', url=NOTE,
    matters='It promises that no fixed list of scores is slow on average, however long the context is.', at='the-bound-read-slowly', main=True)
def _():
    for x, k, B, B2 in inputs(6, 400):
        m, runs = orders(x, k, B, B2)
        for r in runs: assert r[0] == sorted(x, reverse=True)[:k]
        assert Fr(sum(r[2] for r in runs), len(runs)) <= (1 + Fr(k, B2)) * (k + B + B2) * H(m)
    m, runs = orders(TOY, 2, 4, 2)                          # the toy of the article
    assert (m, runs[0][1], runs[0][2], runs[0][3]) == (3, [4, 2, 1], 11, 2)
    assert sorted(r[2] for r in runs) == [10, 10, 10, 11, 11, 11]
    close(float((1 + Fr(2, 2)) * 8 * H(3)), 29.3, 0.05)
    h = sum(1 / i for i in range(1, 978)); assert -(-10**6 // 1024) == 977
    close(h, 7.4622, 5e-5); close(1.5 * 2560 * h, 28655, 0.5)
    x = list(range(250_000)); _, Ai, W, R = scan(x, 512, 1024, 1024, range(245)); assert W == 374_416
    g = random.Random(0); Ws = []                           # sorted input, random orders: far below the bound's worst case
    for _ in range(5): o = list(range(245)); g.shuffle(o); Ws.append(scan(x, 512, 1024, 1024, o)[2])
    assert sum(Ws) / 5 < 23_349


@eq('bound-reached', 'An input on which the harmonic number is exact',
    tex=r'''\mathbb{E}[W] = (B + k) \, H_m''',
    kind='derived', source='Our own case, checked over every order', url='',
    matters='It shows that the logarithm is real work and not only a weakness of the proof.', at='where-the-bound-comes-from')
def _():
    r = random.Random(7)
    for m in range(1, 7):
        for _ in range(4):
            k, B2 = r.randint(1, 4), r.randint(1, 4); B = k + B2 + r.randint(0, 3)
            rank = list(range(m)); r.shuffle(rank)            # which band each block has
            x = [100 * rank[b] + j for b in range(m) for j in r.sample(range(B), B)]
            _, runs = orders(x, k, B, B2)
            assert Fr(sum(q[2] for q in runs), len(runs)) == (B + k) * H(m)
    k, B2, B = 1, 100, 100_000
    close((1 + k / B2) * (k + B + B2) / (B + k), 1.011)


@eq('mask-and-float', 'Clearing the lowest bit, and adding with the floating-point adder (inline)', tex=[], kind='paper',
    source='DeepSelect deep dive, "Implementation"', url=NOTE,
    matters='The kernel reads its data once and moves additions away from the busiest unit.', at='how-the-kernel-makes-the-filter-fast')
def _():
    assert 0b0101 & (0b0101 - 1) == 0b0100
    r = random.Random(8)
    for _ in range(500):
        m = r.getrandbits(32); found, q = [], m
        while q: found.append((q & -q).bit_length() - 1); q &= q - 1
        assert found == [i for i in range(32) if m >> i & 1]
    g = np.random.default_rng(0); top = 2**22
    x = np.append(g.integers(0, top + 1, 200_000), [0, top, 3]).astype(np.uint32)
    y = np.append(g.integers(0, top + 1, 200_000), [0, top, 5]).astype(np.uint32)
    assert np.array_equal((x.view(np.float32) + y.view(np.float32)).view(np.uint32), x + y)
    assert float(np.array([8], np.uint32).view(np.float32)[0]) == 8 * 2.0**-149
    a = np.array([2**25 + 1], np.uint32)                    # and the range matters: large patterns fail
    assert (a.view(np.float32) + a.view(np.float32)).view(np.uint32)[0] != 2 * a[0]


def relu(x): return np.maximum(x, 0)


QT, WT = np.array([[1., 0], [0, 1]]), np.array([2., 1])


@eq('indexer-score', 'The score of the lightning indexer',
    tex=r'''I_{t,s} = \sum_{h=1}^{H} w_{t,h} \, \mathrm{ReLU}\!\left(q_{t,h}^{\top} k_s\right)''',
    kind='paper', source='Linear Indexer, Eq. 1 (from DeepSeek-V3.2)', url=LIN,
    matters='The ReLU between the product and the sum forces one dot product for each head and key.', at='the-score-and-where-its-cost-is')
def _():
    score = lambda k: sum(w * max(sum(a * b for a, b in zip(q, k)), 0) for w, q in zip(WT, QT))
    assert [score(k) for k in ((3, -1), (1, 2), (3, -4))] == [6, 4, 6]


@eq('fold', 'Many heads fold into one query',
    tex=r'''\sum_{h=1}^{H} w_{t,h} \left(q_{t,h}^{\top} k_s\right) = \left(\sum_{h=1}^{H} w_{t,h} \, q_{t,h}\right)^{\!\top} k_s = \bar{q}_t^{\top} k_s''',
    kind='paper', source='Linear Indexer, section 1', url=LIN,
    matters='It replaces 64 dot products for each key by one, with no error of its own.', at='the-fold', main=True)
def _():
    g = np.random.default_rng(1)
    for _ in range(50):
        q, w, K = g.normal(size=(64, 128)), g.normal(size=64), g.normal(size=(30, 128))
        left = [sum(w[h] * (q[h] @ k) for h in range(64)) for k in K]
        qbar = sum(w[h] * q[h] for h in range(64))
        assert np.allclose(left, K @ qbar, atol=1e-9)
    qbar = WT @ QT; assert qbar.tolist() == [2, 1]
    assert [float(qbar @ np.array(k)) for k in ((3, -1), (1, 2), (3, -4))] == [5, 4, 2]


@eq('relu-gap', 'What the fold loses when the ReLU is dropped',
    tex=r'''I_{t,s} - L_{t,s} = \sum_{h=1}^{H} w_{t,h} \, \mathrm{ReLU}\!\left(-q_{t,h}^{\top} k_s\right)''',
    kind='derived', source='Our own step; the paper splits the ReLU in another way in its Eq. 2', url=LIN,
    matters='If these parts change the ranking, the cheap score picks the wrong entries.', at='the-fold')
def _():
    g = np.random.default_rng(2)
    q, w, K = g.normal(size=(64, 128)), g.normal(size=64), g.normal(size=(500, 128)); P = K @ q.T
    I, L = relu(P) @ w, P @ w
    assert np.allclose(I - L, relu(-P) @ w)
    assert np.allclose(I, (L + np.abs(P) @ w) / 2)          # Eq. 2 of the paper
    k = np.array([3., -1]); close(WT @ relu(QT @ k) - WT @ (QT @ k), 1); close(WT @ relu(-(QT @ k)), 1)


@eq('fold-cost', 'Multiplications for one query',
    tex=r'''\begin{aligned}
\text{original} &= S \, H \, (d + 1) \\
\text{direct} &= H \, d + S \, d \\
\text{careful} &= H \, d + S \, d + B \, H \, (d + 1)
\end{aligned}''',
    kind='derived', source='Our own count; the paper gives O(SHd) for the original', url=LIN,
    matters='The scan is the part that grows with the context, and only the fold takes H out of it.', at='what-the-paper-measured')
def _():
    def count(S, H, d, B=0, fold=True):
        n = 0
        def dot():
            nonlocal n; n += sum(1 for _ in range(d))
        if fold:
            for _ in range(H): dot()                       # weight times query vector
            for _ in range(S): dot()
        for _ in range((B if fold else S) * H): dot(); n += 1   # the head weight after the ReLU
        return n
    r = random.Random(3)
    for _ in range(40):
        S, h, d = (r.randint(1, 12) for _ in range(3)); B = r.randint(1, S)
        assert count(S, h, d, fold=False) == S * h * (d + 1) and count(S, h, d) == h * d + S * d
        assert count(S, h, d, B) == h * d + S * d + B * h * (d + 1)
    S, h, d, B = 65536 // 4, 64, 128, 2048
    close(S * h * (d + 1) / 1e6, 135, 0.5); close((h * d + S * d) / 1e6, 2.1, 0.05); close((h * d + S * d + B * h * (d + 1)) / 1e6, 19.0, 0.05)


@eq('dsec-density', 'Sandboxes for each machine and core (inline)', tex=[], kind='count',
    source='DSec paper, abstract and hardware section', url='https://arxiv.org/abs/2609.22978',
    matters='More sandboxes than cores can only work because most of them are waiting.', at='the-scale')
def _():
    close(3e6 / 86400, 35, 0.5); close(3e6 / 160, 18750, 1e-9); close(380e3 / 30e3, 12.7, 0.05)
