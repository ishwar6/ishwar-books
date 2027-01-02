"""The equations of code/deepseek/part11.md: one RL push, prefix caching, tool calls, error over steps, noise in scores, the DeepSelect bound, the folded indexer.
The top-k of the design note runs here in plain Python, and small inputs go through EVERY block order, with exact fractions."""
import itertools, json, math, pathlib, random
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


PAGE = (pathlib.Path(__file__).parents[1] / 'part11.md').read_text().split('<!--PAGE')[0]     # the first page
RES = pathlib.Path(__file__).parents[1] / 'results'


def says(*parts):
    """Each text is on the first page, letter for letter."""
    for p in parts: assert p in PAGE, f'not on the page: {p}'


def pct(x, digits=1): return f'{100 * x:.{digits}f}%'


@eq('graph-of-calls', 'The time of calls that need each other (inline)', tex=[], kind='derived', source='Our own sum over the turns', url='',
    matters='The longest chain of calls that need each other sets the smallest number of turns.', at='when-one-call-needs-another')
def _():
    def turns(needs):                                      # the smallest number of turns = the longest chain
        depth = lambda c: 1 + max([depth(d) for d in needs[c]], default=0)
        return max(map(depth, needs))
    def greedy(needs):
        done, n = set(), 0
        while len(done) < len(needs): done |= {c for c in needs if set(needs[c]) <= done}; n += 1
        return n
    plans = [{i: [] for i in range(6)}, {0: [], 1: [0], 2: [0], 3: [0], 4: [1, 2, 3], 5: [4]}, {i: [i - 1] if i else [] for i in range(6)}]
    assert [turns(p) for p in plans] == [greedy(p) for p in plans] == [1, 4, 6]
    assert [turns(p) * 6 + 6 for p in plans] == [12, 30, 42]
    saved = json.loads((RES / 'part11_steps.json').read_text())['calls']
    assert [c['formula'] for c in saved] == [12, 30, 42]
    says('it took {:.1f}, {:.1f} and {:.1f} seconds'.format(*(c['measured'] for c in saved)))
    assert 6 * 20_000 == 120_000
    r = random.Random(5)
    for _ in range(200):
        p = {i: [j for j in range(i) if r.random() < .3] for i in range(r.randint(1, 9))}
        assert turns(p) == greedy(p)


@eq('one-push', 'One push of a policy with two actions',
    tex=r"""z_j \leftarrow z_j + \eta \, (r - b) \left(\mathbb{1}[j = a] - p_j\right)""",
    kind='standard', source='Williams (1992), REINFORCE, for a softmax', url='https://doi.org/10.1007/BF00992696',
    matters='It changes what the model tends to do without any change of its shape.', at='one-push-by-hand')
def _():
    soft = lambda z: [math.exp(v) / sum(map(math.exp, z)) for v in z]
    r = random.Random(3)
    for _ in range(100):                                   # the bracket is the slope of ln p_a
        z = [r.uniform(-2, 2) for _ in range(4)]; a = r.randrange(4); p = soft(z)
        for j in range(4):
            up, dn = z[:], z[:]; up[j] += 1e-5; dn[j] -= 1e-5
            close((math.log(soft(up)[a]) - math.log(soft(dn)[a])) / 2e-5, (j == a) - p[j], 1e-6)
    p = soft([0, 0]); z = [0 + 1 * (1 - .5) * ((j == 1) - p[j]) for j in (0, 1)]
    close(z[1], .25, 1e-12); close(z[0], -.25, 1e-12); assert pct(soft(z)[1]) == '62.2%'; says('62.2\\%')


def agent(P, d, n):
    """Send every request as a list of token names and count the matches with the request before. Returns input, computed."""
    sent = computed = 0; last = []
    for i in range(n):
        now = list(range(P + i * d)); k = 0
        while k < min(len(last), len(now)) and last[k] == now[k]: k += 1
        sent += len(now); computed += len(now) - k; last = now
    return sent, computed


@eq('agent-input', 'The input tokens of an agent',
    tex=r"""I = \sum_{i=0}^{n-1} (P + i\,d) = nP + d\,\frac{n(n-1)}{2}""",
    kind='derived', source='Our own sum over the requests', url='',
    matters='The input grows with the square of the number of turns, because each request repeats the history.', at='count-the-tokens-not-the-requests')
def _():
    f = lambda P, d, n: n * P + d * n * (n - 1) // 2
    for P, d, n in ((7, 3, 5), (20, 1, 20), (11, 4, 9)): assert agent(P, d, n)[0] == f(P, d, n)
    assert f(20_000, 1_000, 20) == 590_000 and f(20_000, 1_000, 40) == 1_580_000 and f(10_000, 500, 11) == 137_500
    says('590,000', '1,580,000', '137{,}500')


@eq('agent-computed', 'The tokens that a perfect prefix cache leaves to compute',
    tex=r"""M = P + (n-1)\,d, \qquad \text{hit rate} = 1 - \frac{M}{I}""",
    kind='derived', source='Our own count', url='',
    matters='With a perfect cache the work grows with the length of the last request, not with the square of the turns.', at='count-the-tokens-not-the-requests')
def _():
    for P, d, n in ((7, 3, 5), (20, 1, 20), (11, 4, 9)): assert agent(P, d, n)[1] == P + (n - 1) * d
    sent, left = agent(20, 1, 20); assert pct(1 - left / sent) == '93.4%'         # in thousands of tokens
    assert 20_000 + 19 * 1_000 == 39_000 and 20_000 + 39 * 1_000 == 59_000 and 19 * 50 == 950 and pct(950 / 590_000) == '0.2%'
    assert 10_000 + 10 * 500 == 15_000 and pct(1 - 15_000 / 137_500) == '89.1%'
    saved = json.loads((RES / 'part11_prefix.json').read_text()); rate = {k: sum(v['hits']) / sum(v['sizes']) for k, v in saved.items()}
    s = saved['only add at the end']; assert sum(s['sizes']) - sum(s['hits']) == s['sizes'][-1] == 4_071 and len(s['sizes']) == 13
    says('93.4%', '39,000', '59,000', '89.1%', '4,071', f"{pct(rate['only add at the end'])} matched", f"hits to {pct(rate['clock on line 1'])}",
         f"cut them to {pct(rate['tools in a new order'])}", f"a clock at the end it is {pct(rate['clock at the end'])}")


@eq('steps-multiply', 'The chance to finish a task of n steps', tex=r"""P_{\text{task}} = p^{\,n}""",
    kind='standard', source='The product rule for independent events', url='https://en.wikipedia.org/wiki/Independence_(probability_theory)',
    matters='A step that is right 95% of the time still fails most long tasks.', at='small-errors-multiply')
def _():
    for n in range(1, 8):                                  # every pattern of right and wrong steps, with exact fractions
        p = Fr(19, 20); total = {k: sum(math.prod(p if s else 1 - p for s in o) for o in itertools.product((0, 1), repeat=n) if sum(o) == k) for k in range(n + 1)}
        assert total[n] == p ** n and sum(total.values()) == 1
    assert pct(.95 ** 20) == '35.8%' and pct(.9 ** (1 / 20)) == '99.5%'; says('35.8%', '99.5\\%')


@eq('step-with-check', 'A step with a check and one retry', tex=r"""q = p + (1 - p)\,c\,p""",
    kind='derived', source='Our own sum over the cases', url='',
    matters='It shows how much a check is worth without any change of the model.', at='small-errors-multiply')
def _():
    p, c = Fr(95, 100), Fr(8, 10)
    q = sum(w1 * w2 * w3 for first, w1 in ((1, p), (0, 1 - p)) for caught, w2 in ((1, c), (0, 1 - c)) for again, w3 in ((1, p), (0, 1 - p))
            if first or (caught and again))
    assert q == Fr(988, 1000) == p + (1 - p) * c * p and pct(float(q) ** 20) == '78.5%' and float(q) ** 20 > 2 * .95 ** 20
    row = next(r for r in json.loads((RES / 'part11_steps.json').read_text())['steps'] if r['n'] == 20)
    says('0.988', '78.5\\%', f"{pct(row['plain'])} finished without a check and {pct(row['checked'])} with one")


@eq('search-helps', 'A right answer with search', tex=r"""P_{\text{right}} = h\,u + (1 - h)\,m""",
    kind='standard', source='The law of total probability', url='https://en.wikipedia.org/wiki/Law_of_total_probability',
    matters='Even a perfect search cannot give more than the chance that the model reads the page correctly.', at='the-weights-are-not-the-whole-system')
def _():
    h, u, m = Fr(9, 10), Fr(9, 10), Fr(3, 10)
    right = sum(a * b for found, a in ((1, h), (0, 1 - h)) for ok, b in ((1, u if found else m), (0, 1 - (u if found else m))) if ok)
    assert right == h * u + (1 - h) * m == Fr(84, 100) and h * u == Fr(81, 100) and (1 - h) * m == Fr(3, 100)
    says('0.81 + 0.03 = 84\\%')


@eq('pass-at-k', 'At least one pass in k tries', tex=r"""\text{pass@}k = 1 - (1 - p)^k""",
    kind='standard', source='The complement rule for independent tries', url='https://en.wikipedia.org/wiki/Complementary_event',
    matters='A best-of-five score looks far better than a first-try score of the same model.', at='how-to-read-a-table-of-scores')
def _():
    def any_pass(p, k): return sum(math.prod(p if s else 1 - p for s in o) for o in itertools.product((0, 1), repeat=k) if any(o))
    assert pct(any_pass(.3, 5)) == '83.2%' and pct(1 - .7 ** 5) == '83.2%'
    close((any_pass(.6, 1) + any_pass(0, 1)) / 2, .3, 1e-12); assert pct((any_pass(.6, 5) + any_pass(0, 5)) / 2) == '49.5%'
    says('83.2%', '49.5%')


@eq('score-noise', 'The standard error of a pass rate', tex=r"""\text{SE} = \sqrt{\frac{p\,(1 - p)}{n}}""",
    kind='standard', source='The binomial proportion', url='https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval',
    matters='On a test of 82 tasks a gap of 8 points can be luck.', at='how-to-read-a-table-of-scores')
def _():
    def se(p, n):                                          # from the whole binomial distribution, not from the formula
        w = [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
        mean = sum(k / n * v for k, v in enumerate(w)); return math.sqrt(sum((k / n - mean) ** 2 * v for k, v in enumerate(w)))
    for p, n in ((.833, 82), (.749, 82), (.427, 65), (.657, 65), (.5, 10)): close(se(p, n), math.sqrt(p * (1 - p) / n), 1e-9)
    a, b = se(.749, 82), se(.833, 82); close(b, .041); close(a, .048); close(math.hypot(a, b), .063)
    assert round(196 * b) == 8 and round(196 * a) == 9 and round(196 * math.hypot(a, b)) == 12
    close(83.3 - 74.9, 8.4, 1e-9); close(65.7 - 42.7, 23.0, 1e-9); assert round(196 * math.hypot(se(.427, 65), se(.657, 65))) == 17
    assert not any(round(100 * k / 82, 1) == 83.3 for k in range(83))                  # not a whole number of tasks
    x, y = se(.52, 100), se(.48, 100); assert round(100 * x) == round(100 * y) == 5 and round(100 * math.hypot(x, y)) == 7 and round(196 * math.hypot(x, y)) == 14
    r = random.Random(4)                                   # part marks between 0 and 1 never have more variance than p(1 - p)
    for _ in range(200):
        v = [r.random() for _ in range(9)]; q = sum(v) / 9; assert sum((t - q) ** 2 for t in v) / 9 <= q * (1 - q) + 1e-12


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
