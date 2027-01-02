"""The equations of code/papers/deepseek-r1/part7.md (scores, error bars, pass@k, votes, ratings, process rewards, tree search).
Every test computes from the definition: it counts all picks, adds up all outcomes, or simulates with a fixed seed.
~/.venvs/attn/bin/python code/deepseek/eqs/bench.py r7"""
import collections, itertools, math
from fractions import Fraction
import numpy as np
import sympy as sp
from bench import eq, close

R1 = 'https://arxiv.org/abs/2501.12948v1'
CODEX = 'https://arxiv.org/abs/2107.03374'
MILLER = 'https://arxiv.org/abs/2411.00640'
WANG = 'https://arxiv.org/abs/2203.11171'
LCAE = 'https://arxiv.org/abs/2404.04475'
ARENA = 'https://arxiv.org/abs/2403.04132'
PRM = 'https://arxiv.org/abs/2305.20050'
AGZ = 'https://doi.org/10.1038/nature24270'


def se(p, n): return math.sqrt(p * (1 - p) / n)


@eq('pass1', 'pass@1 as an average', r'''\text{pass@1} = \frac{1}{k}\sum_{i=1}^{k} p_i''', 'paper', 'DeepSeek-R1 v1, §3, page 12', R1,
    'It scores one sampled answer, and it is steadier than one greedy answer.', 'evaluation-setup', main=True)
def _():
    p = (1, 0, 1, 1, 0, 1, 1, 0)
    close(sum(p) / len(p), 0.625, 0)
    for q in (0.2, 0.625, 0.9):                                                # its mean over all 2^8 outcomes is the true chance
        mean = sum(math.prod(q if b else 1 - q for b in o) * sum(o) / 8 for o in itertools.product((0, 1), repeat=8))
        close(mean, q, 1e-12)


@eq('bern-var', 'Variance of a right-or-wrong score', r'''\text{Var} = p\,(1 - p)^2 + (1 - p)\,p^2 = p\,(1 - p)''', 'standard', 'Variance of one yes-or-no trial; used by Miller (2024), §2', MILLER,
    'It is the seed of every error bar on these pages.', 'error-bars-how-far-can-you-trust-798')
def _():
    p = sp.symbols('p')
    var = p * (1 - p) ** 2 + (1 - p) * (0 - p) ** 2
    assert sp.expand(var - p * (1 - p)) == 0
    from scipy.stats import bernoulli
    for q in (0.1, 0.5, 0.798):
        close(bernoulli.var(q), float(var.subs(p, q)), 1e-12)


@eq('score-se', 'Standard error of a benchmark score', r'''\text{SE} = \sqrt{\frac{p\,(1 - p)}{n}}''', 'paper', 'Miller (2024), Eq. 2', MILLER,
    'Without it a gap of 0.6 points on 30 problems looks like a win.', 'error-bars-how-far-can-you-trust-798', main=True)
def _():
    p, n = 0.798, 30
    probs = [math.comb(n, c) * p ** c * (1 - p) ** (n - c) for c in range(n + 1)]   # all possible exam results
    mean = sum(w * c / n for c, w in enumerate(probs))
    sd = math.sqrt(sum(w * (c / n - mean) ** 2 for c, w in enumerate(probs)))
    close(sd, se(p, n), 1e-12)
    close(sd, 0.073)
    close(1.96 * sd * 100, 14, 0.5)
    close(0.867 ** 21, 0.05, 0.005)
    gaps = np.array([0, 0, -0.25, 0, 0, 0, 0.5, 0])                            # our 8 problems, sampling minus greedy
    close(gaps.mean(), 0.031)
    close(gaps.std(ddof=1), 0.209)
    close(gaps.std(ddof=1) / math.sqrt(8), 0.074)


@eq('se-two-lucks', 'Question luck and answer luck', r'''\text{SE}^2 = \frac{1}{n}\left[\text{Var}(x) + \frac{\text{mean of } x(1 - x)}{k}\right]''', 'paper', 'Miller (2024), §3.1', MILLER,
    'It says when more samples help, and when only more questions help.', 'error-bars-how-far-can-you-trust-798', main=True)
def _():
    def exact(xs, ws, n, k):                                                   # variance of one question's score, from all outcomes
        pts = [(w * math.comb(k, c) * x ** c * (1 - x) ** (k - c), c / k) for x, w in zip(xs, ws) for c in range(k + 1)]
        m = sum(w * s for w, s in pts)
        return sum(w * (s - m) ** 2 for w, s in pts) / n
    def formula(xs, ws, n, k):
        m = sum(w * x for x, w in zip(xs, ws))
        return (sum(w * (x - m) ** 2 for x, w in zip(xs, ws)) + sum(w * x * (1 - x) for x, w in zip(xs, ws)) / k) / n
    rng = np.random.default_rng(0)
    for _ in range(30):
        xs, ws, n, k = rng.uniform(size=5), rng.dirichlet(np.ones(5)), int(rng.integers(5, 60)), int(rng.integers(1, 40))
        close(exact(xs, ws, n, k), formula(xs, ws, n, k), 1e-12)
        m = float(xs @ ws)
        close(formula(xs, ws, n, 1), m * (1 - m) / n, 1e-12)                   # k = 1 gives p(1-p)/n, the largest
        assert formula(xs, ws, n, k) <= m * (1 - m) / n + 1e-15
    close(math.sqrt(exact([0.8], [1], 30, 64)), 0.009)
    for k in (1, 64):
        close(math.sqrt(exact([1, 0], [0.8, 0.2], 30, k)), 0.073)
    close(0.8 * 0.2 ** 2 + 0.2 * 0.8 ** 2, 0.16, 1e-12)


@eq('se-gap', 'Standard error of a difference', r'''\text{SE}_{A - B} = \sqrt{\text{SE}_A^2 + \text{SE}_B^2}''', 'standard', 'Variances of independent scores add; Miller (2024), §4.1', MILLER,
    'It decides whether R1 and o1-1217 can be told apart on AIME.', 'error-bars-how-far-can-you-trust-798', main=True)
def _():
    def gap(a, b, n=30):                                                       # variance of A - B from every pair of exam results
        A, B = ([math.comb(n, c) * p ** c * (1 - p) ** (n - c) for c in range(n + 1)] for p in (a, b))
        m = a - b
        return math.sqrt(sum(A[i] * B[j] * ((i - j) / n - m) ** 2 for i in range(n + 1) for j in range(n + 1)))
    for a, b, points, err, ratio, tol in ((0.798, 0.792, 0.6, 10.4, 0.06, 0.005), (0.798, 0.392, 40.6, 11.5, 3.5, 0.05)):
        close(gap(a, b), math.hypot(se(a, 30), se(b, 30)), 1e-9)
        close((a - b) * 100, points, 1e-9)
        close(gap(a, b) * 100, err, 0.05)
        close((a - b) / gap(a, b), ratio, tol)


@eq('pass-at-k', 'Unbiased pass@k', r'''\widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}''', 'paper', 'Chen et al. (2021), Codex, Eq. 1, one problem', CODEX,
    'It scores a user who may try k times, with no bias from few samples.', 'passk-the-general-form', main=True)
def _():
    def picks(n, c, k):                                                        # count the picks one by one
        g = list(itertools.combinations(range(n), k))
        return Fraction(sum(any(i < c for i in s) for s in g), len(g))
    for n in range(1, 9):
        for c in range(n + 1):
            for k in range(1, n + 1):
                assert picks(n, c, k) == 1 - Fraction(math.comb(n - c, k), math.comb(n, k))
            assert picks(n, c, 1) == Fraction(c, n)
    close(float(picks(5, 2, 2)), 0.7, 1e-12)
    assert len(str(math.comb(200, 100))) == 59
    q, w = 0.5, [0.25, 0.5, 0.25]                                              # the bias example, n = 2, k = 2
    close(sum(a * (1 - (1 - c / 2) ** 2) for c, a in enumerate(w)), 0.625, 1e-12)
    close(sum(a * float(picks(2, c, 2)) for c, a in enumerate(w)), 0.75, 1e-12)
    close(1 - (1 - q) ** 2, 0.75, 1e-12)
    close(1 - (15 / 16) ** 8, 0.403)
    close(float(picks(16, 1, 8)), 0.5, 1e-12)
    for q in (0.1, 0.37):                                                      # unbiased for another n and k
        close(sum(math.comb(7, c) * q ** c * (1 - q) ** (7 - c) * float(picks(7, c, 3)) for c in range(8)), 1 - (1 - q) ** 3, 1e-12)


@eq('pass-at-k-product', 'pass@k as a product', r'''\frac{\binom{n-c}{k}}{\binom{n}{k}} = \prod_{i=n-c+1}^{n} \left(1 - \frac{k}{i}\right)''', 'paper', 'Chen et al. (2021), Codex, Figure 3', CODEX,
    'It avoids numbers of 59 digits, so ordinary floats are enough.', 'passk-the-general-form')
def _():
    for n in range(1, 25):
        for c in range(n + 1):
            for k in range(1, n - c + 1):
                assert math.prod((1 - Fraction(k, i) for i in range(n - c + 1, n + 1)), start=Fraction(1)) == Fraction(math.comb(n - c, k), math.comb(n, k))
    close((1 - 2 / 4) * (1 - 2 / 5), 0.3, 1e-12)
    # the story of the proof: place c right samples on n places, count how often all miss the k picked ones
    miss = [not set(s) & {0, 1} for s in itertools.permutations(range(5), 2)]
    close(sum(miss) / len(miss), 0.3, 1e-12)


def vote(p_right, wrongs, k):
    """Exact chance that the right answer wins the vote, over all vote counts. A tie of t answers counts 1/t."""
    ps, total = (p_right, *wrongs), 0.0
    for cs in itertools.product(range(k + 1), repeat=len(ps) - 1):
        last = k - sum(cs)
        if last < 0: continue
        n = (*cs, last)
        if n[0] < max(n): continue
        total += math.exp(math.lgamma(k + 1) + sum(c * math.log(p) - math.lgamma(c + 1) for c, p in zip(n, ps))) / n.count(max(n))
    return total


@eq('majority', 'The majority vote', r'''\hat{a} = \arg\max_{a} \sum_{i=1}^{k} \mathbf{1}(a_i = a)''', 'paper', 'Wang et al. (2022), Self-Consistency, §2', WANG,
    'It turns 71.0 into 86.7 for R1-Zero, and it can also hide a common mistake.', 'the-majority-vote', main=True)
def _():
    answers = ['12', '7', '12', '9', '5', '12', '3', '8']
    votes = {a: sum(1 for x in answers if x == a) for a in answers}
    assert max(votes, key=votes.get) == collections.Counter(answers).most_common(1)[0][0] == '12'
    close(votes['12'] / 8, 0.375, 0)
    for ps, want in (((0.4, (0.2,) * 3), {1: 0.4, 8: 0.580, 64: 0.957}), ((0.4, (0.6,)), {1: 0.4, 8: 0.290, 64: 0.054})):
        for k, w in want.items():
            close(vote(*ps, k), w)
    close(vote(0.4, (0.5, 0.05, 0.05), 64), 0.199)                             # three wrong values, but one is common
    win, tie = sum(math.comb(8, c) * 0.4 ** c * 0.6 ** (8 - c) for c in range(5, 9)), math.comb(8, 4) * 0.4 ** 4 * 0.6 ** 4
    close(win, 0.174)
    close(tie, 0.232)
    close(win + tie / 2, 0.290)
    rng = np.random.default_rng(0)                                             # ten wrong answers: simulate
    for k, w in ((1, 0.3), (8, 0.573), (64, 0.996)):
        n = rng.multinomial(k, [0.3] + [0.07] * 10, size=300_000)
        top = n.max(axis=1)
        close(((n[:, 0] == top) / (n == top[:, None]).sum(axis=1)).mean(), w, 0.004)


@eq('length-controlled', 'Win rate with the length taken out', r'''P(\text{win}) = \text{logistic}\Big( \theta + \phi \, \tanh(\ell) \Big), \qquad \text{logistic}(u) = \frac{1}{1 + e^{-u}}''',
    'paper', 'Dubois et al. (2024), Eq. 1, without the difficulty term', LCAE, 'Without it a model can win a judge over with long answers.', 'deepseek-r1-evaluation')
def _():
    lg = lambda u: 1 / (1 + math.exp(-u))
    P = lambda th, ph, l: lg(th + ph * math.tanh(l))
    close(0.5 + math.tanh(1), 1.262)
    close(P(0.5, 1, 1), 0.779)
    close(P(0.5, 1, 0), 0.622)
    close(P(0.5, 1, 1) - P(0.5, 1, 0), 0.157)
    close(P(0, 1, 0), 0.5, 0)
    rng = np.random.default_rng(1)
    for th, ph, l in rng.normal(size=(50, 3)) * 2:
        close(P(-th, ph, -l), 1 - P(th, ph, l), 1e-12)                         # swap the two models
        assert abs(math.tanh(l)) < 1
    # a fit gives the parameters back, and the length-free win rate with them
    x = rng.normal(size=60_000)
    y = rng.random(60_000) < 1 / (1 + np.exp(-(0.5 + np.tanh(x))))
    w, X = np.zeros(2), np.c_[np.ones_like(x), np.tanh(x)]
    for _ in range(12):
        q = 1 / (1 + np.exp(-X @ w))
        w += np.linalg.solve(X.T @ (X * (q * (1 - q))[:, None]), X.T @ (y - q))
    close(lg(w[0]), 0.622, 0.01)


@eq('elo', 'Win chance from a rating gap', r'''P(\text{A beats B}) = \frac{10^{R_A/400}}{10^{R_A/400} + 10^{R_B/400}} = \frac{1}{1 + 10^{(R_B - R_A)/400}}''',
    'paper', 'Chatbot Arena (2024), Eq. 2, in the chess scale', ARENA, 'It says what a gap of 32 rating points means: almost a fair coin.', 'deepseek-r1-evaluation', main=True)
def _():
    P = lambda a, b: 10 ** (a / 400) / (10 ** (a / 400) + 10 ** (b / 400))
    a, b = sp.symbols('a b', real=True)
    full = 10 ** (a / 400) / (10 ** (a / 400) + 10 ** (b / 400))
    assert sp.simplify(full - 1 / (1 + 10 ** ((b - a) / 400))) == 0
    close(2 / (2 + 1), 2 / 3, 1e-12)
    close(P(2029, 2061), 0.454)
    close(1 / P(1134, 2029), 174, 0.5)
    close(P(1000, 1400), 0.09, 0.005)
    xa, xb = 2029 * math.log(10) / 400, 2061 * math.log(10) / 400               # the e^xi form of the paper
    close(1 / (1 + math.exp(xb - xa)), P(2029, 2061), 1e-12)


@eq('prm-product', 'One score from many step scores', r'''\text{score} = \prod_{t=1}^{m} r_t''', 'paper', "Lightman et al. (2023), Let's Verify Step by Step, §2.6", PRM,
    'It shows why a long and careful answer can score below a short bad one.', 'process-reward-models')
def _():
    def all_right(chances):                                                    # walk step by step over every outcome
        return sum(math.prod(r if ok else 1 - r for r, ok in zip(chances, o)) for o in itertools.product((True, False), repeat=len(chances)) if all(o))
    close(all_right([0.95] * 10), 0.599)
    close(all_right([0.95] * 9 + [0.1]), 0.063)
    close(math.prod([0.99] * 300), 0.049)
    ok = (np.random.default_rng(2).random((200_000, 10)) < 0.95).all(axis=1).mean()
    close(ok, 0.599, 0.005)


def tree(judge, rounds=60, width=3, prior=(0.5, 0.3, 0.2), right=(1, 2, 1), c=1.0):
    """The search of the article, written a second time from the four steps in the text."""
    seen = collections.defaultdict(list)                                       # path -> the values found below it
    first = None
    for r in range(1, rounds + 1):
        path = ()
        while len(path) < 3:
            total = sum(len(seen[path + (a,)]) for a in range(width))
            def rule(a):
                v = seen[path + (a,)]
                return (sum(v) / len(v) if v else 0) + c * prior[a] * math.sqrt(max(total, 1)) / (1 + len(v))
            path += (max(range(width), key=rule),)
            if not seen[path]: break
        v = float(path == right) if len(path) == 3 else 0.5 if judge == 'blind' else 0.8 if right[:len(path)] == path else 0.2
        if path == right and first is None: first = r
        for i in range(1, len(path) + 1): seen[path[:i]].append(v)
    return first, len(seen[right]), [len(seen[(a,)]) for a in range(width)]


@eq('puct', 'Which branch the search takes', r'''a^{*} = \arg\max_a \big[\, Q(a) + U(a) \,\big], \qquad U(a) = c \, P(a) \, \frac{\sqrt{\sum_b N(b)}}{1 + N(a)}''',
    'paper', 'AlphaGo Zero (2017), Methods, Select', AGZ, 'Without the bonus the search would never test a branch that started badly.', 'monte-carlo-tree-search', main=True)
def _():
    P, N, Q = (0.5, 0.3, 0.2), (4, 1, 0), (0.2, 0.8, 0)
    U = [p * math.sqrt(sum(N)) / (1 + n) for p, n in zip(P, N)]
    for u, q, a, b in zip(U, Q, (0.224, 0.335, 0.447), (0.424, 1.135, 0.447)):
        close(u, a)
        close(q + u, b)
    assert tree('good') == (19, 39, [7, 50, 3])
    assert tree('blind') == (34, 26, [14, 37, 9])
    assert tree('good', width=2)[:2] == (None, 0)
    n = np.zeros(3)                                                            # equal values: visits settle at the policy's shares
    for _ in range(20_000):
        n[np.argmax(np.array(P) * math.sqrt(max(n.sum(), 1)) / (1 + n))] += 1
    assert np.allclose(n / n.sum(), P, atol=0.001)


@eq('q-mean', 'The mean value of a branch', r'''Q(a) = \frac{W(a)}{N(a)}''', 'paper', 'AlphaGo Zero (2017), Methods, Backup', AGZ,
    'It is the part of the rule that learns from the search.', 'monte-carlo-tree-search')
def _():
    vals = np.random.default_rng(3).random(200)
    W = N = 0
    for i, v in enumerate(vals, 1):                                            # the back-up step
        W, N = W + v, N + 1
        close(W / N, vals[:i].mean(), 1e-12)


@eq('tree-size', 'Size of the search trees', [], 'count', 'Our count; Go and chess sizes from the AlphaGo paper', '',
    'It puts the exponentially larger search space of the paper into digits.', 'monte-carlo-tree-search')
def _():
    close(math.log10(250 ** 150), 359.7, 0.05)
    close(math.log10(35 ** 80), 123.5, 0.05)
    close(math.log10(151665) * 1997, 10346, 0.5)
    assert len(str(250 ** 150)) == 360 and len(str(35 ** 80)) == 124
