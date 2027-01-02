"""Tests for the equations of code/papers/deepseek-r1/part4.md: scores, votes, noise, the length drift, and the problem of Table 3."""
import itertools, math, random
import numpy as np
import sympy as sp
from bench import eq, close

V1 = 'https://arxiv.org/abs/2501.12948v1'; DSM = 'https://arxiv.org/abs/2402.03300'
STAT = 'https://en.wikipedia.org/wiki/Bernoulli_distribution'; VIETA = 'https://en.wikipedia.org/wiki/Vieta%27s_formulas'


def vote_right(k, p, wrong):
    """Exact chance that the right value has strictly more votes than each wrong value (a multinomial sum)."""
    f = math.factorial; total = 0.0
    for a in range(1, k + 1):
        poly = np.zeros(k - a + 1); poly[0] = 1
        for w in wrong:
            poly = np.convolve(poly, [w ** j / f(j) for j in range(min(a - 1, k - a) + 1)])[:k - a + 1]
        total += p ** a / f(a) * f(k) * poly[k - a]
    return total


@eq('r4-pass1', 'pass@1, the mean grade', tex=r'\text{pass@1} = \frac{1}{k}\sum_{i=1}^{k} p_i', kind='paper',
    source='DeepSeek-R1 v1, §3 (unnumbered)', url=V1, matters='One run of a sampled model is a coin toss; the mean of many is a score.',
    at='how-the-scores-are-counted', main=True)
def _():
    right, answers = {'A': 42, 'B': 5}, {'A': [42, 42, 17, 42], 'B': [5, 7, 9, 7]}
    score = {q: sum(a == right[q] for a in answers[q]) / 4 for q in right}
    close(score['A'], 0.75); close(score['B'], 0.25); close(sum(score.values()) / 2, 0.5)
    top = {q: max(set(answers[q]), key=answers[q].count) for q in right}
    assert top['A'] == right['A'] and top['B'] == 7 != right['B']
    # fair estimate: the average of the score over every possible outcome is the true rate q
    q, k = 0.3, 5
    close(sum(math.prod(q if x else 1 - q for x in o) * sum(o) / k for o in itertools.product([0, 1], repeat=k)), q, 1e-12)
    close(0.710 * 30, 21.3, 0.01); assert 4 < 0.156 * 30 < 5


@eq('r4-lead', 'The lead of the right answer in a vote',
    tex=r'\mathbb{E}[D] = k\,(p - w), \qquad \operatorname{Var}[D] = k\,\big(p + w - (p - w)^2\big) .', kind='derived',
    source='Our derivation, from the mean and variance of independent votes', url='',
    matters='The lead grows like k and its wobble like the root of k, so many votes make the winner clear.', at='when-a-vote-beats-one-answer')
def _():
    p, w, k = 0.4, 0.25, 4
    dist = {}
    for o in itertools.product([(1, p), (-1, w), (0, 1 - p - w)], repeat=k):
        d = sum(x for x, _ in o); dist[d] = dist.get(d, 0) + math.prod(c for _, c in o)
    mean = sum(d * c for d, c in dist.items()); var = sum(d * d * c for d, c in dist.items()) - mean ** 2
    close(mean, k * (p - w), 1e-12); close(var, k * (p + w - (p - w) ** 2), 1e-12)
    lead = lambda p, w: (64 * (p - w), math.sqrt(64 * (p + w - (p - w) ** 2)))
    m, s = lead(0.40, 0.03); close(m, 23.7, 0.05); close(s, 4.3, 0.05); assert m / s > 5
    close(lead(0.40, 0.45)[0], -3.2, 1e-9)


@eq('r4-vote', 'When a vote of many answers is right', tex=r'\lim_{k \to \infty} P(\text{the vote is right}) = \begin{cases} 1 & \text{if } p > \max_j w_j \\ 0 & \text{if } p < \max_j w_j \end{cases}',
    kind='derived', source='Our derivation, from the lead above', url='',
    matters='The right answer needs no majority; it must only beat each single wrong value.', at='when-a-vote-beats-one-answer', main=True)
def _():
    scatter, trap = (0.40, [0.03] * 20), (0.40, [0.45] + [0.03] * 5)
    for p, wrong in (scatter, trap): close(p + sum(wrong), 1, 1e-12)
    assert vote_right(64, *scatter) > 0.999
    close(vote_right(64, *trap), 0.308)
    close(vote_right(1, *trap), 0.40, 1e-12)
    # the exact count against brute force on a small case
    p, wrong, k = 0.4, [0.35, 0.25], 5; hit = 0
    for o in itertools.product(range(3), repeat=k):
        c = [o.count(i) for i in range(3)]
        hit += math.prod([p, *wrong][i] for i in o) * (c[0] > max(c[1:]))
    close(vote_right(k, p, wrong), hit, 1e-12)
    # the limit: p a little above or below the best wrong value, with p far below one half
    rng = np.random.default_rng(0)
    for p, wrong, want in ((0.30, [0.25, 0.25, 0.20], 1), (0.25, [0.30, 0.25, 0.20], 0)):
        n = rng.multinomial(40000, [p, *wrong], 2000)
        close((n[:, 0] > n[:, 1:].max(1)).mean(), want, 0.01)
    # the ballots of the sketch and of the scene
    assert round(0.4 * 64) == 26 and round(0.45 * 64) == 29 and 26 + 18 * 2 + 2 == 64 and 26 + 29 + 4 * 2 + 1 == 64


@eq('r4-var', 'The variance of one grade',
    tex=r'\operatorname{Var}[X] = p - p^2 = p(1 - p) = \tfrac{1}{4} - \left(p - \tfrac{1}{2}\right)^2 \le \tfrac{1}{4} .', kind='standard',
    source='Variance of a Bernoulli variable', url=STAT, matters='It caps the noise of any right-or-wrong score, whatever the model is.', at='how-noisy-is-one-score')
def _():
    p = sp.symbols('p', real=True)
    var = (1 ** 2 * p + 0 ** 2 * (1 - p)) - (1 * p + 0 * (1 - p)) ** 2
    assert sp.expand(var - (sp.Rational(1, 4) - (p - sp.Rational(1, 2)) ** 2)) == 0 and sp.expand(var - p * (1 - p)) == 0
    assert max(x * (1 - x) for x in np.linspace(0, 1, 1001)) <= 0.25 + 1e-15
    close(float(var.subs(p, 0.9)), 0.09, 1e-12)


@eq('r4-se', 'The standard error of a benchmark score',
    tex=[r'\operatorname{SE}(S) = \frac{1}{30}\sqrt{\sum_{j=1}^{30} \frac{p_j(1 - p_j)}{m}} \;\le\; \sqrt{\frac{0.25}{30\,m}} .',
         r'\sqrt{\frac{0.25}{30}} = 0.091 , \qquad \sqrt{\frac{0.25}{30 \times 16}} = 0.023 .'], kind='standard',
    source='Standard error of a mean of independent grades', url='https://en.wikipedia.org/wiki/Standard_error',
    matters='With one answer per problem a score can move nine points by chance alone.', at='how-noisy-is-one-score', main=True)
def _():
    rng = np.random.default_rng(1); rate = rng.uniform(0, 1, 30)
    for m in (1, 16):
        said = math.sqrt(sum(rate * (1 - rate) / m)) / 30
        runs = (rng.binomial(m, rate, (100000, 30)) / m).mean(1)
        close(runs.std(), said, said * 0.02); assert said <= math.sqrt(0.25 / (30 * m))
    close(math.sqrt(0.25 / 30), 0.091); close(math.sqrt(0.25 / 480), 0.023)
    close(math.sqrt(0.25 / 30) / math.sqrt(0.25 / 480), 4, 1e-9); close(100 * math.sqrt(2 * 0.25 / 480), 3.2, 0.05)
    close(100 * 26 / 30, 86.7, 0.05); close(100 * 25 / 30, 83.3, 0.05)


@eq('r4-reweight', 'One small step on a softmax over whole answers',
    tex=r"p_i' = \frac{p_i\, e^{\eta A_i}}{Z}, \qquad Z = \sum_j p_j\, e^{\eta A_j} .", kind='derived',
    source='Our toy model: add the step size times the advantage to each score of a softmax', url='',
    matters='It turns "make good answers more likely" into a formula that keeps the chances at one.', at='one-equation-for-the-drift')
def _():
    rng = np.random.default_rng(2); soft = lambda z: np.exp(z) / np.exp(z).sum()
    z, A, eta = rng.normal(size=6), rng.normal(size=6), 0.3
    p = soft(z); new = p * np.exp(eta * A); Z = new.sum()
    assert np.allclose(new / Z, soft(z + eta * A), atol=1e-14); close((new / Z).sum(), 1, 1e-12)


@eq('r4-drift', 'The drift of the mean answer length',
    tex=r'\Delta\,\mathbb{E}[L] \;\approx\; \eta\,\big(\mathbb{E}[A L] - \mathbb{E}[A]\,\mathbb{E}[L]\big) = \eta\,\operatorname{Cov}(A, L) .', kind='derived',
    source='Our derivation, first order in the step size', url='',
    matters='In a simple model of the update, it says when answers get longer without any reward for length.', at='one-equation-for-the-drift', main=True)
def _():
    def move(p, A, L, eta):
        q = p * np.exp(eta * A); q /= q.sum(); return (q - p) @ L
    L, A, p = np.array([300., 450, 1200, 1500]), np.array([-1., -1, 1, 1]), np.full(4, 0.25)
    close(p @ L, 862.5, 1e-9); close(p @ (A * L), 487.5, 1e-9); close(0.1 * (p @ (A * L)), 48.75, 1e-9); close(move(p, A, L, 0.1), 48.6, 0.05)
    # the exact slope at step size 0 is the covariance, for random answers; the error of the rule shrinks like the square
    rng = np.random.default_rng(3)
    for _ in range(20):
        p = rng.dirichlet(np.ones(7)); A = rng.normal(size=7); L = rng.uniform(50, 2000, 7)
        cov = p @ (A * L) - (p @ A) * (p @ L); h = 1e-5
        close((move(p, A, L, h) - move(p, A, L, -h)) / (2 * h), cov, 1e-4 * (1 + abs(cov)))
        close((move(p, A, L, 1e-2) - 1e-2 * cov) / (move(p, A, L, 5e-3) - 5e-3 * cov), 4, 0.3)


@eq('r4-token', 'The push on one token of an answer',
    tex=r'\frac{\partial J_{\text{reward}}}{\partial \ell_{i,t}} = \frac{A_i\, \rho_{i,t}}{G\,|o_i|} = \frac{A_i}{G\,|o_i|} .', kind='derived',
    source='Our slope of the reward part of DeepSeekMath, Eq. 3', url=DSM,
    matters='Dividing by the length punishes a long wrong answer less for each token.', at='one-equation-for-the-drift')
def _():
    G = 16; lens = [100, 1000] + [50] * 14; A = [-1., -1] + [1 / 7] * 14
    rng = random.Random(4); old = [[-rng.random() for _ in range(n)] for n in lens]
    def J(new):
        out = 0
        for a, o, n in zip(A, old, new):
            r = [math.exp(x - y) for x, y in zip(n, o)]
            out += a and sum(min(q * a, min(max(q, 0.8), 1.2) * a) for q in r) / len(o)
        return out / G
    def slope(i, t, h=1e-4):
        up, dn = [list(x) for x in old], [list(x) for x in old]; up[i][t] += h; dn[i][t] -= h
        return (J(up) - J(dn)) / (2 * h)
    close(slope(0, 7), -1 / 1600, 1e-9); close(slope(1, 7), -1 / 16000, 1e-9)
    close(-1 / 1600, -0.000625, 1e-12); close(-1 / 16000, -0.0000625, 1e-12)


x, a = sp.symbols('x a', real=True)
QUARTIC = x ** 4 - 2 * a * x ** 2 - x + a ** 2 - a
AHA = 'DeepSeek-R1 v1, Table 3'


def left(av, xv):
    return math.sqrt(av - math.sqrt(av + xv))


def answer(av):
    return (math.sqrt(4 * av - 3) - 1) / 2


@eq('r4-square', 'Square twice', tex=[r'a - \sqrt{a + x} = x^2 \quad\Longrightarrow\quad \sqrt{a + x} = a - x^2 .',
    r'a + x = (a - x^2)^2 = a^2 - 2a x^2 + x^4 \quad\Longrightarrow\quad x^4 - 2a x^2 - x + (a^2 - a) = 0 .'], kind='paper', source=AHA, url=V1,
    matters='Squaring removes the roots, but it also lets false solutions in.', at='solve-it-yourself')
def _():
    assert sp.expand((a - x ** 2) ** 2 - (a + x) - QUARTIC) == 0
    for av in (1.3, 3, 7.7):
        r = answer(av); close(left(av, r), r, 1e-12); close(av - math.sqrt(av + r), r * r, 1e-12); close(math.sqrt(av + r), av - r * r, 1e-12)
        close(float(QUARTIC.subs({a: av, x: r})), 0, 1e-9)


@eq('r4-vieta', 'The sum of the four roots (Vieta)', tex=r'(x - r_1)(x - r_2)(x - r_3)(x - r_4) = x^4 - (r_1 + r_2 + r_3 + r_4)\,x^3 + \dots',
    kind='standard', source="Vieta's formulas", url=VIETA, matters='It gives the tempting wrong answer, a sum of zero.', at='solve-it-yourself')
def _():
    r = sp.symbols('r1:5'); poly = sp.Poly(sp.expand(sp.prod(x - s for s in r)), x)
    assert poly.coeff_monomial(x ** 4) == 1 and sp.expand(poly.coeff_monomial(x ** 3) + sum(r)) == 0
    assert sp.Poly(QUARTIC, x).coeff_monomial(x ** 3) == 0
    for av in (3, 7, 13, 2.5): close(sum(np.roots([1, 0, -2 * av, -1, av * av - av])).real, 0, 1e-9)


@eq('r4-factor', 'Read the quartic as a quadratic in a', tex=[r'a^2 - (2x^2 + 1)\,a + (x^4 - x) = 0 .',
    r'a = \frac{(2x^2 + 1) \pm (2x + 1)}{2} \quad\Longrightarrow\quad a = x^2 + x + 1 \ \text{ or } \ a = x^2 - x .',
    r'(x^2 + x + 1 - a)\,(x^2 - x - a) = 0 .'], kind='derived', source='Our factoring of the quartic in Table 3', url=V1,
    matters='It splits a hard quartic into two easy quadratics.', at='solve-it-yourself')
def _():
    assert sp.expand(a ** 2 - (2 * x ** 2 + 1) * a + x ** 4 - x - QUARTIC) == 0
    assert sp.expand((2 * x ** 2 + 1) ** 2 - 4 * (x ** 4 - x) - (2 * x + 1) ** 2) == 0
    for s, want in ((1, x ** 2 + x + 1), (-1, x ** 2 - x)):
        root = (2 * x ** 2 + 1 + s * (2 * x + 1)) / 2
        assert sp.expand(root - want) == 0 and sp.expand(QUARTIC.subs(a, root)) == 0
    assert sp.expand((x ** 2 + x + 1 - a) * (x ** 2 - x - a) - QUARTIC) == 0


@eq('r4-answer', 'The only real solution', tex=r'x = \frac{\sqrt{4a - 3} - 1}{2} .', kind='derived',
    source='Our solution of the problem in Table 3 (the paper cuts the answer)', url=V1,
    matters='Three of the four roots are false, so each root must be checked in the first equation.', at='solve-it-yourself', main=True)
def _():
    close(answer(3), 1, 1e-12); close(answer(7), 2, 1e-12); close(answer(13), 3, 1e-12); close(answer(2.5), 0.8229)
    for av in (1.01, 1.5, 3, 7, 50):
        real = [r.real for r in np.roots([1, 0, -2 * av, -1, av * av - av]) if abs(r.imag) < 1e-7]
        good = [r for r in real if av - math.sqrt(av + r) >= 0 and abs(left(av, r) - r) < 1e-6]
        assert len(good) == 1; close(good[0], answer(av), 1e-6)
    d = math.sqrt(13)
    for v, inner, side in ((1, 2, 1), (-2, 1, 1.4142), ((1 + d) / 2, 2.3028, 0.8350), ((1 - d) / 2, 1.3028, 1.3028)):
        close(math.sqrt(3 + v), inner); close(left(3, v), side)
    close((1 + d) / 2, 2.3028); close((1 - d) / 2, -1.3028)
    # the two sign checks of the article keep one root, also just above a = 1, where a float check of the first equation fails
    import pathlib, re
    page = (pathlib.Path(__file__).resolve().parents[2] / 'papers/deepseek-r1/part4.md').read_text(); ns = dict(math=math)
    exec(next(b for b in re.findall(r'```python\n(.*?)```', page, flags=re.S) if 'def satisfies_original' in b), ns)
    for av in (1.00000001, 1.0001, 1.01, 2.5, 3, 7, 13, 1000):
        good = [r for r in ns['candidates'](av) if ns['satisfies_original'](av, r)]
        assert len(good) == 1; close(good[0], answer(av), 1e-12)
    assert 1.00000001 - math.sqrt(1.00000001 + answer(1.00000001)) < 1e-17
    # the second way: the left side falls, it starts above 0 and ends at 0 where x = a^2 - a
    for av in (1.2, 3, 9):
        ys = [left(av, t) for t in np.linspace(0, av * av - av - 1e-9, 200)]
        assert ys[0] > 0 and all(p > q for p, q in zip(ys, ys[1:])) and ys[-1] < 1e-3


@eq('r4-wait', 'The sum behind our real "Wait"', tex=[], kind='count', source='Our run, problem 20', url='',
    matters='The model lost and repaired one sign in a one-line sum.', at='a-real-wait-from-our-run')
def _():
    assert (1 + 2j) * 6 - 3j == 6 + 9j and (1 * 6 - 2j * 6) - 3j != 6 + 9j


@eq('r4-density', 'Reflection words against answer length', tex=[], kind='count', source='DeepSeek-R1 long version, Figures 1b and 9a, read from the PDF', url='https://arxiv.org/abs/2501.12948v2',
    matters='The words rose less than the length, so the raw count alone does not show denser reflection.', at='reflection-and-new-approaches')
def _():
    import json, pathlib
    P = json.load(open(pathlib.Path(__file__).resolve().parents[2] / 'papers/deepseek-r1/results/r1_part4_plots.json'))
    m = lambda v: sum(v) / len(v)
    w0, w1 = m([v for s, v in P['reflect'] if s < 1050]), m([v for s, v in P['reflect'] if s > 8300])
    l0, l1 = m([v for s, v in P['length'] if s <= 1000]), m([v for s, v in P['length'] if s > 8300])
    close(w0, 1387, 0.5); close(w1, 8520, 0.5); close(w1 / w0, 6.1, 0.05); close(l0, 973, 0.5); close(l1, 12731, 0.5); close(l1 / l0, 13.1, 0.05)
    close((w1 / l1) / (w0 / l0), 0.5, 0.05)


@eq('r4-groups', 'The covariance inside one group of answers', tex=[], kind='derived', source='Our run, results/r1_part4_cov.json', url='',
    matters='Averages over all problems gave the wrong sign for the base model.', at='one-equation-for-the-drift')
def _():
    import json, pathlib
    rng = np.random.default_rng(5)
    for _ in range(50):
        ok = np.array([1.] * int(rng.integers(1, 8))); ok = np.r_[ok, np.zeros(8 - len(ok))]; L = rng.uniform(50, 2000, 8)
        A = (ok - ok.mean()) / ok.std(); p = ok.mean()
        close((A * L).mean() - A.mean() * L.mean(), math.sqrt(p * (1 - p)) * (L[ok == 1].mean() - L[ok == 0].mean()), 1e-8)
    close(math.sqrt(0.75 * 0.25) * (335.7 - 71), 114.6, 0.05)
    R = json.load(open(pathlib.Path(__file__).resolve().parents[2] / 'papers/deepseek-r1/results/r1_part4_cov.json'))
    for tag, n, up, mean in (('base', 12, 10, 56.8), ('distill', 9, 0, -178.1)):
        c = [g[4] for g in R[tag]['groups']]; assert len(c) == n and sum(v > 0 for v in c) == up; close(np.mean(c), mean, 0.05)
    assert len(R['base']['strict']) == 8 and min(R['base']['strict']) > 0
