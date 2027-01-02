"""Tests of the equations in code/papers/deepseek-r1/part1.md (the big idea, and the run of the distilled model)."""
import itertools, math, re
import numpy as np
from bench import eq, close, CODE, source

R1, SC = 'https://arxiv.org/abs/2501.12948', 'https://arxiv.org/abs/2203.11171'
Z = np.array([2., 1., .5, -1.])
LOG = (CODE / 'papers/deepseek-r1/results/r1_part1_stdout.txt').read_text()


def probs(z, T=1.):
    e = np.exp((z - z.max()) / T); return e / e.sum()


@eq('vote-wins', 'The chance that a majority vote is right', r'''P(\text{vote right}) = \sum_{j=(k+1)/2}^{k} \binom{k}{j}\, p^{j}\, (1-p)^{k-j}''',
    'derived', 'Our count for two possible answers (the binomial distribution); the vote is from Wang et al. 2022', SC,
    'With two possible answers, it shows that a vote helps only when the right one is already the favourite.', 'why-a-vote-helps', main=True)
def _():
    P = lambda p, k: sum(math.comb(k, j) * p ** j * (1 - p) ** (k - j) for j in range((k + 1) // 2, k + 1))
    for k in (1, 3, 5, 7):                                         # against a list of every possible outcome
        for p in (.2, .4, .6, .9):
            close(P(p, k), sum(math.prod(p if s else 1 - p for s in o) for o in itertools.product((0, 1), repeat=k) if 2 * sum(o) > k), 1e-12)
    for j, v in ((3, .3456), (4, .2592), (5, .0778)): close(math.comb(5, j) * .6 ** j * .4 ** (5 - j), v, 6e-5)
    close(P(.6, 5), .683); close(P(.6, 63), .946); close(P(.4, 5), .317); half = math.comb(64, 32) * .24 ** 32
    close(half, .027); close(sum(math.comb(64, j) * .6 ** j * .4 ** (64 - j) for j in range(33, 65)), .933); assert P(.5, 63) - .5 < 1e-12
    r = np.random.default_rng(0); close(((r.random((400000, 5)) < .6).sum(1) > 2).mean(), .683, 3e-3)
    def most(p, k):                                                # exact: the first answer has the most votes, with no tie
        tot = 0
        for a in range(1, k + 1):
            ways = {0: 1.}                                         # wrong votes used so far -> weight, each wrong answer below a votes
            for q in p[1:]:
                new = {}
                for u, w in ways.items():
                    for j in range(min(a - 1, k - a - u) + 1): new[u + j] = new.get(u + j, 0) + w * q ** j / math.factorial(j)
                ways = new
            tot += math.factorial(k) * p[0] ** a / math.factorial(a) * ways.get(k - a, 0)
        return tot
    close(most([.4] + [.1] * 6, 15), .824); close(most([.4, .41, .19], 15), .407); close(most([.6, .4], 5), P(.6, 5), 1e-12)


@eq('temperature', 'Softmax with a temperature', r'''p_i = \frac{\exp(z_i / T)}{\sum_{j} \exp(z_j / T)}''', 'paper', 'Hinton et al. 2015, Eq. 1; the value 0.6 is from R1, Section 3', 'https://arxiv.org/abs/1503.02531',
    'It is the one knob between always the same answer and random text.', 'one-decoding-step-by-hand', main=True)
def _():
    for T, row in ((1, (.609, .224, .136, .030)), (.6, (.783, .148, .064, .005))):
        for a, b in zip(probs(Z, T), row): close(a, b)
    w = np.exp(Z); [close(a, b, 6e-3) for a, b in zip(w, (7.39, 2.72, 1.65, .37))]; close(w.sum(), 12.12, 6e-3)   # hand sums, as printed
    w = np.exp(Z / .6); [close(a, b, 6e-3) for a, b in zip(w, (28.03, 5.29, 2.30, .19))]; close(w.sum(), 35.82, 6e-3); close(28.03 / 35.82, .783)
    close(probs(Z, .2)[0], .993); close(probs(Z, 3)[0], .372); close(probs(Z, 3)[3], .137)
    assert probs(Z, .02)[0] > 1 - 1e-12 and np.abs(probs(Z, 1e6) - .25).max() < 1e-5    # the two ends


@eq('temperature-gap', 'What the temperature does to a gap', r'''\frac{p_i}{p_j} = \frac{\exp(z_i / T)}{\exp(z_j / T)} = \exp\Big(\frac{z_i - z_j}{T}\Big)''',
    'derived', 'The sum of the softmax cancels', 'https://arxiv.org/abs/1503.02531', 'It shows that only gaps between logits count, and T divides every gap.', 'one-decoding-step-by-hand')
def _():
    r = np.random.default_rng(1)
    for _ in range(300):
        z, T = r.normal(size=6) * 2, r.uniform(.3, 3); p = probs(z, T); i, j = r.integers(0, 6, 2); close(math.log(p[i] / p[j]), (z[i] - z[j]) / T, 1e-9)
    close(math.exp(1), 2.72, 5e-3); close(math.exp(1 / .6), 5.29, 5e-3)


@eq('top-p', 'Top-p (nucleus) sampling', r'''\sum_{i \in V} p_i \ge p, \qquad p'_i = \begin{cases} p_i \,/ \sum_{j \in V} p_j & \text{if } i \in V \\ 0 & \text{otherwise} \end{cases}''',
    'paper', 'Holtzman et al. 2020, Section 3.1, Eq. 2; the value 0.95 is from R1, Section 3', 'https://arxiv.org/abs/1904.09751',
    'It cuts the long tail of unlikely tokens, which together can derail a long answer.', 'one-decoding-step-by-hand')
def _():
    def keep(p, top):                                              # from the definition: the smallest set, by trying all of them
        for n in range(1, len(p) + 1):
            ok = [s for s in itertools.combinations(range(len(p)), n) if sum(p[i] for i in s) >= top - 1e-12]
            if ok: return max(ok, key=lambda s: sum(p[i] for i in s))
    def ours(p, top):                                              # the rule of the code on the page
        o = np.argsort(-p); before = np.cumsum(p[o]) - p[o]; return o[before < top]
    r = np.random.default_rng(2)
    for _ in range(300): p = r.dirichlet(np.ones(7) * .5); assert set(keep(p, .9)) == set(ours(p, .9).tolist())
    p = probs(Z, .6); V = keep(p, .95); assert V == (0, 1, 2)
    close(p[0], .78266, 6e-6); close(p[1], .14782, 6e-6); close(p[0] + p[1], .93048, 6e-6); close(p[2], .06424, 6e-6); close(p[:3].sum(), .995)
    for a, b in zip(p[:3] / p[:3].sum(), (.787, .149, .065)): close(a, b, 6e-4)
    assert [len(keep(probs(Z, T), .95)) for T in (.2, .3, .6, 1, 1.5, 3)] == [1, 1, 3, 3, 4, 4]


@eq('pass-at-1', 'Pass@1', r'''\text{pass@1} = \frac{1}{k} \sum_{i=1}^{k} p_i''', 'paper', 'DeepSeek-R1 v1, Section 3, page 12 (no number); after Chen et al. 2021', R1,
    'One lucky sample proves little; the mean of k samples is a steadier score.', 'pass1-and-majority-voting-by-code', main=True)
def _():
    for part, want, votes in ((LOG.split('-- distilled model')[1].split('-- base model')[0], .5, {'2220': 4}), (LOG.split('-- base model')[1], .875, {'2220': 7, '210': 1})):
        rows = re.findall(r'^  sample \d:.*answer (\S+)\s+correct (True|False)', part, flags=re.M); assert len(rows) == 8
        close(sum(c == 'True' for _, c in rows) / 8, want, 1e-12)
        got = [a.strip("'") for a, _ in rows if a != 'None']; assert {a: got.count(a) for a in got} == votes
    assert next(n for n in range(30, 9999, 30) if set(str(n)) <= {'0', '2'}) == 2220


@eq('standard-error', 'How far a score of k samples can be off', r'''\text{SE} = \sqrt{\frac{q\,(1 - q)}{k}}''', 'standard', 'Standard error of a proportion', 'https://en.wikipedia.org/wiki/Standard_error',
    'Without it, 4 of 8 against 7 of 8 looks like a proof that one model is better.', 'how-sure-is-a-score-from-eight-samples')
def _():
    for q in (.1, .5, .875):                                       # exact: every count of right samples, with its probability
        for k in (1, 8, 64):
            w = [math.comb(k, j) * q ** j * (1 - q) ** (k - j) for j in range(k + 1)]; m = sum(a * j / k for j, a in enumerate(w))
            close(m, q, 1e-12); close(math.sqrt(sum(a * (j / k - m) ** 2 for j, a in enumerate(w))), math.sqrt(q * (1 - q) / k), 1e-12)
    close(math.sqrt(.25 / 8), .18, 5e-3); close(math.sqrt(.875 * .125 / 8), .12, 5e-3)


@eq('elo', 'The Elo model: a gap in rating as a chance to win', [], 'standard', 'Elo rating system; Codeforces publishes the same form', 'https://codeforces.com/blog/entry/20762',
    'It turns a rating of 2,029 into something you can feel: how often one player beats another.', 'summary-of-evaluation-results')
def _():
    P = lambda a, b: 1 / (1 + 10 ** (-(a - b) / 400))
    close(P(2029, 1134), .994); close(P(2029, 2061), .454); close(P(1400, 1000), 10 / 11, 1e-12); close(P(1, 1), .5, 1e-12)
    for a, b in np.random.default_rng(3).uniform(500, 3000, (200, 2)): close(P(a, b), 1 / (1 + math.exp(-(a - b) * math.log(10) / 400)), 1e-12)


@eq('parameter-count', 'Why the two parameter counts differ', [], 'count', 'Our count from the shapes our script prints', R1,
    'It shows that the student has the same design as its base model: only the weights moved.', 'running-a-distilled-model')
def _():
    a, b = (int(v.replace(',', '')) for v in re.findall(r'params ([\d,]+)', LOG)[:2]); assert a - b == 151936 * 1536 == 233373696; close((a + b) * 4 / 1e9, 13.3, .05)


@eq('paper-numbers', 'The gaps we read from the tables of the paper', [], 'count', 'DeepSeek-R1 v1, Tables 4 to 6 and Figure 1', R1,
    'The text argues with these gaps, so each one must match the tables.', 'figure-1')
def _():
    r1, o1, s32, mini, v3 = np.array([[79.8, 96.3, 71.5, 97.3, 90.8, 49.2], [79.2, 96.6, 75.7, 96.4, 91.8, 48.9], [72.6, 90.6, 62.1, 94.3, 87.4, 36.8],
                                       [63.6, 93.4, 60.0, 90.0, 85.2, 41.6], [39.2, 58.7, 59.1, 90.2, 88.5, 42.0]])
    raw = (CODE / 'papers/deepseek-r1/paper_v1.txt').read_text().split('Accuracy / Percentile (%)')[1].split('DeepSeek-R1')[0].split()
    assert [float(x) for x in raw] == np.concatenate([r1, o1, s32, mini, v3]).tolist()
    d = r1 - o1; close(d[0], .6, 1e-9); close(d[3], .9, 1e-9); close(d[2], -4.2, 1e-9); close(d[4], -1, 1e-9); assert (s32 > mini).sum() == 4 and np.abs(d).max() < 4.3
    close(.156 * 30, 4.7, .05); close(804745 * 5355.3 / 1e9, 4.3, .05); assert round(.71 * 30) == 21 and 19 < 671 / 32 < 22
