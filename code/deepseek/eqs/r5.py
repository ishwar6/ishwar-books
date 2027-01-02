"""Tests for the equations of code/papers/deepseek-r1/part5.md: the cold start, the language reward, rejection sampling, the data mix, the last RL stage."""
import itertools, json, math, pathlib, random, re
import numpy as np
from bench import eq, close

V2 = 'https://arxiv.org/abs/2501.12948v2'; V1 = 'https://arxiv.org/abs/2501.12948v1'; DSM = 'https://arxiv.org/abs/2402.03300'
NEU = 'https://mcnp.lanl.gov/pdf_files/InBook_Computing_1961_Neumann_JohnVonNeumannCollectedWorks_VariousTechniquesUsedinConnectionwithRandomDigits.pdf'
RES = pathlib.Path(__file__).resolve().parents[2] / 'papers/deepseek-r1/results'
load = lambda f: json.load(open(RES / f))


def adv(r, ddof, eps=0.0):
    r = np.asarray(r, float); return (r - r.mean()) / (r.std(ddof=ddof) + eps)


@eq('r5-lone', 'A lone right answer in a group',
    tex=r'A_{\text{right}} = \frac{1 - 1/G}{\sqrt{G-1}/G} = \sqrt{G-1}, \qquad A_{\text{wrong}} = \frac{0 - 1/G}{\sqrt{G-1}/G} = -\frac{1}{\sqrt{G-1}} .',
    kind='derived', source='Our case of the GRPO advantage, DeepSeek-R1 long version, Eq. 3', url=V2,
    matters='Early in RL one lucky answer gets the whole push up, with its odd habits.', at='why-rl-from-a-raw-base-model-starts-badly', main=True)
def _():
    for G in range(2, 65):
        A = adv([1] + [0] * (G - 1), 0); close(A[0], math.sqrt(G - 1), 1e-12); close(A[-1], -1 / math.sqrt(G - 1), 1e-12); close(A.sum(), 0, 1e-10)
    A = adv([1, 0, 0, 0], 0); close(A[0], 1.732); close(A[1], -0.577)
    A = adv([1] + [0] * 15, 0); close(A[0], 3.873); close(A[1], -0.258)


@eq('r5-useful', 'How often a group teaches', tex=[], kind='derived', source='Our count, derived in Part 3 of this series', url='',
    matters='A few good examples before RL give five times more useful groups.', at='why-rl-from-a-raw-base-model-starts-badly')
def _():
    f = lambda p, G=16: 1 - p ** G - (1 - p) ** G
    brute = lambda p, G: sum(math.prod(p if v else 1 - p for v in o) for o in itertools.product([0, 1], repeat=G) if 0 < sum(o) < G)
    close(f(0.1, 6), brute(0.1, 6), 1e-12); close(f(0.01), 0.149); close(f(0.1), 0.815); close(f(0.1) / f(0.01), 5.5, 0.05)


@eq('r5-language', 'The language consistency reward',
    tex=r'R_{\text{language}} = \frac{\text{Num}(\text{Words}_{\text{target}})}{\text{Num}(\text{Words})}', kind='paper',
    source='DeepSeek-R1 long version, Eq. 7', url=V2, matters='Without it the thinking drifts into a mix of languages that few can read.',
    at='the-language-consistency-reward', main=True)
def _():
    def share(text, target):
        words = re.findall(r'[A-Za-z]+|[\u4e00-\u9fff]', text)
        return sum((w[0] < '\u4e00') == (target == 'en') for w in words) / len(words), len(words)
    v, n = share('First 15% of 80 is: \u7136\u540e\u662f\u6240\u4ee5 Let me check', 'en')
    assert n == 11; words = 'First of is \u7136 \u540e \u662f \u6240 \u4ee5 Let me check'.split()
    close(share(' '.join(words), 'en')[0], 6 / 11, 1e-12); close(6 / 11, 0.545); close(12 / 14, 0.857)
    P = load('r1_part5_plots.json'); last = lambda k: np.mean([q[1] for q in P[k][-10:]])
    for k, yes, no in (('language consistency', 0.987, 0.895), ('LiveCodeBench pass@1', 0.479, 0.487), ('AIME accuracy', 0.594, 0.606)):
        close(last(k + ' with'), yes); close(last(k + ' without'), no)


@eq('r5-sum', 'The reward of stage 2', tex=r'r_i = r_i^{\text{acc}} + R_{\text{language}}(o_i)', kind='paper',
    source='DeepSeek-R1 v1, §2.3.2, in words ("directly summing them")', url=V1,
    matters='Two right answers now differ, so GRPO can prefer the readable one.', at='summing-the-two-rewards')
def _():
    r = [1 + 1, 1 + 6 / 11, 0 + 1, 0 + 0.375]; A = adv(r, 1, 1e-4)
    for got, want in zip(A, (1.097, 0.449, -0.328, -1.219)): close(got, want, 6e-4)
    close(np.mean(r), 1.230); close(np.std(r, ddof=1), 0.702)
    for got, want in zip(adv([1, 1, 0, 0], 1, 1e-4), (0.866, 0.866, -0.866, -0.866)): close(got, want)
    assert min(1 + l for l in (0, 1)) == max(0 + l for l in (0, 1)) == 1      # the tie


@eq('r5-mixed', 'One mixed answer in a clean group',
    tex=r'A_{\text{mixed}} = \frac{-d\,(G-1)/G}{d/\sqrt{G}} = -\frac{G-1}{\sqrt{G}}, \qquad A_{\text{clean}} = \frac{d/G}{d/\sqrt{G}} = \frac{1}{\sqrt{G}} .',
    kind='derived', source='Our case of the GRPO advantage, with a standard deviation over G - 1', url='',
    matters='If all answers are right, the size of one slip nearly cancels, so even a small language reward pushes hard.', at='one-mixed-answer-in-a-clean-group', main=True)
def _():
    for G in (2, 4, 16, 64):
        for d in (0.01, 0.3, 0.9):
            r = [2 - d] + [2] * (G - 1); A = adv(r, 1)
            close(np.std(r, ddof=1), d / math.sqrt(G), 1e-12); close(A[0], -(G - 1) / math.sqrt(G), 1e-9); close(A[1], 1 / math.sqrt(G), 1e-9)
    A = adv([2, 2, 2, 1.545], 1); close(A[3], -1.5, 1e-9); close(A[0], 0.5, 1e-9)
    A = adv([1.99] + [2] * 15, 1, 1e-4); close(A[0], -3.61, 0.005); close(adv([1.5] + [2] * 15, 1)[0], -3.75, 1e-9)


@eq('r5-clip', 'What a clip ratio of 10 allows',
    tex=r'1 - \varepsilon \le \rho \le 1 + \varepsilon: \qquad \varepsilon = 0.2 \Rightarrow [0.8,\ 1.2], \qquad \varepsilon = 10 \Rightarrow [-9,\ 11] .',
    kind='paper', source='The clip of DeepSeek-R1 long version, Eq. 1, with the settings of §3.2.1', url=V2,
    matters='With 10 the lower limit never acts and the upper one almost never.', at='summing-the-two-rewards')
def _():
    clip = lambda r, e: min(max(r, 1 - e), 1 + e)
    close(clip(0.13 / 0.10, 0.2), 1.2, 1e-12); close(clip(0.13 / 0.10, 10), 1.3, 1e-12); close(clip(1e9, 10), 11, 0); close(clip(-1e9, 10), -9, 0)
    paid = lambda r, A, e: min(r * A, clip(r, e) * A)
    close(paid(1.3, 1, 0.2), 1.2, 1e-12); close(paid(1.3, 1, 10), 1.3, 1e-12); close(paid(0.5, -1, 0.2), -0.8, 1e-12)
    assert all(paid(r, -1, 10) == -r for r in np.linspace(0, 50, 501))      # a bad answer is never clipped
    rng = np.random.default_rng(0); new, old = rng.uniform(1e-6, 1, (2, 10000))
    assert all(clip(q, 10) == q for q in new / old if q <= 11)


def kept(pi, c):
    p = sum(q * k for q, k in zip(pi, c)); return [q * k / p for q, k in zip(pi, c)], p


@eq('r5-kept', 'What rejection sampling keeps',
    tex=r"P(o \mid q, \text{kept}) = \frac{\pi(o \mid q)\, c(o)}{p}, \qquad p = \sum_{o'} \pi(o' \mid q)\, c(o') .", kind='standard',
    source='The rejection method of von Neumann (1951), with a yes-or-no check', url=NEU,
    matters="The data keeps the model's own mix of right answers and adds nothing new.", at='what-the-kept-answers-look-like-in-one-equation', main=True)
def _():
    pi, c = [0.2, 0.1, 0.4, 0.3], [1, 1, 0, 0]; q, p = kept(pi, c)
    close(p, 0.3, 1e-12); close(q[0], 0.667); close(q[1], 0.333); assert q[2] == q[3] == 0; close(q[0] / q[1], 2, 1e-9)
    rng = random.Random(0); got = [o for o in rng.choices(range(4), pi, k=200000) if c[o]]
    close(got.count(0) / len(got), q[0], 0.006)


@eq('r5-tries', 'The cost of one kept answer',
    tex=r'\mathbb{E}[\text{tries for one kept answer}] = \frac{1}{p}, \qquad P(\text{at least one kept of } n) = 1 - (1 - p)^n .', kind='standard',
    source='The geometric distribution', url='https://en.wikipedia.org/wiki/Geometric_distribution',
    matters='Questions with a low pass rate are more often missing from the kept data.', at='what-the-kept-answers-look-like-in-one-equation')
def _():
    p = 0.3; close(sum(n * (1 - p) ** (n - 1) * p for n in range(1, 400)), 1 / p, 1e-9); close(1 / p, 3.3, 0.04)
    brute = sum(math.prod(p if v else 1 - p for v in o) for o in itertools.product([0, 1], repeat=8) if any(o))
    close(brute, 1 - (1 - p) ** 8, 1e-12); close(brute, 0.942); close(1 - 0.99 ** 8, 0.077)
    R = load('r1_part5_reject.json'); n = [v for _, v in R['funnel']]; assert n == [80, 42, 41, 41, 40, 39]
    assert sum(v > 0 for v in R['per_problem'].values()) == 6 and sum(R['per_problem'].values()) == 41


@eq('r5-judge', 'Wrong answers that an imperfect judge lets in',
    tex=r'P(\text{wrong} \mid \text{kept}) = \frac{(1-p)\,f}{p\,t + (1-p)\,f} .', kind='standard', source="Bayes' rule",
    url='https://en.wikipedia.org/wiki/Bayes%27_theorem', matters='A good judge still fills the data of hard questions with errors.',
    at='what-rejection-sampling-means')
def _():
    f = lambda p, t, e: (1 - p) * e / (p * t + (1 - p) * e)
    close(f(0.3, 0.95, 0.05), 0.109); close(100 * f(0.3, 0.95, 0.05), 10.9, 0.05); close(0.7 * 0.05, 0.035, 1e-12); close(0.3 * 0.95, 0.285, 1e-12); close(f(0.05, 0.95, 0.05), 0.5, 1e-12)
    rng = np.random.default_rng(1); right = rng.random(400000) < 0.3; keep = rng.random(400000) < np.where(right, 0.95, 0.05)
    close((~right[keep]).mean(), f(0.3, 0.95, 0.05), 0.004)


N = dict(math=(395285, 6094.2), code=(211129, 7435.7), general=(177812, 1419.8)); TOTAL, MEAN = 804745, 5355.3


@eq('r5-count', 'The 800k, counted', tex=r'395{,}285 + 211{,}129 + 10{,}124 + 10{,}395 + 177{,}812 = 804{,}745 .', kind='count',
    source='DeepSeek-R1 long version, Table 5', url=V2, matters='It shows that "about 800k" is 804,745 and that the parts fit.', at='the-data-mix-600k--200k--800k')
def _():
    four = 395285 + 211129 + 10124 + 10395; assert four == 626933 and four + 177812 == TOTAL


@eq('r5-tokens', 'The share of the tokens',
    tex=r'\text{share}_d = \frac{n_d\, \bar{L}_d}{N\, \bar{L}} , \qquad \text{share}_{\text{general}} = \frac{177{,}812 \times 1{,}419.8}{804{,}745 \times 5{,}355.3} = 0.059 .',
    kind='count', source='Our count from DeepSeek-R1 long version, Table 5', url=V2,
    matters='A fifth of the samples is only a twentieth of what the model reads.', at='the-data-mix-600k--200k--800k')
def _():
    share = lambda d: N[d][0] * N[d][1] / (TOTAL * MEAN)
    close(share('general'), 0.059); close(N['general'][0] / TOTAL, 0.221); close(TOTAL * MEAN / 1e9, 4.31, 0.005)
    rest = 1 - sum(share(d) for d in N); assert 0 < rest < 0.03       # STEM and logic fill what is left


@eq('r5-pair', 'From a score gap to a chance', tex=[], kind='standard', source='The Bradley-Terry model; the loss is Eq. 1 of Llama 2', url='https://arxiv.org/abs/2307.09288',
    matters='A single score learns from pairs of answers, with no absolute scale.', at='what-a-preference-reward-model-is')
def _():
    s = lambda z: 1 / (1 + math.exp(-z)); w = lambda a, b: math.exp(a) / (math.exp(a) + math.exp(b))
    close(w(2, 1), s(1), 1e-12); close(w(7, 6), w(2, 1), 1e-12); close(s(1), 0.73, 0.005); close(s(1), 0.731); close(s(-1), 0.27, 0.005)
    for gap, loss in ((1, 0.313), (0, 0.693), (-1, 1.313)): close(-math.log(s(gap)), loss)


@eq('r5-order', 'Four judgements in a random order',
    tex=r'\hat{\Delta} = \Delta + \frac{b}{4}\sum_{j=1}^{4} s_j, \qquad \mathbb{E}[\hat{\Delta}] = \Delta, \qquad \operatorname{sd}[\hat{\Delta}] = \frac{b}{\sqrt{4}} = \frac{b}{2} .',
    kind='derived', source='Our model of the shuffling in DeepSeek-R1 long version, §3.1', url=V2,
    matters='A random order removes the bias on average and halves the error of one pair.', at='what-a-preference-reward-model-is')
def _():
    D, b = 0.7, 1.6; v = [D + b / 4 * sum(s) for s in itertools.product([1, -1], repeat=4)]
    close(np.mean(v), D, 1e-12); close(np.std(v), b / 2, 1e-12); close(np.mean(np.isclose(v, D)), 0.375, 1e-12); assert len(v) == 16


@eq('r5-last', 'The reward of the last RL stage', tex=r'''\begin{aligned}
\text{Reward} &= \text{Reward}_{\text{reasoning}} + \text{Reward}_{\text{general}} + \text{Reward}_{\text{language}} \\
\text{Reward}_{\text{reasoning}} &= \text{Reward}_{\text{rule}} \\
\text{Reward}_{\text{general}} &= \text{Reward}_{\text{reward\_model}} + \text{Reward}_{\text{format}}
\end{aligned}''', kind='paper', source='DeepSeek-R1 long version, Eqs. 8, 9 and 10', url=V2,
    matters='One sum lets a program grade maths and a model grade letters in the same run.', at='what-a-preference-reward-model-is', main=True)
def _():
    reward = lambda rule=0, model=0, form=0, lang=0: rule + (model + form) + lang
    close(reward(rule=1 + 1, lang=0.9), 2.9, 1e-12); close(reward(model=1.2, form=1, lang=1), 3.2, 1e-12)
    assert 1.2 + 0 < 0.5 + 1 and 2 * 1.2 + 0 > 2 * 0.5 + 1      # the scale of one part decides who wins
    # prompts are never compared: a constant or a scale for one kind of prompt leaves its advantages as they are
    r = np.random.default_rng(2).normal(size=16); assert np.allclose(adv(r, 1), adv(5 * r + 3, 1), atol=1e-12)


@eq('r5-hack', 'The reward rises while the coding score falls', tex=[], kind='count', source='DeepSeek-R1 long version, Figure 6 and §3.2.2, read from the PDF', url=V2,
    matters='It is why the reward models act for only 400 steps.', at='what-a-preference-reward-model-is')
def _():
    P = load('r1_part5_plots.json'); R = [v[1] for v in P['fig6 reward']]; C = {round(s): v for s, v in P['fig6 perf']}
    close(np.mean(R[:10]), 3.53, 0.005); close(np.mean(R[-10:]), 4.35, 0.005); close(C[50], 0.335); close(C[700], 0.289)
    assert max(C, key=C.get) == 350; close(C[350], 0.346); close(1 - C[700] / C[350], 1 / 6, 0.01); close(np.mean(R[-10:]) / np.mean(R[:10]), 1.23, 0.01)
    close(400 / 1700, 0.235)
