"""Tests of the equations in code/papers/deepseek-r1/partb.md (the two Background pages)."""
import itertools, json, math, pathlib
import numpy as np
from bench import eq, close, CODE

RES = CODE / 'papers/deepseek-r1/results'
GPT1 = 'https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf'
IGPT, CHR, PPO = 'https://arxiv.org/abs/2203.02155', 'https://arxiv.org/abs/1706.03741', 'https://arxiv.org/abs/1707.06347'
SC, DSM, W92 = 'https://arxiv.org/abs/2203.11171', 'https://arxiv.org/abs/2402.03300', 'https://doi.org/10.1007/BF00992696'
SB, ZERO = 'http://incompleteideas.net/book/the-book-2nd.html', 'https://arxiv.org/abs/1910.02054'

TH = np.array([.5, 0, -.5, 0]); RW = np.array([0., 0, 1, 0])       # the four-answer game of the page
sig = lambda z: 1 / (1 + np.exp(-z))


def soft(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def num_grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        d = np.zeros_like(x); d.flat[i] = h
        g.flat[i] = (f(x + d) - f(x - d)) / (2 * h)
    return g


class Tiny:
    """A real autoregressive policy over 3 tokens and 3 steps: its logits depend on the whole prefix, through two weight tables."""
    V, T = 3, 3

    def __init__(self, seed):
        r = np.random.default_rng(seed); self.w = r.normal(size=(1 + self.T * self.V, self.V)); self.reward = {y: r.normal() for y in self.all()}

    def all(self):
        return list(itertools.product(range(self.V), repeat=self.T))

    def feats(self, y, t):
        f = np.zeros(1 + self.T * self.V); f[0] = 1
        for i in range(t): f[1 + i * self.V + y[i]] = 1
        return f

    def step(self, w, y, t):                                       # p(next token | the t tokens before it)
        return soft(self.feats(y, t) @ w)

    def p(self, w, y):
        return math.prod(self.step(w, y, t)[y[t]] for t in range(self.T))

    def dlog(self, w, y):                                          # the slope of log p(y): one term for each token
        return sum(np.outer(self.feats(y, t), np.eye(self.V)[y[t]] - self.step(w, y, t)) for t in range(self.T))

    def J(self, w):
        return sum(self.p(w, y) * self.reward[y] for y in self.all())


@eq('next-token-loss', 'The next-token cross-entropy', r'''\mathcal{L} = -\frac{1}{T-1}\sum_{t=1}^{T-1} \log p_\theta(x_{t+1} \mid x_1, \dots, x_t)''',
    'paper', 'Radford et al. 2018 (GPT-1), Eq. 1, with a minus sign and a mean', GPT1,
    'It lets plain text be its own answer key, so no person has to label it.', 'how-a-language-model-learns', main=True)
def _():
    p = [.5, .25, .9]; cost = [-math.log(v) for v in p]
    for a, b in zip(cost, (.693, 1.386, .105)): close(a, b)
    close(sum(cost) / 3, .728)
    r = np.random.default_rng(0); z = r.normal(size=(7, 11)) * 3; x = r.integers(0, 11, 8)
    import torch, torch.nn.functional as F
    ours = -np.mean([math.log(soft(z[t])[x[t + 1]]) for t in range(7)])
    close(ours, F.cross_entropy(torch.tensor(z), torch.tensor(x[1:])).item(), 1e-9)
    log = (RES / 'r1_partb_loss_stdout.txt').read_text()           # the printed table of our run gives the printed mean
    col = [float(l.split()[-1]) for l in log.split('-log p\n')[1].split('  mean loss')[0].strip().split('\n')]
    assert len(col) == 14
    close(sum(col) / 14, 1.7773, 1e-3)


@eq('chain-rule-of-text', 'The probability of a text, token by token', r'''p_\theta(x_2, \dots, x_T \mid x_1) = \prod_{t=1}^{T-1} p_\theta(x_{t+1} \mid x_1, \dots, x_t)''',
    'standard', 'Chain rule of probability', 'https://en.wikipedia.org/wiki/Chain_rule_(probability)',
    'It is why a model that only guesses the next token still gives a probability to whole texts.', 'where-the-logarithm-comes-from')
def _():
    r = np.random.default_rng(1); joint = r.random((4, 4, 4, 4)); joint /= joint.sum()   # any joint distribution of 4 tokens
    for x in itertools.product(range(4), repeat=4):
        cond = joint[x[0]] / joint[x[0]].sum()                     # p(x2, x3, x4 | x1)
        prod = math.prod(joint[x[:t + 1]].sum() / joint[x[:t]].sum() for t in range(1, 4))
        close(cond[x[1:]], prod, 1e-12)
    close(.5 * .25 * .9, .1125, 1e-12); close(math.log(.1125), -2.185); close(-math.log(.1125) / 3, .728)
    assert abs(math.log10(.5 ** 1000) + 301) < .05 and np.float32(.5) ** np.float32(1000) == 0
    close(1000 * math.log(.5), -693, .5)


@eq('perplexity', 'Perplexity', r'''\text{perplexity} = e^{\mathcal{L}}''', 'standard', 'Standard definition (natural-log loss)',
    'https://en.wikipedia.org/wiki/Perplexity', 'It turns a loss, which has no feel, into a number of equally likely choices.', 'the-loss-in-code')
def _():
    for n in (2, 6, 151936): close(math.exp(-sum(1 / n * math.log(1 / n) for _ in range(n))), n, n * 1e-9)
    close(1 / 5.91, .169); close(math.exp(-9.317), .00009, 1e-6); close(math.exp(1.7773), 5.91, 5e-3); close(math.log(151936), 11.93, 5e-3)


@eq('sft-loss', 'The fine-tuning loss, on the response only', r'''\mathcal{L}_{\text{SFT}} = -\frac{\sum_{t=1}^{T-1} m_{t+1} \log p_\theta(x_{t+1} \mid x_1, \dots, x_t)}{\sum_{t=1}^{T-1} m_{t+1}}''',
    'derived', 'Our formula for the usual masked loss (PyTorch ignore_index)', 'https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html',
    'The mask is a choice. Without it, a long prompt takes most of the training signal away from the answer.', 'supervised-fine-tuning-from-base-model-to-chat-model')
def _():
    import torch, torch.nn.functional as F
    r = np.random.default_rng(2)
    for _ in range(20):
        z = r.normal(size=(9, 6)); x = r.integers(0, 6, 10); m = np.array([0] * 4 + [1] * 6)
        lp = np.array([math.log(soft(z[t])[x[t + 1]]) for t in range(9)])
        lab = np.where(m == 1, x, -100)
        close(-(m[1:] * lp).sum() / m[1:].sum(), F.cross_entropy(torch.tensor(z), torch.tensor(lab[1:])).item(), 1e-9)
    close((-math.log(.25) - math.log(.9)) / 2, .746)


@eq('majority-vote', 'The majority vote (self-consistency)', r'''\hat{a} = \arg\max_{a} \sum_{i=1}^{k} \mathbb{1}[a_i = a]''',
    'paper', 'Wang et al. 2022, Section 2 (their m is our k)', SC,
    'It turns many unreliable samples into one steadier answer, with no training.', 'chain-of-thought-let-the-model-write-its-steps', main=True)
def _():
    a = [18, 18, 16, 18, 20]; n = {v: sum(x == v for x in a) for v in a}
    assert n == {18: 3, 16: 1, 20: 1} and max(n, key=n.get) == 18
    s = [None, None, '320', None, None, '460', '230', None, None, '240', None, None, '230', '150', '230', None]
    got = [x for x in s if x]; assert len(got) == 7 and max(set(got), key=got.count) == '230' and got.count('230') == 3
    assert sorted(got.count(v) for v in set(got)) == [1, 1, 1, 1, 3]
    p, k3 = (.4, .41, .19), 0                                       # a wrong favourite: 3 samples still beat 1 (first seen wins a tie)
    for s in itertools.product(range(3), repeat=3): k3 += math.prod(p[i] for i in s) * (max(s, key=s.count) == 0)
    close(k3, .414); assert k3 > .4


@eq('sum-over-paths', 'An answer collects all the paths that lead to it', r'''P(a \mid x) = \sum_{z} P(z, a \mid x)''',
    'paper', 'Wang et al. 2022, Section 2, in words ("marginalization")', SC,
    'It says why the vote counts answers and not whole solutions.', 'chain-of-thought-let-the-model-write-its-steps')
def _():
    paths = [(.4, 16), (.2, 18), (.2, 18), (.2, 18)]
    tot = {a: sum(p for p, b in paths if b == a) for a in (16, 18)}
    close(tot[18], .6, 1e-12); assert max(paths)[1] == 16 and max(tot, key=tot.get) == 18
    r = np.random.default_rng(3); got = np.array([a for _, a in paths])[r.choice(4, 200000, p=[p for p, _ in paths])]
    close((got == 18).mean(), .6, 5e-3)                            # the share of votes estimates the sum


@eq('expected-reward', 'The goal: the expected reward', r'''J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[\, r(x, y) \,\big]''',
    'paper', 'Williams 1992, Section 3 (written E{r | W})', W92,
    'Everything in RL follows from this choice: raise the mean score, not the score of one lucky answer.', 'reinforcement-learning-in-the-words-of-a-language-model')
def _():
    m = Tiny(4); ys = m.all(); p = np.array([m.p(m.w, y) for y in ys]); rw = np.array([m.reward[y] for y in ys])
    close(p.sum(), 1, 1e-12)
    x = np.random.default_rng(4).choice(len(ys), 400000, p=p)
    close(rw[x].mean(), m.J(m.w), 6e-3); close(soft(TH) @ RW, .1425, 5e-5); close(np.mean([1] * 3 + [0] * 7), .3, 1e-12)


REINFORCE = r'''\nabla_\theta J = \mathbb{E}\big[\, (r(x, y) - b)\, \nabla_\theta \log \pi_\theta(y \mid x) \,\big],
\qquad
\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})'''


@eq('reinforce', 'REINFORCE with a baseline', REINFORCE, 'paper', 'Williams 1992, Eq. 11 and Theorem 2; Sutton and Barto, Eq. 13.11', W92,
    'The reward can come from any program, because nobody has to take its slope.', 'reinforcement-learning-in-the-words-of-a-language-model', main=True)
def _():
    for seed in range(4):                                          # all 27 answers of a small autoregressive policy, no sampling
        m = Tiny(seed); want = num_grad(m.J, m.w)
        for b in (0., 5., -2.3):
            got = sum(m.p(m.w, y) * (m.reward[y] - b) * m.dlog(m.w, y) for y in m.all())
            assert np.abs(got - want).max() < 1e-7


@eq('move-1', 'Move 1: the slope passes the reward by', r'''\nabla_\theta J = \sum_y r(x, y)\, \nabla_\theta \pi_\theta(y \mid x)''',
    'standard', 'Sutton and Barto, Section 13.2 (policy gradient theorem), for one reward at the end', SB,
    'It separates the reward, which has no slope, from the probability, which has one.', 'where-the-formula-comes-from')
def _():
    m = Tiny(5)
    got = sum(m.reward[y] * num_grad(lambda w: m.p(w, y), m.w) for y in m.all())
    assert np.abs(got - num_grad(m.J, m.w)).max() < 1e-7


@eq('move-2', 'Move 2: the log-derivative step', r'''\nabla_\theta J = \sum_y \pi_\theta(y \mid x)\, r(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x) = \mathbb{E}\big[\, r(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x) \,\big]''',
    'standard', 'Sutton and Barto, Section 13.3', SB,
    'Without it the sum runs over every possible answer and cannot be sampled.', 'where-the-formula-comes-from')
def _():
    m = Tiny(6)
    for y in m.all():                                              # slope of p = p times slope of log p, for every answer
        assert np.abs(num_grad(lambda w: m.p(w, y), m.w) - m.p(m.w, y) * num_grad(lambda w: math.log(m.p(w, y)), m.w)).max() < 1e-7
    got = sum(m.p(m.w, y) * m.reward[y] * m.dlog(m.w, y) for y in m.all())
    assert np.abs(got - num_grad(m.J, m.w)).max() < 1e-7


@eq('move-3', 'Move 3: a baseline adds zero on average', r'''\sum_y \pi_\theta(y \mid x)\, b\, \nabla_\theta \log \pi_\theta(y \mid x) = b \sum_y \nabla_\theta \pi_\theta(y \mid x) = b\, \nabla_\theta \sum_y \pi_\theta(y \mid x) = b\, \nabla_\theta 1 = 0''',
    'standard', 'Sutton and Barto, Section 13.4, after Eq. 13.10', SB,
    'It is the licence to subtract a baseline that does not depend on the answer: the noise changes, the average does not.', 'where-the-formula-comes-from')
def _():
    m = Tiny(7); b = 3.7
    assert np.abs(sum(m.p(m.w, y) * b * m.dlog(m.w, y) for y in m.all())).max() < 1e-12
    bad = sum(m.p(m.w, y) * m.reward[y] * m.dlog(m.w, y) for y in m.all())
    assert np.abs(bad).max() > 1e-3                                # a "baseline" that depends on the answer does not vanish


@eq('softmax-slope', 'The slope of a softmax log-probability', r'''\frac{\partial \log \pi(a)}{\partial \theta_j} = \mathbb{1}[a = j] - \pi(j)''',
    'standard', 'Sutton and Barto, Eq. 13.9 with one feature for each action', SB,
    'It is the update in full: up for the chosen answer, down for all the others.', 'why-a-baseline-helps')
def _():
    import sympy as sp
    t = sp.symbols('t0:4'); Z = sum(sp.exp(v) for v in t)
    for a in range(4):
        for j in range(4): assert sp.simplify(sp.diff(sp.log(sp.exp(t[a]) / Z), t[j]) - (int(a == j) - sp.exp(t[j]) / Z)) == 0
    pi = soft(TH)
    for x, y in zip(pi, (.3875, .235, .1425, .235)): close(x, y, 6e-5)
    for x, y in zip(np.eye(4)[2] - pi, (-.3875, -.235, .8575, -.235)): close(x, y, 6e-5)


@eq('exact-gradient', 'The exact gradient of the four-answer game', r'''\frac{\partial J}{\partial \theta_j} = \pi(j)\, \big(r(j) - J\big)''',
    'derived', 'Move 2 with the softmax slope', SB, 'It shows that an answer rises only if its reward is above the mean.', 'why-a-baseline-helps')
def _():
    pi = soft(TH); J = pi @ RW; g = pi * (RW - J)
    assert np.abs(g - num_grad(lambda t: soft(t) @ RW, TH)).max() < 1e-8
    close(g[2], .1222, 5e-5); close(.1425 * .8575, .1222, 5e-5)
    close(5 + J, 5.1425, 5e-5); close(5 - (5 + J), -.1425, 5e-5); close(6 - (5 + J), .8575, 5e-5)


def variance(shift, b):
    pi = soft(TH); each = (RW + shift - b)[:, None] * (np.eye(4) - pi)
    return pi @ ((each - pi @ each) ** 2).sum(1)                   # from the definition: mean squared distance from the mean


@eq('reinforce-variance', 'The noise of one REINFORCE estimate', r'''\text{Var} = \sum_a \pi(a)\, (r(a) - b)^2\, \lVert \nabla \log \pi(a) \rVert^2 - \lVert \nabla J \rVert^2''',
    'derived', 'Mean of the square minus the square of the mean', SB,
    'Noise decides whether training works: with the shift and no baseline, 112 of 200 runs failed.', 'why-a-baseline-helps')
def _():
    pi = soft(TH); n2 = ((np.eye(4) - pi) ** 2).sum(1); g2 = ((pi * (RW - pi @ RW)) ** 2).sum()
    f = lambda shift, b: pi @ ((RW + shift - b) ** 2 * n2) - g2
    J = pi @ RW
    for s, b in ((0, 0), (0, J), (5, 0), (5, 5 + J), (2, .3)): close(f(s, b), variance(s, b), 1e-10)
    close(variance(5, 0), 19.52, 5e-3); close(variance(5, 5 + J), .0959, 6e-5)
    grid = np.linspace(-1, 2, 300001); v = pi @ ((RW[:, None] - grid) ** 2 * n2[:, None]) - g2
    close(grid[v.argmin()], .1974, 1e-4); close(v.min(), .0937, 6e-5)
    for s, b, got in ((0, 0, .1221), (0, J, .0961), (5, 0, 19.526), (5, 5 + J, .0961)):   # sampled values of the run
        assert abs(variance(s, b) / got - 1) < .01
    c = json.loads((RES / 'r1_partb_cloud.json').read_text())
    assert (c['plain']['wrong'], c['shift']['wrong'], c['base']['wrong']) == (0, 50, 0)


@eq('bradley-terry', 'The chance that one answer beats another', r'''P(y_w \succ y_l) = \frac{e^{r_w}}{e^{r_w} + e^{r_l}} = \frac{1}{1 + e^{-(r_w - r_l)}} = \sigma(r_w - r_l)''',
    'paper', 'Christiano et al. 2017, Eq. 1 (Bradley and Terry, 1952)', CHR,
    'It lets a model learn a score from choices, when nobody can give a score directly.', 'from-a-ranking-to-a-loss', main=True)
def _():
    r = np.random.default_rng(8)
    for a, b in r.normal(size=(500, 2)) * 3:
        close(math.exp(a) / (math.exp(a) + math.exp(b)), sig(a - b), 1e-12); close(sig(a - b) + sig(b - a), 1, 1e-12)
        close(sig(a + 10 - b - 10), sig(a - b), 1e-12)
    for d, p in ((.8, .690), (-.8, .310), (3, .953), (0, .5)): close(sig(d), p)


@eq('preference-loss', 'The loss of the reward model and its push', r'''\ell = -\log \sigma(r_w - r_l), \qquad \frac{\partial \ell}{\partial r_w} = -\big(1 - \sigma(r_w - r_l)\big)''',
    'paper', 'Ouyang et al. 2022 (InstructGPT), Eq. 1, for one pair; the slope is ours', IGPT,
    'The push fades when a pair is already ranked right, so hard pairs do the teaching.', 'from-a-ranking-to-a-loss')
def _():
    f = lambda d: -math.log(sig(d)); h = 1e-6
    for d in np.random.default_rng(9).normal(size=300) * 2:
        close((f(d + h) - f(d - h)) / (2 * h), -(1 - sig(d)), 1e-7); close(f(d), math.log(1 + math.exp(-d)), 1e-10)
    for d, l in ((.8, .3711), (-.8, 1.1711), (3, .0486)): close(f(d), l, 6e-5)
    close(1 - sig(.8), .310); close(1 - sig(-.8), .690)
    s = dict(A=-1.35, B=1.35, C=-4.33, D=4.33); pairs = list(itertools.combinations('DBAC', 2)); assert len(pairs) == math.comb(4, 2) == 6
    close(np.mean([f(s[a] - s[b]) for a, b in pairs]), .029, 1e-3)


@eq('rlhf-reward', 'The RLHF reward with its KL penalty', r'''R(x, y) = r_\theta(x, y) - \beta \log \frac{\pi^{RL}(y \mid x)}{\pi^{SFT}(y \mid x)}''',
    'paper', 'Ouyang et al. 2022 (InstructGPT), Eq. 2, without the pre-training term', IGPT,
    'Without the penalty the policy drifts to odd texts that fool the reward model.', 'step-3-raise-the-score-but-stay-close', main=True)
def _():
    p, q = [.6, .9, .3], [.3, .9, .4]
    each = [-.02 * math.log(a / b) for a, b in zip(p, q)]
    for v, w in zip(each, (-.0139, 0, .0058)): close(v, w, 6e-5)
    close(1.5 - .02 * math.log(math.prod(p) / math.prod(q)), 1.4919, 6e-5)


@eq('kl-by-token', 'The penalty splits over the tokens', r'''\log \frac{\pi^{RL}(y \mid x)}{\pi^{SFT}(y \mid x)} = \sum_t \log \frac{\pi^{RL}(y_t \mid x, y_{<t})}{\pi^{SFT}(y_t \mid x, y_{<t})}''',
    'derived', 'Chain rule of probability; the per-token form is DeepSeekMath, Eq. 2', DSM,
    'It gives every token its own price, so the feedback does not wait for the end.', 'step-3-raise-the-score-but-stay-close')
def _():
    m, ref = Tiny(10), Tiny(11)
    for y in m.all():
        close(math.log(m.p(m.w, y) / ref.p(ref.w, y)), sum(math.log(m.step(m.w, y, t)[y[t]] / ref.step(ref.w, y, t)[y[t]]) for t in range(3)), 1e-12)


kl = lambda p, q: float((p * np.log(p / q)).sum())


@eq('kl-divergence', 'KL divergence', r'''\text{KL}(p \,\|\, q) = \sum_y p(y) \log \frac{p(y)}{q(y)} \ge 0''', 'standard', 'Kullback and Leibler, 1951',
    'https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence', 'It makes the leash a cost on average, even when single tokens earn a bonus.', 'step-3-raise-the-score-but-stay-close')
def _():
    p, q = np.array([.6, .4]), np.array([.3, .7])
    close(.6 * math.log(2), .416); close(.4 * math.log(.4 / .7), -.224); close(kl(p, q), .192); close(kl(q, p), .184)
    r = np.random.default_rng(12)
    for _ in range(3000):
        a, b = r.dirichlet(np.ones(6)), r.dirichlet(np.ones(6)); assert kl(a, b) > 0; close(kl(a, a), 0, 1e-12)


@eq('kl-proof', 'Why KL is never below zero', r'''-\text{KL}(p \,\|\, q) = \sum_y p(y) \log \frac{q(y)}{p(y)} \le \sum_y p(y) \Big(\frac{q(y)}{p(y)} - 1\Big) = \sum_y q(y) - \sum_y p(y) = 1 - 1 = 0''',
    'standard', "Gibbs' inequality", 'https://en.wikipedia.org/wiki/Gibbs%27_inequality', 'It proves that drifting away can never pay on average.', 'step-3-raise-the-score-but-stay-close')
def _():
    u = np.exp(np.linspace(-12, 5, 100001)); assert (np.log(u) <= u - 1 + 1e-12).all() and abs(math.log(1) - (1 - 1)) == 0
    r = np.random.default_rng(13)
    for _ in range(1000):
        a, b = r.dirichlet(np.ones(5)), r.dirichlet(np.ones(5)); mid = (a * (b / a - 1)).sum()
        assert -kl(a, b) <= mid + 1e-12 and abs(mid) < 1e-12


REW = [-.02 * math.log(2), 0., 1.5 - .02 * math.log(.3 / .4)]


@eq('critic-advantage', 'The advantage with a critic', r'''\hat{A}_t = (r_t + r_{t+1} + \dots + r_T) - V(s_t)''', 'paper', 'Schulman et al. 2017 (PPO), Eq. 10, with gamma = 1 and no value after the end', PPO,
    'Without a good prediction in V, every token of a good answer gets the same large, noisy push.', 'the-critic-a-learned-baseline')
def _():
    close(sum(REW), 1.4919, 6e-5); close(sum(REW) - 1.2, .2919, 6e-5); close(REW[2], 1.5058, 6e-5); close(REW[2] - 1.6, -.0942, 6e-5)
    m = Tiny(14); want = num_grad(m.J, m.w); r = np.random.default_rng(14); V = {}      # any V(prefix) keeps the exact gradient
    got = 0
    for y in m.all():
        for t in range(m.T):
            v = V.setdefault(y[:t], r.normal())
            got = got + m.p(m.w, y) * (m.reward[y] - v) * np.outer(m.feats(y, t), np.eye(m.V)[y[t]] - m.step(m.w, y, t))
    assert np.abs(got - want).max() < 1e-7


@eq('critic-loss', 'How the critic learns', r'''L^{V}_t = \big(V(s_t) - (r_t + r_{t+1} + \dots + r_T)\big)^2''', 'paper', 'Schulman et al. 2017 (PPO), Section 5, the squared-error loss in Eq. 9', PPO,
    'It is the bill for the baseline: a second large network that must be trained.', 'the-critic-a-learned-baseline')
def _():
    close((1.2 - sum(REW)) ** 2, .0852, 6e-5)
    x = np.random.default_rng(15).normal(size=1001); g = np.linspace(-1, 1, 20001)   # the best single prediction is the mean
    close(g[((g[:, None] - x) ** 2).mean(1).argmin()], x.mean(), 1e-4)


@eq('ppo-ratio', 'The probability ratio of PPO', r'''r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}''', 'paper', 'Schulman et al. 2017 (PPO), Section 3', PPO,
    'It lets one batch of samples serve several update steps.', 'ppo-several-steps-from-one-batch')
def _():
    for a in range(4):                                             # at the old weights its slope is the slope of log pi
        g = num_grad(lambda t: soft(t)[a] / soft(TH)[a], TH); assert np.abs(g - (np.eye(4)[a] - soft(TH))).max() < 1e-8


@eq('importance-sampling', 'Why the ratio corrects old samples', r'''\sum_a \pi_{\theta_{old}}(a \mid s_t)\, \frac{\pi_\theta(a \mid s_t)}{\pi_{\theta_{old}}(a \mid s_t)}\, A(a) = \sum_a \pi_\theta(a \mid s_t)\, A(a)''',
    'standard', 'Importance sampling; used in PPO, Eq. 6', PPO, 'Without it, an average over old samples describes the old policy, not the new one.', 'ppo-several-steps-from-one-batch')
def _():
    close(.5 * 1.2 - .5 * .8, .2, 1e-12); close(.6 - .4, .2, 1e-12)
    r = np.random.default_rng(16); o, n, A = soft(r.normal(size=5)), soft(r.normal(size=5)), r.normal(size=5)
    x = r.choice(5, 400000, p=o); close((n[x] / o[x] * A[x]).mean(), n @ A, 1e-2)
    assert abs(A[x].mean() - n @ A) > 3e-2                         # without the ratio the average is wrong


@eq('ppo-clip', 'The PPO clip, for one token', r'''L_t = \min\big(r_t(\theta)\, \hat{A}_t,\ \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon)\, \hat{A}_t\big), \qquad \text{clip}(r, l, h) = \min(\max(r, l), h)''',
    'paper', 'Schulman et al. 2017 (PPO), Eq. 7, before the mean', PPO, 'Without it, repeated steps on one batch can wreck the policy.', 'ppo-several-steps-from-one-batch', main=True)
def _():
    clip = lambda r, l, h: min(max(r, l), h); L = lambda r, A, e=.2: min(r * A, clip(r, 1 - e, 1 + e) * A); h = 1e-6
    for A, r, v, g in ((1, .5, .5, 1), (1, .9, .9, 1), (1, 1.1, 1.1, 1), (1, 1.5, 1.2, 0), (-1, .5, -.8, 0), (-1, .9, -.9, -1), (-1, 1.1, -1.1, -1), (-1, 1.5, -1.5, -1)):
        close(L(r, A), v, 1e-12); close((L(r + h, A) - L(r - h, A)) / (2 * h), g, 1e-8)
    for r, A in np.random.default_rng(17).uniform([.1, -2], [2.5, 2], (3000, 2)): assert L(r, A) <= r * A + 1e-12   # a lower bound


@eq('ppo-memory', 'The memory of the four models', r'''\text{memory} = \underbrace{16N}_{\text{policy}} + \underbrace{16N}_{\text{critic}} + \underbrace{2N}_{\text{reference}} + \underbrace{2N}_{\text{reward model}} = 36N \text{ bytes}''',
    'count', 'Bytes per parameter from the ZeRO paper (16 trained); the sum is ours', ZERO, 'The critic is 44% of the bill, and it is the part that GRPO removes.', 'the-cost-four-models-in-memory')
def _():
    train, frozen, N = 2 + 2 + 3 * 4, 2, 7e9; tot = (2 * train + 2 * frozen) * N
    assert train == 16 and 2 * train + 2 * frozen == 36
    close(train * N / 1e9, 112, 1e-9); close(frozen * N / 1e9, 14, 1e-9); close(tot / 1e9, 252, 1e-9)
    close(tot / 1e9 - 112, 140, 1e-9); close(112 / 252, .44, 5e-3)


@eq('softmax', 'Softmax, and the cost of one token', r'''p_j = \frac{e^{z_j}}{\sum_{i=1}^{V} e^{z_i}}, \qquad -\log p_j = \log \sum_{i=1}^{V} e^{z_i} - z_j''',
    'standard', 'Standard definition', 'https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html',
    'It turns any list of scores into shares that add up to 1, so the loss can be computed.', 'the-loss-in-code')
def _():
    import torch
    close(soft(np.array([0, math.log(2)]))[1], 2 / 3, 1e-12); close(-math.log(2 / 3), .405, 6e-4)
    for z in np.random.default_rng(18).normal(size=(50, 9)) * 4:
        p = np.exp(z) / np.exp(z).sum(); close(p.sum(), 1, 1e-12)
        assert np.abs(p - torch.softmax(torch.tensor(z), 0).numpy()).max() < 1e-12
        for j in range(9): close(-math.log(p[j]), math.log(np.exp(z).sum()) - z[j], 1e-9)
        q = np.exp(z - z.max()) / np.exp(z - z.max()).sum(); assert np.abs(p - q).max() < 1e-12


@eq('best-baseline', 'The baseline with the least noise', r'''b^* = \frac{\sum_a w_a\, r(a)}{\sum_a w_a}, \qquad w_a = \pi(a)\, \lVert \nabla \log \pi(a) \rVert^2''',
    'derived', 'The slope of the variance formula set to zero', SB,
    'It shows that the mean reward is a good baseline and not the best one.', 'why-a-baseline-helps')
def _():
    pi = soft(TH); w = pi * ((np.eye(4) - pi) ** 2).sum(1); b = w @ RW / w.sum()
    close(w @ RW, .14194, 6e-6); close(w.sum(), .71911, 6e-6); close(.14194 / .71911, .1974, 5e-5); close(b, .1974, 6e-5); close(variance(0, b), .0937, 6e-5)
    for d in (.3, .01, -.01, -.3): assert variance(0, b + d) > variance(0, b)
    close((variance(0, b + 1e-4) - variance(0, b - 1e-4)) / 2e-4, 0, 1e-8)


@eq('reinforce-step', 'One training step with a running baseline', r'''\theta_{n+1} = \theta_n + \eta\, (r_n - b_n)\, \nabla_\theta \log \pi_{\theta_n}(a_n), \qquad b_{n+1} = b_n + \alpha\, (r_n - b_n)''',
    'paper', 'Williams 1992, Section 2 and Eq. 10 (his gamma is our alpha)', W92,
    'It is the whole training loop: two lines turn a score into learning.', 'why-a-baseline-helps')
def _():
    close(soft(TH)[2], .1425, 5e-5); th = TH + .1 * (1 - 0) * (np.eye(4)[2] - soft(TH)); close(soft(th)[2], .1573, 6e-5); close(0 + .1 * (1 - 0), .1, 1e-12)
    good = 0
    for seed in range(20):                                          # train it: rewards 5 and 6, and the running baseline
        r = np.random.default_rng(seed); th, b = TH.copy(), 0.
        for _ in range(300):
            p = soft(th); a = r.choice(4, p=p); x = 5 + RW[a]; th = th + .1 * (x - b) * (np.eye(4)[a] - p); b = b + .1 * (x - b)
        good += soft(th)[2] > .5
    assert good >= 19


@eq('group-mean', 'The factor of a group mean that holds the answer itself', [], 'derived', 'Our expansion of GRPO, without the division by the spread', DSM,
    'It tells when the free-baseline proof fails. With the mean alone, the harm is only a shorter step.', 'why-a-baseline-helps')
def _():
    pi = soft(TH); g = pi * (RW - pi @ RW)
    for G in (2, 3, 4):                                            # every possible group, exactly
        got = np.zeros(4)
        for ys in itertools.product(range(4), repeat=G):
            r = RW[list(ys)]; got += math.prod(pi[y] for y in ys) * sum((r[i] - r.mean()) * (np.eye(4)[y] - pi) for i, y in enumerate(ys)) / G
        assert np.abs(got - (G - 1) / G * g).max() < 1e-12
    pi, r3, got = np.ones(3) / 3, np.array([0., 1, 10]), np.zeros(3)   # with the division by the spread, the direction can turn
    for ys in itertools.product(range(3), repeat=2):
        r = r3[list(ys)]
        if r.std(): got += sum((r[i] - r.mean()) / r.std() * (np.eye(3)[y] - pi) for i, y in enumerate(ys)) / 2 / 9
    true = pi * (r3 - pi @ r3); assert got @ true / np.linalg.norm(got) / np.linalg.norm(true) < .95


@eq('kl-reward-slope', 'A reward that contains the policy', [], 'derived', 'The slope of the RLHF reward, with move 3', IGPT,
    'It is why the code may treat the rewards of a batch as fixed numbers.', 'step-3-raise-the-score-but-stay-close')
def _():
    m, ref = Tiny(19), Tiny(20); B = .3; R = lambda w, y: m.reward[y] - B * math.log(m.p(w, y) / ref.p(ref.w, y))
    full = num_grad(lambda w: sum(m.p(w, y) * R(w, y) for y in m.all()), m.w)
    assert np.abs(full - sum(m.p(m.w, y) * R(m.w, y) * m.dlog(m.w, y) for y in m.all())).max() < 1e-7
    close(.9 * .8 * .5, .36, 1e-12)
