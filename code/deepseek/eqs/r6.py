"""The equations of code/papers/deepseek-r1/part6.md (distillation).
Every test computes from the definition: sums over all classes, finite differences, sympy, samples with a fixed seed.
~/.venvs/attn/bin/python code/deepseek/eqs/bench.py r6"""
import itertools, math
import numpy as np
import sympy as sp
from bench import eq, close

HINTON = 'https://arxiv.org/abs/1503.02531'
KIMRUSH = 'https://arxiv.org/abs/1606.07947'
R1 = 'https://arxiv.org/abs/2501.12948v1'
COVER = 'https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X'
SGDR = 'https://arxiv.org/abs/1608.03983'
MILLER = 'https://arxiv.org/abs/2411.00640'
TE, ST = np.array([0.7, 0.2, 0.1]), np.array([0.5, 0.3, 0.2])       # the teacher and the student of the article


def softmax(z, T=1.0):
    e = np.exp(np.asarray(z, float) / T)
    return e / e.sum()


def cross(p, q):
    """One term at a time, as the article reads it."""
    return sum(-a * math.log(b) for a, b in zip(p, q))


def toy_model(rng, V, L):
    """A random 'language model': for every prefix of length < L, a list of V probabilities."""
    return {pre: rng.dirichlet(np.ones(V)) for n in range(L) for pre in itertools.product(range(V), repeat=n)}


def chance(model, y):
    out = 1.0
    for t in range(len(y)):
        out *= model[y[:t]][y[t]]
    return out


@eq('soft-targets', 'Softmax with a temperature', r'''q_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}''',
    'paper', 'Hinton et al. (2015), Eq. 1', HINTON, 'Without it a sure teacher shows only its first choice, and the student learns nothing from the rest.',
    'the-temperature-and-the-slope-it-leaves', main=True)
def _():
    z = [5, 3, 1]
    for T, want in ((1, (0.867, 0.117, 0.016)), (2, (0.665, 0.245, 0.090))):
        for a, b in zip(softmax(z, T), want):
            close(a, b)
    close(softmax(z)[0] / softmax(z)[2], 54.6, 0.05)
    close(softmax(z, 2)[0] / softmax(z, 2)[2], 7.4, 0.05)
    rng = np.random.default_rng(0)
    for _ in range(50):
        z, T = rng.normal(size=6) * 3, rng.uniform(0.3, 8)
        q = softmax(z, T)
        close(q.sum(), 1, 1e-12)
        close(q[1] / q[4], math.exp((z[1] - z[4]) / T), 1e-9 * q[1] / q[4])      # the bottom cancels
        assert (np.argsort(q) == np.argsort(z)).all()                          # the order never changes


@eq('soft-target-slope', 'Slope of the soft-target loss', r'''\frac{\partial C}{\partial z_i} = \frac{1}{T}\,(q_i - p_i) \approx \frac{1}{N T^2}\,(z_i - v_i)''',
    'paper', 'Hinton et al. (2015), Eq. 2 and 4', HINTON, 'It explains the factor T squared; without it the soft part of a mixed loss almost disappears.',
    'the-temperature-and-the-slope-it-leaves', main=True)
def _():
    def slopes(v, z, T, h=1e-5):        # central differences of the loss itself
        C = lambda s: cross(softmax(v, T), softmax(s, T))
        return np.array([(C(z + h * e) - C(z - h * e)) / (2 * h) for e in np.eye(len(z))])
    rng = np.random.default_rng(1)
    for _ in range(20):
        v, z, T = rng.normal(size=5) * 2, rng.normal(size=5) * 2, rng.uniform(0.5, 6)
        assert np.allclose(slopes(v, z, T), (softmax(z, T) - softmax(v, T)) / T, atol=1e-8)
        v, z, T = v - v.mean(), z - z.mean(), 2000.0                          # large T, both means 0
        assert np.allclose((softmax(z, T) - softmax(v, T)) / T * 5 * T * T, z - v, atol=0.02)
    v, z = np.array([2., 0, -2]), np.array([1., 0, -1])
    s1, s10 = slopes(v, z, 1)[0], slopes(v, z, 10)[0]
    close(s1, -0.2016, 5e-5)
    close(s10, -0.00346, 5e-6)
    close(-1 / (3 * 100), -0.00333, 5e-6)
    close(s1 / s10, 58, 0.5)
    close(s10 * 100, -0.346)


@eq('mixed-loss', 'Hard labels and soft targets in one loss', r'''L = (1 - \alpha)\,\Big[ - \log q^{(1)}_{\text{right}} \Big] + \alpha \, T^2 \, C''',
    'derived', 'Our equation for the words of Hinton et al. (2015), §2', HINTON, 'Without the factor T squared the soft part would hardly move the student.',
    'the-temperature-and-the-slope-it-leaves')
def _():
    v, z, T, a, h = np.array([2., 0, -2]), np.array([1., 0, -1]), 10.0, 0.5, 1e-5
    L = lambda s: (1 - a) * -math.log(softmax(s)[0]) + a * T * T * cross(softmax(v, T), softmax(s, T))
    e = np.array([h, 0, 0])
    close((L(z + e) - L(z - e)) / (2 * h), -0.340)
    close(softmax(z)[0], 0.665)


@eq('word-kd', 'Word-level distillation loss', [r'''\mathcal{L}_{\text{word}} = - \sum_{v} p_T(v) \, \log p_S(v)''',
    r'''-(0.7 \ln 0.5 + 0.2 \ln 0.3 + 0.1 \ln 0.2) = 0.485 + 0.241 + 0.161 = 0.887'''],
    'paper', 'Kim and Rush (2016), §3.1, one position of L_WORD-KD', KIMRUSH, 'The student sees the whole list of the teacher, not one token, at each position.',
    'the-two-losses-side-by-side', main=True)
def _():
    for t, s, want in zip(TE, ST, (0.485, 0.241, 0.161)):
        close(-t * math.log(s), want)
    close(cross(TE, ST), 0.887)
    import torch
    close(torch.nn.functional.cross_entropy(torch.tensor(ST).log()[None], torch.tensor(TE)[None]).item(), cross(TE, ST), 1e-12)


@eq('seq-token', 'Sequence-level loss at one position', r'''\mathcal{L}_{\text{seq}} = - \log p_S(\hat{y})''',
    'paper', 'Kim and Rush (2016), §3.2, one token of the approximation', KIMRUSH, "It needs only the teacher's text, so the student may use another tokenizer.",
    'the-two-losses-side-by-side')
def _():
    import torch
    for token, want in enumerate((0.693, 1.204, 1.609)):
        close(torch.nn.functional.cross_entropy(torch.tensor(ST).log()[None], torch.tensor([token])).item(), want)


@eq('sampled-is-word', 'The sampled loss equals the word-level loss on average',
    r'''\sum_{\hat{y}} p_T(\hat{y}) \, \big[ - \log p_S(\hat{y}) \big] = - \sum_{v} p_T(v) \, \log p_S(v) = \mathcal{L}_{\text{word}}''',
    'derived', 'Ours, from the definition of a mean', KIMRUSH, "It is the reason why sampled text can replace the teacher's probabilities.",
    'the-two-losses-side-by-side', main=True)
def _():
    close(0.7 * 0.693 + 0.2 * 1.204 + 0.1 * 1.609, 0.887)
    rng = np.random.default_rng(2)
    for p, q in [(TE, ST)] + [(rng.dirichlet(np.ones(6)), rng.dirichlet(np.ones(6) * 3)) for _ in range(3)]:
        losses = -np.log(q)[rng.choice(len(p), size=400_000, p=p)]             # really sample from the teacher
        close(losses.mean(), cross(p, q), 5 * losses.std() / math.sqrt(len(losses)))
    counts = {n: np.array(c) for n, c in ((10, (7, 1, 2)), (100, (67, 25, 8)), (1000, (687, 205, 108)))}
    for n, want in ((10, 0.927), (100, 0.894), (1000, 0.897)):                  # the numbers of the 3D scene
        assert counts[n].sum() == n
        close(-(counts[n] * np.log(ST)).sum() / n, want)


@eq('ce-entropy-kl', 'Cross-entropy is entropy plus KL divergence',
    r'''- \sum_{v} p_T(v) \log p_S(v) = \underbrace{- \sum_{v} p_T(v) \log p_T(v)}_{\text{entropy of the teacher}} + \underbrace{\sum_{v} p_T(v) \log \frac{p_T(v)}{p_S(v)}}_{\text{KL divergence}}''',
    'standard', 'Cover and Thomas, Elements of Information Theory, chapter 2', COVER, 'It gives the floor of the loss: a loss of 0.8 may already be a perfect copy.',
    'what-the-student-is-really-asked-to-do', main=True)
def _():
    from scipy.stats import entropy
    parts = [-t * math.log(t) for t in TE]
    for a, b in zip(parts, (0.250, 0.322, 0.230)):
        close(a, b)
    close(entropy(TE), 0.802)
    close(entropy(TE, ST), 0.085)
    rng = np.random.default_rng(3)
    for _ in range(200):
        p, q = rng.dirichlet(np.ones(7)), rng.dirichlet(np.ones(7))
        close(cross(p, q), entropy(p) + entropy(p, q), 1e-9)                   # scipy computes both parts
        assert entropy(p, q) > 0 and abs(entropy(p, p)) < 1e-12
    x = np.linspace(1e-6, 20, 10001)
    assert (np.log(x) <= x - 1 + 1e-12).all()                                  # the inequality of the proof


@eq('answer-chain', 'Log-probability of a whole answer', r'''\log p_S(y \mid x) = \sum_{t} \log p_S(y_t \mid x, y_{<t})''',
    'standard', 'Chain rule of probability; Kim and Rush (2016), §3.2', KIMRUSH, 'It turns the loss of a whole answer into the ordinary next-token loss.',
    'from-one-token-to-a-whole-answer')
def _():
    close(0.5 * 0.25 * 0.8, 0.1, 1e-12)
    close(sum(map(math.log, (0.5, 0.25, 0.8))), -2.303)
    m = toy_model(np.random.default_rng(4), 3, 4)
    all_y = list(itertools.product(range(3), repeat=4))
    close(sum(chance(m, y) for y in all_y), 1, 1e-12)                          # it is a distribution over whole answers
    joint = {y: chance(m, y) for y in all_y}
    for y in all_y[::7]:                                                       # conditionals got back from the joint table
        parts = [sum(v for k, v in joint.items() if k[:t + 1] == y[:t + 1]) / sum(v for k, v in joint.items() if k[:t] == y[:t]) for t in range(4)]
        close(math.log(joint[y]), sum(map(math.log, parts)), 1e-9)


@eq('seq-kd', 'Sequence-level distillation over all answers', r'''\mathcal{L}_{\text{SEQ-KD}} = - \sum_{y} p_T(y \mid x) \, \log p_S(y \mid x)''',
    'paper', 'Kim and Rush (2016), §3.2, L_SEQ-KD', KIMRUSH, 'This is what R1 approximates with sampled answers, because nobody can compute the full sum.',
    'from-one-token-to-a-whole-answer', main=True)
def _():
    rng = np.random.default_rng(5)
    T, S = toy_model(rng, 3, 4), toy_model(rng, 3, 4)
    whole = -sum(chance(T, y) * math.log(chance(S, y)) for y in itertools.product(range(3), repeat=4))
    # the same number, token by token: the word loss at each prefix, weighted by how often the teacher gets there
    close(whole, sum(chance(T, pre) * cross(T[pre], S[pre]) for pre in T), 1e-9)
    close(100_000 ** 2, 10e9, 0)


@eq('filter', 'What the correctness filter does to the target', r'''p_{\text{kept}}(y \mid x) = \frac{p_T(y \mid x)}{\sum_{y' \text{ right}} p_T(y' \mid x)} \quad \text{for a right answer } y, \text{ and 0 for a wrong one}''',
    'derived', 'Ours, a conditional probability; the filter is DeepSeek-R1 v1, §2.3.3', R1, "The student copies the teacher's right answers, so its target is better than the teacher.",
    'from-one-token-to-a-whole-answer')
def _():
    p, right = np.array([0.5, 0.3, 0.2]), np.array([True, False, True])
    draws = np.random.default_rng(6).choice(3, size=600_000, p=p)              # really filter samples
    kept = draws[right[draws]]
    for y, want in enumerate((0.714, 0, 0.286)):
        close((kept == y).mean(), want, 0.003)
    close(p[0] / p[right].sum(), 0.714)
    close(p[2] / p[right].sum(), 0.286)


@eq('list-bytes', 'Storage of full lists against token ids', [], 'count', 'Our count, with the vocabulary of DeepSeek-V3', '',
    'It shows why nobody ships the probabilities of 800k long answers.', 'from-one-token-to-a-whole-answer')
def _():
    lists, ids = np.empty((872, 129280), np.float16).nbytes, np.empty(872, np.int32).nbytes
    close(lists / 872, 258560, 0)
    close(lists / 1e6, 225, 0.5)
    close(ids, 3488, 0)
    close(lists / ids, 64640, 0)


@eq('cosine-decay', 'Cosine decay of the learning rate', r'''\eta(s) = \eta_{\min} + \frac{1}{2}\,(\eta_{\max} - \eta_{\min})\,\big(1 + \cos(\pi s)\big)''',
    'paper', 'Loshchilov and Hutter (2016), Eq. 5', SGDR, 'Large steps early move the student; small steps at the end let it settle.',
    'distillation-fine-tune-small-models-on-r1s-answers')
def _():
    import torch
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1000, eta_min=1e-5)
    seen = []
    for _ in range(1001):
        seen.append(opt.param_groups[0]['lr'])
        opt.step(); sch.step()
    eta = lambda s: 1e-5 + 0.5 * (1e-4 - 1e-5) * (1 + math.cos(math.pi * s))
    for i in range(0, 1001, 50):
        close(seen[i], eta(i / 1000), 1e-10)
    for i, want in ((0, 1e-4), (250, 8.68e-5), (500, 5.5e-5), (750, 2.32e-5), (1000, 1e-5)):
        close(seen[i], want, 5e-8)
    close(800_000 / 64, 12_500, 0)


@eq('sft-loss', 'The SFT loss of the students', r'''\mathcal{L}_{\text{SFT}} = - \frac{1}{N} \sum_{t \in \text{response}} \log p_\theta\left(y_t \mid y_{<t}\right)''',
    'standard', 'The next-token loss; DeepSeek-R1 v1, §2.4 names it only as SFT', R1, 'It is the only training signal of the six distilled models.',
    'the-loss-of-distillation-written-out', main=True)
def _():
    import torch
    close(-(math.log(0.5) + math.log(0.25) + math.log(0.8)) / 3, 0.768)
    close((0.5 * 0.25 * 0.8) ** (-1 / 3), 2.15, 0.005)
    close(math.exp(0.7675), 2.15, 0.005)
    torch.manual_seed(0)
    logits, ids, prompt = torch.randn(12, 20, dtype=torch.float64), torch.randint(0, 20, (12,)), 5
    own = -sum(math.log(math.exp(logits[t - 1, ids[t]]) / sum(math.exp(v) for v in logits[t - 1])) for t in range(prompt, 12)) / (12 - prompt)
    labels = ids.clone(); labels[:prompt] = -100                               # the way of the libraries: mask, shift, mean
    close(torch.nn.functional.cross_entropy(logits[:-1], labels[1:], ignore_index=-100).item(), own, 1e-10)
    n = 7
    close(math.exp(-sum(math.log(1 / n) for _ in range(4)) / 4), n, 1e-9)       # perplexity of n equal choices


@eq('table5-se', 'Largest standard error of a score in Table 5', r'''\text{SE} \le \sqrt{\frac{p\,(1 - p)}{n}}''',
    'standard', 'Miller (2024), Eq. 2, an upper limit for the true mean accuracy p', MILLER, 'On 30 problems a gap of 3 points between two students is too small to rank them.',
    'how-much-of-table-5-is-noise', main=True)
def _():
    close(math.sqrt(0.726 * 0.274 / 30), 0.081)
    close(math.hypot(8.1, 8.4), 11.7, 0.05)
    close(72.6 - 69.7, 2.9, 1e-9)
    rng = np.random.default_rng(7)
    for _ in range(5):                                                         # simulate tests of 30 questions, k answers each
        x, k = rng.beta(0.8, 0.5, size=4000), int(rng.integers(1, 20))
        q = x[rng.integers(0, len(x), size=(40_000, 30))]
        got = (rng.binomial(k, q) / k).mean(axis=1).std()
        assert got <= math.sqrt(x.mean() * (1 - x.mean()) / 30) * 1.015
        if k > 3: assert got < math.sqrt(x.mean() * (1 - x.mean()) / 30)


@eq('paired-gain', 'The gain of the distilled model, problem by problem', [], 'count', 'Our saved answers, results/part6_eval_gen.jsonl, part6_regrade.json', '',
    'The range contains 0, so our small run does not prove the gain.', 'our-table-5-on-a-laptop')
def _():
    import json, pathlib, collections
    f = pathlib.Path(__file__).resolve().parents[2] / 'papers/deepseek-r1/results/r1_part7_stats_stdout.txt'
    rows = [json.loads(l.split('right of 4:')[1]) for l in f.read_text().splitlines() if 'right of 4:' in l]
    base, dist = (np.array(r) / 4 for r in rows)
    d = dist - base
    err = d.std(ddof=1) / 4
    close(base.mean(), 0.328); close(dist.mean(), 0.484); close(d.mean(), 0.156); close(err, 0.142)
    close(d.mean() - 1.96 * err, -0.12, 0.005)
    close(d.mean() + 1.96 * err, 0.44, 0.005)
    close(23 / 64, 0.359)
    close(31 / 64 - 23 / 64, 0.125, 0)
