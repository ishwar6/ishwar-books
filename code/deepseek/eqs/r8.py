"""The equations of code/papers/deepseek-r1/part8.md (train a reasoner from scratch). The page teaches GRPO as code, so
most tests run the real functions of code/papers/deepseek-r1/minir1 against the equation, written here as plain loops.
~/.venvs/attn/bin/python code/deepseek/eqs/bench.py r8"""
import itertools, json, math, pathlib, random, re, sys
import torch
from bench import eq, close

R1 = pathlib.Path(__file__).resolve().parents[2] / 'papers/deepseek-r1'
sys.path.insert(0, str(R1))
from minir1.grpo import group_advantages, grpo_loss, per_token_logps      # noqa: E402
from minir1.rewards import accuracy_reward, extract_boxed, format_reward, to_number, total_reward   # noqa: E402

V1, LONG = 'https://arxiv.org/abs/2501.12948v1', 'https://arxiv.org/abs/2501.12948'
DSM, PPO, V32 = 'https://arxiv.org/abs/2402.03300', 'https://arxiv.org/abs/1707.06347', 'https://arxiv.org/abs/2512.02556'
D = torch.float64
T = lambda v: torch.tensor(v, dtype=D)


def softmax(z, tau=1.0):
    e = [math.exp(v / tau) for v in z]; return [v / sum(e) for v in e]


def adv(r, eps=0.0):
    m = sum(r) / len(r); s = math.sqrt(sum((v - m) ** 2 for v in r) / (len(r) - 1)); return [(v - m) / (s + eps) for v in r]


def token_loss(rho, a, x, eps=0.2, beta=0.04):
    return -(min(rho * a, min(max(rho, 1 - eps), 1 + eps) * a) - beta * (x - math.log(x) - 1))


def batch(rng, B=6, L=5):
    p = [[[rng.uniform(0.05, 0.95) for _ in range(L)] for _ in range(B)] for _ in range(3)]
    n = [rng.randint(1, L) for _ in range(B)]
    return p, [rng.gauss(0, 1) for _ in range(B)], n, T([[float(t < k) for t in range(L)] for k in n])


@eq('equal-group', 'The chance that a whole group gets the same format reward', tex=r'P_{\text{equal}} = p^G + (1-p)^G',
    kind='derived', source='our own count of independent answers', url='',
    matters='A group with equal rewards has no advantage, so its samples teach the format nothing.', at='how-often-is-a-whole-group-equal')
def _():
    P = lambda p, G: p ** G + (1 - p) ** G
    for p, G in [(0.5, 2), (0.3, 4), (0.115, 8)]:       # every pattern of passes and fails, weighted by its probability
        close(sum(math.prod(p if b else 1 - p for b in c) for c in itertools.product([0, 1], repeat=G) if len(set(c)) == 1), P(p, G), 1e-12)
    close(P(0.5, 2), 0.5, 1e-12)
    for k, said in [(2, 0.84), (11, 0.38), (41, 0.01)]: close(P(k / 96, 8), said, 5e-3)
    rng = random.Random(0)                               # questions of different difficulty: never fewer equal groups
    for _ in range(200):
        ps = [rng.random() for _ in range(5)]; assert sum(P(p, 8) for p in ps) / 5 >= P(sum(ps) / 5, 8) - 1e-12


@eq('reward-sum', 'The reward: one point for the number, one for the shape', tex=r'r_i = r_i^{\text{acc}} + r_i^{\text{format}}',
    kind='paper', source='DeepSeek-R1, later version, Eq. 4 (v1 §2.2.2 names the two rules only)', url=LONG,
    matters='The two weights decide how much a tidy wrong answer earns next to a right one.', at='the-rewards')
def _():
    for text, want in [('<think>a</think><answer>5</answer>', 2), ('<think>a</think><answer>6</answer>', 1), ('<answer>5</answer>', 1), ('5', 0)]:
        assert total_reward(text, '5') == accuracy_reward(text, '5') + format_reward(text) == want
    # a box needs its brace right after \boxed (the same rule as in Part 3)
    assert extract_boxed(r'\boxed words {18}') is None and to_number(r'\boxed words {18}') is None
    assert accuracy_reward(r'<answer>\boxed words {18}</answer>', '18') == 0 and accuracy_reward(r'<answer>\boxed {18}</answer>', '18') == 1
    assert extract_boxed(r'\boxed{4}, no: \boxed{\frac{1}{2}}') == r'\frac{1}{2}' and extract_boxed(r'\boxed{\frac{1}{2}') is None
    assert to_number('10 - 2') is None and to_number('2 + ( 8 )') == 8 and to_number('2^{3}') == 3          # the holes named on the page
    assert total_reward('<think>a</think><answer>10 - 2</answer>', '8') == 1
    seen = 0                                             # every saved answer of both runs keeps its saved reward under these rules
    for tag in ('base', 'instruct'):
        e, s = [json.loads((R1 / f'results/r1_part8_{k}_{tag}.json').read_text()) for k in ('eval', 'samples')]
        for o in e['out_before'] + e['out_after'] + [dict(a, gold=g['gold']) for g in s for a in g['answers']]:
            assert (accuracy_reward(o['text'], o['gold']), format_reward(o['text'])) == (o['acc'], o['fmt']); assert '\\boxed' not in o['text']; seen += 1
    assert seen == 248


@eq('softmax-token', 'The probability of one written token', tex=r'\pi_\theta(o_t \mid q, o_{\lt t}) = \frac{e^{z_{o_t}/\tau}}{\sum_{v} e^{z_v/\tau}}',
    kind='standard', source='softmax; Bridle 1990', url='https://proceedings.neurips.cc/paper/1989/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract.html',
    matters='The temperature here must be the one used for sampling, or the ratio starts away from 1.', at='step-2-the-log-probability-of-each-token')
def _():
    p = softmax([2, 1, 0, -1]); close(p[1], 0.237); close(sum(p), 1, 1e-12)
    close(sum(math.exp(v) for v in [2, 1, 0, -1]), 11.475); close(softmax([0, 1, 3, 0])[2], 0.810); close(softmax([1, 0, 0, 2])[3], 0.610)
    assert softmax([2, 1, 0, -1], 2.0)[0] < p[0]         # a higher temperature flattens


@eq('token-logp', 'The log-probability of one token, as per_token_logps computes it',
    tex=r'\log \pi_\theta(o_t \mid q, o_{\lt t}) = \frac{z_{o_t}}{\tau} - \log \sum_{v} e^{z_v/\tau}', kind='derived', source='the logarithm of softmax', url='',
    matters='The ratio, the clip and the KL term all start from this number, one for each token.', at='step-2-the-log-probability-of-each-token', main=True)
def _():
    close(math.log(11.475), 2.440); close(1 - math.log(sum(math.exp(v) for v in [2, 1, 0, -1])), -1.440)
    torch.manual_seed(0); z = torch.randn(2, 9, 7)       # a stand-in model: 5 prompt places and 4 answer places, 7 tokens
    class M:
        def __call__(self, input_ids, attention_mask, logits_to_keep): return type('o', (), dict(logits=z[:, -logits_to_keep:]))
    ids = torch.randint(0, 7, (2, 4)); one = torch.ones(2, 5).long()
    got = per_token_logps(M(), dict(prompt_ids=one, prompt_mask=one, completion_ids=ids, completion_mask=torch.ones(2, 4).long()), 0.7)
    for i in range(2):
        for t in range(4):                               # the score at place 5 + t - 1 predicts answer token t
            close(got[i, t].item(), math.log(softmax(z[i, 4 + t].tolist(), 0.7)[ids[i, t]]), 1e-5)


@eq('answer-logp', 'The log-probability of a whole answer', tex=r'\log \pi_\theta(o_i \mid q) = \sum_{t=1}^{|o_i|} \log \pi_\theta(o_{i,t} \mid q, o_{i,\lt t})',
    kind='standard', source='chain rule of probability', url='https://en.wikipedia.org/wiki/Chain_rule_(probability)',
    matters='It links the whole-answer form of the R1 paper with the per-token code.', at='step-2-the-log-probability-of-each-token')
def _():
    logs = [math.log(softmax(z)[c]) for z, c in [([2, 1, 0, -1], 1), ([0, 1, 3, 0], 2), ([1, 0, 0, 2], 3)]]
    for a, b in zip(logs, [-1.440, -0.211, -0.494]): close(a, b)
    close(sum(logs), -2.145); close(math.exp(sum(logs)), math.prod(math.exp(v) for v in logs), 1e-12)


@eq('advantage', 'The advantage of one answer in its group', tex=r'A_i = \frac{r_i - \text{mean}(r_1, \ldots, r_G)}{\text{std}(r_1, \ldots, r_G)}',
    kind='paper', source='DeepSeek-R1 v1, Eq. 3; DeepSeekMath §4.1.2', url=V1,
    matters='Without the group mean, every answer with a point is pushed up, however easy the question was.', at='step-3-the-group-advantage-eq-3', main=True)
def _():
    a = group_advantages(T([2., 0, 1, 0]), 4).tolist()
    for x, y in zip(a, [1.3054, -0.7833, 0.2611, -0.7833]): close(x, y, 5e-5)
    close(adv([2, 0, 1, 0])[0], 1.3056, 5e-5)
    assert group_advantages(T([1.] * 4), 4).tolist() == [0] * 4
    rng = random.Random(1)
    for _ in range(300):
        g = [[rng.randint(0, 2) for _ in range(8)] for _ in range(2)]     # two groups in one call: each has its own mean
        got = group_advantages(T([float(v) for r in g for v in r]), 8).tolist()
        for k in range(2):
            if len(set(g[k])) > 1:
                for x, y in zip(got[8 * k:8 * k + 8], adv(g[k], 1e-4)): close(x, y, 1e-9)
                close(sum(got[8 * k:8 * k + 8]), 0, 1e-9)
                for x, y in zip(adv(g[k]), adv([10 * v + 3 for v in g[k]])): close(x, y, 1e-9)


@eq('sample-std', 'The standard deviation the code uses', tex=r'\text{std}(r_1, \ldots, r_G) = \sqrt{\frac{1}{G-1}\sum_{i=1}^{G}\big(r_i - \text{mean}\big)^2}',
    kind='standard', source='torch.std; TRL GRPOTrainer divides by G - 1 too', url='https://docs.pytorch.org/docs/stable/generated/torch.std.html',
    matters='The paper leaves the divisor open, and two codes with different divisors train with different step sizes.', at='step-3-the-group-advantage-eq-3')
def _():
    r = [2., 0, 1, 0]; m = 0.75; s = math.sqrt(sum((v - m) ** 2 for v in r) / 3)
    close(sum((v - m) ** 2 for v in r), 2.75, 1e-12); close(s, 0.957); close(T(r).std().item(), s, 1e-12)
    close(math.sqrt(sum((v - m) ** 2 for v in r) / 3) / math.sqrt(sum((v - m) ** 2 for v in r) / 4), math.sqrt(4 / 3), 1e-12); close(math.sqrt(8 / 7), 1.069)


@eq('one-right', 'The advantage of one answer ahead of its group', tex=r'A_{\text{best}} = \frac{(G-1)/G}{1/\sqrt{G}} = \frac{G-1}{\sqrt{G}}, \qquad A_{\text{other}} = -\frac{1}{\sqrt{G}}',
    kind='derived', source='our own, from Eq. 3 with the sample standard deviation', url='',
    matters='It shows why one answer that alone earns more than its group gets a large advantage.', at='step-3-the-group-advantage-eq-3')
def _():
    for G in range(2, 65):
        a = adv([1] + [0] * (G - 1)); close(a[0], (G - 1) / math.sqrt(G), 1e-9); close(a[1], -1 / math.sqrt(G), 1e-9)
    close(adv([1] + [0] * 7)[0], 2.475); close(adv([1] + [0] * 7, 1e-4)[0], 2.474, 3e-4); close(adv([1] + [0] * 7)[1], -0.354); close(adv([1] + [0] * 15)[0], 3.75); close(adv([1] + [0] * 15)[1], -0.25)


@eq('ratio', 'The probability ratio of one token',
    tex=r'\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,\lt t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,\lt t})} = e^{\,\log \pi_\theta(o_{i,t} \mid q, o_{i,\lt t}) - \log \pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,\lt t})}',
    kind='paper', source='PPO §3; DeepSeekMath, Eq. 3', url=DSM,
    matters='From the second mini-batch on, the samples come from an older model, and the ratio accounts for that.', at='step-4-the-clipped-ratio-eq-1', main=True)
def _():
    close(math.log(0.6), -0.511); close(math.log(0.5), -0.693); close(math.log(0.6) - math.log(0.5), 0.182); close(math.exp(0.182), 1.2)
    # with A = 1, beta 0 and a very wide clip, the loss of one token is minus the ratio
    for p, q in [(0.6, 0.5), (0.1, 0.4), (0.9, 0.2)]:
        l, _ = grpo_loss(T([[math.log(p)]]), T([[math.log(q)]]), T([[0.]]), T([1.]), T([[1.]]), 1e9, 0.0); close(-l.item(), p / q, 1e-9)


@eq('importance', 'Why a quotient: samples of the old model, average of the new one',
    tex=r'\sum_{o} \pi_{old}(o)\, \frac{\pi_\theta(o)}{\pi_{old}(o)}\, f(o) = \sum_{o} \pi_\theta(o)\, f(o)', kind='standard', source='importance sampling; used by PPO and TRPO', url=PPO,
    matters='Without it, an average over old samples describes the old model and not the one in training.', at='step-4-the-clipped-ratio-eq-1')
def _():
    close(0.5 * 1.2 * 1 + 0.5 * 0.8 * 0, 0.6, 1e-12)
    rng = random.Random(2)
    for _ in range(100):
        p, q = [softmax([rng.gauss(0, 1) for _ in range(6)]) for _ in range(2)]; f = [rng.gauss(0, 1) for _ in range(6)]
        close(sum(b * (a / b) * v for a, b, v in zip(p, q, f)), sum(a * v for a, v in zip(p, f)), 1e-12)


@eq('grpo-loss', 'The GRPO loss, token by token',
    tex=r'L = -\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\left[\min\left(\rho_{i,t}A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)A_i\right) - \beta\, D_{i,t}\right]',
    kind='paper', source='DeepSeekMath, Eq. 3, with the sign changed; DeepSeek-R1 v1, Eq. 1', url=DSM,
    matters='This one number is all that training sees of the rewards.', at='step-4-the-clipped-ratio-eq-1', main=True)
def _():
    for a, rho, want in [(1, 1.5, 1.2), (1, 0.7, 0.7), (-1, 0.5, -0.8), (-1, 1.3, -1.3)]: close(-token_loss(rho, a, 1.0), want, 1e-12)
    rng = random.Random(3)
    for _ in range(100):
        (new, old, ref), A, n, mask = batch(rng); B = len(A); want = clipped = kl = 0.0
        for i in range(B):
            for t in range(n[i]):
                rho, x = new[i][t] / old[i][t], ref[i][t] / new[i][t]
                want += token_loss(rho, A[i], x) / n[i] / B; kl += x - math.log(x) - 1
                clipped += min(rho * A[i], min(max(rho, .8), 1.2) * A[i]) != rho * A[i]
                assert -token_loss(rho, A[i], x, beta=0) <= rho * A[i] + 1e-12       # never above the plain product
        got, st = grpo_loss(T(new).log(), T(old).log(), T(ref).log(), T(A), mask)
        close(got.item(), want, 1e-9); close(st['kl_sum'], kl, 1e-4); assert st['clipped_sum'] == clipped and st['tokens'] == sum(n)


@eq('kl-term', 'The KL term of one token',
    tex=r'D_{i,t} = x_{i,t} - \log x_{i,t} - 1, \qquad x_{i,t} = \frac{\pi_{ref}(o_{i,t} \mid q, o_{i,\lt t})}{\pi_\theta(o_{i,t} \mid q, o_{i,\lt t})}',
    kind='paper', source='DeepSeek-R1 v1, Eq. 2; DeepSeekMath, Eq. 4; Schulman 2020', url=V1,
    matters='It is the only force left on a group with equal rewards, and the only pull toward the start.', at='step-5-the-kl-leash-eq-2', main=True)
def _():
    k = lambda x: x - math.log(x) - 1
    for p, want in [(0.5, 0), (0.6, 0.01565), (0.4, 0.02686), (0.9, 0.14334)]:
        close(k(0.5 / p), want, 5e-6)
        l, _ = grpo_loss(T([[math.log(p)]]), T([[0.]]), T([[math.log(0.5)]]), T([0.]), T([[1.]]), 0.2, 1.0); close(l.item(), k(0.5 / p), 1e-9)
    assert all(k(j / 100) >= 0 for j in range(1, 2000)); close(k(100), 94.4, 0.05); assert 9 < k(0.5 / 0.9) / k(0.5 / 0.6) < 9.5
    rng = random.Random(4)                               # the average under the current model is the exact KL
    for _ in range(50):
        p, q = [softmax([rng.gauss(0, 1) for _ in range(6)]) for _ in range(2)]
        close(sum(a * k(b / a) for a, b in zip(p, q)), sum(a * math.log(a / b) for a, b in zip(p, q)), 1e-12)


@eq('kl-v32', 'The KL term with the ratio in front', tex=r'D_{i,t}^{\text{V3.2}} = \rho_{i,t}\,\big(x_{i,t} - \log x_{i,t} - 1\big)',
    kind='paper', source='DeepSeek-V3.2, Eq. 7', url=V32,
    matters='TRL turns this on by default, so its KL is not the one of the R1 paper.', at='step-5-the-kl-leash-eq-2')
def _():
    new, old, ref = [.6, .4], [.5, .5], [.5, .5]; k = [r / p - math.log(r / p) - 1 for r, p in zip(ref, new)]
    exact = sum(p * math.log(p / r) for p, r in zip(new, ref)); close(exact, 0.02014, 5e-6); close(.6 * math.log(1.2), 0.10939, 5e-6); close(.4 * math.log(.8), -0.08926, 5e-6)
    close(sum(p * v for p, v in zip(new, k)), 0.02014, 5e-6); close(sum(p * v for p, v in zip(old, k)), 0.02126, 5e-6)
    close(sum(o * p / o * v for o, p, v in zip(old, new, k)), exact, 1e-12); close(sum(p * v for p, v in zip(old, k)) / exact - 1, 0.06, 5e-3)


@eq('masked-mean', 'The mean over real tokens, written with a mask',
    tex=r'\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \ell_{i,t} = \frac{\sum_{t=1}^{T} m_{i,t}\,\ell_{i,t}}{\sum_{t=1}^{T} m_{i,t}}, \qquad L = \frac{1}{B}\sum_{i=1}^{B} \frac{\sum_{t=1}^{T} m_{i,t}\,\ell_{i,t}}{\sum_{t=1}^{T} m_{i,t}}',
    kind='derived', source='our own; the same two lines stand in TRL _compute_loss', url='',
    matters='Without the mask, padding that nobody wrote changes the loss and the gradient.', at='the-masked-mean')
def _():
    RHO, LEN = [[1.5, 1.1, .9, 2], [.7, 1.1, 2, 2], [1, 1.3, 1.1, .9], [1.3, 2, 2, 2]], [3, 2, 4, 1]; A = adv([2, 0, 1, 0], 1e-4)
    cell = [[token_loss(r, a, 1 / r) for r in row] for row, a in zip(RHO, A)]; rows = [sum(c[:n]) / n for c, n in zip(cell, LEN)]
    close(1 / 1.5 - math.log(1 / 1.5) - 1, 0.0721, 5e-5); close(cell[0][0], -1.5637, 5e-5)
    for a, b in zip(rows, [-1.3914, 0.7456, -0.2737, 1.0195]): close(a, b, 5e-5)
    close(sum(rows) / 4, 0.0250, 5e-5)
    new, z = T(RHO).log(), torch.zeros(4, 4, dtype=D); mask = T([[float(t < n) for t in range(4)] for n in LEN])
    f = lambda new, m: grpo_loss(new, z, z, T(A), m)[0].item()
    close(f(new, mask), sum(rows) / 4, 1e-9); close(f(new, torch.ones(4, 4)), 0.2221, 5e-5)
    close(sum(sum(c[:n]) for c, n in zip(cell, LEN)) / 10, -0.2758, 5e-5)
    close(f(new + 5 * (1 - mask), mask), f(new, mask), 1e-12)     # padding values do not matter


@eq('token-slope', 'The slope of the loss for one log-probability',
    tex=r'\frac{\partial L}{\partial \log \pi_\theta(o_{i,t} \mid q, o_{i,\lt t})} = \frac{1}{B\,|o_i|}\Big[-c_{i,t}\,\rho_{i,t}\,A_i + \beta\,(1 - x_{i,t})\Big]',
    kind='derived', source='our own, from the GRPO loss', url='',
    matters='It shows which force moves a token, and that a clipped token keeps only the weak pull of the KL term.', at='the-slope-what-one-training-step-feels', main=True)
def _():
    rng = random.Random(5)
    for _ in range(40):
        (new, old, ref), A, n, mask = batch(rng); B = len(A); lp = T(new).log().requires_grad_(True)
        g = lambda v: grpo_loss(v, T(old).log(), T(ref).log(), T(A), mask)[0]
        g(lp).backward()
        for i in range(B):
            for t in range(5):
                rho, x = new[i][t] / old[i][t], ref[i][t] / new[i][t]
                c = not ((A[i] > 0 and rho > 1.2) or (A[i] < 0 and rho < 0.8))
                want = (-c * rho * A[i] + 0.04 * (1 - x)) / (B * n[i]) if t < n[i] else 0
                close(lp.grad[i, t].item(), want, 1e-9)
        h = torch.zeros(B, 5, dtype=D); h[1, 0] = 1e-6
        if min(abs(new[1][0] / old[1][0] - e) for e in (.8, 1.2)) > 1e-3: close(((g(lp + h) - g(lp - h)) / 2e-6).item(), lp.grad[1, 0].item(), 1e-7)
    a = adv([2, 0, 1, 0], 1e-4)[0]
    close(1.1 * a, 1.4359, 1e-4); close(0.04 * (1 - 1 / 1.1), 0.0036, 5e-5); close((-1.1 * a + 0.04 * (1 - 1 / 1.1)) / 12, -0.1194, 5e-5)
    close(0.04 * (1 - 1 / 1.5) / 12, 0.0011, 5e-5); close(0.04 * (1 - 0.5 / 0.6), 0.006667, 1e-6); assert 380 < 1.4359 / 0.0036 < 410


@eq('logit-slope', 'The slope of a log-probability for one logit', tex=r'\frac{\partial \log \pi_\theta(o_t)}{\partial z_v} = \frac{1}{\tau}\big(y_v - \pi_\theta(v)\big)',
    kind='standard', source='the slope of softmax with cross-entropy; derived on the page', url='https://en.wikipedia.org/wiki/Softmax_function',
    matters='A push on one token is always a push the other way on all the others.', at='the-slope-what-one-training-step-feels')
def _():
    z = [2, 1, 0, -1]; p = softmax(z); g = [(v == 1) - p[v] for v in range(4)]
    for a, b in zip(g, [-0.644, 0.763, -0.087, -0.032]): close(a, b)
    close(sum(g), 0, 1e-12)
    s = torch.tensor([[2., 1, 0, -1]], dtype=D, requires_grad=True); lp = torch.log_softmax(s, -1)[:, 1:2]
    grpo_loss(lp, lp.detach(), lp.detach(), T([-1.]), T([[1.]]))[0].backward(); close(s.grad[0, 1].item(), 0.763)   # A < 0: the written token is pushed down
    for tau in (1.0, 0.6, 2.0):
        for v in range(4):
            up, dn = [list(map(float, z)) for _ in range(2)]; up[v] += 1e-5; dn[v] -= 1e-5
            close((math.log(softmax(up, tau)[1]) - math.log(softmax(dn, tau)[1])) / 2e-5, ((v == 1) - softmax(z, tau)[v]) / tau, 1e-8)


@eq('step-kl', 'The logged KL of a whole step', tex=r'\text{KL per token} = \frac{\sum_{k} S_k}{\sum_{k} n_k}', kind='count', source='minir1/train.py', url='',
    matters='A mean of slice means gives short slices too much weight, and our first log had that error.', at='what-the-log-keeps')
def _():
    close((100 * .1 + 300 * .3) / 400, 0.25, 1e-12); close((.1 + .3) / 2, 0.20, 1e-12)
    rng = random.Random(6); (new, old, ref), A, n, mask = batch(rng); a = [T(new).log(), T(old).log(), T(ref).log(), T(A), mask]
    whole = grpo_loss(*a)[1]; parts = [grpo_loss(*[v[s] for v in a])[1] for s in (slice(0, 4), slice(4, 6))]
    close(sum(q['kl_sum'] for q in parts) / sum(q['tokens'] for q in parts), whole['kl_sum'] / whole['tokens'], 1e-5)


@eq('kl-v32-slope', 'The slope of the V3.2 term when the ratio is 1', tex=r'(x - \log x - 1) + (1 - x) = -\log x', kind='derived', source='our own, by the product rule; TRL documents the same effect', url='',
    matters='The setting changes the gradient even with one step for each batch, where every ratio is 1.', at='a-default-that-changes-the-method')
def _():
    close(-math.log(0.5), 0.693); close(1 - 0.5, 0.5, 1e-12)
    for ref, p in [(.3, .6), (.7, .2), (.5, .5)]:
        s0 = math.log(p); f = lambda s: math.exp(s - s0) * (ref / math.exp(s) - (math.log(ref) - s) - 1)
        close((f(s0 + 1e-5) - f(s0 - 1e-5)) / 2e-5, -math.log(ref / p), 1e-8)
    # averaged over the model's own tokens it is the slope of the exact KL; without the factor it is not
    z, r = [2., 1, 0, -1], softmax([0, 1, 2, 0]); kl = lambda z: sum(a * math.log(a / b) for a, b in zip(softmax(z), r)); p = softmax(z)
    exact = (kl([2 + 1e-5, 1, 0, -1]) - kl([2 - 1e-5, 1, 0, -1])) / 2e-5
    close(sum(p[o] * -math.log(r[o] / p[o]) * ((o == 0) - p[0]) for o in range(4)), exact, 1e-8)
    assert abs(sum(p[o] * (1 - r[o] / p[o]) * ((o == 0) - p[0]) for o in range(4)) - exact) > 0.01


@eq('slices', 'A mini-batch in slices', tex=r'L = \sum_{k} \frac{b_k}{b}\, L_k', kind='derived', source='our own; minir1/train.py, step 4', url='',
    matters='With wrong weights, a short last slice would count as much as a full one.', at='the-slices-add-up')
def _():
    close(3 / 4 * 2 + 1 / 4 * 6, 3, 1e-12); close((2 + 6) / 2, 4, 1e-12)
    rng = random.Random(7)
    for _ in range(20):
        (new, old, ref), A, n, mask = batch(rng); a = [T(new).log(), T(old).log(), T(ref).log(), T(A), mask]
        close(sum(grpo_loss(*[v[s] for v in a])[0].item() * w / 6 for s, w in [(slice(0, 4), 4), (slice(4, 6), 2)]), grpo_loss(*a)[0].item(), 1e-9)


@eq('grad-clip', 'Gradient clipping by the total size', tex=r'g \leftarrow g \times \min\Big(1,\ \frac{c}{\lVert g \rVert}\Big)', kind='standard', source='Pascanu et al. 2012, Algorithm 1', url='https://arxiv.org/abs/1211.5063',
    matters='One unusual batch could otherwise fill the running averages of the optimiser with a huge gradient.', at='two-limits-on-the-step')
def _():
    torch.manual_seed(1)
    for g in [T([3., 4.]), T([.3, .4])] + [torch.randn(5, dtype=D) * s for s in (.1, 1, 10)]:
        w = torch.nn.Parameter(torch.zeros_like(g)); w.grad = g.clone(); torch.nn.utils.clip_grad_norm_([w], 1.0)
        for a, b in zip(w.grad.tolist(), (g * min(1, 1 / math.sqrt((g ** 2).sum()))).tolist()): close(a, b, 1e-5)
    close(3 / 5, 0.6, 1e-12); close(4 / 5, 0.8, 1e-12)


@eq('adam-first', 'The first step of Adam forgets the size of the gradient', tex=r'\Delta w = -\eta\, \frac{g}{\sqrt{g^2} + \epsilon} \approx -\eta \times \text{sign}(g)', kind='derived', source='from Kingma and Ba 2014, Algorithm 1', url='https://arxiv.org/abs/1412.6980',
    matters='It makes the first update the wildest one, and gradient clipping does not stop it.', at='two-limits-on-the-step')
def _():
    def first(g, clip=None):
        w = torch.nn.Parameter(torch.zeros(len(g), dtype=D)); w.grad = T(g); o = torch.optim.AdamW([w], lr=3e-6, betas=(.9, .99), weight_decay=0.0)
        if clip: torch.nn.utils.clip_grad_norm_([w], clip)
        o.step(); return w.tolist()
    g = [.5, -.5, .0005, -.0005]
    for a, v in zip(first(g), g): close(a, -3e-6 * v / (abs(v) + 1e-8), 1e-15); close(a / -3e-6, math.copysign(1, v), 1e-4)
    for a, b in zip(first(g), first(g, 0.1)): close(a / 3e-6, b / 3e-6, 2e-4)
    close(first([1e-8])[0] / -3e-6, 0.5, 1e-6); close(first([1e-9])[0] / -3e-6, 1 / 11, 1e-6)      # tiny gradients move their weight less


@eq('standard-error', 'The luck in the gap between two scores', tex=[r'\text{SE} = \sqrt{\frac{p_0(1-p_0)}{n} + \frac{p_1(1-p_1)}{n}}',
    r'\text{SE} = \sqrt{\frac{0.165 \times 0.835}{200} + \frac{0.39 \times 0.61}{200}} = \sqrt{0.000689 + 0.001190} = 0.0433'],
    kind='standard', source='standard error of a difference of two proportions', url='https://en.wikipedia.org/wiki/Standard_error',
    matters='Without it, nobody can tell a real gain from a lucky set of questions.', at='is-the-gain-larger-than-the-noise')
def _():
    SE = lambda p, q, n: math.sqrt(p * (1 - p) / n + q * (1 - q) / n)
    close(.165 * .835 / 200, .000689, 5e-7); close(.39 * .61 / 200, .001190, 5.01e-7); close(SE(.165, .39, 200), .0433, 5e-5)
    for name, z in [('instruct', 5.2), ('base', -2.4)]:
        e = json.loads((R1 / f'results/r1_part8_eval_{name}.json').read_text()); p, q, n = e['before']['acc'], e['after']['acc'], e['before']['n']
        close((q - p) / SE(p, q, n), z, 0.05)
    pmf = lambda p, n: [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]     # every outcome of two small tests
    a, b, n = pmf(.2, 12), pmf(.5, 12), 12
    close(math.sqrt(sum(x * y * ((j - i) / n - .3) ** 2 for i, x in enumerate(a) for j, y in enumerate(b))), SE(.2, .5, n), 1e-9)


@eq('chain', 'From the slopes of the tokens to the gradient of the weights', tex=r'\nabla_\theta L = \sum_{i,t} \frac{\partial L}{\partial s_{i,t}}\, \nabla_\theta s_{i,t}',
    kind='standard', source='the chain rule', url='https://en.wikipedia.org/wiki/Chain_rule',
    matters='All tokens share the weights, so the push on one token does not decide alone where its probability goes.', at='the-slope-what-one-training-step-feels')
def _():
    torch.manual_seed(0); W = torch.randn(3, 4, dtype=D, requires_grad=True); first = torch.randn(3, dtype=D)
    X = torch.randn(2, 4, 3, dtype=D); X[:, 0] = first; ids = torch.tensor([[1, 0, 2, 2], [1, 3, 0, 2]]); mask = T([[1, 1, 0, 0], [1, 1, 1, 1]])
    s = torch.log_softmax(X @ W, -1).gather(-1, ids[..., None])[..., 0]
    L = grpo_loss(s, s.detach(), s.detach(), T([1, -1]), mask)[0]
    gs, gW = torch.autograd.grad(L, [s, W], retain_graph=True); total = torch.zeros_like(W)
    for i in range(2):
        for t in range(4): total = total + gs[i, t] * torch.autograd.grad(s[i, t], W, retain_graph=True)[0]
    assert (total - gW).abs().max() < 1e-12 and gW.abs().max() > 1e-3
    close(2 * (gs[0, 0] + gs[1, 0]).item(), -1 / 4, 1e-12)            # the shared first word, answers of 2 and 4 tokens


@eq('paired-error', 'The luck in the gap when both scores use the same questions', tex=r'\text{SE}_{\text{paired}} = \sqrt{\frac{W + F - (W-F)^2/n}{n\,(n-1)}}',
    kind='derived', source='the sample variance of the change of each question', url='',
    matters='Both scores use the same 200 questions, so this one is the right size of the luck.', at='is-the-gain-larger-than-the-noise')
def _():
    SE = lambda W, F, n: math.sqrt((W + F - (W - F) ** 2 / n) / (n * (n - 1)))
    for W, F, n in [(9, 4, 40), (3, 5, 11), (45, 0, 200)]:
        d = [1] * W + [-1] * F + [0] * (n - W - F); m = sum(d) / n
        close(SE(W, F, n), math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1) / n), 1e-12)
    def saved(name):
        e = json.loads((R1 / f'results/r1_part8_eval_{name}.json').read_text()); n = e['before']['n']
        pairs = [(a['acc'], b['acc']) for a, b in zip(e['out_before'], e['out_after'])]
        return [sum(p == q for p in pairs) for q in [(0, 1), (1, 0), (1, 1)]] + [round(e['before']['acc'] * n), round(e['after']['acc'] * n), n]
    W, F, stay, r0, r1, n = saved('instruct'); assert (W, F, stay, r0, r1, n) == (9, 4, 3, 33, 78, 200)
    close(SE(W, F, 40), .089, 5e-4); lo, hi = SE(45 + 4, 4, n), SE(45 + 30, 30, n)
    close(lo, .033, 5e-4); close(hi, .049, 5e-4); close(.225 / hi, 4.6, .05); close(.225 / lo, 6.9, .05)
    W, F, stay, r0, r1, n = saved('base'); assert r0 - r1 == 12      # F = W + 12; W can be at most the right answers after, minus those that stayed
    close(.06 / SE(W, W + 12, n), 3.6, .05); close(.06 / SE(r1 - stay, r1 - stay + 12, n), 2.3, .06)


@eq('rollout-budget', 'The most tokens one rollout may write', tex=[], kind='count', source='DeepSeek-R1, later version, §2.1; our config', url=LONG,
    matters='It says how far a laptop run is from the real one, before any talk of the method.', at='what-the-laptop-could-and-could-not-do')
def _():
    assert 27900 < 8192 * 32768 / (32 * 300) < 28000; assert 8192 == 16 * 32 * 16; close(159.795 / 115.125 - 1, 0.39, 0.005); close(147.1 / 114.7 - 1, 0.28, 0.005); assert 10400 // 16 == 650


@eq('huge-ratio', 'One token that makes half of a loss', tex=[], kind='count', source='results/r1_part8_ratio_stdout.txt', url='',
    matters='A loss of 64.7 looks like a bug until its largest tokens are traced.', at='why-is-this-loss-647')
def _():
    log = (R1 / 'results/r1_part8_ratio_stdout.txt').read_text()
    top = re.findall(r'answer (\d), token 1 \' First\': advantage ([-+.\d]+), .*?after step 1 ([\de.-]+), after step 2 ([\d.]+), ratio ([\de.+]+)', log)
    assert len(top) == 3
    for i, a, p1, p2, rho in top: close(float(p2) / float(p1) / float(rho), 1, 0.01); assert float(a) < 0
    close(float(top[0][4]) * 1.2246 / 96 / 8, 36.85, 0.01)
    close(sum(float(x[4]) * -float(x[1]) / 96 / 8 for x in top), 64.63, 0.05)
