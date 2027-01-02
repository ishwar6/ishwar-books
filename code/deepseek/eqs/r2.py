"""The equations of code/papers/deepseek-r1/part2.md: from REINFORCE to GRPO, R1 Equations 1 to 3.
Expectations are taken by listing every case, gradients are checked against finite differences, identities at random inputs.
    ~/.venvs/attn/bin/python code/deepseek/eqs/bench.py r2"""
import itertools, math
import numpy as np
import sympy as sp
from bench import eq, close

R1 = 'https://arxiv.org/abs/2501.12948v1'
DSM = 'https://arxiv.org/abs/2402.03300'
PPO = 'https://arxiv.org/abs/1707.06347'
GAE = 'https://arxiv.org/abs/1506.02438'
KLN = 'http://joschu.net/blog/kl-approx.html'
WIL = 'https://link.springer.com/article/10.1007/BF00992696'
rng = lambda s=0: np.random.default_rng(s)


def softmax(z):
    e = np.exp(z - np.max(z)); return e / e.sum()


def num_grad(f, z, h=1e-5):
    """Central differences: the slope of f for every weight, with no formula from the article."""
    z = np.asarray(z, float)
    return np.array([(f(z + h * e) - f(z - h * e)) / (2 * h) for e in np.eye(len(z))])


def glog(z, a):
    """Gradient of log pi(a), by finite differences."""
    return num_grad(lambda v: math.log(softmax(v)[a]), z)


sig = lambda z: 1 / (1 + math.exp(-z))
logit = lambda p: math.log(p / (1 - p))
clip = lambda r, e: min(max(r, 1 - e), 1 + e)
term = lambda r, A, e: min(r * A, clip(r, e) * A)
kl = lambda p, q: float(np.sum(p * np.log(p / q)))
k3 = lambda x: x - math.log(x) - 1


def adv(r, ddof=0):
    r = np.asarray(r, float); return (r - r.mean()) / r.std(ddof=ddof)


# ------------------------------------------------------------------ page 1: the policy gradient
@eq('r2-average-reward', 'The average reward of the model',
    tex=r'J(\theta) = \sum_{o} \pi_\theta(o \mid q)\, r(o)', kind='standard', source='Williams (1992), the performance measure E{r | W}', url=WIL,
    matters='It is the number that training should raise; without it there is nothing to take a gradient of.', at='from-a-score-to-a-gradient')
def _():
    p, r = softmax(np.array([.3, -1., .8])), np.array([0., 1., .5])
    draws = rng().choice(3, 400_000, p=p)            # let the model write answers and average their rewards
    close(r[draws].mean(), float(p @ r), 3e-3)
    close(0.2 * 1 + 0.8 * 0, 0.2)                     # the two-answer model: J = p


@eq('r2-log-trick', 'The log puts the chance back in front',
    tex=r'\nabla_\theta\, \pi_\theta(o \mid q) = \pi_\theta(o \mid q)\, \nabla_\theta \log \pi_\theta(o \mid q)',
    kind='standard', source='Williams (1992), proof of Theorem 1 (Appendix A)', url=WIL,
    matters='Without it the gradient is not an average over sampled answers, and nobody can list all answers.', at='from-a-score-to-a-gradient')
def _():
    for s in range(20):
        z = rng(s).normal(size=5)
        for a in range(5):
            left = num_grad(lambda v: softmax(v)[a], z)
            assert np.allclose(left, softmax(z)[a] * glog(z, a), atol=1e-8)


@eq('r2-reinforce', 'The policy gradient (REINFORCE)',
    tex=[r'\nabla_\theta J = \sum_{o} \pi_\theta(o \mid q)\, r(o)\, \nabla_\theta \log \pi_\theta(o \mid q) \;\approx\; \frac{1}{N}\sum_{i=1}^{N} r(o_i)\, \nabla_\theta \log \pi_\theta(o_i \mid q)',
         r'0.2 \times 1 \times 0.8 \;+\; 0.8 \times 0 \times (-0.2) = 0.16'],
    kind='standard', source='Williams (1992), Theorem 1', url=WIL,
    matters='It lets a score that has no gradient, such as right or wrong, change the weights of a network.', at='from-a-score-to-a-gradient', main=True)
def _():
    for s in range(20):
        g = rng(s); z, r = g.normal(size=4), g.normal(size=4)
        exact = num_grad(lambda v: float(softmax(v) @ r), z)
        assert np.allclose(exact, sum(softmax(z)[a] * r[a] * glog(z, a) for a in range(4)), atol=1e-8)
    # the estimate is fair: every ordered pair of samples, weighted by its chance, averages to the exact gradient
    p = softmax(z); G = [glog(z, a) for a in range(4)]
    mean = sum(p[a] * p[b] * (r[a] * G[a] + r[b] * G[b]) / 2 for a in range(4) for b in range(4))
    assert np.allclose(mean, exact, atol=1e-8)
    # the two-answer model, one weight
    z0, h = logit(0.2), 1e-5
    close((sig(z0 + h) - sig(z0 - h)) / (2 * h), 0.16)
    up = (math.log(sig(z0 + h)) - math.log(sig(z0 - h))) / (2 * h); dn = (math.log(1 - sig(z0 + h)) - math.log(1 - sig(z0 - h))) / (2 * h)
    close(up, 0.8); close(dn, -0.2)
    close(sig(z0) * 1 * up + (1 - sig(z0)) * 0 * dn, 0.16)


@eq('r2-baseline', 'A baseline takes away nothing on average',
    tex=r'\sum_{o} \pi_\theta(o \mid q)\, b\, \nabla_\theta \log \pi_\theta(o \mid q) = b \sum_{o} \nabla_\theta\, \pi_\theta(o \mid q) = b\, \nabla_\theta \sum_{o} \pi_\theta(o \mid q) = b\, \nabla_\theta 1 = 0',
    kind='standard', source='Williams (1992), Theorem 1: (r - b) times the gradient of the log is unbiased', url=WIL,
    matters='It allows "better than usual" in place of the raw reward, which cuts the noise of the updates.', at='the-baseline-why-it-is-allowed-and-why-it-helps')
def _():
    for s in range(20):
        g = rng(s); z, b = g.normal(size=5), g.normal() * 5
        assert np.allclose(sum(softmax(z)[a] * b * glog(z, a) for a in range(5)), 0, atol=1e-7)
        # the condition matters: a "baseline" that depends on the answer does change the average
        bad = g.normal(size=5); assert abs(sum(softmax(z)[a] * bad[a] * glog(z, a) for a in range(5))).max() > 1e-3
    p, slope, r = np.array([.2, .8]), np.array([.8, -.2]), np.array([1., 0.])
    def stats(b):
        x = (r - b) * slope; m = float(p @ x); return m, float(p @ (x - m) ** 2)
    close(stats(0)[0], 0.16); close(stats(.2)[0], 0.16); close(stats(0)[1], 0.1024); close(stats(.2)[1], 0.0576)
    close(.2 * .8 * .8, .128); close(.8 * -.2 * -.2, .032)
    close(100 * (1 - stats(.2)[1] / stats(0)[1]), 44, .5)
    p, slope = np.array([.8, .2]), np.array([.2, -.8])                  # not a law: here the average reward adds noise
    close(stats(0)[1], .0064); close(stats(.8)[1], .0576); close(stats(.8)[0], stats(0)[0], 1e-12)
    z = logit(.2); close(math.exp(-z) / (1 + math.exp(-z)) ** 2, .16)


@eq('r2-gae', 'The advantage of PPO (generalized advantage estimation)',
    tex=r'\delta_t = r_t + \gamma V_{t+1} - V_t, \qquad A_t = \sum_{l=0}^{T-t} (\gamma\lambda)^l\, \delta_{t+l}',
    kind='paper', source='Schulman et al. (2015), GAE, Eq. 16; PPO, Eq. 11 and 12', url=GAE,
    matters='It is how PPO turns the guesses of a second network into a push for each token; GRPO removes it.', at='ppo-and-its-critic')
def _():
    # the definition of GAE: a (1-lambda) weighted average of the k-step estimates, compared with the short sum
    def gae(r, V, t, g, l):
        d = [r[i] + g * V[i + 1] - V[i] for i in range(len(r))]
        return sum((g * l) ** (i - t) * d[i] for i in range(t, len(r)))
    def kstep(r, V, t, g, k): return sum(g ** i * r[t + i] for i in range(k)) + g ** k * V[t + k] - V[t]
    for s in range(20):
        q = rng(s); T = 6; r, V = q.normal(size=T), np.append(q.normal(size=T), 0.); g, l = q.uniform(.5, 1), q.uniform(0, .95)
        for t in range(T):
            n = T - t    # after the end every longer estimate equals the n-step one, so it takes the rest of the weight
            avg = (1 - l) * sum(l ** (k - 1) * kstep(r, V, t, g, k) for k in range(1, n)) + l ** (n - 1) * kstep(r, V, t, g, n)
            assert abs(avg - gae(r, V, t, g, l)) < 1e-9
    close(gae([0, 0, 1], [.5, .6, .3, 0], 0, 1, .95), 0.447)


@eq('r2-gae-one', 'With lambda = 1 the critic is a plain baseline',
    tex=r'A_t = (V_{t+1} - V_t) + (V_{t+2} - V_{t+1}) + \dots + (r - V_T) = r - V_t',
    kind='paper', source='Schulman et al. (2015), GAE, Eq. 18, with gamma = 1 and one final reward', url=GAE,
    matters='It shows that PPO and GRPO do the same thing, reward minus baseline, with a different baseline.', at='ppo-and-its-critic')
def _():
    for s in range(20):
        V = list(rng(s).normal(size=7)); r = rng(s + 99).normal()
        for t in range(7):
            jumps = [V[i + 1] - V[i] for i in range(t, 6)] + [r - V[6]]
            assert abs(sum(jumps) - (r - V[t])) < 1e-12
    V = [.5, .6, .3]; j = [V[1] - V[0], V[2] - V[1], 1 - V[2]]
    for a, b in zip(j, [.1, -.3, .7]): close(a, b)
    close(sum(j), .5)


@eq('r2-memory', 'The memory of PPO and of GRPO', tex=[], kind='count', source='Our count: 16 bytes for each trained parameter, 2 for each frozen one', url='',
    matters='The critic of a model as large as V3 alone would fill 135 GPUs of 80 GB.', at='ppo-and-its-critic')
def _():
    trained, frozen = 2 + 2 + 4 + 4 + 4, 2           # bf16 weights and gradients, fp32 master weights and two Adam moments
    close(7 * (2 * trained + 2 * frozen), 252); close(7 * (trained + frozen), 126); close(7 * trained, 112)
    close(671 * trained, 10736); close(671 * (2 * trained + 2 * frozen), 24156); close(math.ceil(671 * trained / 80), 135)


# ------------------------------------------------------------------ page 2: Equation 1
def J_eq1(rho, A, x, eps, beta):
    """Equation 1 for one group, one ratio for each answer; x = pi_ref / pi_theta."""
    return sum(term(p, a, eps) - beta * k3(v) for p, a, v in zip(rho, A, x)) / len(A)


@eq('r2-eq1', 'The GRPO objective, as R1 prints it',
    tex=r'''\mathcal{J}_{GRPO}(\theta) = \mathbb{E}\Big[q \sim P(Q),\ \{o_i\}_{i=1}^{G} \sim \pi_{\theta_{old}}(O \mid q)\Big]
\frac{1}{G}\sum_{i=1}^{G}\left( \min\!\left( \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)} A_i,\ \text{clip}\!\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)}, 1-\varepsilon, 1+\varepsilon\right) A_i \right) - \beta\, \mathbb{D}_{KL}\!\left(\pi_\theta \,\|\, \pi_{ref}\right) \right)''',
    kind='paper', source='DeepSeek-R1 v1, Eq. 1', url=R1,
    matters='It is the whole training rule of R1-Zero in one line: raise the better answers, in small steps, with a pull toward a reference.', at='equation-1-term-by-term', main=True)
def _():
    # the worked group of the third page
    rho, A = [1.3, .9, .7, 1.1], adv([1, 0, 0, 1])
    parts = [term(p, a, .2) for p, a in zip(rho, A)]
    for got, say in zip(parts, [1.2, -.9, -.8, 1.1]): close(got, say)
    close(sum(parts) / 4, .15)
    ks = [k3(1 / p) for p in rho]
    for got, say in zip(ks, [.0316, .0058, .0719, .0044]): close(got, say, 6e-5)
    close(sum(ks) / 4, .0284, 6e-5); close(.04 * sum(ks) / 4, .0011, 6e-5); close(J_eq1(rho, A, [1 / p for p in rho], .2, .04), .1489, 6e-5)
    close(.001 * sum(ks) / 4, .00003, 6e-6)
    # at the first step the value is 0 but the gradient is the policy gradient with the advantages as weights
    z = rng(3).normal(size=5); old = softmax(z); ans = [0, 3, 1, 1]; A = adv([1, 0, 0, 1])
    f = lambda v: J_eq1([softmax(v)[a] / old[a] for a in ans], A, [old[a] / softmax(v)[a] for a in ans], .2, .04)
    close(f(z), 0, 1e-9)
    want = sum(a * glog(z, o) for a, o in zip(A, ans)) / 4
    assert np.allclose(num_grad(f, z), want, atol=1e-7) and abs(want).max() > .05


@eq('r2-importance', 'Importance sampling: old answers, new model',
    tex=[r'J(\theta) = \sum_{o} \pi_\theta(o \mid q)\, r(o) = \sum_{o} \pi_{\theta_{old}}(o \mid q)\, \frac{\pi_\theta(o \mid q)}{\pi_{\theta_{old}}(o \mid q)}\, r(o)',
         r'\rho_i = \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)}',
         r'0.20 \times 1.25 \times 1 \;+\; 0.80 \times 0.9375 \times 0 = 0.25'],
    kind='paper', source='The ratio: PPO, §3, and R1 v1, Eq. 1; the derivation is the standard one of importance sampling', url=PPO,
    matters='Long answers are slow to sample; the ratio lets one batch serve several updates without describing the wrong model.',
    at='the-ratio-how-much-more-likely-is-this-answer-now', main=True)
def _():
    for s in range(20):
        g = rng(s); new, old, r = softmax(g.normal(size=6)), softmax(g.normal(size=6)), g.normal(size=6)
        rho = np.exp(np.log(new) - np.log(old))       # as the code computes it
        close(float(old @ (rho * r)), float(new @ r), 1e-12); close(float(old @ rho), 1, 1e-12)
    draws = rng(1).choice(6, 400_000, p=old)         # sampled from the OLD model, weighed for the new one
    close(float((rho * r)[draws].mean()), float(new @ r), 1e-2)
    # two tokens must both be right, 0.5 to 0.6 each: one token's ratio is not enough, the product is exact
    both = lambda weight: sum(.25 * weight(a, b) * (a and b) for a in (0, 1) for b in (0, 1)); ra = lambda v: (.6 if v else .4) / .5
    close(both(lambda a, b: ra(a)), .30); close(both(lambda a, b: ra(a) * ra(b)), .36)
    close(.25 / .2, 1.25); close(.75 / .8, .9375); close(.2 * 1.25 * 1 + .8 * .9375 * 0, .25)
    close(.6 / .2, 3); close(.4 / .8, .5); close(2 * 3 / (2 * 3 + 8 * .5), .6)     # two answers of ten carry 60%


@eq('r2-ratio-slope', 'The gradient of the ratio is the policy gradient at ratio 1',
    tex=r'\nabla_\theta\, \rho_i = \frac{\nabla_\theta\, \pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)} = \rho_i\, \nabla_\theta \log \pi_\theta(o_i \mid q)',
    kind='derived', source='Our derivation; PPO, §3, states that the objectives agree to first order at ratio 1', url=PPO,
    matters='It ties Equation 1 to REINFORCE: the first step on a batch has the form of REINFORCE, with the group advantage as the weight.', at='the-ratio-how-much-more-likely-is-this-answer-now')
def _():
    for s in range(20):
        g = rng(s); z, old = g.normal(size=5), softmax(g.normal(size=5))
        for a in range(5):
            assert np.allclose(num_grad(lambda v: softmax(v)[a] / old[a], z), softmax(z)[a] / old[a] * glog(z, a), atol=1e-6)


@eq('r2-clip', 'The clip and the min as two simple cases',
    tex=r'\min\!\big(\rho A,\ \text{clip}(\rho, 1-\varepsilon, 1+\varepsilon)\, A\big) = \begin{cases} A \cdot \min(\rho,\ 1+\varepsilon) & \text{if } A > 0 \\ A \cdot \max(\rho,\ 1-\varepsilon) & \text{if } A < 0 \\ 0 & \text{if } A = 0 \end{cases}',
    kind='derived', source='Left side: PPO, Eq. 7. The two cases are our derivation (PPO shows them in its Figure 1)', url=PPO,
    matters='Without the clip one lucky batch can move a probability very far; without the min, mistakes would be forgiven too.',
    at='the-clip-and-the-min-no-reward-for-a-large-step', main=True)
def _():
    g = rng()
    for _ in range(20_000):
        r, A, e = g.uniform(0, 3), g.normal(), g.uniform(.01, .99)
        want = A * min(r, 1 + e) if A > 0 else A * max(r, 1 - e)
        assert abs(term(r, A, e) - want) < 1e-12 and term(r, A, e) <= r * A + 1e-12      # and it is a lower bound
    assert term(1.7, 0, .2) == 0
    close(term(.5, -1, .2), -.8); close(term(1.3, -1, .2), -1.3)
    # the table of the article: value and slope for a good and a bad answer
    h = 1e-6; slope = lambda r, A: (term(r + h, A, .2) - term(r - h, A, .2)) / (2 * h)
    for r, a, b, c, d in [(.5, .5, 1, -.8, 0), (.7, .7, 1, -.8, 0), (.9, .9, 1, -.9, -1), (1., 1., 1, -1., -1), (1.1, 1.1, 1, -1.1, -1), (1.3, 1.2, 0, -1.3, -1), (1.5, 1.2, 0, -1.5, -1)]:
        close(term(r, 1, .2), a); close(slope(r, 1), b); close(term(r, -1, .2), c); close(slope(r, -1), d)
    assert all(term(r, -1, 10) == -r for r in np.linspace(0, 20, 50))    # epsilon 10: the lower end, -9, never acts
    close(term(12, 1, 10), 11)


# a tiny language model for the per-token equations: the next token depends on the last one, two weights tables
def chain(theta, toks):
    """log-probabilities of each token; theta is (4, 3): row 0 starts the answer, rows 1 to 3 follow token 0 to 2."""
    th = theta.reshape(4, 3); prev, out = 0, []
    for t in toks: out.append(math.log(softmax(th[prev])[t])); prev = t + 1
    return np.array(out)


@eq('r2-per-token', 'The GRPO objective for each token, as the code computes it',
    tex=r'\mathcal{J}_{GRPO}(\theta) = \mathbb{E}\left[ \frac{1}{G}\sum_{i=1}^{G} \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \Big( \min\!\big(\rho_{i,t} A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\, A_i\big) - \beta\, \mathbb{D}_{KL}\!\left(\pi_\theta \,\|\, \pi_{ref}\right) \Big) \right], \qquad \rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,<t})}',
    kind='paper', source='DeepSeekMath, Eq. 3, with the token advantage of its §4.1.2', url=DSM,
    matters='A clip on the whole answer would cut almost every long answer; a clip on each token does not.', at='the-papers-ratio-is-for-a-whole-answer-code-uses-tokens', main=True)
def _():
    import pathlib, sys, torch
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'papers/deepseek-r1'))
    from r1_part2_grpo import grpo_loss, group_advantages
    g = rng(5); lens = [6, 4, 5, 3]; new, old, ref = (np.log(g.uniform(.05, .95, size=(4, 6))) for _ in range(3))
    old, ref = new + .3 * g.normal(size=(4, 6)), new + .2 * g.normal(size=(4, 6)); A = adv([1, 0, 0, 1])
    J = 0                                             # the equation, written as its two sums
    for i, n in enumerate(lens):
        J += sum(term(math.exp(new[i, t] - old[i, t]), A[i], .2) - .04 * k3(math.exp(ref[i, t] - new[i, t])) for t in range(n)) / n / 4
    mask = np.array([[t < n for t in range(6)] for n in lens], float)
    T = lambda a: torch.tensor(a, dtype=torch.float64)
    close(-grpo_loss(T(new), T(old), T(ref), T(A), T(mask), .2, .04).item(), J, 1e-10)       # the code of the article
    close(1.01 ** 300, 19.79, 5e-3); close(.99 ** 300, .04904, 5e-6); close(1.01 ** 1000, 20960, 5); close(1.1 ** 2, 1.21)
    close((term(1.5, 1, .2) + term(.9, 1, .2)) / 2, 1.05); close(term((1.5 + .9) / 2, 1, .2), 1.2)   # clip first, then average


@eq('r2-token-sum', 'The gradient of a whole answer is a sum over its tokens',
    tex=r'\nabla_\theta \log \pi_\theta(o_i \mid q) = \sum_{t=1}^{|o_i|} \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})',
    kind='derived', source='The chain rule of probability; the length effect: Liu et al. (2025), §3.1', url='https://arxiv.org/abs/2503.20783',
    matters='It shows what the mean over tokens changes: with all else equal, a token of a long wrong answer is punished less.', at='the-papers-ratio-is-for-a-whole-answer-code-uses-tokens')
def _():
    th = rng(2).normal(size=12); toks = [1, 0, 2, 2, 1]; old = chain(th, toks)
    # the chances of all answers of three tokens add up to 1, so the product is a real distribution
    close(sum(math.exp(chain(th, w).sum()) for w in itertools.product(range(3), repeat=3)), 1, 1e-9)
    whole = num_grad(lambda v: math.exp(chain(v, toks).sum() - old.sum()), th)                 # the ratio of the whole answer
    parts = sum(num_grad(lambda v, t=t: chain(v, toks)[t], th) for t in range(5))
    mean = num_grad(lambda v: float(np.exp(chain(v, toks) - old).mean()), th)                  # the per-token form
    assert np.allclose(whole, parts, atol=1e-7) and np.allclose(mean, parts / 5, atol=1e-7)
    close((1 / 400) / (1 / 100), .25)
    close(np.mean([2, -1]), .5); close(np.mean([2 / 4, -1 / 1]), -.25)          # two answers, 4 tokens and 1 token


# ------------------------------------------------------------------ page 2: Equation 2
PI, REF = np.array([.5, .2, .15, .1, .05]), np.array([.4, .3, .1, .1, .1])


@eq('r2-k3', 'Equation 2: a KL estimate for one sample',
    tex=r'k_3(x) = x - \log x - 1, \qquad x = \frac{\pi_{ref}(o)}{\pi_\theta(o)}',
    kind='paper', source='DeepSeek-R1 v1, Eq. 2; DeepSeekMath, Eq. 4; from Schulman (2020)', url=KLN,
    matters='The exact KL is a sum over every possible answer; this needs only the answers that were sampled anyway.',
    at='equation-2-a-kl-that-is-never-negative', main=True)
def _():
    for x, a, b in [(.25, 1.3863, .6363), (.5, .6931, .1931), (.9, .1054, .0054), (1, 0, 0), (1.1, -.0953, .0047), (2, -.6931, .3069), (4, -1.3863, 1.6137)]:
        close(-math.log(x), a, 6e-5); close(k3(x), b, 6e-5)
    x = REF / PI; v1, v3 = -np.log(x), x - np.log(x) - 1
    sd = lambda v: math.sqrt(PI @ (v - PI @ v) ** 2)
    close(sd(v1), .3213, 3e-3); close(sd(v3), .0659, 1e-3); close(float(PI @ (v1 < 0)), .25)       # exact spreads next to the sampled ones
    p, q = np.array([.98, .02]), np.array([.5, .5]); y = q / p                                    # "not a law": here k3 spreads more
    s = lambda v: math.sqrt(p @ (v - p @ v) ** 2); assert s(y - np.log(y) - 1) > s(-np.log(y))


@eq('r2-k3-unbiased', 'The average of k3 is the KL',
    tex=r'\sum_{o} \pi_\theta(o)\left(\frac{\pi_{ref}(o)}{\pi_\theta(o)} - 1 - \log\frac{\pi_{ref}(o)}{\pi_\theta(o)}\right) = \underbrace{\sum_{o} \pi_{ref}(o)}_{=\,1} - \underbrace{\sum_{o} \pi_\theta(o)}_{=\,1} + \sum_{o} \pi_\theta(o) \log\frac{\pi_\theta(o)}{\pi_{ref}(o)} = \mathbb{D}_{KL}(\pi_\theta \,\|\, \pi_{ref})',
    kind='derived', source='Our steps; the claim: DeepSeekMath, §4.1.1, and Schulman (2020)', url=KLN,
    matters='A cheap estimate is only useful if it is right on average; this also shows that the samples must come from the policy.',
    at='equation-2-a-kl-that-is-never-negative')
def _():
    for s in range(50):
        g = rng(s); p, q, other = (softmax(g.normal(size=8) * 2) for _ in range(3))
        v = np.array([k3(b / a) for a, b in zip(p, q)])
        close(float(p @ v), kl(p, q), 1e-9)
        assert abs(float(other @ v) - kl(p, q)) > 1e-4         # samples of another model give another number
    p, half = np.array([.2, .8]), np.array([.5, .5]); old = float(half @ np.array([k3(b / a) for a, b in zip(p, half)]))
    close(kl(p, half), .193); close(old, .339); close(100 * (old / kl(p, half) - 1), 76, .5)
    close(float(PI @ np.array([k3(b / a) for a, b in zip(PI, REF)])), .05664, 6e-6); close(kl(PI, REF), .05664, 6e-6)


@eq('r2-k3-positive', 'Why k3 is never negative',
    tex=r'k_3\'(x) = 1 - \frac{1}{x}, \qquad k_3(1) = 1 - \log 1 - 1 = 0'.replace("\\'", "'"),
    kind='derived', source='Our derivation; Schulman (2020) uses the same fact, log x is at most x - 1', url=KLN,
    matters='A penalty that can be negative would sometimes pay a token for moving away from the reference.', at='equation-2-a-kl-that-is-never-negative')
def _():
    x = sp.symbols('x', positive=True); f = x - sp.log(x) - 1
    assert sp.simplify(sp.diff(f, x) - (1 - 1 / x)) == 0 and f.subs(x, 1) == 0
    assert sp.solve(sp.diff(f, x), x) == [1] and sp.diff(f, x, 2).subs(x, 1) > 0
    assert min(k3(v) for v in np.exp(np.linspace(-12, 12, 100_001))) >= 0
    close(1 - math.log(2), .307)


@eq('r2-k3-small', 'k1 and k3 close to the reference',
    tex=r'k_1(1+u) \approx -u, \qquad k_3(1+u) \approx \tfrac{1}{2}u^2', kind='derived', source='Our derivation, the series of the logarithm', url='',
    matters='It explains the low noise: near the reference one value of k3 is tiny, while k1 jumps to both sides.', at='equation-2-a-kl-that-is-never-negative')
def _():
    u = sp.symbols('u')
    assert sp.series(-sp.log(1 + u), u, 0, 2).removeO() == -u and sp.series(1 + u - sp.log(1 + u) - 1, u, 0, 3).removeO() == u ** 2 / 2
    for v in np.linspace(-.1, .1, 41):
        if v: assert abs(k3(1 + v) / (v * v / 2) - 1) < .08 and abs(-math.log(1 + v) / -v - 1) < .06
    close(-math.log(1.1), -.0953, 6e-5); close(k3(1.1), .0047, 6e-5); close(.1 / (.1 ** 2 / 2), 20)


@eq('r2-k3-gradient', 'The gradient of k3 belongs to the swapped KL',
    tex=r'\nabla_\theta\, k_3 = (1 - x)\, \nabla_\theta \log \pi_\theta(o), \qquad \sum_{o} \pi_\theta(o)\, (1 - x)\, \nabla_\theta \log \pi_\theta(o) = -\sum_{o} \pi_{ref}(o)\, \nabla_\theta \log \pi_\theta(o) = \nabla_\theta\, \mathbb{D}_{KL}(\pi_{ref} \,\|\, \pi_\theta)',
    kind='derived', source='Our derivation; DeepSeek-V3.2, §3.1, reports the biased gradient and Eq. 7 repairs it', url='https://arxiv.org/abs/2512.02556',
    matters='Far from the reference the term pulls with the wrong force, which DeepSeek-V3.2 later had to correct.',
    at='the-gradient-of-equation-2-is-a-different-kl')
def _():
    for s in range(20):
        g = rng(s); z, q = g.normal(size=5), softmax(g.normal(size=5)); p = softmax(z)
        one = [num_grad(lambda v, a=a: k3(q[a] / softmax(v)[a]), z) for a in range(5)]       # samples fixed, as in training
        for a in range(5): assert np.allclose(one[a], (1 - q[a] / p[a]) * glog(z, a), atol=1e-6)
        avg = sum(p[a] * one[a] for a in range(5))
        assert np.allclose(avg, num_grad(lambda v: kl(q, softmax(v)), z), atol=1e-6)
        true = num_grad(lambda v: kl(softmax(v), q), z); assert not np.allclose(avg, true, atol=1e-3)
        fixed = sum(p[a] * num_grad(lambda v, a=a: softmax(v)[a] / p[a] * k3(q[a] / softmax(v)[a]), z) for a in range(5))
        assert np.allclose(fixed, true, atol=1e-6)                                            # V3.2: times the ratio
    def two(p, q, h=1e-5):
        K = lambda a, b: a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b)); z = logit(p)
        d = lambda f: (f(sig(z + h)) - f(sig(z - h))) / (2 * h)
        est = p * d(lambda v: k3(q / v)) + (1 - p) * d(lambda v: k3((1 - q) / (1 - v)))
        return d(lambda v: K(v, q)), est
    close(two(.2, .5)[0], -.222); close(two(.2, .5)[1], -.3); close(two(.45, .5)[0], -.0497, 6e-5); close(two(.45, .5)[1], -.05, 6e-5)


@eq('r2-k3-repaired', 'The ratio repairs the gradient of k3',
    tex=r'\nabla_\theta (\rho\, k_3) = \rho\, k_3\, \nabla_\theta \log \pi_\theta(o) + \rho\, (1 - x)\, \nabla_\theta \log \pi_\theta(o) = \rho\, (-\log x)\, \nabla_\theta \log \pi_\theta(o)',
    kind='derived', source='Our derivation for DeepSeek-V3.2, §3.1, Eq. 7', url='https://arxiv.org/abs/2512.02556',
    matters='With the ratio in front, the KL term pulls with the right force on average, also for tokens of the old policy.',
    at='the-gradient-of-equation-2-is-a-different-kl')
def _():
    for s in range(20):
        g = rng(s); z, q = g.normal(size=4), softmax(g.normal(size=4)); p = softmax(z)
        for old in (softmax(g.normal(size=4)), p):    # an older policy, and the case of ratio 1
            one = [num_grad(lambda v, a=a: softmax(v)[a] / old[a] * k3(q[a] / softmax(v)[a]), z) for a in range(4)]
            for a in range(4): assert np.allclose(one[a], p[a] / old[a] * -math.log(q[a] / p[a]) * glog(z, a), atol=1e-6)
            assert np.allclose(sum(old[a] * one[a] for a in range(4)), num_grad(lambda v: kl(softmax(v), q), z), atol=1e-6)


@eq('r2-ppo-kl', 'The KL penalty inside the reward of PPO',
    tex=r'r_t = r_\varphi(q, o_{\le t}) - \beta \log\frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{ref}(o_t \mid q, o_{<t})}',
    kind='paper', source='DeepSeekMath, Eq. 2', url=DSM,
    matters='PPO adds these fees over the answer, so a long chain of thought pays more than a short one.', at='why-the-kl-goes-into-the-loss-not-into-the-reward')
def _():
    # the summed fee is, on average, beta times the KL of whole answers: list every answer of n tokens
    a, b = rng(1).normal(size=12), rng(2).normal(size=12); fee = {}
    for n in (1, 2, 4):
        words = list(itertools.product(range(3), repeat=n)); P = np.array([math.exp(chain(a, w).sum()) for w in words]); Q = np.array([math.exp(chain(b, w).sum()) for w in words])
        fee[n] = float(sum(p * (chain(a, w) - chain(b, w)).sum() for p, w in zip(P, words))); close(fee[n], kl(P, Q), 1e-9)
    assert fee[1] < fee[2] < fee[4]
    close(500 * .0001, .05); close(10_000 * .0001, 1.0)


# ------------------------------------------------------------------ page 3: Equation 3
@eq('r2-eq3', 'The advantage of one answer in its group',
    tex=[r'A_i = \frac{r_i - \text{mean}}{\text{std}}, \qquad \text{mean} = \frac{1}{G}\sum_{j=1}^{G} r_j, \qquad \text{std} = \sqrt{\frac{1}{G}\sum_{j=1}^{G} (r_j - \text{mean})^2}',
         r'A_1 = \frac{1 - 0.5}{0.5} = +1, \qquad A_2 = \frac{0 - 0.5}{0.5} = -1, \qquad A_3 = -1, \qquad A_4 = +1'],
    kind='paper', source='DeepSeek-R1 v1, Eq. 3; DeepSeekMath, §4.1.2. The papers do not say whether the std divides by G', url=R1,
    matters='It replaces a second network as large as the model with an average over a few answers.', at='equation-3-the-group-is-the-baseline', main=True)
def _():
    def A(r, bessel=0):                               # from the definition, with plain sums
        G = len(r); m = sum(r) / G; s = math.sqrt(sum((v - m) ** 2 for v in r) / (G - bessel)); return [(v - m) / s for v in r]
    for got, say in zip(A([1, 0, 0, 1]), [1, -1, -1, 1]): close(got, say)
    close(A([1, 0, 0, 1], 1)[0], .866)
    for got, say in zip(A([1, 0, 0, 0]), [1.732, -.577, -.577, -.577]): close(got, say)
    for got, say in zip(A([1, 0, 0, 0], 1), [1.5, -.5, -.5, -.5]): close(got, say)
    close(A([1, 1, 1, 0])[3], -1.732)
    run = A([0, 0, 0, 0, 1, 1, 0, 0], 1); close(run[4], 1.62); close(run[0], -.54)              # our real group
    for s in range(50):
        r = rng(s).normal(size=7); a = np.array(A(list(r))); close(a.sum(), 0, 1e-9)
        assert np.allclose(a, A(list(10 * r + 3)))   # the unit and the zero of the reward do not matter


@eq('r2-pass-rate', 'The two advantages for rewards of 0 and 1',
    tex=r'A_{\text{right}} = \frac{1-\hat{p}}{\sqrt{\hat{p}(1-\hat{p})}} = \sqrt{\frac{1-\hat{p}}{\hat{p}}}, \qquad A_{\text{wrong}} = \frac{-\hat{p}}{\sqrt{\hat{p}(1-\hat{p})}} = -\sqrt{\frac{\hat{p}}{1-\hat{p}}}',
    kind='derived', source='Our derivation from Eq. 3', url='',
    matters='It shows at a glance that a rare success gets a large push and a common one a small push.', at='a-shortcut-for-rewards-of-0-and-1')
def _():
    for G in range(2, 65):
        for k in range(1, G):
            a, p = adv([1] * k + [0] * (G - k)), k / G
            close(a[0], math.sqrt((1 - p) / p), 1e-9); close(a[-1], -math.sqrt(p / (1 - p)), 1e-9)
            close(adv([1] * k + [0] * (G - k), 1)[0], a[0] * math.sqrt((G - 1) / G), 1e-9)
    a = adv([1] + [0] * 15); close(a[0], 3.873); close(a[1], -.258)


def average_push(p, G, weight):
    """Average, over every possible group of G answers, of 1/G sum weight_i * slope_i, for the model with one weight."""
    total = 0
    for g in itertools.product([1, 0], repeat=G):
        chance = math.prod(p if v else 1 - p for v in g)
        total += chance * sum(w * ((1 - p) if v else -p) for w, v in zip(weight(np.array(g, float)), g)) / G
    return total


@eq('r2-own-mean', 'The group mean is the mean of the others, times a factor',
    tex=r'r_i - \frac{1}{G}\sum_{j=1}^{G} r_j = \frac{G-1}{G}\left( r_i - \frac{1}{G-1}\sum_{j \ne i} r_j \right)',
    kind='derived', source='Our derivation; the condition on the baseline: Williams (1992), after Eq. 9', url='',
    matters='The baseline contains the answer it judges, which breaks the proof; this shows that only the size of the push changes.',
    at='what-the-group-mean-does-to-the-average-push')
def _():
    for s in range(50):
        r = rng(s).normal(size=6)
        for i in range(6): close(r[i] - r.mean(), 5 / 6 * (r[i] - np.delete(r, i).mean()), 1e-12)
    others = lambda r: r - (r.sum() - r) / (len(r) - 1)
    close(average_push(.2, 4, others), .16, 1e-9); close(average_push(.2, 4, lambda r: r - r.mean()), .12, 1e-9)
    close(average_push(.2, 4, lambda r: adv(r) if r.std() else r * 0), .265)          # the std breaks the fixed share
    close(sum(math.comb(4, k) * .2 ** k * .8 ** (4 - k) * math.sqrt(k / 4 * (1 - k / 4)) for k in range(5)), .265)
    close(average_push(.2, 4, lambda r: adv(r, 1) if r.std() else r * 0), .230)
    for G in (2, 3, 8): close(average_push(.35, G, lambda r: r - r.mean()), (G - 1) / G * .35 * .65, 1e-9)


@eq('r2-unit-size', 'The average squared advantage is 1',
    tex=r'\frac{1}{G}\sum_{i=1}^{G} A_i^2 = \frac{1}{\text{std}^2} \cdot \frac{1}{G}\sum_{i=1}^{G} (r_i - \text{mean})^2 = \frac{\text{std}^2}{\text{std}^2} = 1',
    kind='derived', source='Our derivation from Eq. 3', url='', matters='Every question speaks with the same loudness, whatever points its reward uses.', at='why-divide-by-the-standard-deviation')
def _():
    for s in range(50):
        r = rng(s).normal(size=9) * rng(s + 1).uniform(.01, 100); m = sum(r) / 9; sd = math.sqrt(sum((v - m) ** 2 for v in r) / 9)
        close(sum(((v - m) / sd) ** 2 for v in r) / 9, 1, 1e-9)


@eq('r2-std-push', 'The push of one group, with and without the division',
    tex=r'\text{without the division: } \hat{p}(1-\hat{p}) = \text{std}^2, \qquad \text{with it: } \frac{\text{std}^2}{\text{std}} = \text{std}',
    kind='derived', source='Our derivation; the effect: Liu et al. (2025), §3.1, "difficulty bias"', url='https://arxiv.org/abs/2503.20783',
    matters='The division makes nearly solved and nearly hopeless questions count more; DeepSeek-V3.2 later dropped it.', at='why-divide-by-the-standard-deviation')
def _():
    for G in (4, 16):
        for k in range(1, G):
            for p in (.1, .5, .8):                    # p is the model, k / G what this group happened to give
                r = np.array([1.] * k + [0.] * (G - k)); slope = np.where(r > 0, 1 - p, -p)
                close(float((r - r.mean()) @ slope) / G, r.std() ** 2, 1e-12); close(float(adv(r) @ slope) / G, r.std(), 1e-12)
    var = lambda k: k / 16 * (1 - k / 16)
    close(var(8), .25); close(math.sqrt(var(8)), .5); close(var(1), .0586, 6e-5); close(math.sqrt(var(1)), .2421, 6e-5)
    close(1 / math.sqrt(var(1)), 4.1, .05); close(1 / math.sqrt(var(15)), 4.1, .05); close(1 / math.sqrt(var(8)), 2)
