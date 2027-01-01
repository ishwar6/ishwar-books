"""Tests for the equations of code/deepseek/part4.md: the policy gradient, GRPO, the KL terms, distillation and the cost."""
import itertools, math
import numpy as np
import sympy as sp
from bench import eq, close

DSM = 'https://arxiv.org/abs/2402.03300'; R1 = 'https://arxiv.org/abs/2501.12948'; PPO = 'https://arxiv.org/abs/1707.06347'
V32 = 'https://arxiv.org/abs/2512.02556'; V4 = 'https://arxiv.org/abs/2606.19348'; GAE = 'https://arxiv.org/abs/1506.02438'
WIL = 'https://doi.org/10.1007/BF00992696'; KLN = 'http://joschu.net/blog/kl-approx.html'


def soft(z):
    e = np.exp(np.asarray(z, float) - np.max(z)); return e / e.sum()


def slope(f, z, h=1e-6):
    """Gradient of f at z by central differences."""
    z = np.asarray(z, float); I = np.eye(len(z)) * h
    return np.array([(f(z + d) - f(z - d)) / (2 * h) for d in I])


def dlog(z, a):
    """Slope of log softmax(z)[a], measured, not taken from the formula."""
    return slope(lambda u: math.log(soft(u)[a]), z)


def rand(seed, n=200, k=5):
    g = np.random.default_rng(seed)
    for _ in range(n):
        yield g.normal(0, 1.2, k), g


TOY = np.log([0.25, 0.75]); REW = np.array([2.0, 1.0])


def clipped(rho, A, eps=0.2):
    return min(rho * A, min(max(rho, 1 - eps), 1 + eps) * A)


def k3(x):
    return x - math.log(x) - 1


@eq('policy-gradient', 'The policy gradient with a baseline',
    tex=r'''\nabla_\theta J(\theta) = \mathbb{E}_{o \sim \pi_\theta}\Big[\big(r(o) - b\big)\,\nabla_\theta \log \pi_\theta(o \mid q)\Big]''',
    kind='standard', source='Williams (1992), REINFORCE; PPO, Eq. 1', url=WIL,
    matters='It turns a score that has no slope of its own into a direction for every weight.',
    at='the-policy-gradient-one-rule-that-turns-a-score-into-learning', main=True)
def _():
    for z, g in rand(1):                                        # enumerate every answer; compare with the measured slope of J
        r, b = g.normal(size=5), g.normal() * 3
        p = soft(z)
        rule = sum(p[a] * (r[a] - b) * dlog(z, a) for a in range(5))
        assert np.allclose(rule, slope(lambda u: soft(u) @ r, z), atol=1e-6)
    push = [(REW[a] - 1.25) * dlog(TOY, a)[0] for a in (0, 1, 1, 1)]
    close(push[0], 0.5625); close(push[1], 0.0625); close(np.mean(push), 0.1875)
    step = np.mean([(REW[a] - 1.25) * dlog(TOY, a) for a in (0, 1, 1, 1)], axis=0)
    close(soft(TOY + step)[0], 0.3266)


@eq('average-reward', 'The average reward, the number that training raises',
    tex=r'''J(\theta) = \sum_{o} \pi_\theta(o \mid q)\; r(o)''',
    kind='standard', source='Definition of an expected value; Williams (1992)', url=WIL,
    matters='It says exactly what training should make larger, before any rule for doing it.', at='where-the-rule-comes-from')
def _():
    g = np.random.default_rng(0)
    close(float(soft(TOY) @ REW), 1.25)
    close(REW[g.choice(2, 400_000, p=[0.25, 0.75])].mean(), float(soft(TOY) @ REW), 0.005)   # the sum is the long-run average


@eq('log-derivative', 'The log-derivative step',
    tex=r'''\nabla_\theta J = \sum_{o} r(o)\,\nabla_\theta \pi_\theta(o \mid q) = \sum_{o} \pi_\theta(o \mid q)\; r(o)\,\nabla_\theta \log \pi_\theta(o \mid q)''',
    kind='standard', source='Williams (1992)', url=WIL,
    matters='Without it the slope needs a list of all possible answers, and no such list can be made.', at='where-the-rule-comes-from')
def _():
    for z, g in rand(2):
        r, p = g.normal(size=5), soft(z)
        left = sum(r[a] * slope(lambda u: soft(u)[a], z) for a in range(5))
        right = sum(p[a] * r[a] * dlog(z, a) for a in range(5))
        assert np.allclose(left, right, atol=1e-7) and np.allclose(left, slope(lambda u: soft(u) @ r, z), atol=1e-7)
    x = sp.symbols('x'); f = sp.Function('f')(x)
    assert sp.simplify(sp.diff(f, x) - f * sp.diff(sp.log(f), x)) == 0
    close(0.25 * 2 * 0.75 + 0.75 * 1 * -0.25, 0.1875); close(slope(lambda u: soft(u) @ REW, TOY)[0], 0.1875)


@eq('baseline-zero', 'A baseline changes nothing on average',
    tex=r'''\mathbb{E}_{o \sim \pi_\theta}\big[b\,\nabla_\theta \log \pi_\theta(o \mid q)\big] = b \sum_{o} \nabla_\theta \pi_\theta(o \mid q) = b\,\nabla_\theta 1 = 0''',
    kind='standard', source='Williams (1992)', url=WIL,
    matters='It allows any fixed point of comparison, so noise can go down with no change of direction.', at='where-the-rule-comes-from')
def _():
    for z, g in rand(3):
        b, p = 5 * g.normal(), soft(z)
        assert np.allclose(sum(p[a] * b * dlog(z, a) for a in range(5)), 0, atol=1e-7)
    d = [dlog(TOY, a)[0] for a in (0, 1)]
    close(d[0], 0.75); close(d[1], -0.25); close(0.25 * d[0] + 0.75 * d[1], 0)


@eq('baseline-noise', 'What the baseline does to the noise, and the factor (G - 1) / G', tex=[],
    kind='derived', source='Our calculation; the exact size with the group mean is not discussed in the papers', url='',
    matters='With no baseline the same quality of push needs about twelve times as many samples.', at='why-the-baseline-matters')
def _():
    p = soft(TOY)
    def std(b):
        v = np.array([(REW[a] - b) * dlog(TOY, a)[0] for a in (0, 1)])
        return math.sqrt(p @ (v - p @ v) ** 2)
    close(std(0), 0.758); close(std(1.25), 0.217); close(std(0) / std(1.25), 3.5, 0.05); close((std(0) / std(1.25)) ** 2, 12, 0.5)
    def push(G, base):                                          # every possible group, weighted by its probability
        t = 0
        for grp in itertools.product((0, 1), repeat=G):
            r = [REW[a] for a in grp]
            t += math.prod(p[a] for a in grp) * sum((r[i] - base(r, i)) * dlog(TOY, grp[i])[0] for i in range(G)) / G
        return t
    close(push(4, lambda r, i: sum(r) / 4), 0.140625, 1e-6)
    close(push(4, lambda r, i: (sum(r) - r[i]) / 3), 0.1875, 1e-6)
    t = 0                                                       # the group mean and the division by the group's spread together
    for grp in itertools.product((0, 1), repeat=4):
        r = np.array([REW[a] for a in grp]); d = r.std()
        if d: t += math.prod(p[a] for a in grp) * sum((r[i] - r.mean()) / d * dlog(TOY, grp[i])[0] for i in range(4)) / 4
    close(t, 0.308)
    close(soft(np.array(TOY) + np.array([.1875, -.1875]))[0], .3266, 1e-4)
    for G in (2, 3, 6): close(push(G, lambda r, i: sum(r) / G), 0.1875 * (G - 1) / G, 1e-6)


@eq('td-credit', 'The credit of one token from a value model',
    tex=r'''\delta_t = r_t + V(s_{t+1}) - V(s_t)''',
    kind='paper', source='PPO, Eq. 12, with discount 1', url=PPO,
    matters='It is how PPO spreads one reward at the end over all the tokens before it.', at='where-the-baseline-came-from-before-ppos-value-model')
def _():
    close(0 + 0.5 - 0.3, 0.2)
    # answers of two tokens, all nine cases: with the true value model, the average credit of a token is its true advantage
    for z, g in rand(4, 50, 3):
        p1, p2, R = soft(z), [soft(g.normal(size=3)) for _ in range(3)], g.normal(size=(3, 3))
        V = {(): sum(p1[a] * p2[a][b] * R[a, b] for a in range(3) for b in range(3))}
        for a in range(3): V[a,] = sum(p2[a][b] * R[a, b] for b in range(3))
        delta = lambda s, a: (R[s[0], a] if len(s) == 1 else 0) + V.get(s + (a,), 0) - V[s]
        base = V[()]
        for a in range(3):
            better = np.sum([p2[a][b] * (R[a, b] - base) for b in range(3)])          # mean gain of the whole answers that start with a
            assert abs(delta((), a) - better) < 1e-12
            for b in range(3): assert abs(delta((), a) + delta((a,), b) - (R[a, b] - base)) < 1e-12


@eq('gae', 'Generalised advantage estimation',
    tex=r'''\hat{A}_t = \delta_t + \lambda\,\delta_{t+1} + \lambda^2\,\delta_{t+2} + \cdots''',
    kind='paper', source='Schulman et al. (2015), Eq. 16; PPO, Eq. 11, with discount 1', url=GAE,
    matters='Its lambda decides how much PPO depends on a value model that is hard to train.', at='where-the-baseline-came-from-before-ppos-value-model')
def _():
    def gae(r, V, lam):
        d = [r[t] + V[t + 1] - V[t] for t in range(len(r))]
        return d, sum(lam ** k * x for k, x in enumerate(d))
    d, a = gae([0, 0, 1], [0.4, 0.3, 0.5, 0], 1)
    for x, y in zip(d, (-0.1, 0.2, 0.5)): close(x, y)
    close(a, 0.6); close(gae([0, 0, 1], [0.4, 0.3, 0.5, 0], 0.95)[1], 0.541)
    g = np.random.default_rng(5)
    for _ in range(300):                                        # lambda 1: the middle predictions cancel
        n = g.integers(2, 12); r = g.normal(size=n); V = np.append(g.normal(size=n), 0)
        assert abs(gae(r, V, 1)[1] - (r.sum() - V[0])) < 1e-9
        W = V.copy(); W[1] += 1
        assert abs(gae(r, W, 0.95)[1] - gae(r, V, 0.95)[1]) > 0.01


def adv(r, ddof=0):
    r = np.asarray(r, float); return (r - r.mean()) / r.std(ddof=ddof)


@eq('grpo-advantage', 'The advantage of one answer in its group',
    tex=r'''\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \ldots, r_G)}{\operatorname{std}(r_1, \ldots, r_G)}''',
    kind='paper', source='DeepSeekMath, §4.1.2; R1 (Nature version), Eq. 3', url=DSM,
    matters='Without the group mean, every answer with a positive reward is pushed up, good or bad.', at='the-advantage-by-hand', main=True)
def _():
    for r, want in (([2, 1, 1, 0], (1.414, 0, 0, -1.414)), ([1, 0, 0, 0], (1.732, -0.577, -0.577, -0.577)), ([1, 1, 1, 0], (0.577, 0.577, 0.577, -1.732))):
        for a, b in zip(adv(r), want): close(a, b)
    close(np.std([2, 1, 1, 0]), 0.707); close(adv([2, 1, 1, 0], 1)[0], 1.2247)
    g = np.random.default_rng(6)
    for _ in range(200):
        r = g.normal(size=16); a = adv(r)
        assert abs(a.sum()) < 1e-9 and abs((a ** 2).mean() - 1) < 1e-9 and np.allclose(a, adv(7 * r + 3))
    v = np.array([2, 1, 1, 0]) - 1.0; assert list(v) == [1, 0, 0, -1]                       # V3.2, no division
    w = np.array([1, 0, 0, 0]) - 0.25; assert list(w) == [0.75, -0.25, -0.25, -0.25]


@eq('grpo-objective', 'The GRPO objective',
    tex=[r'''\mathcal{J}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\,\hat{A}_{i,t}\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}''',
         r'''\rho_{i,t} = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})}{\pi_{\theta_{old}}(o_{i,t}\mid q, o_{i,\lt t})}'''],
    kind='paper', source='DeepSeekMath, Eq. 3', url=DSM,
    matters='It is the whole loss: which way to push, how far, and how close to stay to a reference.',
    at='the-full-objective-a-clip-and-a-leash', main=True)
def _():
    import torch
    # the toy batch of part4_grpo.py, written again from the equation, against the saved number and a measured slope
    lens, A = [5, 3, 4, 2], [math.sqrt(2), 0, 0, -math.sqrt(2)]
    g = torch.Generator().manual_seed(7)
    old = -torch.rand(4, 5, generator=g) * 2
    new = old + 0.3 * torch.randn(4, 5, generator=g); ref = old + 0.2 * torch.randn(4, 5, generator=g)
    old, new, ref = (m.double().numpy() for m in (old, new, ref))
    def J(new):
        return sum(sum(clipped(math.exp(new[i, t] - old[i, t]), A[i]) - 0.04 * k3(math.exp(ref[i, t] - new[i, t])) for t in range(n)) / n
                   for i, n in enumerate(lens)) / 4
    close(-J(new), -0.054389, 2e-6)
    for i, want in enumerate((-0.199, 0.003, -0.004, 0.171)):
        d = np.zeros_like(new); d[i, :lens[i]] = 1e-6
        close(-(J(new + d) - J(new - d)) / 2e-6, want, 6e-4)
    # first update: the slope of J is the policy gradient with the advantage in place of the reward
    for z, g in rand(8, 40, 4):
        p0 = soft(z); picks = g.choice(4, 6); a = adv(g.normal(size=6))
        obj = lambda u: np.mean([clipped(soft(u)[o] / p0[o], ai) for o, ai in zip(picks, a)])
        assert np.allclose(slope(obj, z), np.mean([ai * dlog(z, o) for o, ai in zip(picks, a)], axis=0), atol=1e-6)
    close(1.1 ** 26, 11.9, 0.05)                                 # the sequence form: 26 tokens at ratio 1.1


@eq('importance-sampling', 'Old samples stand in for new ones',
    tex=r'''\mathbb{E}_{o \sim \pi_\theta}\big[f(o)\big] = \sum_{o} \pi_{\theta_{old}}(o)\,\frac{\pi_\theta(o)}{\pi_{\theta_{old}}(o)}\,f(o) = \mathbb{E}_{o \sim \pi_{\theta_{old}}}\big[\rho(o)\,f(o)\big]''',
    kind='standard', source='Importance sampling; PPO, Eq. 6 uses it', url=PPO,
    matters='Without the ratio, a costly group of answers could serve for only one update.', at='where-the-ratio-comes-from')
def _():
    old, new = np.array([0.25, 0.75]), np.array([0.4, 0.6])
    close(new @ REW, 1.4); close(old @ (new / old * REW), 1.4); close((new / old)[0], 1.6); close((new / old)[1], 0.8)
    for z, g in rand(9):
        p, q, f = soft(z), soft(g.normal(size=5)), g.normal(size=5)
        assert abs(p @ f - q @ (p / q * f)) < 1e-10
        for a in range(5):                                      # at the start of a round, slope of rho = slope of log pi
            assert np.allclose(slope(lambda u: soft(u)[a] / p[a], z), dlog(z, a), atol=1e-6)
    # the stated limit: a per-token ratio does not correct for the tokens before it (two tokens, all cases)
    p1o, p1n, p2, f = np.array([.5, .5]), np.array([.9, .1]), np.array([[.5, .5], [.5, .5]]), np.array([[1., 1.], [0., 0.]])
    true = sum(p1n[a] * p2[a] @ f[a] for a in (0, 1)); last_only = sum(p1o[a] * p2[a] @ f[a] for a in (0, 1))
    assert abs(true - last_only) > 0.3


@eq('clip', 'The clipped term of PPO',
    tex=r'''\min\big[\rho\,\hat{A},\ \operatorname{clip}(\rho,\,1-\varepsilon,\,1+\varepsilon)\,\hat{A}\big]''',
    kind='paper', source='PPO, Eq. 7', url=PPO,
    matters='Without it, one old group of answers could pull the model arbitrarily far.', at='the-clip', main=True)
def _():
    a = math.sqrt(2)
    for rho, up, dn in ((.5, .707, -1.131), (.8, 1.131, -1.131), (1, 1.414, -1.414), (1.1, 1.556, -1.556), (1.2, 1.697, -1.697), (1.5, 1.697, -2.121), (2, 1.697, -2.828)):
        close(clipped(rho, a), up); close(clipped(rho, -a), dn)
    g = np.random.default_rng(10); h = 1e-6
    for _ in range(3000):
        rho, A = g.uniform(0.05, 3), g.normal()
        assert clipped(rho, A) <= rho * A + 1e-12                                            # the pessimistic one
        if min(abs(rho - .8), abs(rho - 1.2)) < 1e-3: continue
        s = (clipped(rho + h, A) - clipped(rho - h, A)) / (2 * h)
        flat = (A > 0 and rho > 1.2) or (A < 0 and rho < 0.8)
        assert abs(s - (0 if flat else A)) < 1e-6
    for rho in np.linspace(0.01, 10.9, 50): assert clipped(rho, 1, 10) == rho                # epsilon 10: only 11 can act
    assert clipped(12, 1, 10) == 11


P4, Q4 = np.array([.5, .3, .15, .05]), np.array([.4, .4, .1, .1])


@eq('k3', 'The KL estimate from one sampled token',
    tex=r'''\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] \approx \frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - \log\frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - 1''',
    kind='paper', source='DeepSeekMath, Eq. 4, after Schulman (2020)', url=DSM,
    matters='It prices the distance to the reference without a sum over the whole vocabulary.', at='the-kl-leash', main=True)
def _():
    for p, q, want in ((.5, .4, .0231), (.9, .1, 1.3083), (.1, .9, 5.8028)): close(k3(q / p), want, 6e-5)
    x = Q4 / P4; three = np.array([k3(v) for v in x]); one = -np.log(x)
    close(P4 @ three, 0.05143, 6e-6)
    sd = lambda v: math.sqrt(P4 @ (v - P4 @ v) ** 2)
    close(sd(one), 0.309); close(sd(three), 0.061)
    for z, g in rand(11):
        p, q = soft(z), soft(g.normal(size=5)); v = [k3(b / a) for a, b in zip(p, q)]
        assert min(v) >= 0 and abs(p @ v - p @ np.log(p / q)) < 1e-10
    worse = [(p, q) for p, q in [(np.array([.98, .02]), np.array([.5, .5]))]                 # "not for every pair of models"
             if np.std([k3(b / a) for a, b in zip(p, q)]) > np.std(-np.log(q / p))]
    assert worse
    old, cur, ref = np.array([.5, .5]), np.array([.9, .1]), np.array([.1, .9])      # tokens from an older model: the average is wrong
    k = ref / cur - np.log(ref / cur) - 1
    close(old @ k, 3.556); close(cur @ k, 1.758); close(cur @ np.log(cur / ref), 1.758)


@eq('kl', 'The KL divergence',
    tex=r'''\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] = \sum_j \pi_\theta(j)\,\log\frac{\pi_\theta(j)}{\pi_{ref}(j)}''',
    kind='standard', source='Kullback and Leibler (1951)', url='https://doi.org/10.1214/aoms/1177729694',
    matters='It is the distance that the leash keeps short, and k3 only estimates it.', at='the-kl-leash')
def _():
    t = P4 * np.log(P4 / Q4)
    close(t[0], 0.1116, 6e-5); close(t.sum(), 0.0514, 6e-5)
    for z, g in rand(12):
        p, q = soft(z), soft(g.normal(size=5))
        assert p @ np.log(p / q) > 0 and abs(p @ np.log(p / p)) < 1e-15


@eq('k3-zero-part', 'The part that k3 adds is zero on average',
    tex=r'''\mathbb{E}_{o \sim \pi_\theta}[x - 1] = \sum_j \pi_\theta(j)\,\frac{\pi_{ref}(j)}{\pi_\theta(j)} - 1 = \sum_j \pi_{ref}(j) - 1 = 0''',
    kind='standard', source='Schulman (2020), Approximating KL Divergence', url=KLN,
    matters='It is why k3 can be never negative and still be right on average.', at='the-kl-leash')
def _():
    for z, g in rand(13):
        p, q, old = soft(z), soft(g.normal(size=5)), soft(g.normal(size=5))
        assert abs(p @ (q / p - 1)) < 1e-12
        assert abs(old @ (q / p - 1)) > 1e-6                                                 # false for tokens of another model
    t = np.linspace(0.01, 20, 5000); assert (np.log(t) <= t - 1 + 1e-12).all()


@eq('grpo-token-gradient', 'The weight of the push on one token',
    tex=r'''\nabla_\theta\Big(\rho\,\hat{A} - \beta\,(x - \log x - 1)\Big) = \Big[\hat{A} + \beta\,(x - 1)\Big]\,\nabla_\theta \log \pi_\theta''',
    kind='paper', source='DeepSeekMath, Eq. 20 and 21', url=DSM,
    matters='It shows in one number how the reward and the leash compete for each token.', at='the-kl-leash')
def _():
    for z, g in rand(14):
        p0, ref, A, beta, a = soft(z), soft(g.normal(size=5)), g.normal(), g.uniform(0, 1), g.integers(5)
        f = lambda u: soft(u)[a] / p0[a] * A - beta * k3(ref[a] / soft(u)[a])
        assert np.allclose(slope(f, z), (A + beta * (ref[a] / p0[a] - 1)) * dlog(z, a), atol=1e-5)
    close(math.sqrt(2) + 0.04 * (0.8 - 1), 1.406); close(0.04 * (0.9 / 0.1 - 1), 0.32)


@eq('ppo-kl-reward', 'The KL fee inside the reward of PPO',
    tex=r'''r_t = r_\varphi(q, o_{\le t}) - \beta \log\frac{\pi_\theta(o_t \mid q, o_{\lt t})}{\pi_{ref}(o_t \mid q, o_{\lt t})}''',
    kind='paper', source='DeepSeekMath, Eq. 2, after Ouyang et al. (2022)', url=DSM,
    matters='Fees inside the reward add up over the tokens, so long answers can look expensive.', at='the-kl-leash')
def _():
    fee = lambda p, q: 0.04 * math.log(p / q)
    close(fee(.5, .4), 0.009); close(math.log(.5 / .4), 0.223)
    assert abs(sum(P4[i] * fee(P4[i], Q4[i]) for i in range(4)) - 0.04 * (P4 @ np.log(P4 / Q4))) < 1e-15
    total = lambda n: sum(fee(.5, .4) for _ in range(n))                                     # summed in PPO, averaged in GRPO
    close(total(10_000) / total(500), 20); close(total(10_000) / 10_000, total(500) / 500)


@eq('language-reward', 'The language consistency reward', tex=[],
    kind='paper', source='R1 (Nature version), Eq. 7', url=R1,
    matters='It buys reasoning in one language at the price of a slightly lower score.', at='two-rewards-of-r1-that-had-a-price')
def _():
    import re
    t = 'First square both sides 然后 we get a quartic 方程 so check each root'
    w = re.findall(r'[A-Za-z]+|[\u4e00-\u9fff]+', t); en = [v for v in w if v.isascii()]
    assert (len(en), len(w)) == (12, 14); close(len(en) / len(w), 0.857)


@eq('sft-loss', 'The loss of learning from a teacher\'s text',
    tex=r'''\mathcal{L}_{SFT} = -\frac{1}{|o|}\sum_{t=1}^{|o|} \log \pi_\theta(o_t \mid q, o_{\lt t})''',
    kind='paper', source='DeepSeekMath, Eq. 6 (there without the minus sign, to be maximised)', url=DSM,
    matters='Every token of a good answer is pushed up, even for a question the student never solves.',
    at='distillation-small-models-learn-more-by-copying')
def _():
    close(-(math.log(.5) + math.log(.8)) / 2, 0.458)
    for z, g in rand(15):                                       # its average is KL(teacher || student) plus a constant
        s, t = soft(z), soft(g.normal(size=5))
        assert abs(-(t @ np.log(s)) - (t @ np.log(t / s) - t @ np.log(t))) < 1e-10
    # the push has weight 1 on every token: the slope of the mean log is the plain mean of the slopes
    z = np.array([.3, -1, .5]); f = lambda u: (math.log(soft(u)[0]) + math.log(soft(u)[2])) / 2
    assert np.allclose(slope(f, z), (dlog(z, 0) + dlog(z, 2)) / 2, atol=1e-7)


@eq('v32-kl', 'The corrected KL estimate of V3.2',
    tex=r'''\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] \approx \rho_{i,t}\,\big(x - \log x - 1\big), \qquad x = \frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})}''',
    kind='paper', source='DeepSeek-V3.2, Eq. 7', url=V32,
    matters='The slope of plain k3 grows without limit on tokens that the model has almost dropped.', at='four-changes-that-keep-big-rl-stable')
def _():
    for z, g in rand(16):
        ref, old, p = soft(g.normal(size=5)), soft(g.normal(size=5)), soft(z)
        kl = lambda u: soft(u) @ np.log(soft(u) / ref)
        term = lambda u, a: soft(u)[a] / old[a] * k3(ref[a] / soft(u)[a])
        assert abs(sum(old[a] * term(z, a) for a in range(5)) - kl(z)) < 1e-10               # value, from old samples
        grads = [slope(lambda u: term(u, a), z) for a in range(5)]
        assert np.allclose(sum(old[a] * grads[a] for a in range(5)), slope(kl, z), atol=1e-6)   # slope, from old samples
        for a in range(5): assert np.allclose(grads[a], -p[a] / old[a] * math.log(ref[a] / p[a]) * dlog(z, a), atol=1e-4)
    z, ref = np.array([math.log(9), 0.0]), np.array([.1, .9]); p = soft(z)
    one = lambda f: (f([z[0] + 1e-6, 0]) - f([z[0] - 1e-6, 0])) / 2e-6
    close(one(lambda u: soft(u) @ np.log(soft(u) / ref)), 0.3955, 6e-5)
    close(sum(p[a] * one(lambda u: k3(ref[a] / soft(u)[a])) for a in (0, 1)), 0.8)
    close(sum(p[a] * one(lambda u: soft(u)[a] / p[a] * k3(ref[a] / soft(u)[a])) for a in (0, 1)), 0.3955, 6e-5)
    close(math.log(9), 2.2, 0.005); close(9 - 1, 8)
    q = 1e-9; assert 0.9 / q - 1 > 1e8 and abs(q / 0.1 * math.log(0.9 / q)) < 1e-6


@eq('v32-mask', 'Off-policy sequence masking',
    tex=r'''M_i = 0 \quad \text{if} \quad \hat{A}_i < 0 \ \text{ and } \ \frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\log\frac{\pi_{old}(o_{i,t})}{\pi_\theta(o_{i,t})} > \delta, \qquad M_i = 1 \ \text{otherwise}''',
    kind='paper', source='DeepSeek-V3.2, Eq. 9', url=V32,
    matters='A bad answer that today\'s model would not write can push the training in a wrong direction.', at='four-changes-that-keep-big-rl-stable')
def _():
    def M(A, old, new, d): return 0 if A < 0 and np.mean(np.log(np.array(old) / new)) > d else 1
    old = np.array([.6, .4, .9]); close(np.mean(np.log(old / (old / 2))), 0.693)
    assert (M(-1, old, old / 2, .5), M(-1, old, old / 2, .8), M(1, old, old / 2, .5), M(-1, old, old, .5)) == (0, 1, 1, 1)
    for z, g in rand(17):                                       # on average over old samples, the log is a KL
        o, n = soft(z), soft(g.normal(size=5)); assert o @ np.log(o / n) > 0


@eq('opd', 'On-policy distillation from many teachers',
    tex=r'''\mathcal{L}_{OPD}(\theta) = \sum_{i=1}^{N} w_i\,\mathbb{D}_{KL}\big(\pi_\theta \,\|\, \pi_{E_i}\big)''',
    kind='paper', source='DeepSeek-V4, Eq. 29', url=V4,
    matters='It merges the specialists into one model, on the student\'s own text and its own mistakes.', at='v4-on-policy-distillation-from-many-teachers')
def _():
    kl = lambda p, q: float(np.dot(p, np.log(np.divide(p, q))))
    s, t1 = [.6, .4], [.8, .2]
    close(kl(s, t1), 0.105); close(kl(s, s), 0); close(.5 * kl(s, t1) + .5 * kl(s, s), 0.052)
    # "tokens that the teacher finds unlikely cost the most": the mistake costs more with the student first
    bad_s, t = [.5, .5], [.999, .001]
    assert kl(bad_s, t) > kl(t, bad_s)


@eq('r1-cost', 'The GPU hours and the price of R1', tex=[],
    kind='count', source='R1 (Nature version), Supplementary B.4.4 and Table 7; the share is our arithmetic', url=R1,
    matters='It shows that $294K buys only the last step on top of a base model.', at='the-nature-version-cost-data-and-safety')
def _():
    assert 64 * 8 * 198 == 101_376 and 64 * 8 * 80 == 40_960
    assert round(64 * 8 * 198, -3) + 5_000 + round(64 * 8 * 80, -3) == 147_000 and 147_000 * 2 == 294_000
    close(147 / 2788 * 100, 5.3, 0.05); assert 5 / 2788 < 0.002; close(0.1 * 2664, 266, 0.5)
    assert 24_667 + 50_275 + 4_417 + 5_908 == 85_267
