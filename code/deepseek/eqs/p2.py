"""Tests for the equations of code/deepseek/part2.md: experts, gate, bias, routing, MLA, RoPE, MTP and the count.
Run: ~/.venvs/attn/bin/python code/deepseek/eqs/bench.py p2"""
import itertools, json, math, pathlib
from collections import Counter
import numpy as np
import sympy as sp
from bench import eq, close

RES = pathlib.Path(__file__).resolve().parent.parent / 'results'
CFG = json.loads((RES / 'part2_v3_config.json').read_text())
V3, V2 = 'https://arxiv.org/abs/2412.19437', 'https://arxiv.org/abs/2405.04434'
MOE, WANG, MTP = 'https://arxiv.org/abs/2401.06066', 'https://arxiv.org/abs/2408.15664', 'https://arxiv.org/abs/2404.19737'
ROPE, CODE = 'https://arxiv.org/abs/2104.09864', 'https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py'
BINOM = 'https://en.wikipedia.org/wiki/Binomial_coefficient'

D, W, WE, VOC, L, DENSE = (CFG[k] for k in ('hidden_size', 'intermediate_size', 'moe_intermediate_size', 'vocab_size', 'num_hidden_layers', 'first_k_dense_replace'))
NR, KR, NS, NODES, M = (CFG[k] for k in ('n_routed_experts', 'num_experts_per_tok', 'n_shared_experts', 'n_group', 'topk_group'))
RQ, DC, NH, DH, DR, DV = (CFG[k] for k in ('q_lora_rank', 'kv_lora_rank', 'num_attention_heads', 'qk_nope_head_dim', 'qk_rope_head_dim', 'v_head_dim'))


def sigmoid(x): return 1 / (1 + np.exp(-x))
def softmax(x): e = np.exp(x - np.max(x, -1, keepdims=True)); return e / e.sum(-1, keepdims=True)
def rng(seed=0): return np.random.default_rng(seed)
def same(a, b, tol=1e-9): assert np.max(np.abs(np.asarray(a) - np.asarray(b))) <= tol, f'{a} is not {b}'


def ffn(d, w):
    """The three weight matrices of a SwiGLU FFN, built and used, so their shapes must fit."""
    g = rng(d + w); gate, up, down = g.normal(size=(w, d)), g.normal(size=(w, d)), g.normal(size=(d, w))
    f = lambda x: down @ ((gate @ x) * sigmoid(gate @ x) * (up @ x))
    assert f(np.ones(d)).shape == (d,)
    return f, gate.size + up.size + down.size


def gates(s, k, b=0.0):
    """Top-k by s + b, gates from s."""
    ids = np.argsort(-(s + b), kind='stable')[:k]
    kept = np.zeros_like(s); kept[ids] = s[ids]
    return kept / kept.sum(), ids


# ---------------------------------------------------------------------------------- page 1: experts and the gate
@eq('ffn-count', 'Parameters of one feed-forward network', tex=r'''\text{parameters of one FFN} = 3 \times d \times w''', kind='derived', source='Counted from the SwiGLU of Shazeer (2020)', url='https://arxiv.org/abs/2002.05202',
    matters='Every expert and every dense layer is counted with this product, so all the totals of the page rest on it.', at='a-map-of-the-model')
def _():
    close(ffn(4, 8)[1], 96, 0)
    for d, w in [(3, 5), (16, 40), (64, 24)]: close(ffn(d, w)[1], 3 * d * w, 0)
    close(3 * D * W, 396_361_728, 0)


@eq('moe-same-work', 'Nine small experts do the work of one dense network', tex=r'''\underbrace{3 \times 7{,}168 \times 18{,}432}_{\text{dense FFN}} = 396{,}361{,}728 = 9 \times \underbrace{3 \times 7{,}168 \times 2{,}048}_{\text{one expert}}''', kind='count', source='Counted from config.json of DeepSeek-V3', url='https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json',
    matters='It shows what the design buys: the same work for each token, with 28.6 times the parameters to learn with.', at='why-mixture-of-experts')
def _():
    one = 3 * D * WE
    close(one, 44_040_192, 0); close((KR + NS) * one, 3 * D * W, 0)
    close((NR + NS) / (KR + NS), 28.6, 0.05); close((NR + NS) * one / 1e9, 11.32, 0.005)
    close(NR * D, 1_835_008, 0); assert NR * D / (9 * one) < 0.005


@eq('segment-same-cost', 'Cutting the experts smaller costs nothing', tex=r'''\underbrace{3 \times d \times \frac{w}{m}}_{\text{one small expert}} \times \underbrace{m \times K}_{\text{small experts used}} = 3 \times d \times w \times K''', kind='derived', source='Algebra for DeepSeekMoE, §3.1', url=MOE,
    matters='If the finer cut cost more, a better score could come from the extra work and not from the arrangement.', at='step-1-cut-each-expert-into-smaller-pieces')
def _():
    for d, w, K, m in [(4, 8, 2, 4), (6, 12, 3, 2), (5, 30, 1, 6)]:
        close(m * K * ffn(d, w // m)[1], K * ffn(d, w)[1], 0)
    close(2 * ffn(4, 8)[1], 192, 0); close(ffn(4, 2)[1], 24, 0)


@eq('teams', 'The number of possible teams of experts', tex=r'''\binom{n}{k} = \frac{n!}{k!\,(n-k)!}''', kind='standard', source='Binomial coefficient; used in DeepSeekMoE, §3.1', url=BINOM,
    matters='More possible teams for the same cost is the reason DeepSeek gives for many small experts.', at='step-1-cut-each-expert-into-smaller-pieces')
def _():
    f = lambda n, k: math.factorial(n) // (math.factorial(k) * math.factorial(n - k))
    for n in range(1, 9):
        for k in range(1, n + 1):
            orders = list(itertools.permutations(range(n), k))
            assert len(orders) == math.factorial(n) // math.factorial(n - k)
            assert len({frozenset(p) for p in orders}) == f(n, k)          # every team is counted k! times
    close(f(4, 2), 6, 0); close(f(16, 2), 120, 0); close(f(64, 8), 4_426_165_368, 0); close(f(256, 8), 409_663_695_276_000, 0)
    close(f(64, 8) / f(16, 2) / 1e6, 37, 0.5)

    def limited(nodes, per, k, most):   # teams that touch exactly j nodes, by inclusion and exclusion; then j = 1 .. most
        return sum(math.comb(nodes, j) * sum((-1) ** (j - i) * math.comb(j, i) * math.comb(per * i, k) for i in range(1, j + 1)) for j in range(1, most + 1))
    brute = sum(len({e // 3 for e in t}) <= 2 for t in itertools.combinations(range(12), 4))
    close(limited(4, 3, 4, 2), brute, 0)
    close(limited(NODES, NR // NODES, KR, M), 71_614_201_382_880, 0)


@eq('affinity', 'The score of an expert for a token', tex=r'''s_{i,t} = \mathrm{Sigmoid}(u_t^{\top} e_i), \qquad \mathrm{Sigmoid}(x) = \frac{1}{1 + e^{-x}}''', kind='paper', source='DeepSeek-V3, Eq. 15', url=V3,
    matters='With a softmax in its place, the gap between two experts would depend on all the others, and a bias would be hard to set.', at='the-equations-of-one-v3-moe-layer', main=True)
def _():
    close(sigmoid(0), 0.5); close(sigmoid(2), 0.88, 0.005); close(sigmoid(-1), 0.27, 0.005)
    x = np.sort(rng().normal(0, 3, 500)); assert (np.diff(sigmoid(x)) > 0).all()
    two, three = softmax(np.array([1., 0.])), softmax(np.array([1., 0., 3.]))
    close(two[0], 0.73, 0.005); close(two[1], 0.27, 0.005); close(two[0] - two[1], 0.46, 0.005)
    close(three[0], 0.11, 0.005); close(three[1], 0.04, 0.005); close(three[0] - three[1], 0.07, 0.005)
    close(sigmoid(1), 0.73, 0.005)


@eq('gate', 'Keep the top 8 and rescale them', tex=r'''g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} \in \mathrm{Topk}(\{s_{j,t}\}, K_r) \\ 0 & \text{otherwise} \end{cases}, \qquad
g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}''', kind='paper', source='DeepSeek-V3, Eq. 13 and 14', url=V3,
    matters='Without the division, the size of the output would swing with how high the kept scores happen to be.', at='the-equations-of-one-v3-moe-layer', main=True)
def _():
    g, _ = gates(np.array([.9, .6, .55, .3, .2, .1]), 4)
    for a, b in zip(g, [0.383, 0.255, 0.234, 0.128, 0, 0]): close(a, b)
    for seed in range(50):
        s = sigmoid(rng(seed).normal(size=NR)); g, ids = gates(s, KR)
        close(g.sum(), 1, 1e-12); assert (g > 0).sum() == KR and s[g > 0].min() >= s[g == 0].max()
        same(g[ids] / g[ids[0]], s[ids] / s[ids[0]])                     # the ratios between experts are kept
    close(4 * .9, 3.6, 1e-9); close(4 * .3, 1.2, 1e-9)
    tok = json.loads((RES / 'part2_router.json').read_text())['token']   # the saved token: 8 gates that add up to 2.5
    s = np.array(tok['s'])[tok['experts']]; same(s / s.sum() * CFG['routed_scaling_factor'], tok['gates'], 1e-6)
    close(min(tok['gates']), 0.29, 0.005); close(max(tok['gates']), 0.33, 0.005)
    close(min(tok['s']), 0.23, 0.005); close(max(tok['s']), 0.78, 0.005)


@eq('moe-output', 'The output of a mixture-of-experts layer', tex=r'''h'_t = u_t + \sum_{i=1}^{N_s} \mathrm{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\, \mathrm{FFN}^{(r)}_i(u_t)''', kind='paper', source='DeepSeek-V3, Eq. 12; the weighted sum is from Shazeer et al. (2017), Eq. 1', url=V3,
    matters='An expert with a gate of 0 adds nothing, so it need not run: this is where the saving of work comes from.', at='the-equations-of-one-v3-moe-layer', main=True)
def _():
    g, _ = gates(np.array([.9, .6, .55, .3, .2, .1]), 4)
    routed = g @ np.array([2, -1, 0, 1, 99, 99])                        # the two experts that were not picked have no effect
    close(routed, 0.638); close(1.0 + 0.5 + routed, 2.138)
    # a full small layer: running only the chosen experts gives the sum over all of them
    d, n = 6, 10; u = rng(3).normal(size=d); E = rng(4).normal(size=(n, d)); fs = [ffn(d, 3 + i)[0] for i in range(n)]; shared = ffn(d, 20)[0]
    g, ids = gates(sigmoid(E @ u), 3)
    y = np.array(u) + shared(u)
    for i in ids: y = y + g[i] * fs[i](u)
    same(y, u + shared(u) + sum(g[i] * fs[i](u) for i in range(n)), 1e-10)


@eq('router-slope', 'How the router learns from the experts it picked', tex=r'''\frac{\partial R}{\partial s_k} = \frac{E_k}{S} - \frac{\sum_i s_i E_i}{S^2} = \frac{E_k - R}{S}''', kind='derived', source='Our derivative of DeepSeek-V3, Eq. 12 and 13', url=V3,
    matters='An expert that is never picked gets no signal at all, so a bad start can last: the reason for the bias.', at='the-equations-of-one-v3-moe-layer')
def _():
    full = lambda s, o: gates(s, 4)[0] @ o                                # with the hard top 4 inside
    s, o = np.array([.9, .6, .55, .3, .2, .1]), np.array([2., -1, 0, 1, 5, 5]); R = full(s, o)
    num = [(full(s + 1e-6 * e, o) - full(s - 1e-6 * e, o)) / 2e-6 for e in np.eye(6)]
    same(num[:4], (o[:4] - R) / 2.35, 1e-6); close(num[0], .579, 6e-4); same(num[4:], 0, 0)


# ---------------------------------------------------------------------------------- page 2: balance and routing
@eq('fair-share', 'The fair share of tokens for one expert', tex=r'''\overline{\mathrm{load}} = \frac{T \times K_r}{N_r}''', kind='derived', source='Counted; the expected load of Wang et al. (2024), §4.1', url=WANG,
    matters='The bias rule and MaxVio both compare a load with this number.', at='load-balancing-keeping-256-experts-busy')
def _():
    close(10 * 2 / 4, 5, 0); close(4096 * KR / NR, 128, 0)
    s = rng(1).normal(size=(4096, NR)); ids = np.argsort(-s, 1)[:, :KR]
    close(np.bincount(ids.ravel(), minlength=NR).mean(), 128, 0)


@eq('bias-rule', 'The bias that keeps the experts busy', tex=r'''g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} + b_i \in \mathrm{Topk}(\{s_{j,t} + b_j\}, K_r) \\ 0 & \text{otherwise} \end{cases}
\qquad\quad
b_i \leftarrow b_i - \gamma \cdot \mathrm{sign}\big(\mathrm{load}_i - \overline{\mathrm{load}}\big)''', kind='paper', source='DeepSeek-V3, Eq. 16; Wang et al. (2024), Algorithm 1', url=V3,
    matters='Without it a few experts take most tokens: the busiest one in our run got 678 where 128 is fair.', at='the-bias-rule-written-out', main=True)
def _():
    up = lambda b, load, mean, y=0.001: b - y * np.sign(load - mean)
    close(up(0, 170, 128), -0.001, 1e-12); close(up(0, 89, 128), 0.001, 1e-12); assert up(0, 128, 128) == 0
    b = 0
    for _ in range(20): b = up(b, 170, 128)
    close(b, -0.020, 1e-12)
    loads = rng(2).integers(0, 300, 1000)                                # the form of Algorithm 1 is the same rule
    same(up(0, loads, 128), 0.001 * np.sign(128 - loads), 1e-15)
    g, ids = gates(np.array([.604, .600]), 1, np.array([-.003, .003])); assert ids[0] == 1 and g[1] == 1
    s = np.array([.604, .600, .5]); g, ids = gates(s, 2, np.array([-.003, .003, 0])); close(g[0], .604 / 1.204, 1e-12)   # the gate uses s, not s + b
    # a small router with popular experts: the rule must bring MaxVio down, and the wrong sign must not
    def run(sign):
        g = rng(0); pop = g.normal(0, .35, 32); b = np.zeros(32)
        for _ in range(400):
            sc = sigmoid(g.normal(0, 0.5, (1024, 32)) + pop)
            load = np.bincount(np.argpartition(-(sc + b), 2, 1)[:, :2].ravel(), minlength=32); b -= sign * .001 * np.sign(load - load.mean())
        return (load.max() - load.mean()) / load.mean()
    on, off, wrong = run(1), run(0), run(-1); assert on < 0.6 and off > 2 and wrong > off, (on, off, wrong)
    r = json.loads((RES / 'part2_balance.json').read_text())['runs']['B bias rule']
    close(min(r['bias']), -0.104); close(max(r['bias']), 0.245)


@eq('bias-flip', 'When the bias changes the choice', tex=r'''s_A + b_A < s_B + b_B \quad\Longleftrightarrow\quad s_A - s_B < b_B - b_A''', kind='derived', source='Our algebra from DeepSeek-V3, Eq. 16', url=V3,
    matters='It says how strong the bias is: it decides close calls, and leaves a clear choice of the router alone.', at='the-bias-rule-written-out')
def _():
    s, b = rng(5).random((2, 5000)), rng(6).normal(0, .3, (2, 5000))
    left, right = s[0] + b[0] < s[1] + b[1], s[0] - s[1] < b[1] - b[0]
    assert (left == right).all() and 0.1 < left.mean() < 0.9
    assert not .62 - .003 < .60 + .003 and .604 - .003 < .600 + .003
    close(.62 - .003, .617, 1e-9); close(.604 - .003, .601, 1e-9); close(.600 + .003, .603, 1e-9)
    gap = sp.Rational(2, 100); step = sp.Rational(1, 1000)               # exact, so that the tie at step 10 is a tie
    first = next(n for n in range(100) if gap < 2 * n * step); close(first, 11, 0)


@eq('maxvio', 'How uneven the load is', tex=r'''\mathrm{MaxVio} = \frac{\max_i \mathrm{load}_i - \overline{\mathrm{load}}}{\overline{\mathrm{load}}}''', kind='paper', source='Wang et al. (2024), Eq. 4', url=WANG,
    matters='The GPU with the busiest expert sets the pace, so the largest load counts and not the average one.', at='a-simulation-watch-the-bias-even-out-the-load')
def _():
    mv = lambda l: (max(l) - np.mean(l)) / np.mean(l)
    close(mv([15, 5, 10, 10]), 0.5, 1e-12); assert mv([7] * 5) == 0; close(mv([20, 5, 5, 10]), 1, 1e-12)
    r = json.loads((RES / 'part2_balance.json').read_text())['runs']
    for name, a, b in [('A no balancing', 'load_last', 4.30), ('B bias rule', 'load_first', 3.88), ('B bias rule', 'load_last', 0.33)]:
        assert sum(r[name][a]) == 4096 * 8; close(mv(r[name][a]), b, 0.005)
    tail = r['B bias rule']['maxvio'][100:]; close(min(tail), 0.20, 0.005); close(max(tail), 0.45, 0.005)


@eq('chance-spread', 'The unevenness that chance alone makes', tex=r'''\sqrt{T\,p\,(1-p)} = \sqrt{4{,}096 \times \tfrac{1}{32} \times \tfrac{31}{32}} = 11.1 \text{ tokens}''', kind='standard', source='Standard deviation of the binomial distribution', url='https://en.wikipedia.org/wiki/Binomial_distribution',
    matters='It explains why no balancing rule can bring MaxVio to 0 on one batch of random tokens.', at='a-simulation-watch-the-bias-even-out-the-load')
def _():
    T, p = 4096, KR / NR
    close(p, 1 / 32, 0); close(math.sqrt(T * p * (1 - p)), 11.1, 0.05)
    n, q = 12, 1 / 32                                                    # small case: the exact distribution, all counts
    pr = [math.comb(n, k) * q ** k * (1 - q) ** (n - k) for k in range(n + 1)]
    mean = sum(k * x for k, x in enumerate(pr)); close(sum((k - mean) ** 2 * x for k, x in enumerate(pr)), n * q * (1 - q), 1e-12)
    ids = np.argpartition(rng(7).random((T, NR)), KR, 1)[:, :KR]          # a fair router that picks 8 different experts
    load = np.bincount(ids.ravel(), minlength=NR); close(load.std(), 11.1, 1.5)
    assert 2 < (load.max() - 128) / 11.1 < 5
    close(math.sqrt(4 * T * p * (1 - p)) / math.sqrt(T * p * (1 - p)), 2, 1e-12)


TOY = np.array([[.9, .1, .1, .1], [.8, .2, .1, .1], [.7, .1, .6, .2], [.1, .2, .3, .9]])


def bal(s, picks, k=1):
    """sum f_i P_i; picks: a list of the experts of each token."""
    T, n = s.shape
    f = n / (k * T) * np.bincount(np.ravel(picks), minlength=n)
    P = (s / s.sum(1, keepdims=True)).mean(0)
    return f, P, float(f @ P)


@eq('balance-loss', 'The balance loss', tex=r'''\mathcal{L}_{\mathrm{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad
f_i = \frac{N_r}{K_r T} \sum_{t=1}^{T} \mathbb{1}\big(\text{token } t \text{ picks expert } i\big), \qquad
P_i = \frac{1}{T} \sum_{t=1}^{T} \frac{s_{i,t}}{\sum_{j} s_{j,t}}''', kind='paper', source='DeepSeek-V3, Eq. 17 to 20', url=V3,
    matters='It is the older remedy for a router that collapses, and V3 keeps a very weak copy as a safety net.', at='the-classic-fix-an-auxiliary-loss')
def _():
    f, P, loss = bal(TOY, [0, 0, 0, 3]); same(f, [3, 0, 0, 1], 1e-12)
    for a, b in zip(P, [.480, .111, .185, .223]): close(a, b)
    close(loss, 1.664); close(loss / bal(TOY, [0, 1, 2, 3])[2], 1.66, 0.005)
    f, P, loss = bal(TOY, [0, 1, 2, 3]); same(f, 1, 1e-12); close(loss, 1, 1e-12); close(P.sum(), 1, 1e-12)
    for s2, want in [([[.9, .1], [.9, .1]], 1.8), ([[.9, .1], [.1, .9]], 1.0)]: s2 = np.array(s2); close(bal(s2, s2.argmax(1))[2], want, 1e-12)
    s = sigmoid(rng(8).normal(size=(64, NR))); f, P, _ = bal(s, np.argsort(-s, 1)[:, :KR], KR)
    close(f.mean(), 1, 1e-12); close(P.sum(), 1, 1e-12)                   # a fair share is 1; the shares add up to 1
    same(f, np.bincount(np.argsort(-s, 1)[:, :KR].ravel(), minlength=NR) / (64 * KR / NR), 1e-12)
    r = json.loads((RES / 'part2_balance.json').read_text())['runs']; close(r['A no balancing']['loss_last'] * 1e4, 1.114); close(r['B bias rule']['loss_last'] * 1e4, 1.002)


@eq('balance-slope', 'Which way the balance loss pushes', tex=r'''\frac{\partial}{\partial s_k} \sum_i f_i\, \frac{s_i}{S} = \frac{f_k}{S} - \frac{\sum_i f_i\, s_i}{S^2} = \frac{1}{S} \Big( f_k - \sum_i f_i\, \frac{s_i}{S} \Big)''', kind='derived', source='Our derivative of DeepSeek-V3, Eq. 17 to 20', url=V3,
    matters='It shows that the loss lowers the scores of busy experts, and that it does so by a gradient into the model.', at='which-way-the-loss-pushes')
def _():
    slope = lambda f, s: (f - f @ s / s.sum()) / s.sum()
    for seed in range(20):                                               # against finite differences
        f, s = rng(seed).random(6) * 3, rng(seed + 99).random(6) + .05
        part = lambda x: f @ x / x.sum()
        num = [(part(s + 1e-6 * e) - part(s - 1e-6 * e)) / 2e-6 for e in np.eye(6)]
        same(num, slope(f, s), 1e-6); same(f / s.sum() - f @ s / s.sum() ** 2, slope(f, s), 1e-12)
        same(slope(np.ones(6), s), 0, 1e-12)
    g = slope(np.array([3., 0, 0, 1]), TOY[0]); close(TOY[0].sum(), 1.2, 1e-12)
    close(3 * .75 + .1 / 1.2, 2.333); close(g[0], .556); close(g[1], -1.944)


@eq('maxvio-max', 'The largest possible MaxVio', tex=r'''\mathrm{MaxVio}_{\max} = \frac{T - T K_r / N_r}{T K_r / N_r} = \frac{N_r}{K_r} - 1 = \frac{256}{8} - 1 = 31''', kind='derived', source='Our bound from Wang et al. (2024), Eq. 4', url=WANG,
    matters='It tells you that the 31 in our collapse run is total collapse and not just a bad batch.', at='a-harsher-test-a-router-that-collapses')
def _():
    T, t, n, k = 4096, *sp.symbols('T N K', positive=True)
    assert sp.simplify((t - t * k / n) / (t * k / n) - (n / k - 1)) == 0
    close(NR / KR - 1, 31, 0); close((T - 128) / 128, 31, 0)
    worst = max((max(c.values()) - 4 * 2 / 4) / (4 * 2 / 4) for c in (Counter(e for p in picks for e in p) for picks in itertools.product(itertools.combinations(range(4), 2), repeat=4)))
    close(worst, 4 / 2 - 1, 0)                                           # every routing of 4 tokens over 4 experts
    assert max(json.loads((RES / 'part2_balance.json').read_text())['runs']['C feedback, no balancing']['maxvio']) == 31


@eq('node-score', 'The score that picks the 4 machines', tex=r'''\mathrm{score}_{n,t} = \sum_{i \,\in\, \mathrm{Topk}(\{s_{j,t} + b_j \,:\, j \text{ on node } n\},\ K_r / M)} (s_{i,t} + b_i)''', kind='derived', source='The rule of DeepSeek-V3, §2.1.2 (in words) and its reference code', url=CODE,
    matters='A free choice would send a token to 5.3 machines on average in our random test, over the slow network.', at='how-the-4-nodes-are-chosen')
def _():
    s = np.array([.90, .10, .30, .60, .55, .05, .20, .15, .25, .85, .05, .10])
    def route(s, m, k, best):
        score = np.sort(s.reshape(-1, 3), 1)[:, -best:].sum(1); nodes = np.argsort(-score)[:m]
        ids = sorted((e for e in range(12) if e // 3 in nodes), key=lambda e: -s[e])[:k]
        return score, set(nodes.tolist()), ids
    score, nodes, ids = route(s, 2, 4, 2)
    for a, b in zip(score, [1.20, 1.15, .45, .95]): close(a, b, 1e-9)
    assert nodes == {0, 1} and ids == [0, 3, 4, 2]; close(s[ids].sum(), 2.35, 1e-9)
    old, nodes, ids = route(s, 2, 4, 1); assert nodes == {0, 3} and set(ids[:3]) == {0, 9, 2}; close(s[ids].sum(), 2.15, 1e-9)
    w = np.array([.90, .89, .86, .88, .87, .01, .99, .10, .09]); sc = np.sort(w.reshape(3, 3), 1)[:, -2:].sum(1)   # a good guess, not always the best
    assert set(np.argsort(-sc)[:2].tolist()) == {0, 1} and np.sort(w[:6])[-4:].sum() < np.sort(w[[0, 1, 2, 6, 7, 8]])[-4:].sum()
    for seed in range(200):                                              # with K/M experts from each kept node, no other pair of nodes collects more
        s = rng(seed).random(12); score, nodes, _ = route(s, 2, 4, 2)
        best = max(sum(np.sort(s[3 * n:3 * n + 3])[-2:].sum() for n in pair) for pair in itertools.combinations(range(4), 2))
        close(sum(score[n] for n in nodes), best, 1e-12)
    r = json.loads((RES / 'part2_router.json').read_text()); t = r['token']
    sb = (np.array(t['s']) + t['bias']).reshape(NODES, -1); score = np.sort(sb, 1)[:, -KR // M:].sum(1)
    same(score, t['node_score'], 1e-6); assert sorted(np.argsort(-score)[:M].tolist()) == t['nodes'] == [0, 3, 4, 7]
    close(r['nodes_free_mean'], 5.30, 0.005); close(r['over4'], 0.83, 0.005)


# ---------------------------------------------------------------------------------- page 3: MLA
WUK = np.array([[1., 2], [0, 1]])


@eq('mla-latent', 'One short vector for all keys and values', tex=r'''c^{KV}_t = W^{DKV} h_t, \qquad k^{C}_t = W^{UK} c^{KV}_t, \qquad v^{C}_t = W^{UV} c^{KV}_t''', kind='paper', source='DeepSeek-V2, Eq. 9 to 11; DeepSeek-V3, Eq. 1, 2 and 5', url=V2,
    matters='Only the short vector is stored, so the cache no longer grows with the number of heads.', at='compress-then-cache-the-compressed-version', main=True)
def _():
    c = np.array([[1, 1, 0, 0], [0, 0, 1, 1]]) @ np.array([2, 1, 1, 0]); same(c, [3, 1]); same(WUK @ c, [5, 1])
    down, uk, uv = rng(1).normal(size=(3, 20)), rng(2).normal(size=(16, 3)), rng(3).normal(size=(16, 3))
    h = rng(4).normal(size=(20, 50))
    assert np.linalg.matrix_rank(np.vstack([uk @ down @ h, uv @ down @ h])) == 3       # keys and values together: rank of the latent
    assert np.linalg.matrix_rank(rng(5).normal(size=(32, 20)) @ h) == 20               # a direct matrix: up to the width of h
    close(NH * DH, 16_384, 0)


@eq('mla-cache', 'What one token leaves in memory', tex=[r'''\text{MLA cache per token} = (d_c + d^R_h) \times l \times b''', r'''(512 + 64) \times 61 \times 2 = 70{,}272 \text{ bytes} = 68.6 \text{ KiB}'''], kind='paper', source='DeepSeek-V2, §2.1.3 and Table 1 (in numbers); the bytes are ours', url=V2,
    matters='This number times the length of the chat is the memory a conversation holds on the GPU.', at='compress-then-cache-the-compressed-version', main=True)
def _():
    cache = lambda dc, dr, l, b: sum(np.zeros(n, dtype=f'V{b}').nbytes for _ in range(l) for n in (dc, dr))   # real buffers
    close(cache(4, 2, 2, 2), 24, 0); close(cache(DC, DR, L, 2), 70_272, 0); close(70_272 / 1024, 68.6, 0.05)
    close(cache(DC, DR, L, 2) * 131_072 / 2 ** 30, 8.58, 0.005); close(8 * 81_559 / 1024, 637, .5); assert int(8 * 81_559 * 2 ** 20 / (70_272 * 131_072)) == 74
    close((512 + 16 + 128) * L, 40_016, 0)
    close((DC + DR) / (2 * DH), 2.25, 0); close(1 - 576 * 60 * 6 / 8 / 389_120, 0.933); close(1 - 576 * 60 * 2 / 389_120, 0.822)


@eq('mha-cache', 'What plain attention would leave in memory', tex=r'''\underbrace{128}_{\text{heads}} \times \underbrace{(192 + 128)}_{\text{key + value}} \times \underbrace{61}_{\text{layers}} \times \underbrace{2}_{\text{bytes}} = 4{,}997{,}120 \text{ bytes}''', kind='derived', source='DeepSeek-V2, Table 1, with the head sizes of V3 and 2 bytes for a number', url=V2,
    matters='It is the size MLA is compared with: 71 times more, so one chat of 128K tokens nearly fills eight 80 GB GPUs.', at='how-small-is-70272-bytes')
def _():
    b = NH * ((DH + DR) + DV) * L * 2
    close(b, 4_997_120, 0); close(b / 1024, 4880, 0); close(b / 70_272, 71.1, 0.05)
    close(b * 131_072 / 2 ** 30, 610, 0.005); assert .9 < b * 131_072 / (8 * 81_559 * 2 ** 20) < 1
    close(2 * 8 * 128 * L * 2 / 70_272, 3.56, 0.005)


@eq('absorb-key', 'Move the matrix to the query', tex=r'''q^{\top} \big(W^{UK} c\big) \;=\; \big(W^{UK\top} q\big)^{\top} c''', kind='derived', source='Our algebra for DeepSeek-V2, §2.1.2 ("can be absorbed")', url=V2,
    matters='Without it every key of every earlier token would be computed again at each step.', at='absorption-never-rebuild-the-keys-at-all', main=True)
def _():
    q, c = np.array([1., 1]), np.array([3., 1]); same(WUK.T @ q, [1, 3]); close(q @ (WUK @ c), 6, 0); close((WUK.T @ q) @ c, 6, 0)
    for seed in range(50):
        g = rng(seed); W, q, c = g.normal(size=(DH, DC)), g.normal(size=DH), g.normal(size=DC)
        close(q @ (W @ c), (W.T @ q) @ c, 1e-9)
    n, m = 2, 3                                                           # and as symbols, term by term
    W, q, c = sp.Matrix(n, m, sp.symbols('w:6')), sp.Matrix(sp.symbols('q:2')), sp.Matrix(sp.symbols('c:3'))
    assert sp.expand((q.T * (W * c))[0] - ((W.T * q).T * c)[0]) == 0


@eq('attention', 'From scores to the output of a head', tex=r'''a_j = \frac{e^{\beta\, q^{\top} k_j}}{\sum_{m} e^{\beta\, q^{\top} k_m}}, \qquad o = \sum_j a_j\, v_j''', kind='paper', source='DeepSeek-V2, Eq. 18; DeepSeek-V3, Eq. 10; the scale is from Vaswani et al. (2017)', url=V2,
    matters='Without the scale, scores of long keys are so large that one weight takes nearly everything.', at='absorption-never-rebuild-the-keys-at-all')
def _():
    beta = 1 / math.sqrt(DH + DR); a = softmax(beta * np.array([7., 0]))
    close(7 * beta, .505); close(a[0], .62, .005); close(a[1], .38, .005); close(math.sqrt(192), 13.9, .05)
    g = rng(9); score = (g.normal(size=(40_000, 192)) * g.normal(size=(40_000, 192))).sum(1)
    close(score.std(), 13.9, .3); close((score * beta).std(), 1, .02)
    raw = score[:4000].reshape(-1, 8); assert softmax(raw).max(1).mean() > .9 > .6 > softmax(raw * beta).max(1).mean()
    r = CFG['rope_scaling']; close((.1 * r['mscale'] * math.log(r['factor']) + 1) ** 2, 1.87, .005)
    close(r['original_max_position_embeddings'] * r['factor'], 163_840, 0)


@eq('absorb-value', 'Mix first, then apply the matrix once', tex=r'''o = \sum_j a_j \big(W^{UV} c_j\big) = W^{UV} \Big( \sum_j a_j\, c_j \Big)''', kind='derived', source='Our algebra for DeepSeek-V2, §2.1.2 ("can be absorbed")', url=V2,
    matters='It removes the other half of the rebuild: no value of an earlier token is ever computed.', at='absorption-never-rebuild-the-keys-at-all')
def _():
    W, c = np.array([[1., 0], [1, 1]]), np.array([[3., 1], [1, 3]]); same(c @ W.T, [[3, 4], [1, 4]])
    a = np.array([.5, .5]); same(a @ (c @ W.T), [2, 4]); same(a @ c, [2, 2]); same(W @ (a @ c), [2, 4])
    for seed in range(20):
        g = rng(seed); W, c, a = g.normal(size=(8, 32)), g.normal(size=(30, 32)), softmax(g.normal(size=30))
        same(sum(a[j] * (W @ c[j]) for j in range(30)), W @ (a @ c), 1e-9)


@eq('absorb-cost', 'The work for one cached token, both ways', tex=[r'''\underbrace{32{,}768 \times 512}_{\text{rebuild keys and values}} + \underbrace{128 \times (192 + 128)}_{\text{score and mix}} = 16{,}818{,}176''', r'''128 \times (576 + 512) = 139{,}264'''], kind='count', source='Counted from the shapes in config.json', url=CODE,
    matters='The absorbed order does about 120 times less work for each earlier token.', at='absorption-never-rebuild-the-keys-at-all')
def _():
    mul = lambda A, B: A[0] * A[1] * B[1]                                 # multiply-adds of a matrix product
    rebuild = NH * (mul((DH, DC), (DC, 1)) + mul((DV, DC), (DC, 1))); score_mix = NH * ((DH + DR) + DV)
    naive, absorbed = rebuild + score_mix, NH * ((DC + DR) + DC)
    close(rebuild, 32_768 * 512, 0); close(naive, 16_818_176, 0); close(absorbed, 139_264, 0); close(naive / absorbed, 120.8, .05)
    fixed = NH * (mul((DC, DH), (DH, 1)) + mul((DV, DC), (DC, 1))); close(fixed, 16_777_216, 0)
    close(64 * naive / (64 * absorbed + fixed), 42, .5); assert abs(10 ** 7 * naive / (10 ** 7 * absorbed + fixed) - naive / absorbed) < .01


def turn(steps, d=2, step=math.pi / 6):
    """The rotation of RoPE for a position: one 2 x 2 turn for each pair, each pair with its own speed."""
    R = np.zeros((d, d))
    for i in range(d // 2):
        a = steps * step * 10000 ** (-2 * i / d); R[2*i:2*i+2, 2*i:2*i+2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return R


@eq('rope-distance', 'After RoPE, only the distance counts', tex=r'''(R_t\, q)^{\top} (R_j\, k) = q^{\top} R_t^{\top} R_j\, k = q^{\top} R_{j-t}\, k''', kind='paper', source='RoFormer (Su et al., 2021), Eq. 16', url=ROPE,
    matters='The model learns "three tokens back" once, and it holds at every place in the text.', at='why-position-needs-its-own-small-key')
def _():
    q = np.array([1., 0]); close((turn(3) @ q) @ (turn(1) @ q), .5, 1e-12); close((turn(9) @ q) @ (turn(7) @ q), .5, 1e-12)
    for seed in range(50):
        g = rng(seed); q, k = g.normal(size=(2, DR)); t, j = g.integers(0, 60, 2); s = (turn(t, DR) @ q) @ (turn(j, DR) @ k)
        close(s, q @ turn(t, DR).T @ turn(j, DR) @ k, 1e-9); close(s, q @ turn(j - t, DR) @ k, 1e-9); close(s, (turn(t + 9, DR) @ q) @ (turn(j + 9, DR) @ k), 1e-9)


@eq('rope-clash', 'Why a rotated key cannot be absorbed', tex=r'''q^{\top} R_{j-t}\, W^{UK} c_j = \big( W^{UK\top} R_{t-j}\, q \big)^{\top} c_j''', kind='derived', source='Our algebra for DeepSeek-V2, §2.1.3', url=V2,
    matters='With rotated content keys, each cached token needs its own changed query, and the saving of absorption is gone.', at='why-position-needs-its-own-small-key')
def _():
    d, dc = 16, 10
    for seed in range(20):
        g = rng(seed); W, q, c = g.normal(size=(d, dc)), g.normal(size=d), g.normal(size=dc); t, j = g.integers(0, 50, 2)
        close(q @ turn(j - t, d) @ W @ c, (W.T @ turn(t - j, d) @ q) @ c, 1e-9)
    asked = {tuple(np.round(W.T @ turn(20 - j, d) @ q, 9)) for j in range(20)}; assert len(asked) == 20    # one changed query for each cached position
    R, c = np.array([[0., -1], [1, 0]]), np.array([3., 1]); same(turn(3), R, 1e-12)
    same(R @ (WUK @ c), [-1, 5]); same(R @ c, [-1, 3]); same(WUK @ (R @ c), [5, 3])


@eq('mla-position', 'The position key and the two queries', tex=r'''k^{R}_t = \mathrm{RoPE}\big(W^{KR} h_t\big), \qquad
c^{Q}_t = W^{DQ} h_t, \qquad
q^{C}_t = W^{UQ} c^{Q}_t, \qquad
q^{R}_t = \mathrm{RoPE}\big(W^{QR} c^{Q}_t\big)''', kind='paper', source='DeepSeek-V2, Eq. 12 to 15; DeepSeek-V3, Eq. 3 and 6 to 8', url=V2,
    matters='A separate key of 64 numbers carries the position, so the content key needs no rotation and can be absorbed.', at='why-position-needs-its-own-small-key')
def _():
    shapes = dict(KR=(DR, D), DQ=(RQ, D), UQ=(NH * DH, RQ), QR=(NH * DR, RQ))
    assert shapes['UQ'][1] == shapes['DQ'][0] == shapes['QR'][1]
    close(NH * DR, 8192, 0); close(NH * DR / (DC + DR), 14, .3)
    # small layer: key and query made at positions t and j; the position score follows the distance only
    g = rng(1); d, r, nh, dr = 12, 7, 3, 4
    WKR, WDQ, WQR = g.normal(size=(dr, d)), g.normal(size=(r, d)), g.normal(size=(nh * dr, r)); h, x = g.normal(size=(2, d))
    k = lambda j: turn(j, dr) @ (WKR @ h); q = lambda t: (WQR @ (WDQ @ x)).reshape(nh, dr) @ turn(t, dr).T
    same(q(9) @ k(4), q(29) @ k(24), 1e-9); assert np.abs(q(9) @ k(4) - q(9) @ k(5)).max() > 1e-3


@eq('two-part-score', 'Content and position are scored apart', tex=r'''q_{t,i}^{\top} k_{j,i} = \underbrace{q^{C\,\top}_{t,i}\, k^{C}_{j,i}}_{\text{content: what is it?}} + \underbrace{q^{R\,\top}_{t,i}\, k^{R}_{j}}_{\text{position: where is it?}}''', kind='paper', source='DeepSeek-V2, Eq. 16 to 18; DeepSeek-V3, Eq. 4, 9 and 10', url=V2,
    matters='The first part can be read from the latent and the second from the small key, so nothing is rebuilt.', at='why-position-needs-its-own-small-key')
def _():
    close(np.dot([1, 2, 1, 0], [3, 1, 2, 0]), 7, 0); close(1 * 3 + 2 * 1, 5, 0)
    g = rng(2); qc, qr, c, kr, W = g.normal(size=DH), g.normal(size=DR), g.normal(size=DC), g.normal(size=DR), g.normal(size=(DH, DC))
    whole = np.concatenate([qc, qr]) @ np.concatenate([W @ c, kr]); assert DH + DR == 192
    close(whole, (W.T @ qc) @ c + qr @ kr, 1e-9)


# ---------------------------------------------------------------------------------- page 4: MTP and the count
@eq('gloeckle-loss', 'One loss for each future token', tex=r'''L_n = -\sum_{t} \sum_{i=1}^{n} \log P(x_{t+i} \mid z_t)''', kind='paper', source='Gloeckle et al. (2024), §2', url=MTP,
    matters='It is the design V3 started from: every head guesses alone, without the tokens in between.', at='multi-token-prediction-learning-to-see-two-tokens-ahead')
def _():
    close(-math.log(.5), .693); close(-math.log(.25), 1.386); close(-math.log(.5) - math.log(.25), 2.079, 6e-4)
    a, b = softmax(rng(0).normal(size=5)), softmax(rng(1).normal(size=5))
    joint = np.outer(a, b); same(-np.log(joint), -np.log(a)[:, None] - np.log(b)[None], 1e-12)     # independent: the log splits
    dep = np.array([[.5, 0], [0, .5]]); assert abs(dep[0, 0] - dep.sum(1)[0] * dep.sum(0)[0]) > .2       # dependent: it does not


@eq('chain-rule', 'Two tokens, one after the other', tex=r'''P(t_2, t_3 \mid t_1) = P(t_2 \mid t_1) \times P(t_3 \mid t_1, t_2)''', kind='standard', source='The chain rule of probability', url='https://en.wikipedia.org/wiki/Chain_rule_(probability)',
    matters='A head that cannot see the token in between can give a good chance to a pair that no text contains.', at='multi-token-prediction-learning-to-see-two-tokens-ahead')
def _():
    p = softmax(rng(3).normal(size=60)).reshape(3, 4, 5)                 # any joint distribution of t1, t2, t3
    p1, p12 = p.sum((1, 2)), p.sum(2)
    same(p / p1[:, None, None], (p12 / p1[:, None])[:, :, None] * (p / p12[:, :, None]), 1e-12)
    joint = np.array([[.5, 0], [0, .5]])                                 # green tea, green coffee; black tea, black coffee
    blind = joint.sum(0); close(joint.sum(1)[0] * blind[1], .25, 0); close(joint[0, 1], 0, 0)
    best = min(-(.5 * math.log(x) + .5 * math.log(1 - x)) for x in np.linspace(.01, .99, 99)); close(best, .693)
    close(-math.log(joint[0, 0] / joint[0].sum()), 0, 0)


@eq('mtp-module', 'The module that looks two tokens ahead', tex=r'''h'^{k}_i = M_k\big[\mathrm{RMSNorm}(h^{k-1}_i);\ \mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\big], \qquad
h^{k}_{1:T-k} = \mathrm{TRM}_k\big(h'^{k}_{1:T-k}\big), \qquad
P^{k}_{i+k+1} = \mathrm{OutHead}\big(h^{k}_i\big)''', kind='paper', source='DeepSeek-V3, Eq. 21 to 23', url=V3,
    matters='It is given the true next token, so its guess of the token after it is not blind.', at='multi-token-prediction-learning-to-see-two-tokens-ahead')
def _():
    norm = lambda x: x / np.sqrt((x ** 2).mean(-1, keepdims=True))
    close(norm(np.array([3., 4]))[0], .85, .005); close(norm(np.array([3., 4]))[1], 1.13, .005); close(math.sqrt(12.5), 3.54, .005)
    x = rng(0).normal(size=40); same(norm(1000 * x), norm(x), 1e-9)
    # a small module with a causal block: T inputs, T - k outputs, each a distribution over the vocabulary
    g = rng(1); d, V, T, k = 6, 9, 5, 1; emb, head, Mk = g.normal(size=(V, d)), g.normal(size=(V, d)), g.normal(size=(d, 2 * d))
    h0 = g.normal(size=(T, d)); t = g.integers(0, V, T)
    def module(h0, t):
        joined = np.concatenate([norm(h0[:T - k]), norm(emb[t[k:]])], 1); assert joined.shape == (T - k, 2 * d)
        x = joined @ Mk.T; x = x + np.cumsum(x, 0) / np.arange(1, T - k + 1)[:, None]          # stands for TRM_k: sees earlier positions only
        return softmax(x @ head.T)
    P = module(h0, t); assert P.shape == (T - k, V); same(P.sum(1), 1, 1e-12)
    t2 = t.copy(); t2[3] = (t[3] + 1) % V; Q = module(h0, t2)              # token 4 feeds position 3: positions 1 and 2 must not change
    same(P[:2], Q[:2], 1e-12); assert np.abs(P[2] - Q[2]).max() > 1e-6
    close(Mk.shape[0], d, 0); close(2 * D, 14_336, 0)


@eq('mtp-loss', 'The loss with the extra prediction', tex=r'''\mathcal{L}^{k}_{\mathrm{MTP}} = -\frac{1}{T} \sum_{i=2+k}^{T+1} \log P^{k}_i[t_i], \qquad
\mathcal{L} = \mathcal{L}_{\mathrm{main}} + \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}^{k}_{\mathrm{MTP}}''', kind='paper', source='DeepSeek-V3, Eq. 24 and 25', url=V3,
    matters='The weight decides how hard the second guess pulls on the model: 0.3 early in training, 0.1 late.', at='multi-token-prediction-learning-to-see-two-tokens-ahead', main=True)
def _():
    def loss(P, t, T, k): return -sum(math.log(P[i][t[i]]) for i in range(2 + k, T + 2)) / T     # t and P are counted from 1
    T, k = 5, 1; t = {i: 0 for i in range(1, 7)}
    assert len(range(2 + k, T + 2)) == T - k == 4
    close(loss({i: [.25, .75] for i in range(3, 7)}, t, T, k), 1.109)
    close(-math.log(.25), 1.386); close(-math.log(.5), .693); close(-math.log(1), 0, 0)
    total = lambda main, extra, lam: main + lam / len(extra) * sum(extra)
    close(total(2.0, [2.6], .3), 2.78, 1e-9); close(total(2.0, [2.6], .1), 2.26, 1e-9)
    close(total(2.0, [2.6] * 4, .3), 2.78, 1e-9)                         # dividing by D: more modules are not louder


@eq('draft-tokens', 'Tokens for each step with one draft', tex=r'''\text{tokens per step} = 1 + p''', kind='derived', source='Our mean, for the acceptance rate of DeepSeek-V3, §5.4.3', url=V3,
    matters='It is the ceiling on the gain: with 85% to 90% accepted, no more than 1.85 to 1.90 times.', at='at-inference-drop-it-or-use-it-as-a-drafter')
def _():
    p = sp.symbols('p'); assert sp.expand(2 * p + (1 - p) - (1 + p)) == 0
    close(1 + .5, 3 / 2, 0)
    for q, want in [(.85, 1.85), (.90, 1.90)]: close((1 + (rng(4).random(400_000) < q)).mean(), want, .003)


@eq('draft-speed', 'The speed-up after the cost of the draft', tex=r'''\text{speed-up} = \frac{1 + p}{1 + c}''', kind='derived', source='Our estimate from two numbers in DeepSeek-V3, §5.4.3', url=V3,
    matters='It shows when drafting loses time: when the accepted share is smaller than the extra time of a step.', at='at-inference-drop-it-or-use-it-as-a-drafter')
def _():
    speed = lambda p, c: (1 + p) / (1 + c)
    close(1.85 / 1.8, 1.028); close(1.85 / 1.8 - 1, .028); close(1.90 / 1.8 - 1, .056)
    close(speed(.85, .028), 1.8, .001); close(speed(.90, .056), 1.8, .001)
    for p, c in rng(5).random((500, 2)): assert (speed(p, c) < 1) == (p < c)
    n = 200_000; got = 1 + (rng(6).random(n) < .85); close(got.sum() / (n * 1.028), speed(.85, .028), .005)      # tokens over time, simulated


def attention_shapes():
    """Every weight of one MLA layer of V3, as in the released code."""
    return [(D, RQ), (RQ,), (RQ, NH * (DH + DR)), (D, DC + DR), (DC,), (DC, NH * (DH + DV)), (NH * DV, D)]


A = sum(math.prod(s) for s in attention_shapes())
F, E, G = 3 * D * W, 3 * D * WE, NR * D + NR


@eq('mla-count', 'Parameters of the attention in one layer', tex=r'''\begin{aligned}
\text{MLA, one layer} ={}& \underbrace{d\,r_q + r_q}_{\text{query down, norm}} + \underbrace{r_q\,n_h\,(d_h + d^R_h)}_{\text{query up}} + \underbrace{d\,(d_c + d^R_h) + d_c}_{\text{KV down, norm}} \\
&+ \underbrace{d_c\,n_h\,(d_h + d_v)}_{\text{KV up}} + \underbrace{n_h\,d_v\,d}_{\text{output}}
\end{aligned}''', kind='derived', source='Counted from the weights in the released code', url=CODE,
    matters='Attention is 1.7% of the stored model, but about 30% of what one token uses.', at='the-671b-and-37b-counted-from-configjson')
def _():
    five = [D * RQ + RQ, RQ * NH * (DH + DR), D * (DC + DR) + DC, DC * NH * (DH + DV), NH * DV * D]
    assert five == [11_011_584, 37_748_736, 4_129_280, 16_777_216, 117_440_512]
    close(sum(five), 187_107_328, 0); close(A, sum(five), 0)


@eq('total-count', 'The 671 billion, added up', tex=r'''\text{total} = \underbrace{2\,V d}_{\text{embedding, head}} + \underbrace{61\,(A + 2d)}_{\text{attention, norms}} + \underbrace{3\,F}_{\text{dense FFN}} + \underbrace{58\,(257\,E + G)}_{\text{experts, router}} + \underbrace{d}_{\text{last norm}}''', kind='derived', source='Counted from config.json of DeepSeek-V3', url='https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json',
    matters='It checks the 671B of the paper to the last parameter, and shows that nearly all of it is experts.', at='the-671b-and-37b-counted-from-configjson', main=True)
def _():
    assert (L, L - DENSE, NR + NS) == (61, 58, 257)
    five = [2 * VOC * D, L * (A + 2 * D), DENSE * F, (L - DENSE) * ((NR + NS) * E + G), D]
    assert five == [1_853_358_080, 11_414_421_504, 1_189_085_184, 656_569_547_264, 7_168]
    close(sum(five), 671_026_419_200, 0); close(G, 1_835_264, 0)
    lib = json.loads((RES / 'part2_params.json').read_text()); close(lib['total'], sum(five), 0)
    close(2*10*2 + 2*(20 + 2*2) + 24 + (4*6 + 3*2 + 3) + 2, 147, 0)
    close(58 * NR * E / sum(five), .9745, 5e-5); close(L * A / sum(five), .017)


@eq('active-count', 'What one token uses', tex=[r'''\text{active} = \text{total} - L_{\mathrm{MoE}} \times (N_r - K_r) \times P_{\mathrm{expert}}''', r'''671{,}026{,}419{,}200 - 58 \times 248 \times 44{,}040{,}192 = 37{,}552{,}297{,}472'''], kind='derived', source='Counted from config.json of DeepSeek-V3', url='https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json',
    matters='The stored size sets the memory you need, and the active size sets the work for each token.', at='the-671b-and-37b-counted-from-configjson', main=True)
def _():
    close(2 * 4 * 10 + 20 - 2 * (4 - 1) * 10, 40, 0)
    used = 2 * VOC * D + L * (A + 2 * D) + DENSE * F + 58 * ((KR + NS) * E + G) + D           # added up from what does run
    close(671_026_419_200 - 58 * (NR - KR) * E, used, 0); close(used, 37_552_297_472, 0)
    close((used - VOC * D) / 1e9, 36.63, .005); close(used / 671_026_419_200, .056); close(671.03 / 37.55, 18, .2); close(L * A / used, .30, .005)


@eq('mtp-count', 'Parameters of the extra layer', tex=r'''\text{MTP module} = \underbrace{A + 2d + 257\,E + G}_{\text{one MoE layer}} + \underbrace{d \times 2d}_{M_k} + \underbrace{3d}_{\text{three norms}} = 11{,}610{,}068{,}224''', kind='derived', source='Counted from the parts in DeepSeek-V3, §2.2, and the checkpoint notes', url='https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md',
    matters='It explains why the model page says 685B while the paper says 671B.', at='why-hugging-face-says-685b')
def _():
    layer = A + 2 * D + (NR + NS) * E + G; mtp = layer + D * 2 * D + 3 * D
    close(layer, 11_507_286_272, 0); close(D * 2 * D, 102_760_448, 0); close(mtp, 11_610_068_224, 0)
    close(671_026_419_200 + mtp + 2 * VOC * D, 684_489_845_504, 0)
