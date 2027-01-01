"""Tests for the equations of code/deepseek/part8.md: GRPO's group, voting, proof rewards, tree search, tiles, OCR tokens, ESFT."""
import itertools, math
import numpy as np
import sympy as sp
from bench import eq, close

DSM = 'https://arxiv.org/abs/2402.03300'; V2 = 'https://arxiv.org/abs/2511.22570'; P15 = 'https://arxiv.org/abs/2408.08152'
GRM = 'https://arxiv.org/abs/2504.02495'; VL2 = 'https://arxiv.org/abs/2412.10302'; OCR = 'https://arxiv.org/abs/2510.18234'
ESFT = 'https://arxiv.org/abs/2407.01906'; OCRCODE = 'https://github.com/deepseek-ai/DeepSeek-OCR'
VOTE = 'rl-enhances-majk-but-not-passk'


@eq('group-advantage', 'The group comparison of GRPO, as code computes it',
    tex=r'''\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \ldots, r_G)}{\operatorname{std}(r_1, \ldots, r_G) + \epsilon}''',
    kind='paper', source='DeepSeekMath, §4.1.2; the epsilon is from code such as TRL', url=DSM,
    matters='The group replaces a second large network that would have to predict the score.', at='grpo-is-born')
def _():
    def adv(r, e=1e-4):
        m = sum(r) / len(r); s = math.sqrt(sum((x - m) ** 2 for x in r) / len(r)); return m, s, [(x - m) / (s + e) for x in r]
    m, s, a = adv([1, 0, 0, 1]); close(m, .5); close(s, .5)
    for x, y in zip(a, (1, -1, -1, 1)): close(x, y)
    assert adv([0, 0, 0, 0])[2] == [0, 0, 0, 0]
    close(np.std([1, 0, 0, 1], ddof=1), .577); close(.5 / (np.std([1, 0, 0, 1], ddof=1) + 1e-4), .866)   # TRL divides by G - 1
    try: adv([0, 0, 0, 0], 0); raise AssertionError('0/0 should fail')
    except ZeroDivisionError: pass


def every(p, K, win):
    """Add up the chances of all 2^K right/wrong patterns that `win` accepts."""
    return sum(math.prod(p if x else 1 - p for x in d) for d in itertools.product((0, 1), repeat=K) if win(sum(d)))


@eq('pass-at-k', 'Pass@K: at least one of K samples is right',
    tex=r'''\text{Pass@}K = 1 - (1 - p)^K''',
    kind='derived', source='Derived here; DeepSeekMath, Figure 7, measures it by counting', url=DSM,
    matters='It shows what a model can find, even when its usual answer is wrong.', at=VOTE, main=True)
def _():
    f = lambda p, K: 1 - (1 - p) ** K
    close(f(.3, 4), .76, .001); close(f(.6, 3), .936); assert min(f(.4, 33), f(.6, 33)) > .999
    for p in (.05, .3, .6, .9):
        for K in range(1, 10): assert abs(every(p, K, lambda j: j >= 1) - f(p, K)) < 1e-12


@eq('maj-at-k', 'Maj@K with two possible answers',
    tex=r'''\text{Maj@}K = \sum_{j > K/2} \binom{K}{j}\, p^{j} (1-p)^{K-j}''',
    kind='standard', source='Binomial distribution, Condorcet (1785); DeepSeekMath, Figure 7, measures it by counting', url=DSM,
    matters='A vote makes the favourite answer stronger, so it helps only a model that is usually right.', at=VOTE, main=True)
def _():
    f = lambda p, K: sum(math.comb(K, j) * p ** j * (1 - p) ** (K - j) for j in range(K // 2 + 1, K + 1))
    close(f(.6, 3), .648); close(f(.4, 3), .352); close(f(.6, 33), .879); close(f(.4, 33), .121)
    for p in (.2, .4, .6, .9):
        for K in (1, 3, 5, 9): assert abs(every(p, K, lambda j: j > K / 2) - f(p, K)) < 1e-12
    for K in range(1, 60, 2):                                   # Condorcet: up above one half, down below it
        assert f(.6, K + 2) > f(.6, K) and f(.4, K + 2) < f(.4, K) and abs(f(.5, K) - .5) < 1e-9
    assert f(.6, 401) > .999


@eq('sharpen', 'Sharpening a distribution',
    tex=r'''p'_a = \frac{p_a^{\alpha}}{\sum_b p_b^{\alpha}}''',
    kind='derived', source='Our toy, not a formula of the paper; the same as sampling at temperature 1 / alpha', url='',
    matters='It moves Maj@K and Pass@K in different directions without teaching the model anything.', at=VOTE)
def _():
    f = lambda p, a: np.asarray(p) ** a / (np.asarray(p) ** a).sum()
    A, B = np.array([.5, .2, .15, .1, .05]), np.array([.25, .45, .15, .1, .05])
    close((A ** 2).sum(), .325); close(f(A, 2)[0], .77, .001); close(f(B, 2)[0], .21, .002)
    close(A[0] / A[1], 2.5); close(f(A, 2)[0] / f(A, 2)[1], 6.25)
    g = np.random.default_rng(0)
    for _ in range(300):
        z = g.normal(size=5); p = np.exp(z) / np.exp(z).sum(); a = g.uniform(1.05, 4); s = f(p, a)
        t = np.exp(z * a) / np.exp(z * a).sum()                 # softmax at temperature 1 / a
        assert np.allclose(s, t) and (np.argsort(s) == np.argsort(p)).all() and s.max() > p.max()
    def win(p, K):
        t = 0
        for d in itertools.product(range(5), repeat=K):
            c = [d.count(i) for i in range(5)]
            if c[0] == max(c): t += math.prod(p[i] for i in d) / c.count(max(c))
        return t
    close(win(B, 3), .2375); close(win(f(B, 2), 3), .146); close(.25 ** 2 * (3 - .5), .156)
    for p in (B, f(B, 2)): assert abs(p[0] * (1 + p[0] - (p ** 2).sum()) - win(p, 3)) < 1e-12
    close(1093 / 2000, .5465)


R_score = lambda s1, s: 1 - abs(s1 - s)
STOPS = (0, .5, 1)


@eq('verifier-score', 'The score reward of the verifier',
    tex=r'''R_{\text{score}}(s', s) = 1 - |s' - s|''',
    kind='paper', source='DeepSeekMath-V2, Eq. 1', url=V2,
    matters='It pays a grader for agreeing with experts, and a near miss more than a full miss.', at='the-problem-a-right-answer-is-not-a-right-proof')
def _():
    close(R_score(1, .5), .5); close(R_score(.5, 1), .5); close(R_score(0, 1), 0)
    for s in STOPS:
        assert max(STOPS, key=lambda g: R_score(g, s)) == s and R_score(s, s) == 1 and all(0 <= R_score(g, s) <= 1 for g in STOPS)


@eq('verifier-reward', 'The verifier is also paid for its reasons',
    tex=r'''R_V = R_{\text{format}} \times R_{\text{score}} \times R_{\text{meta}}''',
    kind='paper', source='DeepSeekMath-V2, Eq. 3', url=V2,
    matters='Without the last factor, a right score with invented reasons gets the full reward.', at='the-problem-a-right-answer-is-not-a-right-proof')
def _():
    cases = [(f, R_score(a, b), m) for f in (0, 1) for a in STOPS for b in STOPS for m in STOPS]
    for c in cases:
        r = math.prod(c); assert 0 <= r <= min(c) and (r == 0) == (0 in c)
    assert math.prod((1, R_score(0, 0), 0)) == 0 and sum((1, R_score(0, 0), 0)) == 2


@eq('generator-reward', 'The reward of the proof writer',
    tex=r'''R = R_{\text{format}} \times \left(0.76\, s + 0.24\, (1 - |s' - s|)\, m\right)''',
    kind='paper', source='DeepSeekMath-V2, Eq. 5 and 6 joined', url=V2,
    matters='It pays for an honest note about gaps, so the model learns to look for them.', at='the-problem-a-right-answer-is-not-a-right-proof', main=True)
def _():
    R = lambda s, own, m, f=1: f * (.76 * s + .24 * R_score(own, s) * m)
    close(R(.5, .5, 1), .62); close(R(.5, 1, 1), .5); close(R(.5, 1, 0), .38); close(R(1, 1, 1), 1); close(R(0, 0, 1), .24); close(R(0, 1, 1), 0)
    for s in STOPS:
        for own in STOPS:
            for m in STOPS:
                assert R(s, s, m) >= R(s, own, m) and 0 <= R(s, own, m) <= 1 and R(s, own, m, 0) == 0
    honest = [R(s, s, 1) for s in STOPS]; assert honest == sorted(honest)       # a better proof pays more
    assert all(R(b, 0, 0) > R(a, a, 1) for a, b in ((0, .5), (.5, 1)))           # even with no credit for the self-check


@eq('tree-score', 'How RMaxTS picks a branch',
    tex=r'''Q(s, a) = \frac{W_\gamma(s, a)}{N_\gamma(s, a)} + \sqrt{\frac{2 \ln \sum_{a'} N_\gamma(s, a')}{N_\gamma(s, a)}}''',
    kind='paper', source='DeepSeek-Prover-V1.5, Eq. 7 to 9, after UCB1 (Auer et al., 2002)', url=P15,
    matters='Without the bonus, the search stays with the first branch that paid.', at='how-the-tree-search-picks-its-next-step')
def _():
    def Q(R, others, g=1.0):
        N = lambda n: sum(g ** k for k in range(n))
        W = sum(g ** (len(R) - t) * r for t, r in enumerate(R, 1))
        return W / N(len(R)) + math.sqrt(2 * math.log(N(len(R)) + sum(N(n) for n in others)) / N(len(R)))
    A, B = [1, 0, 0, 1, 0, 0, 0, 0], [1, 0]
    close(math.log(10), 2.303); close(Q(A, [2]), 1.01, .005); close(Q(B, [8]), 2.02, .005)
    close(.99 ** 100, .37, .005)
    assert Q([0] * 50 + [1] * 50, [10], .9) > Q([1] * 50 + [0] * 50, [10], .9)   # with a discount, new rewards count more
    assert abs(Q([0] * 5 + [1] * 5, [10]) - Q([1] * 5 + [0] * 5, [10])) < 1e-12
    n, t, u = sp.symbols('n t u', positive=True)
    root = sp.sqrt(2 * sp.log(t) / n)
    assert sp.simplify(2 * n * root ** 2 - 4 * sp.log(t)) == 0
    for p in (.1, .5, .8):                                       # Hoeffding's bound itself, exact binomial
        for m in (5, 20, 60):
            for d in (.05, .1, .2):
                chance = sum(math.comb(m, j) * p ** j * (1 - p) ** (m - j) for j in range(m + 1) if j / m <= p - d)
                assert chance <= math.exp(-2 * m * d * d) + 1e-12


@eq('grm-sum', 'Adding up the judgements of a reward model',
    tex=r'''S_i = \sum_{j=1}^{K} s_{ij}''',
    kind='paper', source='SPCT / DeepSeek-GRM, Eq. 14', url=GRM,
    matters='A count of wins forgets by how much an answer won; a sum keeps it.', at='grm-and-spct-a-judge-for-answers-no-program-can-check')
def _():
    a, b = np.array([6, 6, 1]), np.array([5, 5, 10])
    assert (a > b).sum() == 2 and a.sum() == 13 and b.sum() == 20
    g = np.random.default_rng(1)                                 # noisy scores on the 1 to 10 scale: more judgements, better choice
    def right(K, n=20000):
        s = lambda m: np.clip(np.rint(g.normal(m, 2, (n, K))), 1, 10).sum(1)
        x, y = s(6), s(5); return (x > y).mean() + .5 * (x == y).mean()
    r = [right(K) for K in (1, 8, 32)]; assert r[0] + .1 < r[1] < r[2] and r[0] > .5


def pixel_rows(n, k): return math.ceil(n / k)


@eq('vl2-tiles', 'The tiles of one image',
    tex=r'''\text{tiles} = c \times r + 1''',
    kind='paper', source='DeepSeek-VL2, §2, page 5: (1 + m x n) tiles', url=VL2,
    matters='Each tile is one pass through the vision encoder, so this is the encoder\'s cost.', at='vl2-tiles-of-any-shape')
def _():
    assert 4 * 2 + 1 == 9
    grids = [(c, r) for c in range(1, 10) for r in range(1, 10) if c * r <= 9]
    assert len(grids) == 23 and max(c * r + 1 for c, r in grids) == 10


def vl2_layout(c, r):
    """Lay the sequence out token by token: thumbnail rows, a separator, then the rows of the joined tiles."""
    side = pixel_rows(384 // 14 + (384 // 14) % 2, 2)            # 27 patches, padded to 28, joined 2 by 2
    seq = []
    for _ in range(side): seq += ['g'] * side + ['nl']
    seq.append('sep')
    for _ in range(r * side): seq += ['t'] * (c * side) + ['nl']
    return seq


@eq('vl2-tokens', 'The vision tokens of one image in VL2',
    tex=r'''N = \underbrace{14 \times 15}_{\text{thumbnail}} + \underbrace{1}_{\text{separator}} + (r \times 14) \times (c \times 14 + 1)''',
    kind='paper', source='DeepSeek-VL2, §2, page 5', url=VL2,
    matters='These places come out of the same context window as the text.', at='vl2-tiles-of-any-shape', main=True)
def _():
    N = lambda c, r: 14 * 15 + 1 + (r * 14) * (c * 14 + 1)
    for c in range(1, 10):
        for r in range(1, 10):
            if c * r <= 9: assert len(vl2_layout(c, r)) == N(c, r)
    assert [N(*g) for g in ((1, 1), (4, 2), (3, 3), (2, 4))] == [421, 1807, 2017, 1835] and 28 * 57 == 1596
    assert vl2_layout(2, 4).count('nl') - vl2_layout(4, 2).count('nl') == 28
    def best(W, H, cap=True):                                    # the released rule: most kept pixels, then least padding
        def key(g):
            s = min(g[0] * 384 / W, g[1] * 384 / H); k = int(W * s) * int(H * s)
            k = min(k, W * H) if cap else k; return (k, -(g[0] * g[1] * 384 ** 2 - k))
        return max(((c, r) for c in range(1, 10) for r in range(1, 10) if c * r <= 9), key=key)
    assert [best(*i) for i in ((384, 384), (3024, 4032), (1920, 1080), (1240, 1754), (3000, 1000), (1000, 3000))] == [(1, 1), (3, 3), (4, 2), (3, 3), (4, 2), (2, 4)]
    assert best(384, 384, cap=False) != (1, 1)                   # why the count stops at the pixels of the original
    s = min(1536 / 1920, 768 / 1080); close(s, .711); assert int(1920 * s) * int(1080 * s) == 1_048_320


@eq('ocr-ratio', 'The optical compression ratio',
    tex=r'''\text{ratio} = \frac{N_{\text{text}}}{N_{\text{vision}}}''',
    kind='paper', source='DeepSeek-OCR, §4.1 and Table 2', url=OCR,
    matters='It is the number that decides how much of the text comes back.', at='deepseek-ocr-a-page-as-a-picture')
def _():
    close(700 / 64, 10.9, .05); close(995 / 100, 9.95); close(995 / 111, 8.96, .005)
    # Table 2: each printed ratio must lie inside the range that its group of pages allows
    rows = [(600, 10.5, 6.7), (700, 11.8, 7.5), (800, 13.2, 8.5), (900, 15.1, 9.7), (1000, 16.5, 10.6), (1100, 17.7, 11.3), (1200, 19.7, 12.6)]
    for lo, a, b in rows:
        assert lo / 64 <= a <= (lo + 100) / 64 and lo / 100 <= b <= (lo + 100) / 100
        close(a * 64, b * 100, 10)                               # the same pages, so the same text


def conv(n): return (n + 2 * 1 - 3) // 2 + 1                     # kernel 3, stride 2, padding 1


@eq('ocr-tokens', 'The vision tokens of one page in DeepSeek-OCR',
    tex=r'''N_{\text{vision}} = \frac{(\text{side} / 16)^2}{16}''',
    kind='paper', source='DeepSeek-OCR, §3.2.1 and Table 1', url=OCR,
    matters='It fixes the price of a page before a word of it is read.', at='deepencoder-cheap-first-careful-second', main=True)
def _():
    for side, want in ((512, 64), (640, 100), (1024, 256), (1280, 400)):
        g = conv(conv(side // 16)); assert g * g == want == (side / 16) ** 2 / 16
    assert (1024 // 16) ** 2 == 4096


@eq('ocr-places', 'The places that a page takes in the decoder',
    tex=r'''N_{\text{places}} = g \times (g + 1) + 1''',
    kind='count', source='Counted from the released code, which adds a new-line token to each row and one separator', url=OCRCODE,
    matters='The real saving in context is a little smaller than the ratio in the paper.', at='deepencoder-cheap-first-careful-second')
def _():
    for t, want in ((64, 73), (100, 111), (256, 273), (400, 421)):
        g = math.isqrt(t); seq = []
        for _ in range(g): seq += ['v'] * g + ['nl']
        assert len(seq + ['sep']) == want == g * (g + 1) + 1


@eq('ocr-valid', 'The tokens that cover a page that is not square',
    tex=r'''N_{\text{valid}} = \left\lceil N_{\text{actual}} \times \left(1 - \frac{\max(w, h) - \min(w, h)}{\max(w, h)}\right) \right\rceil''',
    kind='paper', source='DeepSeek-OCR, Eq. 1', url=OCR,
    matters='Padding costs tokens too: an A4 page wastes about 29% of them.', at='go-deeper-an-optical-compression-calculator')
def _():
    from fractions import Fraction as F
    V = lambda n, w, h: math.ceil(n * (1 - F(max(w, h) - min(w, h), max(w, h))))
    assert V(256, 210, 297) == 182 and V(400, 210, 297) == 283
    close(256 * 210 / 297, 181.01, .005); close(256 * .707, 180.99, .005); close(87 / 297, .293)
    for w in range(1, 40):
        for h in range(1, 40): assert V(256, w, h) == V(256, h, w) == math.ceil(F(256 * min(w, h), max(w, h)))


@eq('esft-token', 'How much a task uses an expert',
    tex=r'''r_i = \frac{n_i}{T \times K}''',
    kind='paper', source='ESFT, Eq. 7, for samples of equal length', url=ESFT,
    matters='It finds the few experts that are worth training for one task.', at='go-deeper-esft-fine-tune-only-the-experts-a-task-uses')
def _():
    close(30 / (100 * 6), .05)
    g = np.random.default_rng(2); Ns, L, E, K = 8, 64, 64, 6     # the paper's double mean over samples and tokens
    s = g.normal(size=(Ns, L, E)) + np.linspace(2, 0, E)
    gate = np.where(s >= np.sort(s, -1)[..., -K][..., None], np.exp(s), 0)
    paper = np.mean([np.mean((gate[j] > 0) / K, axis=0) for j in range(Ns)], axis=0)
    ours = (gate > 0).sum((0, 1)) / (Ns * L * K)
    assert np.allclose(paper, ours) and abs(ours.sum() - 1) < 1e-12
