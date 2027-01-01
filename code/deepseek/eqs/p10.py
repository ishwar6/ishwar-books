"""Tests for the equations of code/deepseek/part10.md, the six maths pages. Run: bench.py p10"""
import itertools, math, random
import numpy as np
import sympy as sp
from bench import eq, close

V3 = ('https://arxiv.org/abs/2412.19437'); V2 = 'https://arxiv.org/abs/2405.04434'; V32 = 'https://arxiv.org/abs/2512.02556'
DSM = 'https://arxiv.org/abs/2402.03300'; PPO = 'https://arxiv.org/abs/1707.06347'; WIL = 'https://link.springer.com/article/10.1007/BF00992696'
ATT = 'https://arxiv.org/abs/1706.03762'; BRI = 'https://proceedings.neurips.cc/paper/1989/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract.html'
Z = np.array([2., 1., 0.]); R3 = np.array([0., 1., 0.]); L128 = 131072


def rng(): return np.random.default_rng(10)
def softmax(z): e = np.exp(np.asarray(z, float) - np.max(z)); return e / e.sum()
def sigmoid(x): return 1 / (1 + np.exp(-x))
def allclose(a, b, tol=1e-9): assert np.allclose(a, b, rtol=0, atol=tol), f'{a} is not {b}'
def slope(f, x, h=1e-6):
    """Slope of f for every entry of x, by a small move both ways."""
    x = np.asarray(x, float); g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        a, b = x.copy(), x.copy(); a[i] += h; b[i] -= h; g[i] = (f(a) - f(b)) / (2 * h)
    return g
def kl(p, q): return float(np.sum(p * np.log(p / q)))
def shares(r, n): return softmax(r.normal(size=n))
def adv(r): r = np.asarray(r, float); return (r - r.mean()) / math.sqrt(((r - r.mean()) ** 2).mean())
def clip(x, e): return min(1 + e, max(1 - e, x))
def term(rho, a, e): return min(rho * a, clip(rho, e) * a)
def e4m3():
    v = {m / 8 * 2.0 ** -6 for m in range(8)} | {(1 + m / 8) * 2.0 ** E for E in range(-6, 9) for m in range(8) if (E, m) != (8, 7)}
    return np.array(sorted(v | {-x for x in v}))
F8 = e4m3()
def fp8(x): return float(F8[np.argmin(np.abs(F8 - x))])


# ------------------------------------------------------------------ the five signs and rung 1
@eq('sum-sign', 'The sum sign', tex=r'\sum_{i=1}^{3} r_i = r_1 + r_2 + r_3', kind='standard', source='Standard notation', url='https://en.wikipedia.org/wiki/Summation',
    matters='Every longer formula of the series is a sum, so a reader who misses this sign can read none of them.', at='five-signs-you-will-see-everywhere')
def _():
    r = {1: 2, 2: 1, 3: 3}; assert sum(r[i] for i in range(1, 4)) == 6

@eq('weighted-sum', 'The weighted sum', tex=[r'0.5 \times 2 + 0.2 \times 1 + 0.3 \times 3 = 1.0 + 0.2 + 0.9 = 2.1', r'y = \sum_{j=1}^{n} w_j \, x_j'],
    kind='standard', source='School arithmetic', url='https://en.wikipedia.org/wiki/Weighted_arithmetic_mean', matters='Layers, attention outputs and expected rewards are all weighted sums.',
    at='rung-1-the-weighted-sum-and-the-dot-product')
def _():
    w, x = [.5, .2, .3], [2, 1, 3]; parts = [a * b for a, b in zip(w, x)]
    for a, b in zip(parts, (1.0, .2, .9)): close(a, b, 1e-9)
    close(sum(parts), 2.1, 1e-9)

@eq('dot-product', 'The dot product', tex=[r'q \cdot k = \sum_{j=1}^{n} q_j \, k_j', r'q \cdot k = 1 \times 3 + 2 \times 1 = 5'], kind='standard', source='Vector algebra',
    url='https://en.wikipedia.org/wiki/Dot_product', matters='It is the score of attention, of the expert router and of the sparse indexer.', at='rung-1-the-weighted-sum-and-the-dot-product', main=True)
def _():
    d = lambda a, b: sum(x * y for x, y in zip(a, b))
    assert (d((1, 2), (3, 1)), d((1, 2), (-2, 1)), d((1, 2), (-1, -2)), d((1, 2), (6, 2))) == (5, 0, -5, 10)

@eq('dot-triangle', 'Why a right angle gives 0', tex=r'|q - k|^2 = |q|^2 + |k|^2 - 2\,(q \cdot k)', kind='derived', source='Pythagoras; the steps are ours', url='',
    matters='It explains why the score is 0 at a right angle and negative for opposite directions.', at='rung-1-the-weighted-sum-and-the-dot-product')
def _():
    r = rng()
    for _ in range(200):
        q, k = r.normal(size=(2, 5)); allclose(((q - k) ** 2).sum(), (q ** 2).sum() + (k ** 2).sum() - 2 * q @ k)
    assert 5 == 5 + 10 - 2 * 5 == (1 - 3) ** 2 + (2 - 1) ** 2
    # the sign follows the angle, built here without a dot product
    for t in np.linspace(.05, math.pi - .05, 40):
        q, k = np.array([2., 0]), 1.5 * np.array([math.cos(t), math.sin(t)]); assert (q @ k > 0) == (t < math.pi / 2)

@eq('dot-shadow', 'The dot product as a shadow', tex=r'q \cdot k = |q| \times (\text{length of the shadow of } k \text{ on } q)', kind='derived', source='School geometry; the steps are ours', url='',
    matters='It shows that a long vector gets a high score even when its direction is only roughly right.', at='rung-1-the-weighted-sum-and-the-dot-product')
def _():
    r = rng()
    def shadow(q, k):   # the point of the line of q that is nearest to k, found by search, not with a dot product
        u, lo, hi = q / np.sqrt((q ** 2).sum()), -50., 50.
        for _ in range(200):
            a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if ((k - a * u) ** 2).sum() < ((k - b * u) ** 2).sum(): hi = b
            else: lo = a
        return (lo + hi) / 2
    for _ in range(20):
        q, k = r.normal(size=(2, 3)); allclose(q @ k, math.sqrt((q ** 2).sum()) * shadow(q, k), 1e-5)
    q = np.array([1., 2, 2]); close(shadow(q, np.array([2., 2, 1])), 2.667); close(shadow(q, np.array([-1., -2, -2])), -3)

# ------------------------------------------------------------------ rung 2
@eq('matrix-vector', 'A matrix times a vector', tex=[r'y_i = \sum_{j=1}^{n} W_{i,j} \, x_j \qquad \text{for each row } i = 1, \ldots, m',
    r'\begin{pmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \end{pmatrix} \begin{pmatrix} 3 \\ 1 \\ 2 \end{pmatrix} = \begin{pmatrix} 1 \times 3 + 0 \times 1 + 2 \times 2 \\ 0 \times 3 + 1 \times 1 + 1 \times 2 \end{pmatrix} = \begin{pmatrix} 7 \\ 3 \end{pmatrix}'],
    kind='standard', source='Matrix algebra, Cayley 1858', url='https://mathshistory.st-andrews.ac.uk/HistTopics/Matrices_and_determinants/', matters='Nearly all weights and nearly all work of a model sit in this product.',
    at='rung-2-a-matrix-times-a-vector')
def _():
    f = lambda W, x: [sum(W[i][j] * x[j] for j in range(len(x))) for i in range(len(W))]
    assert f([[1, 0, 2], [0, 1, 1]], [3, 1, 2]) == [7, 3] and 512 * 7168 == 3670016
    r = rng(); W, x = r.normal(size=(4, 6)), r.normal(size=6); allclose(f(W, x), W @ x)

@eq('doubly-stochastic', 'A mixing matrix keeps the total', tex=[r'\begin{pmatrix} 0.366 & 0.634 \\ 0.634 & 0.366 \end{pmatrix} \begin{pmatrix} 4 \\ 2 \end{pmatrix} = \begin{pmatrix} 2.732 \\ 3.268 \end{pmatrix}',
    r'\sum_{i} y_i = \sum_{i} \sum_{j} W_{i,j}\, x_j = \sum_{j} \Big( \sum_{i} W_{i,j} \Big) x_j = \sum_{j} x_j'], kind='derived', source='The constraint is mHC, Eq. 6; the proof is ours', url='https://arxiv.org/abs/2512.24880',
    matters='Without it the residual streams of V4 could grow at every layer until the training breaks.', at='rung-2-a-matrix-times-a-vector')
def _():
    y = np.array([[.366, .634], [.634, .366]]) @ [4, 2]; close(y[0], 2.732, 1e-9); close(y[1], 3.268, 1e-9); close(y.sum(), 6, 1e-9)
    r = rng()
    for _ in range(50):   # mixtures of permutation matrices have rows and columns that add up to 1
        W = sum(c * np.eye(5)[r.permutation(5)] for c in r.dirichlet(np.ones(6))); x = r.normal(size=5) * 10; y = W @ x
        allclose(y.sum(), x.sum()); assert y.max() <= x.max() + 1e-9 and y.min() >= x.min() - 1e-9
    W = np.array([[.5, .5], [.7, .3]]); assert abs((W @ [4, 2]).sum() - 6) > .1    # rows alone are not enough

# ------------------------------------------------------------------ rung 3
@eq('softmax', 'Softmax', tex=[r'p_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}', r'p = \left( \frac{7.389}{11.107},\ \frac{2.718}{11.107},\ \frac{1}{11.107} \right) = (0.665,\ 0.245,\ 0.090)'],
    kind='standard', source='Boltzmann 1868; named softmax by Bridle, 1989', url=BRI, matters='Without shares there is no next token to pick and no loss to train on.', at='rung-3-softmax-and-sigmoid', main=True)
def _():
    e = [math.exp(v) for v in (2, 1, 0)]; close(e[0], 7.389); close(e[1], 2.718); close(sum(e), 11.107)
    for a, b in zip(e, (.665, .245, .090)): close(a / sum(e), b)
    p = [math.exp(v) for v in (3, 1, 0)]; close(p[0] / sum(p), .844); close(p[1] / sum(p), .114); close(p[2] / sum(p), .042)
    assert all(v > 0 for v in e)

@eq('softmax-shift', 'Only differences count', tex=r'\frac{e^{z_i + c}}{\sum_{j} e^{z_j + c}} = \frac{e^{c}\, e^{z_i}}{e^{c} \sum_{j} e^{z_j}} = \frac{e^{z_i}}{\sum_{j} e^{z_j}} = p_i', kind='derived',
    source='Our steps, from the rule for exponents', url='', matters='A model may move all its scores up or down together, and nothing it says changes.', at='rung-3-softmax-and-sigmoid')
def _():
    z = sp.symbols('z0:4', real=True); c = sp.symbols('c', real=True); S = sum(sp.exp(v) for v in z)
    for v in z: assert sp.simplify(sp.exp(v + c) / sum(sp.exp(w + c) for w in z) - sp.exp(v) / S) == 0
    r = rng()
    for _ in range(50):
        x = r.normal(size=5); p, k = softmax(x), r.normal() * 20; e = np.exp(x + k); allclose(e / e.sum(), p); allclose(p[0] / p[1], math.exp(x[0] - x[1]), 1e-6 * p[0] / p[1] + 1e-9)
    e = np.exp([12., 11, 10]); allclose(e / e.sum(), [.665, .245, .090], 5e-4)

@eq('softmax-stable', 'Softmax as a program computes it', tex=r'p_i = \frac{e^{z_i - m}}{\sum_{j} e^{z_j - m}}, \qquad m = \max_j z_j', kind='derived', source='The shift rule; standard practice', url='https://arxiv.org/abs/1909.03469',
    matters='Without it a score near 1,000 is too large for the computer, and training stops.', at='rung-3-softmax-and-sigmoid')
def _():
    z = [1002., 1001., 1000.]; m = max(z); e = [math.exp(v - m) for v in z]; allclose([x / sum(e) for x in e], [.665, .245, .090], 5e-4); assert max(e) == 1
    try: math.exp(1002); raise AssertionError('no overflow')
    except OverflowError: pass
    r = rng()
    for _ in range(50): x = r.normal(size=6) * 3; f = lambda c: np.exp(x - c) / np.exp(x - c).sum(); allclose(f(x.max()), f(0))

@eq('temperature', 'Softmax with a temperature', tex=r'p_i = \frac{e^{z_i / T}}{\sum_{j=1}^{n} e^{z_j / T}}', kind='standard', source='The Boltzmann distribution', url='https://en.wikipedia.org/wiki/Softmax_function',
    matters='It sets how varied the sampled answers are, and training by reward needs varied answers.', at='rung-3-softmax-and-sigmoid')
def _():
    f = lambda T: [math.exp(v / T) / sum(math.exp(w / T) for w in (2, 1, 0)) for v in (2, 1, 0)]
    allclose(f(2), [.506, .307, .186], 5.1e-4); allclose(f(.5), [.867, .117, .016], 5.1e-4); allclose(f(1), softmax(Z))
    assert all(f(a)[0] > f(b)[0] for a, b in ((.5, 1), (1, 2), (2, 5)))

@eq('sigmoid', 'The sigmoid', tex=r'\mathrm{Sigmoid}(x) = \frac{1}{1 + e^{-x}}', kind='standard', source='Verhulst, 1838', url='https://en.wikipedia.org/wiki/Logistic_function',
    matters='The router of V3 scores each expert alone with it, so one good expert does not push another down.', at='rung-3-softmax-and-sigmoid')
def _():
    f = lambda x: 1 / (1 + math.exp(-x)); close(f(0), .5); close(f(2), .881); close(f(-2), .119)
    for x in np.linspace(-9, 9, 40): allclose(f(x), math.exp(x) / (math.exp(x) + math.exp(0))); allclose(f(x) + f(-x), 1)

# ------------------------------------------------------------------ rung 4
@eq('log-product', 'The log of a product is a sum', tex=[r'a \times b = e^{\ln a} \times e^{\ln b} = e^{\ln a + \ln b}', r'-\ln\big(p_1 \times p_2 \times \cdots \times p_T\big) = -\ln p_1 - \ln p_2 - \cdots - \ln p_T'], kind='standard',
    source='Napier, 1614', url='https://mathshistory.st-andrews.ac.uk/Biographies/Napier/', matters='It lets the losses of the single tokens add up to the loss of a whole text.', at='rung-4-the-logarithm-and-cross-entropy')
def _():
    random.seed(1)
    for _ in range(100):
        a, b = random.uniform(.01, 9), random.uniform(.01, 9); allclose(math.exp(math.log(a) + math.log(b)), a * b); allclose(math.log(a / b), math.log(a) - math.log(b))
        p = [random.uniform(.01, 1) for _ in range(6)]; allclose(-math.log(math.prod(p)), sum(-math.log(x) for x in p))
    close(.665 * .5 * .1, .03325, 1e-9); close(-math.log(.665 * .5 * .1), 3.404); close(-math.log(.01), 4.605); close(-math.log(.0001), 9.210)

@eq('cross-entropy', 'The cross-entropy loss', tex=[r'\mathcal{L} = -\ln p_{\text{right}}', r'\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \ln p_t(\text{right token at } t)'], kind='standard',
    source='Shannon 1948; with softmax in Bridle, 1989', url='https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf', matters='It is the one number that pre-training pushes down, over 14.8 trillion tokens.',
    at='rung-4-the-logarithm-and-cross-entropy', main=True)
def _():
    p = softmax(Z)
    for a, b in zip(p, (.408, 1.408, 2.408)): close(-math.log(a), b)
    m = (-math.log(.665) - math.log(.5) - math.log(.1)) / 3; close(m, 1.135); close(math.exp(m), 3.11, 5e-3); close(-math.log(1 / 129280), 11.77, 5e-3)
    for n in (2, 7, 100): allclose(math.exp(-math.log(1 / n)), n)     # n equal choices: the perplexity is n

# ------------------------------------------------------------------ rung 5
@eq('slope', 'The slope, measured', tex=r'\text{slope} \approx \frac{f(5.01) - f(5)}{0.01} = \frac{4.0401 - 4}{0.01} = 4.01', kind='standard', source='Newton and Leibniz', url='https://mathshistory.st-andrews.ac.uk/HistTopics/The_rise_of_calculus/',
    matters='The slope is the only thing that tells a training step which way to move a weight.', at='rung-5-the-slope-and-one-training-step')
def _():
    f = lambda w: (w - 3) ** 2; close((f(5.01) - f(5)) / .01, 4.01, 1e-6); gaps = [abs((f(5 + h) - f(5)) / h - 4) for h in (1e-1, 1e-2, 1e-3)]; assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1.1e-3

@eq('slope-rules', 'The slope rules for a square and for e to a power', tex=[r'\frac{(x + h)^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h', r'\frac{e^{x + h} - e^{x}}{h} = e^{x} \times \frac{e^{h} - 1}{h}'], kind='standard',
    source='Calculus; written out step by step here', url='https://mathshistory.st-andrews.ac.uk/HistTopics/The_rise_of_calculus/', matters='Every slope in training is put together from a few rules like these two.', at='where-the-four-rules-come-from')
def _():
    x, h = sp.symbols('x h', real=True)
    assert sp.simplify(((x + h) ** 2 - x ** 2) / h - (2 * x + h)) == 0 and sp.simplify((sp.exp(x + h) - sp.exp(x)) / h - sp.exp(x) * (sp.exp(h) - 1) / h) == 0
    assert sp.limit((sp.exp(h) - 1) / h, h, 0) == 1 and sp.limit(((x + h) ** 2 - x ** 2) / h, h, 0) == 2 * x
    close((math.exp(.001) - 1) / .001, 1.0005, 1e-6); close((2 ** 1e-6 - 1) / 1e-6, .693); close((3.001 ** 2 - 9) / .001, 6.001, 1e-6); close((math.exp(1.001) - math.exp(1)) / .001, 2.720)

@eq('slope-log', 'The slope of the logarithm', tex=r'h = x\,(e^{k} - 1) \quad\Longrightarrow\quad \frac{\text{move of } \ln x}{\text{move of } x} = \frac{k}{h} = \frac{1}{x} \times \frac{k}{e^{k} - 1}', kind='standard', source='Calculus; our steps', url='https://en.wikipedia.org/wiki/Natural_logarithm',
    matters='It gives the short slope of the loss, and later the policy gradient.', at='where-the-four-rules-come-from')
def _():
    for x in (.1, .5, 2, 7, 40):
        
        for k in (.5, -.3, 1e-3): h = math.exp(math.log(x) + k) - x; allclose(h, x * (math.exp(k) - 1)); close(k / h * x, k / (math.exp(k) - 1), 1e-9)
        close(float(slope(np.log, x)) * x, 1, 1e-6)
    k = sp.symbols('k'); assert sp.limit(k / (sp.exp(k) - 1), k, 0) == 1; close((math.log(2.001) - math.log(2)) / .001, .500)

@eq('chain-rule', 'The chain rule', tex=r'\frac{\text{move of the outside}}{\text{move of } x} = \frac{\text{move of the outside}}{\text{move of the inside}} \times \frac{\text{move of the inside}}{\text{move of } x}', kind='standard',
    source='Leibniz', url='https://en.wikipedia.org/wiki/Chain_rule', matters='It carries the slope of the loss back through dozens of layers to every weight.', at='where-the-four-rules-come-from')
def _():
    pairs = [(np.log, lambda x: x * x), (np.exp, lambda x: -x), (np.sin, np.exp), (lambda x: x * x, lambda x: x - 3)]
    for f, g in pairs:
        for x in (.3, 1.1, 2.4): allclose(float(slope(lambda t: f(g(t)), x)), float(slope(f, g(x))) * float(slope(g, x)), 1e-6)
    close(1 / 9 * 6, .667); close((math.log(3.001 ** 2) - math.log(9)) / .001, .667)

@eq('training-step', 'One training step', tex=r'w \leftarrow w - \eta \, \frac{\partial \mathcal{L}}{\partial w}', kind='standard', source='Gradient descent, Cauchy 1847', url='https://en.wikipedia.org/wiki/Gradient_descent',
    matters='Every weight of every DeepSeek model was set by steps of this kind.', at='rung-5-the-slope-and-one-training-step', main=True)
def _():
    f = lambda w: (w - 3) ** 2; w = 5.0; seen = []
    for _ in range(2): w -= .1 * float(slope(f, w)); seen += [w, f(w)]
    allclose(seen, [4.6, 2.56, 4.28, 1.6384], 1e-5)

@eq('step-helps', 'Why a small step lowers the loss', tex=r'f(w - \eta\, s) \approx f(w) + s \times (-\eta\, s) = f(w) - \eta\, s^2', kind='derived', source='Our step, from the meaning of the slope', url='',
    matters='It is true for small steps only: a learning rate that is too large makes the loss worse.', at='rung-5-the-slope-and-one-training-step')
def _():
    f = lambda w: (w - 3) ** 2; close(4 - .1 * 16, 2.4, 1e-9); close(f(5 - 1.1 * 4), 5.76, 1e-9); close(5 - 1.1 * 4, .6, 1e-9)
    g = lambda z: -math.log(softmax(z)[0]); s = slope(g, Z); err = []
    for eta in (1e-1, 1e-2, 1e-3): err.append(abs(g(Z - eta * s) - (g(Z) - eta * s @ s)) / eta); assert g(Z - eta * s) < g(Z)
    assert err[0] > 5 * err[1] > 25 * err[2]        # the error shrinks faster than the step

@eq('loss-slope', 'The slope of the loss for each score', tex=[r'\frac{\partial \mathcal{L}}{\partial z_j} = p_j - y_j', r'\ln p_{\text{right}} = z_{\text{right}} - \ln S'], kind='standard', source='Bridle, 1989', url=BRI,
    matters='It is the push that starts every training step: up by what is missing, down by the own share.', at='the-slope-of-the-loss', main=True)
def _():
    r = rng()
    for n in (2, 3, 8):
        z = r.normal(size=n) * 2; k = int(r.integers(n)); loss = lambda v: -math.log(math.exp(v[k]) / sum(math.exp(x) for x in v))
        allclose(slope(loss, z), softmax(z) - np.eye(n)[k], 1e-7); allclose(-loss(z), z[k] - math.log(sum(math.exp(x) for x in z))); allclose((softmax(z) - np.eye(n)[k]).sum(), 0)
    z = Z.copy(); L = lambda v: -math.log(softmax(v)[0]); g = slope(L, z); allclose(g, [-.335, .245, .090], 5.1e-4)
    z1 = z - g; allclose(z1, [2.335, .755, -.090], 5.1e-4); close(softmax(z1)[0], .772); close(L(z1), .258)
    for _ in range(4): z1 = z1 - slope(L, z1)
    close(L(z1), .102)

@eq('weight-slope', 'From the score back to a weight', tex=r'\frac{\partial \mathcal{L}}{\partial W_{j,k}} = \underbrace{(p_j - y_j)}_{\text{slope for the score}} \times \underbrace{h_k}_{\text{slope of the score}}', kind='derived',
    source='The chain rule; backpropagation is Rumelhart et al., 1986', url='https://www.nature.com/articles/323533a0', matters='Without this step the slope would stop at the scores, and no weight would ever learn.', at='from-the-scores-back-to-the-weights')
def _():
    r = rng(); W, h = r.normal(size=(4, 3)), r.normal(size=3); f = lambda M: -math.log(softmax(M @ h)[2])
    allclose(slope(f, W), np.outer(softmax(W @ h) - np.eye(4)[2], h), 1e-7)
    d = softmax(Z)[0] - 1; close(d * 1, -.335); close(d * 2, -.670)

@eq('hidden-slope', 'The slope for the layer below', tex=r'\frac{\partial \mathcal{L}}{\partial h_k} = \sum_{j} W_{j,k}\, (p_j - y_j)', kind='derived', source='The chain rule; backpropagation is Rumelhart et al., 1986', url='https://www.nature.com/articles/323533a0',
    matters='It hands the slopes down to the next layer, so every layer can learn and not only the last.', at='from-the-scores-back-to-the-weights')
def _():
    r = rng()
    for _ in range(10):
        W, h = r.normal(size=(5, 3)), r.normal(size=3); g = slope(lambda v: -math.log(softmax(W @ v)[1]), h); d = softmax(W @ h) - np.eye(5)[1]; allclose(g, [sum(W[j, k] * d[j] for j in range(5)) for k in range(3)], 1e-7)
    W = np.array([[2., 0], [1, 0], [0, 0]]); h = np.array([1., 2]); allclose(W @ h, Z); close(slope(lambda v: -math.log(softmax(W @ v)[0]), h)[0], -.425)

@eq('cosine', 'The cosine fall of the learning rate', tex=r'\eta(t) = \eta_{\min} + \frac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos\frac{\pi t}{T_{d}}\right)', kind='paper', source='SGDR, Eq. 5; settings from the V3 report, §4.2',
    url='https://arxiv.org/abs/1608.03983', matters='Large steps at the end would keep the weights jumping around the lowest point.', at='the-step-that-deepseek-v3-takes')
def _():
    hi, lo, T = 2.2e-4, 2.2e-5, 4.3e12; f = lambda t: lo + .5 * (hi - lo) * (1 + math.cos(math.pi * t / T))
    allclose([f(0), f(T / 2), f(T)], [2.2e-4, 1.21e-4, 2.2e-5], 1e-12); v = [f(T * k / 50) for k in range(51)]; assert all(a > b for a, b in zip(v, v[1:]))

@eq('adamw', 'AdamW', tex=[r'm \leftarrow \beta_1 m + (1 - \beta_1)\, g, \qquad v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2',
    r'\hat m = \frac{m}{1 - \beta_1^{\,t}}, \qquad \hat v = \frac{v}{1 - \beta_2^{\,t}}, \qquad w \leftarrow w - \eta \left( \frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda\, w \right)'], kind='paper', source='Loshchilov and Hutter 2017, Algorithm 2',
    url='https://arxiv.org/abs/1711.05101', matters='With the plain rule, weights with tiny slopes would hardly move at all.', at='the-step-that-deepseek-v3-takes')
def _():
    import torch
    def run(w, gs, eta, b1=.9, b2=.95, lam=.1, eps=1e-8):
        m = v = 0.
        for t, g in enumerate(gs, 1): m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g; w = w - eta * (m / (1 - b1 ** t) / (math.sqrt(v / (1 - b2 ** t)) + eps) + lam * w)
        return w
    close(run(5, [4], .1), 4.85, 1e-6); close(run(5, [.004], .1), 4.85, 1e-5)
    gs = [4, -1, .5, 2.5, -3]; w = torch.tensor([5.], dtype=torch.float64, requires_grad=True); o = torch.optim.AdamW([w], lr=.1, betas=(.9, .95), eps=1e-8, weight_decay=.1)
    for g in gs: w.grad = torch.tensor([float(g)], dtype=torch.float64); o.step()
    allclose(run(5, gs, .1), w.item(), 1e-9)
    m = 0.
    for t in range(1, 30): m = .9 * m + .1 * 7; allclose(m, (1 - .9 ** t) * 7)      # the reason for the repair

# ------------------------------------------------------------------ rung 6
@eq('attention', 'Attention for one query', tex=[r'a_s = \frac{e^{\,q \cdot k_s / \sqrt{d}}}{\sum_{j=1}^{L} e^{\,q \cdot k_j / \sqrt{d}}}, \qquad \text{out} = \sum_{s=1}^{L} a_s \, v_s',
    r'\text{out} = 0.665 \times (1, 0) + 0.245 \times (0, 1) + 0.090 \times (1, 1) = (0.755,\ 0.335)'], kind='paper', source='Vaswani et al. 2017, Eq. 1', url=ATT,
    matters='It is the only place where one token can read another.', at='rung-6-attention-and-its-square-cost', main=True)
def _():
    import torch
    q, K, V = np.ones(4), np.array([[2, 1, 0, 1], [1, 0, 1, 0], [0, 0, 0, 0.]]), np.array([[1, 0], [0, 1], [1, 1.]])
    a = softmax(K @ q / 2); allclose(a, [.665, .245, .090], 5e-4); allclose(a @ V, [.755, .335], 5e-4)
    t = lambda x: torch.tensor(x)[None]; allclose(torch.nn.functional.scaled_dot_product_attention(t(q[None]), t(K), t(V)).numpy()[0, 0], a @ V)

@eq('sqrt-d', 'Why the score is divided by the square root of d', tex=r'\operatorname{mean}\big[(q \cdot k)^2\big] = \underbrace{1 + 1 + \dots + 1}_{d \text{ squares}} + \underbrace{0}_{\text{all mixed products}} = d', kind='derived',
    source='The claim is footnote 4 of Vaswani et al.; the coin version is ours', url=ATT, matters='Without it one token would take nearly all the weight, and the slopes would be almost 0.', at='why-divide-by-the-square-root-of-the-length')
def _():
    for d in (1, 2, 3, 5):      # every case: all signs of q and of k
        s = [sum(a * b for a, b in zip(q, k)) ** 2 for q in itertools.product((1, -1), repeat=d) for k in itertools.product((1, -1), repeat=d)]; assert sum(s) == d * len(s)
    assert sorted(a + b for a in (1, -1) for b in (1, -1)) == [-2, 0, 0, 2]
    close(math.sqrt(128), 11.3, .05); assert round(math.exp(11.3), -3) == 81000
    x = rng().normal(size=(2, 200000, 16)); close((((x[0] * x[1]).sum(1)) ** 2).mean() / 16, 1, .03)      # mean 0, variance 1, as in the footnote

@eq('attention-slope', 'The slope of an attention weight', tex=r'\frac{\partial a_s}{\partial z_s} = a_s \times \frac{\partial \ln a_s}{\partial z_s} = a_s\,(1 - a_s)', kind='derived', source='Our steps; the effect is in Vaswani et al., section 3.2.1', url=ATT,
    matters='When one token takes nearly all the weight this is almost 0, and attention stops learning.', at='why-divide-by-the-square-root-of-the-length')
def _():
    r = rng()
    for _ in range(20): z = r.normal(size=5) * 2; i = int(r.integers(5)); a = softmax(z)[i]; allclose(slope(lambda v: softmax(v)[i], z)[i], a * (1 - a), 1e-8); allclose(a * slope(lambda v: math.log(softmax(v)[i]), z)[i], a * (1 - a), 1e-8)
    close(.665 * .335, .223); a = softmax([11.3, 0])[0]; close(a * (1 - a), .000012, 5e-7)

@eq('pairs', 'The pairs of full attention', tex=r'P(L) = 1 + 2 + \dots + L = \frac{L\,(L+1)}{2}', kind='count', source='Arithmetic, our steps', url='', matters='Twice the text costs four times the work, which is why long texts need another attention.', at='the-cost')
def _():
    for L in range(1, 200): assert sum(range(1, L + 1)) == L * (L + 1) // 2
    P = lambda L: L * (L + 1) // 2; assert (P(4), P(8), P(L128)) == (10, 36, 8590000128); close(P(2 * L128) / P(L128), 4, 1e-4)

@eq('pair-cost', 'What one pair and one new token cost in V3', tex=[r'128 \times (576 + 512) = 139{,}264 \ \text{multiply-adds for each pair and layer}', r'\text{FLOPs for one new token} = 2 \times 61 \times 139{,}264 \times L'],
    kind='count', source='Our count from the V3 config', url=V3, matters='At 128K tokens, reading back costs about 30 times the rest of the model.', at='the-cost')
def _():
    heads, dc, dr, layers = 128, 512, 64, 61; one = sum(1 for _ in range(heads)) * ((dc + dr) + dc); assert one == 139264
    f = 2 * layers * one * L128 / 1e9; close(f, 2226.9, .05); close(f / (2 * 37), 30, .5)

# ------------------------------------------------------------------ rung 7
@eq('low-rank', 'Low rank: one big matrix from two thin ones', tex=[r'\begin{pmatrix} 1 \\ 2 \\ 3 \end{pmatrix} \begin{pmatrix} 1 & 0 & 2 \end{pmatrix} = \begin{pmatrix} 1 & 0 & 2 \\ 2 & 0 & 4 \\ 3 & 0 & 6 \end{pmatrix}',
    r'W = A\,B, \qquad \underbrace{m \times n}_{\text{numbers in } W} \quad \text{against} \quad \underbrace{m \times r + r \times n}_{\text{numbers in } A \text{ and } B}'], kind='standard', source='Matrix algebra; best copies: Eckart and Young, 1936',
    url='https://en.wikipedia.org/wiki/Low-rank_approximation', matters='It makes the keys of V3 with 12 million numbers in place of 117 million.', at='rung-7-low-rank-and-the-bytes-for-each-token')
def _():
    W = np.outer([1, 2, 3], [1, 0, 2]); assert W.tolist() == [[1, 0, 2], [2, 0, 4], [3, 0, 6]] and (W @ [1, 1, 1]).tolist() == [3, 6, 9]
    r = rng()
    for k in (1, 2, 4):
        A, B, x = r.normal(size=(9, k)), r.normal(size=(k, 7)), r.normal(size=7); allclose((A @ B) @ x, A @ (B @ x)); assert np.linalg.matrix_rank(A @ B) == k and A.size + B.size == 9 * k + k * 7

@eq('low-rank-pays', 'When two thin matrices are cheaper', tex=r'r < \frac{m\,n}{m + n}', kind='derived', source='Our step from the two counts', url='', matters='Above this middle size the split costs more than the full matrix.', at='rung-7-low-rank-and-the-bytes-for-each-token')
def _():
    for m in range(1, 25):
        for n in range(1, 25):
            for k in range(1, 25): assert (m * k + k * n < m * n) == (k * (m + n) < m * n) == (k < m * n / (m + n) - 1e-12)
    assert 6 * 3 + 3 * 6 == 36

@eq('mla-latent', 'The latent of MLA', tex=r'c^{KV}_t = W^{DKV} h_t, \qquad k^{C}_t = W^{UK} c^{KV}_t', kind='paper', source='DeepSeek-V2, Eq. 9 and 10', url=V2, matters='The model stores the short latent and never the long keys and values.', at='rung-7-low-rank-and-the-bytes-for-each-token')
def _():
    down, up, direct = 512 * 7168, 128 * 128 * 512, 128 * 128 * 7168; assert (down, up, down + up, direct) == (3670016, 8388608, 12058624, 117440512); close(direct / (down + up), 9.74, 5e-3)
    r = rng(); D, U, h = r.normal(size=(3, 12)), r.normal(size=(8, 3)), r.normal(size=12); allclose(U @ (D @ h), (U @ D) @ h); assert np.linalg.matrix_rank(U @ D) == 3

@eq('cache-bytes', 'Bytes stored for each token', tex=[r'\text{bytes for each token} = 2 \times L \times H_{kv} \times d_h \times b', r'(d_c + d^R_h) \times l \times b = (512 + 64) \times 61 \times 2 = 70{,}272 \ \text{bytes}'], kind='derived',
    source='The count of numbers is DeepSeek-V2, §2.1.3; the bytes are ours', url=V2, matters='This memory limits how long a conversation can be and how many users fit on a GPU.', at='bytes-for-each-token')
def _():
    def plain(L, H, d, b): return sum(np.zeros((H, d)).size * b for _ in range(L) for _kv in 'kv')
    assert plain(2, 1, 4, 2) == 32 and plain(95, 8, 128, 2) == 389120
    mla = (512 + 64) * 61 * 2; full = 128 * (192 + 128) * 61 * 2; assert (mla, full) == (70272, 4997120); close(full / mla, 71.11, 5e-3); close(mla * L128 / 1e9, 9.21, 5e-3); close(mla * 2 ** 20 / 1e9, 73.69, 5e-3)

@eq('absorb', 'The matrix changes sides', tex=[r'q^{\top} \big(W^{UK} c\big) \;=\; \big(W^{UK\top} q\big)^{\top} c', r'\sum_{i} q_i \Big( \sum_{j} W_{i,j}\, c_j \Big) = \sum_{i,\,j} q_i\, W_{i,j}\, c_j = \sum_{j} \Big( \sum_{i} W_{i,j}\, q_i \Big) c_j',
    r'W = \begin{pmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \end{pmatrix}'], kind='derived', source='Named in DeepSeek-V2, §2.1.2; the steps are ours', url=V2, matters='Without it the keys of every old token would be rebuilt for every new token.', at='never-rebuild-the-keys')
def _():
    r = rng()
    for _ in range(50):
        W, q, c = r.normal(size=(5, 3)), r.normal(size=5), r.normal(size=3); a = sum(q[i] * sum(W[i, j] * c[j] for j in range(3)) for i in range(5)); allclose(a, sum(sum(W[i, j] * q[i] for i in range(5)) * c[j] for j in range(3))); allclose(a, (W.T @ q) @ c)
        q2, k2 = r.normal(size=(2, 7)); allclose(q2 @ k2, q2[:4] @ k2[:4] + q2[4:] @ k2[4:])     # the position part is only added
    W = np.array([[1, 0, 2], [0, 1, 1]]); q, c = np.array([1, 2]), np.array([3, 1, 2]); assert (W @ c).tolist() == [7, 3] and (W.T @ q).tolist() == [1, 2, 4] and q @ (W @ c) == (W.T @ q) @ c == 13

# ------------------------------------------------------------------ rung 8
def gate(s, k, b=None):
    s = np.asarray(s, float); top = np.argsort(-(s if b is None else s + b), kind='stable')[:k]; g = np.zeros_like(s); g[top] = s[top]; return g / g.sum()

@eq('moe-gate', 'The gate of the experts', tex=r'''s_{i,t} = \mathrm{Sigmoid}(u_t^{\top} e_i), \qquad
g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} \in \mathrm{Topk}(\{s_{j,t}\}, K_r) \\ 0 & \text{otherwise} \end{cases}, \qquad
g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}''', kind='paper', source='DeepSeek-V3, Eq. 13 to 15', url=V3, matters='It lets a model of 671 billion weights use about 37 billion for each token.', at='rung-8-the-gate-that-picks-the-top-experts', main=True)
def _():
    allclose(gate([.9, .2, .6, .1, .55, .3], 2), [.6, 0, .4, 0, 0, 0]); r = rng()
    for _ in range(30):
        s = sigmoid(r.normal(size=(256, 8)) @ r.normal(size=8)); g = gate(s, 8); allclose(g.sum(), 1); assert (g > 0).sum() == 8 and s[g > 0].min() >= s[g == 0].max()

@eq('moe-output', 'The output of an expert layer', tex=[r"h'_t = u_t + \sum_{i=1}^{N_s} \mathrm{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\, \mathrm{FFN}^{(r)}_i(u_t)", r"h' = 1.0 + 0.5 + 0.6 \times 2.0 + 0.4 \times (-1.0) = 2.3"], kind='paper',
    source='DeepSeek-V3, Eq. 12', url=V3, matters='Experts with a gate of 0 never run, and that is the whole saving.', at='rung-8-the-gate-that-picks-the-top-experts')
def _():
    g = gate([.9, .2, .6, .1, .55, .3], 2); ran = []
    def expert(i): ran.append(i); return {0: 2.0, 2: -1.0}[i]
    close(1.0 + 0.5 + sum(g[i] * expert(i) for i in range(6) if g[i]), 2.3, 1e-9); assert ran == [0, 2]

@eq('moe-bias', 'The bias that keeps the load fair', tex=r'''g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} + b_i \in \mathrm{Topk}(\{s_{j,t} + b_j\}, K_r) \\ 0 & \text{otherwise} \end{cases}
\qquad\quad
b_i \leftarrow b_i - \gamma \cdot \mathrm{sign}\big(\mathrm{load}_i - \overline{\mathrm{load}}\big)''', kind='paper', source='DeepSeek-V3, Eq. 16; Wang et al. 2024, Algorithm 1', url='https://arxiv.org/abs/2408.15664',
    matters='Without it a few experts take most tokens and the others never learn.', at='the-bias-that-keeps-the-load-fair')
def _():
    load = np.array([5, 3, 2, 2]); allclose(-.001 * np.sign(load - load.mean()), [-.001, 0, .001, .001]); b = np.array([-.003, .003])
    assert gate([.62, .60], 1, b)[0] == 1 and gate([.604, .600], 1, b)[1] == 1 and gate([.604, .600], 1)[0] == 1
    r = rng(); S = sigmoid(r.normal(size=(400, 8)) + np.linspace(1.5, 0, 8)); b = np.zeros(8); vio = []      # the rule really evens out the load
    for _ in range(600):
        load = np.bincount(np.argsort(-(S + b), axis=1)[:, :2].ravel(), minlength=8); vio.append((load.max() - load.mean()) / load.mean()); b -= .001 * np.sign(load - load.mean())
    assert vio[0] > .5 and vio[-1] < .1

@eq('maxvio', 'The largest overload', tex=r'\mathrm{MaxVio} = \frac{\max_i \mathrm{load}_i - \overline{\mathrm{load}}}{\overline{\mathrm{load}}}', kind='paper', source='Wang et al. 2024, Eq. 4', url='https://arxiv.org/abs/2408.15664',
    matters='The busiest expert sets the speed of the whole layer, so its overload is what must fall.', at='the-bias-that-keeps-the-load-fair')
def _():
    f = lambda l: (max(l) - sum(l) / len(l)) / (sum(l) / len(l)); close(f([5, 3, 2, 2]), .667); assert f([3, 3, 3]) == 0

@eq('balance-loss', 'The balance loss', tex=[r'''\mathcal{L}_{\mathrm{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad
f_i = \frac{N_r}{K_r T} \sum_{t=1}^{T} \mathbb{1}\big(s_{i,t} \in \mathrm{Topk}(\{s_{j,t}\}, K_r)\big), \qquad
P_i = \frac{1}{T} \sum_{t=1}^{T} \frac{s_{i,t}}{\sum_{j} s_{j,t}}''', r'\sum_i f_i P_i = 3 \times 0.48 + 1 \times 0.223 = 1.663'], kind='paper', source='DeepSeek-V3, Eq. 17 to 20', url=V3,
    matters='It pulls down the affinity of busy experts, but a strong weight would disturb the language loss.', at='the-older-way-a-balance-loss')
def _():
    close(3 * .48 + .223, 1.663, 1e-9); assert 4 / (1 * 4) * 3 == 3; close(sum((.48, .111, .185, .223)), 1, 2e-3); r = rng()
    for _ in range(20):
        N, K, T = 8, 2, 50; s = sigmoid(r.normal(size=(T, N))); hit = np.zeros((T, N)); np.put_along_axis(hit, np.argsort(-s, 1)[:, :K], 1, 1)
        f = N / (K * T) * hit.sum(0); P = (s / s.sum(1, keepdims=True)).mean(0); allclose(f.mean(), 1); allclose(P.sum(), 1); allclose(slope(lambda x: f @ (x / x.sum()), s[0]), (f - f @ s[0] / s[0].sum()) / s[0].sum(), 1e-6); allclose(np.ones(N) @ P, 1)
        allclose(slope(lambda x: .0001 * f @ x, P, 1e-3), .0001 * f, 1e-9)

# ------------------------------------------------------------------ rung 9
@eq('mtp-total', 'The loss with a second prediction', tex=[r'\mathcal{L} = \mathcal{L}_{\mathrm{main}} + \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}^{k}_{\mathrm{MTP}}',
    r'\lambda = 0.3: \quad 0.693 + 0.3 \times 1.386 = 1.109 \qquad\qquad \lambda = 0.1: \quad 0.693 + 0.1 \times 1.386 = 0.832'], kind='paper', source='DeepSeek-V3, Eq. 25', url=V3,
    matters='Each training text teaches twice, and a small weight keeps the second guess from taking over.', at='rung-9-the-loss-of-multi-token-prediction')
def _():
    f = lambda lam, extra: -math.log(.5) + lam / len(extra) * sum(-math.log(p) for p in extra); close(f(.3, [.25]), 1.109); close(f(.1, [.25]), .832); m = 3 * math.log(4) / 4; close(m, 1.040); close(math.log(2) + .3 * m, 1.005); close(math.log(2) + .1 * m, .797); allclose(f(.3, [.25] * 4), f(.3, [.25]))

@eq('mtp-depth', 'The loss of one extra module', tex=r'\mathcal{L}^{k}_{\mathrm{MTP}} = -\frac{1}{T} \sum_{i=2+k}^{T+1} \ln P^{k}_{i}[t_i]', kind='paper', source='DeepSeek-V3, Eq. 24', url=V3,
    matters='The shifted start keeps each module from being asked for a token it was already shown.', at='rung-9-the-loss-of-multi-token-prediction')
def _():
    T = 4; can = lambda k: [i + 1 + k for i in range(1, T + 1) if i + 1 + k <= T + 1]      # from input i, module k guesses token i + 1 + k
    assert can(0) == [2, 3, 4, 5] and can(1) == [3, 4, 5]
    for k in range(3): assert can(k) == list(range(2 + k, T + 2))
    allclose(-sum(math.log(.25) for _ in can(1)) / T, .75 * 1.386294, 1e-5)

@eq('mtp-input', 'The input of an extra module', tex=r"h'^{k}_i = M_k\big[\mathrm{RMSNorm}(h^{k-1}_i);\ \mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\big]", kind='paper', source='DeepSeek-V3, Eq. 21', url=V3,
    matters='The module sees both what the model thinks and the real next token.', at='rung-9-the-loss-of-multi-token-prediction')
def _():
    r = rng(); n = 6; h, e, M = r.normal(size=n) * 50, r.normal(size=n) * .02, r.normal(size=(n, 2 * n)); N = lambda a: a / math.sqrt((a * a).mean())
    out = M @ np.concatenate([N(h), N(e)]); assert out.shape == (n,) and 2 * 7168 == 14336; allclose(out, M[:, :n] @ N(h) + M[:, n:] @ N(e)); allclose(out, M @ np.concatenate([N(9 * h), N(e / 7)]))

@eq('rmsnorm', 'RMSNorm', tex=r'\mathrm{RMSNorm}(a)_i = g_i \, \frac{a_i}{\sqrt{\frac{1}{n} \sum_{j=1}^{n} a_j^2}}', kind='paper', source='Zhang and Sennrich 2019, Eq. 4', url='https://arxiv.org/abs/1910.07467',
    matters='Without it the larger of two joined vectors would drown the smaller one.', at='rung-9-the-loss-of-multi-token-prediction')
def _():
    f = lambda a, g=1: g * np.asarray(a, float) / math.sqrt(np.mean(np.square(a))); allclose(f([1, 7]), [.2, 1.4]); allclose(f([10, 70]), [.2, 1.4]); r = rng()
    for _ in range(20): x = r.normal(size=9) * 30; allclose(np.mean(f(x) ** 2), 1); allclose(f(x), f(x * 5.5))

# ------------------------------------------------------------------ rung 10
@eq('half-step', 'The rounding error is at most half a step', tex=r'|\hat{x} - x| \le \frac{\text{step}}{2}', kind='derived', source='Our argument; standard for any even grid', url='', matters='It says how fine a grid must be before you choose the number of bits.', at='rung-10-rounding-to-8-and-4-bits')
def _():
    r = rng(); worst = 0
    for x in r.uniform(-20, 20, 20000): e = abs(.25 * round(x / .25) - x); worst = max(worst, e); assert e <= .125 + 1e-12
    assert worst > .1249; close(abs(.25 * round(1.1 / .25) - 1.1), .1, 1e-9)

@eq('e4m3', 'The numbers of FP8', tex=r'x = \pm \Big(1 + \frac{m}{8}\Big) \times 2^{E}, \qquad m = 0, 1, \ldots, 7, \qquad E = -6, \ldots, 8', kind='paper', source='FP8 Formats for Deep Learning, Table 1', url='https://arxiv.org/abs/2209.05433',
    matters='Its few points decide which numbers V3 can store in one byte.', at='rung-10-rounding-to-8-and-4-bits')
def _():
    def decode(b):      # from the bits: 1 sign, 4 exponent with bias 7, 3 mantissa
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        if e == 15 and m == 7: return None
        return (-1) ** s * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
    v = sorted({decode(b) for b in range(256)} - {None}); assert v == F8.tolist() and max(v) == 448 == 1.75 * 256
    assert sum(1 <= x < 2 for x in v) == sum(2 <= x < 4 for x in v) == 8 and fp8(1.1) == 1.125 and fp8(300) == 288

@eq('fp8-relative', 'The FP8 error as a part of the number', tex=r'\frac{|\hat{x} - x|}{|x|} \le \frac{2^{E} / 16}{2^{E}} = \frac{1}{16} = 6.25\%', kind='derived', source='Our step from the table of the format', url='',
    matters='Large and small numbers lose the same few percent, so the format suits numbers of very different sizes.', at='rung-10-rounding-to-8-and-4-bits')
def _():
    xs = np.exp(rng().uniform(math.log(2 ** -6), math.log(448), 6000)); e = [abs(fp8(x) - x) / x for x in xs]; assert max(e) <= 1 / 16 and max(e) > .057
    assert abs(fp8(.00448) - .00448) / .00448 > 1 / 16 and abs(fp8(900) - 900) / 900 > 1 / 16      # outside the range the bound fails

@eq('fp8-scale', 'One scale for a group', tex=r's = \frac{448}{\max_{i \in G} |x_i|}, \qquad q_i = \mathrm{fp8}(s \, x_i), \qquad \hat{x}_i = \frac{q_i}{s}', kind='derived', source='DeepSeek-V3, §3.3.2 describes it; the line is ours', url=V3,
    matters='One very large number spoils its whole group, so V3 keeps the groups small.', at='the-scale')
def _():
    f = lambda G: [fp8(448 / max(map(abs, G)) * x) / (448 / max(map(abs, G))) for x in G]; a, b = f([.5, -1.2, 2.0, .01])[3], f([.5, -1.2, 1000, .01])[3]
    close(a, .010045, 1e-6); close(b, .008719, 1e-6); close(a / .01 - 1, .004); close(1 - b / .01, .128); assert fp8(.00448) == .00390625

@eq('fp4', 'A group in four bits', tex=[r'(1.8,\ -0.4,\ 5.2,\ 0.1) \ \rightarrow\ (2,\ -0.5,\ 6,\ 0) \ \rightarrow\ (1.0,\ -0.25,\ 3.0,\ 0)', r'\text{bits for each value} = 4 + \frac{8}{32} = 4.25'], kind='derived',
    source='The format is MXFP4; the example and the count are ours', url='https://arxiv.org/abs/2310.10537', matters='It cuts the experts of V4-Flash to 147.2 GB, but the smallest values are lost.', at='four-bits')
def _():
    pos = sorted({m / 2 * 1.0 for m in range(2)} | {(1 + m / 2) * 2.0 ** E for E in range(0, 3) for m in range(2)}); assert pos == [0, .5, 1, 1.5, 2, 3, 4, 6]
    g = sorted(pos + [-v for v in pos]); G = (.9, -.2, 2.6, .05); d = [x / .5 for x in G]; q = [min(g, key=lambda v: abs(v - x)) for x in d]; allclose(d, [1.8, -.4, 5.2, .1]); assert q == [2, -.5, 6, 0]
    allclose([v * .5 for v in q], [1, -.25, 3, 0]); allclose([abs(v * .5 - x) for v, x in zip(q, G)], [.1, .05, .4, .05]); assert (32 * 4 + 8) / 32 == 4.25 and 6 * .25 < 2.6 <= 6 * .5
    close(277025390592 * 4.25 / 8 / 1e9, 147.2, .05)

# ------------------------------------------------------------------ rung 11
@eq('indexer', 'The score of the lightning indexer', tex=r'I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \mathrm{ReLU}\big(q^I_{t,j} \cdot k^I_s\big)', kind='paper', source='DeepSeek-V3.2, Eq. 1', url=V32,
    matters='A cheap score finds the few old tokens that are worth a full read.', at='rung-11-top-k-selection-in-sparse-attention')
def _():
    f = lambda k: sum(w * max(0, sum(a * b for a, b in zip(q, k))) for w, q in ((2, (1, 0)), (1, (0, 1)))); assert [f(k) for k in ((3, -1), (-2, 2), (1, 1))] == [6, 2, 3]

@eq('sparse-attention', 'Attention over the kept tokens', tex=r'u_t = \mathrm{Attn}\big(h_t,\ \{\, c_s \mid I_{t,s} \in \text{Top-}k(I_{t,:}) \,\}\big)', kind='paper', source='DeepSeek-V3.2, Eq. 2', url=V32,
    matters='The model reads at most 2,048 old tokens, however long the text is.', at='rung-11-top-k-selection-in-sparse-attention', main=True)
def _():
    keep = lambda I, k: set(np.argsort(-np.asarray(I))[:k].tolist()); assert keep([6, 2, 3], 2) == {0, 2}
    r = rng(); q, K, V = r.normal(size=4), r.normal(size=(9, 4)), r.normal(size=(9, 2)); att = lambda s: softmax(K[s] @ q / 2) @ V[s]; allclose(att(sorted(keep(K @ q, 9))), softmax(K @ q / 2) @ V)
    s = sorted(keep(K @ q, 3)); z = np.full(9, -1e9); z[s] = K[s] @ q / 2; allclose(att(s), softmax(z) @ V)      # the same as a mask on the scores

@eq('indexer-loss', 'How the indexer learns', tex=r'\mathcal{L}^{I} = \sum_{t} \mathbb{D}_{KL}\big[\,p_{t,:}\ \|\ \mathrm{Softmax}(I_{t,:})\,\big]', kind='paper', source='DeepSeek-V3.2, Eq. 3', url=V32,
    matters='A top-k has no useful slope, so without this loss the indexer would never learn to choose.', at='rung-11-top-k-selection-in-sparse-attention')
def _():
    q = softmax([6, 2, 3]); allclose(q, [.936, .017, .047], 5.1e-4); p = np.array([.9, .02, .08]); close(kl(p, q), .011); f = lambda I: kl(p, softmax(I)); I = np.array([6., 2, 3])
    allclose(slope(f, I), softmax(I) - p, 1e-7)
    for _ in range(4000): I -= 2 * (softmax(I) - p)
    assert f(I) < 1e-8

@eq('indexer-loss-sparse', 'The indexer loss in the second stage', tex=r'\mathcal{L}^{I} = \sum_{t} \mathbb{D}_{KL}\big[\,p_{t,S_t}\ \|\ \mathrm{Softmax}(I_{t,S_t})\,\big]', kind='paper', source='DeepSeek-V3.2, Eq. 4', url=V32,
    matters='The model no longer computes full attention, so only the kept tokens can teach the indexer.', at='rung-11-top-k-selection-in-sparse-attention')
def _():
    I = np.array([6., 2, 3]); S = sorted(np.argsort(-I)[:2]); assert S == [0, 2]; allclose(softmax(I[S]), [.953, .047], 5.1e-4)
    p = np.array([.9, .08]); p = p / p.sum(); f = lambda J: kl(p, softmax(J[S])); g = slope(f, I); allclose(g[S], softmax(I[S]) - p, 1e-7); allclose(g[1], 0)      # a dropped token teaches nothing

@eq('sparse-pairs', 'The pairs of sparse attention', tex=[r'P_{\text{sparse}}(L) = \sum_{t=1}^{L} \min(t, k) = \frac{k\,(k+1)}{2} + (L - k)\,k \qquad \text{for } L > k',
    r'\frac{2{,}048 \times 2{,}049}{2} + 129{,}024 \times 2{,}048 = 2{,}098{,}176 + 264{,}241{,}152 = 266{,}339{,}328'], kind='count', source='Our count, k from the V3.2 report', url=V32,
    matters='The work grows with the length of the text and no longer with its square.', at='the-new-cost')
def _():
    f = lambda L, k: k * (k + 1) // 2 + (L - k) * k
    for L in range(2, 60):
        for k in range(1, L): assert f(L, k) == sum(min(t, k) for t in range(1, L + 1))
    n = int(np.minimum(np.arange(1, L128 + 1), 2048).sum()); assert n == 266339328 == 2098176 + 264241152 and f(8, 2) == 15; close(L128 * (L128 + 1) / 2 / n, 32.3, .05)

@eq('sparse-flops', 'The cost of one new token with sparse attention', tex=r'\underbrace{2 \times 61 \times 8{,}192 \times 131{,}072}_{\text{indexer: } 131.0 \text{ billion}} + \underbrace{2 \times 61 \times 139{,}264 \times 2{,}048}_{\text{main attention: } 34.8 \text{ billion}} = 165.8 \text{ billion FLOPs}',
    kind='count', source='Our count from the V3.2 config', url=V32, matters='The cheap scorer still reads everything, so the real saving is 13.4 times, not 32.3.', at='the-new-cost')
def _():
    a, b = 2 * 61 * 64 * 128 * L128 / 1e9, 2 * 61 * 139264 * 2048 / 1e9; close(a, 131.0, .05); close(b, 34.8, .05); close(a + b, 165.8, .05); close(2 * 61 * 139264 * L128 / 1e9 / (a + b), 13.4, .05); assert 139264 / 8192 == 17

@eq('break-even', 'Where sparse attention starts to pay', tex=r'40{,}960\,t = 8{,}192\,t + 139{,}264 \times 2{,}048 \quad\Longrightarrow\quad t = \frac{285{,}212{,}672}{32{,}768} = 8{,}704', kind='derived', source='Our count from the config', url='',
    matters='Below this length the old attention is cheaper, so the trick is only for long texts.', at='where-it-starts-to-pay')
def _():
    t = sp.symbols('t'); assert sp.solve(40960 * t - 8192 * t - 139264 * 2048, t) == [8704] and 128 * (192 + 128) == 40960
    n = np.arange(1, 20001); full, new = np.cumsum(40960 * n), np.cumsum(8192 * n + 139264 * np.minimum(n, 2048)); assert abs(int(n[np.argmax(new < full)]) - 16315) <= 1

@eq('compressed-bytes', 'Bytes for each token when entries are shared', tex=[r'\text{bytes for each token} = \sum_{\text{layers}} \frac{e_{\text{main}} + e_{\text{indexer}}}{m}', r'\frac{21 \times (584 + 68)}{4} + \frac{20 \times 584}{128} = 3{,}423 + 91.25 = 3{,}514.25'], kind='derived',
    source='Our count; DeepSeek prints 3,514 for V4-Flash', url='', matters='It is 20 times less memory than the 70,272 bytes of V3.', at='store-fewer-entries')
def _():
    layers = [(584 + 68, 4)] * 21 + [(584, 128)] * 20; close(sum(e / m for e, m in layers), 3514.25, 1e-9); assert 21 * 652 / 4 == 3423 and 20 * 584 / 128 == 91.25 and 100 / 4 == 25; close(70272 / 3514.25, 20, .05)
    N = 128 * 40; close(sum(e * (N // m) for e, m in layers) / N, 3514.25, 1e-9)      # stored for a whole text

# ------------------------------------------------------------------ rung 12
P3 = softmax(Z); J3 = float(P3 @ R3)
@eq('expected-reward', 'The expected reward', tex=[r'J(\theta) = \sum_{a} \pi_\theta(a)\, r(a)', r'J = 0.665 \times 0 + 0.245 \times 1 + 0.090 \times 0 = 0.245'], kind='standard', source='Williams, 1992', url=WIL,
    matters='It turns "write better answers" into one number that a training step can raise.', at='rung-12-the-policy-gradient')
def _():
    close(J3, .245); assert sum(range(1, 7)) / 6 == 3.5; x = rng().choice(3, size=200000, p=P3); close(R3[x].mean(), J3, 4e-3)

@eq('log-trick', 'The log trick', tex=r'\nabla_\theta\, \pi_\theta(a) = \pi_\theta(a)\; \nabla_\theta \ln \pi_\theta(a)', kind='standard', source='Williams, 1992', url=WIL, matters='It turns a slope over all possible answers into an average over a few sampled ones.', at='rung-12-the-policy-gradient')
def _():
    r = rng(); X = r.normal(size=(6, 4))      # a model with weights: scores = X th
    for _ in range(5):
        th = r.normal(size=4)
        for a in range(6): f = lambda t: softmax(X @ t)[a]; allclose(slope(f, th), f(th) * slope(lambda t: math.log(f(t)), th), 1e-8)

@eq('policy-gradient', 'The policy gradient', tex=[r'\nabla_\theta J = \sum_{a} \pi_\theta(a)\; r(a)\; \nabla_\theta \ln \pi_\theta(a)', r'\nabla_\theta J \approx \frac{1}{G} \sum_{i=1}^{G} r_i \; \nabla_\theta \ln \pi_\theta(o_i)'], kind='paper', source='Williams 1992 (REINFORCE), Theorem 1', url=WIL,
    matters='It never needs the slope of the reward, so a plain right-or-wrong check is enough.', at='rung-12-the-policy-gradient', main=True)
def _():
    r = rng(); X, th, rew = r.normal(size=(6, 4)), r.normal(size=4), r.normal(size=6); p = softmax(X @ th); g = [slope(lambda t: math.log(softmax(X @ t)[a]), th) for a in range(6)]
    exact = slope(lambda t: softmax(X @ t) @ rew, th); allclose(sum(p[a] * rew[a] * g[a] for a in range(6)), exact, 1e-7)
    G = 3; mean = sum(math.prod(p[a] for a in o) * sum(rew[a] * g[a] for a in o) / G for o in itertools.product(range(6), repeat=G)); allclose(mean, exact, 1e-7)      # every sample of 3, weighted: no bias

@eq('answer-log', 'The probability of an answer of many tokens', tex=r'\ln \pi_\theta(o_i) = \sum_{t=1}^{|o_i|} \ln \pi_\theta(o_{i,t} \mid q, o_{i,<t})', kind='standard', source='The product rule of probability', url='https://en.wikipedia.org/wiki/Chain_rule_(probability)',
    matters='One reward at the end of a long answer can push on each of its tokens.', at='an-answer-is-many-tokens')
def _():
    r = rng(); joint = r.dirichlet(np.ones(27)).reshape(3, 3, 3)
    for a, b, c in itertools.product(range(3), repeat=3):
        cond = (joint[a].sum(), joint[a, b].sum() / joint[a].sum(), joint[a, b, c] / joint[a, b].sum()); allclose(math.log(joint[a, b, c]), sum(map(math.log, cond)))
    close(math.log(.5), -.693); close(math.log(.2), -1.609); close(.5 * .2, .1, 1e-12)

@eq('toy-gradient', 'The exact push in the toy', tex=[r'\frac{\partial J}{\partial z_j} = \sum_{a} p_a\, r_a\, (y_j - p_j) = p_j\, r_j - p_j \sum_{a} p_a\, r_a = p_j\,(r_j - J)',
    r'\big(0.665 \times (0 - 0.245),\ \ 0.245 \times (1 - 0.245),\ \ 0.090 \times (0 - 0.245)\big) = (-0.163,\ +0.185,\ -0.022)'], kind='derived', source='Our steps, for a softmax', url='',
    matters='It shows that an answer rises only when it is better than the average.', at='check-the-toy')
def _():
    r = rng()
    for _ in range(10): z, w = r.normal(size=(2, 5)); allclose(slope(lambda v: softmax(v) @ w, z), softmax(z) * (w - softmax(z) @ w), 1e-7)
    g = slope(lambda v: softmax(v) @ R3, Z); allclose(g, [-.163, .185, -.022], 5.1e-4); z = Z + g; allclose(z, [1.837, 1.185, -.022], 5.1e-4); allclose(softmax(z), [.596, .311, .093], 5.1e-4)

@eq('baseline', 'A baseline changes nothing on average', tex=[r'\sum_{a} \pi_\theta(a)\; b\; \nabla_\theta \ln \pi_\theta(a) = b \sum_{a} \nabla_\theta\, \pi_\theta(a) = b\; \nabla_\theta \sum_{a} \pi_\theta(a) = b\; \nabla_\theta\, 1 = 0',
    r'\nabla_\theta J \approx \frac{1}{G} \sum_{i=1}^{G} (r_i - b) \; \nabla_\theta \ln \pi_\theta(o_i)'], kind='standard', source='Williams, 1992', url=WIL, matters='It lowers the noise of the push, so fewer sampled answers give the same step.', at='the-baseline')
def _():
    r = rng(); X, th, rew = r.normal(size=(5, 3)), r.normal(size=3), r.normal(size=5); p = softmax(X @ th); g = [slope(lambda t: math.log(softmax(X @ t)[a]), th) for a in range(5)]; exact = slope(lambda t: softmax(X @ t) @ rew, th)
    for b in (-3, .4, 10):
        allclose(sum(p[a] * b * g[a] for a in range(5)), 0, 1e-7); allclose(sum(p[a] * p[c] * ((rew[a] - b) * g[a] + (rew[c] - b) * g[c]) / 2 for a in range(5) for c in range(5)), exact, 1e-7)
    push = lambda b: np.array([(R3[a] - b) * ((a == 1) - P3[1]) for a in range(3)]); out = [(float(P3 @ push(b)), float(P3 @ (push(b) - P3 @ push(b)) ** 2)) for b in (0, J3)]
    close(out[0][0], .185); close(out[1][0], .185); close(out[0][1], .105); close(out[1][1], .048); close(push(0)[1], .755); close(push(J3)[1], .570); close(push(J3)[0], .060)
    v = lambda b, p: p * (1 - p) * (1 - p - b) ** 2; w = lambda b, p: p * ((1 - b) * (1 - p)) ** 2 + (1 - p) * (b * p) ** 2 - (p * (1 - p)) ** 2; allclose(v(.3, .6), w(.3, .6)); close(w(0, .9), .0009, 1e-9); close(w(.9, .9), .0576, 1e-9)

# ------------------------------------------------------------------ rung 13
@eq('advantage', 'The advantage of one answer in its group', tex=[r'\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \ldots, r_G)}{\operatorname{std}(r_1, \ldots, r_G)}',
    r'\operatorname{mean} = \frac{1}{G}\sum_{i=1}^{G} r_i, \qquad \operatorname{std} = \sqrt{\frac{1}{G}\sum_{i=1}^{G} \big(r_i - \operatorname{mean}\big)^2}'], kind='paper', source='DeepSeekMath, §4.1.2', url=DSM,
    matters='Without the group mean, every answer with a positive reward is pushed up, good or bad.', at='rung-13-the-advantage', main=True)
def _():
    allclose(adv([2, 1, 1, 0]), [1.414, 0, 0, -1.414], 5e-4); allclose(adv([1, 0, 0, 1]), [1, -1, -1, 1]); allclose(adv([20, 10, 10, 0]), adv([2, 1, 1, 0])); close(math.sqrt(.5), .7071, 5e-5); close(adv([2, 0, 0, 0])[0], 1.732)
    r = rng()
    for _ in range(50): x = r.normal(size=16) * 7; a = adv(x); allclose(a.sum(), 0); allclose((a ** 2).mean(), 1); allclose(adv(3 * x + 5), a)
    close(1 / np.std([2, 1, 1, 0], ddof=1), 1.225); allclose(adv([1, 0]), adv([.51, .49]))

@eq('advantage-binary', 'The advantage when rewards are 0 or 1', tex=[r'\operatorname{std}^2 = p\,(1 - p)^2 + (1 - p)\,p^2 = p\,(1 - p)\,\big[(1 - p) + p\big] = p\,(1 - p)',
    r'\hat{A}_{\text{right}} = \frac{1 - p}{\sqrt{p\,(1 - p)}} = \sqrt{\frac{1 - p}{p}}, \qquad \hat{A}_{\text{wrong}} = -\sqrt{\frac{p}{1 - p}}'], kind='derived', source='Our steps from the definition', url='',
    matters='A rare right answer gets a push almost four times as strong as in an even group.', at='when-every-reward-is-0-or-1')
def _():
    for G in (4, 16, 64):
        for k in range(1, G): a, p = adv([1] * k + [0] * (G - k)), k / G; allclose(a[0], math.sqrt((1 - p) / p)); allclose(a[-1], -math.sqrt(p / (1 - p))); allclose(np.var([1] * k + [0] * (G - k)), p * (1 - p))
    a = adv([1] + [0] * 15); close(a[0], 3.873); close(a[1], -.258); a = adv([1] * 15 + [0]); close(a[0], .258); close(a[-1], -3.873)

@eq('group-round', 'The push of one group on each score', tex=r'\frac{1}{G} \sum_{i=1}^{G} \hat{A}_i\,(y_{i,j} - p_j) = \frac{1}{G} \sum_{i=1}^{G} \hat{A}_i\, y_{i,j} - \frac{p_j}{G} \sum_{i=1}^{G} \hat{A}_i = \frac{1}{G} \sum_{i=1}^{G} \hat{A}_i\, y_{i,j}',
    kind='derived', source='Our steps, for a softmax', url='', matters='It lets a reader follow one whole round of learning with a pencil.', at='one-full-round-by-hand')
def _():
    draws, A = [0, 1, 0, 2], adv([0, 1, 0, 0]); f = lambda z: sum(a * math.log(softmax(z)[d]) for a, d in zip(A, draws)) / 4; g = slope(f, Z); allclose(g, [-.289, .433, -.144], 5.1e-4)
    allclose(A, [-.577, 1.732, -.577, -.577], 5e-4); close(np.std([0, 1, 0, 0]), .433); z = Z + g; allclose(z, [1.711, 1.433, -.144], 5.1e-4); allclose(softmax(z), [.523, .396, .082], 5.1e-4); close(2 * A[0], -1.155)
    r = rng(); d = r.integers(3, size=16); A = adv(r.normal(size=16)); allclose(slope(lambda z: sum(a * math.log(softmax(z)[k]) for a, k in zip(A, d)) / 16, Z), [A[d == j].sum() / 16 for j in range(3)], 1e-7)

@eq('silent-group', 'How often a group teaches nothing', tex=r'\text{chance of a silent group} = p^{G} + (1 - p)^{G}', kind='derived', source='Our step; the draws are independent', url='',
    matters='A question that is far too hard gives no signal at all, however long you train.', at='when-a-group-teaches-nothing')
def _():
    f = lambda p, G: p ** G + (1 - p) ** G
    for p in (.1, J3, .5): allclose(f(p, 4), sum(math.prod(p if x else 1 - p for x in o) for o in itertools.product((0, 1), repeat=4) if len(set(o)) == 1))
    close(f(J3, 4), .329); close((1 - J3) ** 4, .325); close(J3 ** 4, .004); close(f(J3, 16), .011); close(f(.01, 16), .85, 5e-3); close(f(.01, 64), .53, 5e-3)

@eq('mean-contains-self', 'The mean contains the answer itself', tex=[r'r_i - \operatorname{mean} = \Big(1 - \frac{1}{G}\Big)\, r_i \;-\; \frac{1}{G}\sum_{k \ne i} r_k', r'1 - \frac{1}{G} = \frac{G - 1}{G}'], kind='derived', source='Our steps', url='',
    matters='The average push has the right direction but only (G-1)/G of the exact size.', at='the-mean-contains-the-answer-itself')
def _():
    r = rng()
    for G in (2, 4, 16): x = r.normal(size=G); allclose(x - x.mean(), [(1 - 1 / G) * x[i] - np.delete(x, i).sum() / G for i in range(G)])
    exact = P3 * (R3 - J3); G = 4; mean = np.zeros(3)
    for o in itertools.product(range(3), repeat=G): w = math.prod(P3[a] for a in o); m = sum(R3[a] for a in o) / G; mean += w * sum((R3[a] - m) * (np.eye(3)[a] - P3) for a in o) / G
    allclose(mean, .75 * exact); close(mean[1], .139); close(.75 * 2 - .25 * 2, 1)

# ------------------------------------------------------------------ rung 14
@eq('ratio', 'The probability ratio', tex=r'\rho_{i,t} = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}\mid q, o_{i,<t})}', kind='paper', source='PPO, Eq. 6; inside DeepSeekMath, Eq. 3', url=PPO,
    matters='Without it, answers of a slightly older model would be read as answers of the new one.', at='the-ratio')
def _():
    close(.33 / .30, 1.1, 1e-9)
    for a in range(3): allclose(slope(lambda z: softmax(z)[a] / P3[a], Z), slope(lambda z: math.log(softmax(z)[a]), Z), 1e-8)      # at ratio 1 both slopes agree
    z = Z + [.5, 0, 0]; assert np.abs(slope(lambda v: softmax(v)[0] / P3[0], z) - slope(lambda v: math.log(softmax(v)[0]), z)).max() > .01      # later they do not

@eq('importance-sampling', 'Why the ratio is the right correction', tex=r'\sum_{a} \pi_\theta(a)\, r(a) = \sum_{a} \pi_{\theta_{old}}(a) \, \frac{\pi_\theta(a)}{\pi_{\theta_{old}}(a)}\, r(a)', kind='standard', source='Importance sampling', url='https://en.wikipedia.org/wiki/Importance_sampling',
    matters='It allows more than one training step on the same costly group of answers.', at='the-ratio')
def _():
    r = rng()
    for _ in range(50): p, q, w = shares(r, 6), shares(r, 6), r.normal(size=6); allclose(p @ w, sum(q[a] * (p[a] / q[a]) * w[a] for a in range(6)))
    new = softmax(Z + P3 * (R3 - J3)); x = r.choice(3, size=400000, p=P3); close(((new / P3)[x] * R3[x]).mean(), new[1], 4e-3); close(new[1], .311)

@eq('clip', 'The clip and the smaller of two products', tex=[r'\operatorname{clip}(\rho,\ 1-\varepsilon,\ 1+\varepsilon) = \begin{cases} 1-\varepsilon & \rho < 1-\varepsilon \\ \rho & 1-\varepsilon \le \rho \le 1+\varepsilon \\ 1+\varepsilon & \rho > 1+\varepsilon \end{cases}',
    r'\min\big[\rho\,\hat{A},\ \operatorname{clip}(\rho, 1-\varepsilon, 1+\varepsilon)\,\hat{A}\big]'], kind='paper', source='PPO, Eq. 7', url=PPO, matters='It stops the credit for pushing one token further and further on the word of one old group.', at='the-clip')
def _():
    A = math.sqrt(2); table = {.5: (.707, -1.131), .8: (1.131, -1.131), 1: (1.414, -1.414), 1.1: (1.556, -1.556), 1.2: (1.697, -1.697), 1.5: (1.697, -2.121), 2: (1.697, -2.828)}
    for rho, (g, b) in table.items(): close(term(rho, A, .2), g); close(term(rho, -A, .2), b)
    r = rng(); s = lambda rho, a: (term(rho + 1e-7, a, .2) - term(rho - 1e-7, a, .2)) / 2e-7
    for rho, a in zip(r.uniform(.2, 2, 300), r.normal(size=300)):
        flat = rho > 1.2 if a > 0 else rho < .8; close(s(rho, a), 0 if flat else a, 1e-5); assert term(rho, a, .2) <= rho * a + 1e-12

@eq('kl', 'The KL divergence', tex=[r'\mathbb{D}_{KL}\big[p\,\|\,q\big] = \sum_{x} p(x)\, \ln\frac{p(x)}{q(x)}', r'0.7 \ln\tfrac{0.7}{0.5} + 0.2 \ln\tfrac{0.2}{0.3} + 0.1 \ln\tfrac{0.1}{0.2} = 0.2355 - 0.0811 - 0.0693 = 0.0851'], kind='standard',
    source='Kullback and Leibler, 1951', url='https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence', matters='It keeps the trained model from drifting far from the model it started as.', at='the-kl-term')
def _():
    p, q = np.array([.7, .2, .1]), np.array([.5, .3, .2]); t = p * np.log(p / q); allclose(t, [.2355, -.0811, -.0693], 5.1e-5); close(t.sum(), .0851, 5.1e-5); assert abs(kl(p, q) - kl(q, p)) > 1e-3
    r = rng()
    for _ in range(200): a, b = shares(r, 5), shares(r, 5); assert kl(a, b) > 0; allclose(kl(a, a), 0)

@eq('kl-short', 'The short form of the KL term', tex=[r'\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] \approx \frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - \ln\frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - 1', r'0.7 \times 0.051 + 0.2 \times 0.095 + 0.1 \times 0.307 = 0.085',
    r'\sum_{x} p(x) \Big( \frac{q(x)}{p(x)} - \ln\frac{q(x)}{p(x)} - 1 \Big) = \underbrace{\sum_{x} q(x)}_{1} + \sum_{x} p(x) \ln\frac{p(x)}{q(x)} - \underbrace{\sum_{x} p(x)}_{1} = \mathbb{D}_{KL}\big[p\,\|\,q\big]'], kind='paper',
    source='DeepSeekMath, Eq. 4, from Schulman (2020)', url=DSM, matters='It needs only the sampled token, not a sum over all 129,280 tokens of the vocabulary.', at='the-kl-term')
def _():
    f = lambda x: x - math.log(x) - 1; r = rng()
    for _ in range(100): p, q = shares(r, 6), shares(r, 6); allclose(sum(p[i] * f(q[i] / p[i]) for i in range(6)), kl(p, q))
    assert f(1) == 0 and all(f(x) > 0 for x in np.exp(r.normal(size=500))); x = sp.symbols('x', positive=True); assert sp.solve(sp.diff(x - sp.log(x) - 1, x), x) == [1]
    v = [f(b / a) for a, b in ((.7, .5), (.2, .3), (.1, .2))]; allclose(v, [.051, .095, .307], 5.1e-4); close(.7 * .051 + .2 * .095 + .1 * .307, .085, 5.1e-4); close(f(2), .307); close(f(.8), .023); close(f(.64), .086); close(-math.log(.64), .446); allclose([math.log(1.4), math.log(2 / 3), math.log(.5)], [.336, -.405, -.693], 5.1e-4)

@eq('kl-corrected', 'The corrected KL term of V3.2', tex=[r'\rho_{i,t}\,\big(x - \ln x - 1\big)', r'\underbrace{(x - \ln x - 1)\,s}_{\text{from the ratio}} + \underbrace{(1 - x)\,s}_{\text{from the bracket}} = -\ln x \; s = \ln\frac{\pi_\theta}{\pi_{ref}}\; s'], kind='paper',
    source='DeepSeek-V3.2, Eq. 7; the proof is ours', url=V32, matters='Without the ratio, the push of the KL term points with the wrong strength even on perfect samples.', at='the-kl-term')
def _():
    ref = np.array([.1, .9]); z0 = np.log([.9, .1]); p0 = softmax(z0); f = lambda x: x - math.log(x) - 1
    exact = slope(lambda z: kl(softmax(z), ref), z0); plain = sum(p0[a] * slope(lambda z: f(ref[a] / softmax(z)[a]), z0) for a in range(2)); fixed = sum(p0[a] * slope(lambda z: softmax(z)[a] / p0[a] * f(ref[a] / softmax(z)[a]), z0) for a in range(2))
    close(exact[0], .396); close(plain[0], .800); close(fixed[0], .396); r = rng()
    for _ in range(10):
        z, q = r.normal(size=4), shares(r, 4); p = softmax(z)
        allclose(sum(p[a] * slope(lambda v: softmax(v)[a] / p[a] * f(q[a] / softmax(v)[a]), z) for a in range(4)), slope(lambda v: kl(softmax(v), q), z), 1e-7)
        allclose(sum(p[a] * slope(lambda v: f(q[a] / softmax(v)[a]), z) for a in range(4)), p - q, 1e-7)
        s = slope(lambda v: math.log(softmax(v)[1]), z); allclose(slope(lambda v: softmax(v)[1] / p[1] * f(q[1] / softmax(v)[1]), z), math.log(p[1] / q[1]) * s, 1e-7)

@eq('grpo', 'The GRPO objective', tex=[r'\mathcal{J}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\,\hat{A}_{i,t}\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}',
    r'\frac{1.626 + 0 + 0 - 1.131}{4} = 0.124', r'\mathcal{J} = 0.124 - 0.0009 = 0.123'], kind='paper', source='DeepSeekMath, Eq. 3', url=DSM, matters='It is the one training rule behind the reasoning of DeepSeekMath, R1-Zero and R1.', at='all-of-it-together', main=True)
def _():
    A = adv([2, 1, 1, 0]); ratios = [[1.1, 1.5], [1.0], [.9, 1.3, 1.0], [.5]]; k = .8 - math.log(.8) - 1; J = lambda beta: np.mean([np.mean([term(x, a, .2) - beta * k for x in rs]) for a, rs in zip(A, ratios)])
    close(np.mean([term(x, A[0], .2) for x in ratios[0]]), 1.626); close(J(0), .124); close(J(.04), .123); close(.04 * k, .0009, 5e-5); close(term(1.1 * 1.5, A[0], .2), 1.697)
    # at ratio 1 its slope is the policy gradient with the advantage in the place of the reward
    d, a = [0, 1, 0, 2], adv([0, 1, 0, 0]); obj = lambda z: np.mean([term(softmax(z)[x] / P3[x], b, .2) for x, b in zip(d, a)]); allclose(slope(obj, Z), [-.289, .433, -.144], 5.1e-4)

# ------------------------------------------------------------------ rung 15
@eq('pass-at-k', 'Pass@K', tex=r'\text{Pass@}K = 1 - (1 - p)^K', kind='standard', source='Independent tries; the metric is in Chen et al., 2021', url='https://arxiv.org/abs/2107.03374', matters='It only grows with more tries, so it says little about how reliable one answer is.', at='rung-15-passk-and-majority-voting')
def _():
    f = lambda p, K: 1 - (1 - p) ** K; close(f(.3, 4), .7599, 1e-9); close(f(.6, 3), .936, 1e-9); close(f(.4, 3), .784, 1e-9); assert (f(0, 2) + f(1, 2)) / 2 == .5 and f(.5, 2) == .75
    for p in (.1, .3, .8): allclose(f(p, 5), sum(math.prod(p if x else 1 - p for x in o) for o in itertools.product((0, 1), repeat=5) if any(o)))

@eq('pass-at-k-counted', 'Pass@K from counted samples', tex=r'\text{Pass@}K \approx 1 - \frac{\binom{n - c}{K}}{\binom{n}{K}}', kind='paper', source='Chen et al. 2021, Eq. 1', url='https://arxiv.org/abs/2107.03374', matters='The plain formula with a measured p gives a result that is too low on average.', at='rung-15-passk-and-majority-voting')
def _():
    f = lambda n, c, K: 1 - math.comb(n - c, K) / math.comb(n, K); close(f(4, 2, 2), .833); assert 1 - (1 - .5) ** 2 == .75
    for n, c, K in ((4, 2, 2), (7, 3, 3), (6, 1, 4)): pick = [any(i < c for i in s) for s in itertools.combinations(range(n), K)]; allclose(f(n, c, K), sum(pick) / len(pick))
    n, K = 6, 3
    for p in (.2, .5, .7): w = [math.comb(n, c) * p ** c * (1 - p) ** (n - c) for c in range(n + 1)]; true = 1 - (1 - p) ** K; allclose(sum(x * f(n, c, K) for c, x in enumerate(w)), true); assert sum(x * (1 - (1 - c / n) ** K) for c, x in enumerate(w)) < true - .01

def maj(p, K=3): return sum(math.prod(p if x else 1 - p for x in o) for o in itertools.product((0, 1), repeat=K) if sum(o) * 2 > K)
@eq('majority', 'The majority vote of three', tex=[r'\text{Maj@}3 = p^3 + 3\,p^2\,(1 - p)', r'\text{Maj@}3 - p = 3p^2 - 2p^3 - p = p\,(1 - p)\,(2p - 1)'], kind='standard', source='Condorcet, 1785', url='https://plato.stanford.edu/entries/jury-theorems/',
    matters='A vote makes the favourite answer stronger, also when the favourite is wrong.', at='rung-15-passk-and-majority-voting')
def _():
    p = sp.symbols('p'); assert sp.expand(p ** 3 + 3 * p ** 2 * (1 - p) - p - p * (1 - p) * (2 * p - 1)) == 0
    for x in np.linspace(.02, .98, 25): allclose(maj(x), x ** 3 + 3 * x * x * (1 - x)); assert abs(x - .5) < 1e-9 or (maj(x) > x) == (x > .5)
    close(maj(.6), .648, 1e-9); close(maj(.4), .352, 1e-9); close(.6 * .4 * .2, .048, 1e-9); close(.6 ** 3, .216, 1e-9); close(.6 * .6 * .4, .144, 1e-9)

# ------------------------------------------------------------------ the table of the other equations
@eq('other-equations', 'The checks of the last table', tex=[], kind='count', source='Our arithmetic', url='', matters='These lines carry the cost and memory claims of the other pages of the series.', at='the-other-equations-of-the-series')
def _():
    assert 6 * 10 * 100 == 6000 and 3 * 3 == 9 and 65536 // 16 + 16 * 64 + 512 == 5632; close(6 * 37e9 * 14.8e12 / 1e24, 3.3, .05); close(1 / (1 + math.exp(-2)), .881); assert 1 - abs(.5 - 1) == .5
    F, B, S = 1, 2, 4; assert S * (F + B) + (S - 1) * (F + B) - S * (F + B) == 9      # a stage works S(F+B) of the (2S-1)(F+B) steps of S micro-batches
