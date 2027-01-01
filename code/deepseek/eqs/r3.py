"""The equations of code/papers/deepseek-r1/part3.md: the reward model of RLHF, the two rules of R1-Zero, the fit of Gao et al.,
and the chance that a group teaches anything.   ~/.venvs/attn/bin/python code/deepseek/eqs/bench.py r3"""
import itertools, math, pathlib, re
import numpy as np
import sympy as sp
from bench import eq, close

LONG = 'https://arxiv.org/abs/2501.12948'
GAO = 'https://arxiv.org/abs/2210.10760'
IGPT = 'https://arxiv.org/abs/2203.02155'
PART3 = pathlib.Path(__file__).resolve().parents[2] / 'papers/deepseek-r1/part3.md'
_code = {}


def article():
    """The functions of the article itself, taken from its code blocks, so the test runs the code that the reader sees."""
    if not _code:
        from fractions import Fraction
        src = (PART3.parent / 'r1_part3_rewards.py').read_text()
        names = 'UNITS NUM'.split()
        consts = [re.search(rf'^{n} = (?:.*\n)(?:[ )].*\n)*', src, flags=re.M)[0] for n in names]
        blocks = [b for b in re.findall(r'```python\n(.*?)```', PART3.read_text(), flags=re.S) if re.search(r'def (extract_boxed|normalise|format_reward_regex|format_reward_parser)\b', b)]
        assert len(blocks) == 4
        _code.update(re=re, Fraction=Fraction)
        exec('\n'.join(consts + blocks), _code)
    return _code


def J_slope(f, x, h=1e-6): return (f(x + h) - f(x - h)) / (2 * h)
sigma = lambda z: 1 / (1 + math.exp(-z))
loss = lambda w, l: -math.log(sigma(w - l))


@eq('r3-reward-model', 'The loss of a reward model',
    tex=r'\mathcal{L}(\phi) = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)', kind='paper', source='InstructGPT, Eq. 1, for one pair', url=IGPT,
    matters='It is how a network learns what people prefer; R1-Zero refuses it, because RL finds the flaws of the network.', at='background-the-reward-model-of-rlhf')
def _():
    close(sigma(.8), .690); close(loss(1.2, .4), .371); close(loss(.4, 1.2), 1.171); close(sigma(-.8), .310); close(loss(3, -3), .002)
    close(J_slope(lambda m: -math.log(sigma(m)), .8), -.310); close(J_slope(lambda m: -math.log(sigma(m)), -.8), -.690)
    # two scores learned from comparisons: the margin settles where the model's chance equals the share of wins, 70%
    a = b = 0.
    for _ in range(4000):
        g = .7 * (1 - sigma(a - b)) - .3 * (1 - sigma(b - a)); a, b = a + .1 * g, b - .1 * g
    close(sigma(a - b), .7, 1e-6)


@eq('r3-bradley-terry', 'From two strengths to a sigmoid',
    tex=r'P(y_w \text{ wins}) = \frac{e^{r_w}}{e^{r_w} + e^{r_l}} = \frac{1}{1 + e^{-(r_w - r_l)}} = \sigma(r_w - r_l)',
    kind='standard', source='The Bradley-Terry model (1952)', url='https://doi.org/10.1093/biomet/39.3-4.324',
    matters='It shows why only the difference of two scores counts, so a reward model has no fixed zero.', at='background-the-reward-model-of-rlhf')
def _():
    for s in range(50):
        w, l, c = np.random.default_rng(s).normal(size=3) * 3
        share = math.exp(w) / (math.exp(w) + math.exp(l))
        close(share, sigma(w - l), 1e-12); close(math.exp(w + c) / (math.exp(w + c) + math.exp(l + c)), share, 1e-12)


@eq('r3-accuracy', 'The accuracy reward',
    tex=r'r_{\text{acc}}(o) = \begin{cases} 1 & \text{if } \operatorname{norm}\big(\operatorname{box}(o)\big) = \operatorname{norm}(a^\star) \\ 0 & \text{otherwise.} \end{cases}',
    kind='derived', source='Our equation for the words of DeepSeek-R1 v1, §2.2.2', url=LONG,
    matters='It decides which answers are pushed up; a checker that misreads fractions would teach the model to avoid them.', at='accuracy-rewards')
def _():
    c = article(); r = c['accuracy_reward_ours']
    assert r(r'so it is \boxed{0.5}', r'\tfrac{1}{2}') == 1 and r('so it is 0.5', r'\tfrac{1}{2}') == 0
    pairs = [(r'\frac{1}{2}', '0.5', 1), (r'\dfrac{3}{4}', '3/4', 1), (r'-\frac{1}{2}', '-0.5', 1), ('1000', '1,000', 1), ('18', r'18 \text{ dollars}', 1), ('18', '18 dollars', 1),
             ('3', 'x = 3', 1), ('5', r'\frac{10}{2}', 1), ('1000', '10^{3}', 0), (r'\frac{\sqrt{2}}{2}', r'\sqrt{2}/2', 0), (r'50\%', '0.5', 0), (r'\{1,2\}', r'\{2,1\}', 0),
             (r'\frac{1}{3}', '0.333', 0), (r'2\pi', '6.28', 0), ('(1,2)', '(2,1)', 0)]
    for gold, pred, want in pairs: assert r(rf'The answer is \boxed{{{pred}}}.', gold) == want, (gold, pred)
    assert c['extract_boxed'](r'\boxed{\frac{3}{4}}') == r'\frac{3}{4}' and c['naive_boxed'](r'\boxed{\frac{3}{4}}') == r'\frac{3'
    assert r(r'\boxed{50}', r'50\%') == 1 and r(r'\boxed{18 cents}', '18') == 1 and r(r'\boxed{1,234,567}', '1234567') == 0     # its known gaps
    try: r(r'\boxed{1/0}', '1'); raise AssertionError('1/0 was read')
    except ZeroDivisionError: pass
    n, count = 0, []                                  # the running count of the sketch
    for t in ['{', r'\frac', '{', '3', '}', '{', '4', '}', '}']: n += (t == '{') - (t == '}'); count.append(n)
    assert count == [1, 1, 2, 2, 1, 2, 2, 1, 0]


@eq('r3-sum', 'The reward: accuracy plus format',
    tex=r'r(o) = r_{\text{acc}}(o) + r_{\text{format}}(o), \qquad r_{\text{format}}(o) = \begin{cases} 1 & \text{if } o \text{ has the shape } \texttt{<think>}\dots\texttt{</think> <answer>}\dots\texttt{</answer>} \\ 0 & \text{otherwise.} \end{cases}',
    kind='paper', source='The sum: DeepSeek-R1, later long version, Eq. 4. The strict format rule is ours', url=LONG,
    matters='It is the only number that reaches the weights; with equal weights, only an answer with both points stands out.', at='format-rewards', main=True)
def _():
    c = article(); fmt = lambda o: c['format_reward_parser'](o)[0]; r = lambda o: c['accuracy_reward_ours'](o, '18') + fmt(o)
    tidy = lambda x: rf'<think> 9 x 2 </think> <answer> \boxed{{{x}}} </answer>'
    got = [r(tidy(18)), r(r'it is \boxed{18}'), r(tidy(17)), r(r'it is \boxed{17}')]
    assert got == [2, 1, 1, 0]
    a = (np.array(got) - np.mean(got)) / np.std(got); close(np.std(got), .707)
    for v, w in zip(a, [1.414, 0, 0, -1.414]): close(v, w)
    empty = r'<think></think> <answer> \boxed{18} </answer>'; assert c['format_reward_regex'](empty) == 1 and fmt(empty) == 0


R = lambda d, a, b: d * (a - b * math.log(d))


@eq('r3-gao', 'The true quality while RL chases a learned reward',
    tex=r'R_{RL}(d) = d\,\big(\alpha - \beta \log d\big)', kind='paper', source='Gao et al. (2022), §1 (an empirical fit)', url=GAO,
    matters='It turns "too much RL on a proxy hurts" into a curve with a peak that can be computed.', at='the-peak-as-an-equation', main=True)
def _():
    close(R(math.e, 1, .5), 1.359); close(R(5, 1, .5), .976); close(R(math.exp(2), 1, .5), 0, 1e-9); close(math.exp(2), 7.389); close(math.log(5), 1.609)
    # it rises, turns once, and falls
    v = [R(d, 1, .5) for d in np.linspace(.05, 12, 2000)]; up = np.diff(v) > 0; assert up[0] and not up[-1] and (np.diff(up.astype(int)) != 0).sum() == 1


@eq('r3-gao-peak', 'Where the peak lies',
    tex=r"R_{RL}'(d) = \alpha - \beta \log d - \beta = 0 \quad\Rightarrow\quad d^\star = e^{\alpha/\beta - 1}, \qquad R_{RL}(d^\star) = \beta\, d^\star",
    kind='derived', source='Our derivation from the fit of Gao et al. (2022)', url=GAO,
    matters='After this point each step of RL makes the model worse while its reward still rises.', at='the-peak-as-an-equation')
def _():
    d, a, b = sp.symbols('d a b', positive=True); f = d * (a - b * sp.log(d)); top = sp.exp(a / b - 1)
    assert sp.simplify(sp.diff(f, d) - (a - b * sp.log(d) - b)) == 0
    assert sp.simplify(sp.expand_log(sp.diff(f, d).subs(d, top), force=True)) == 0 and sp.simplify(sp.expand_log(f.subs(d, top), force=True) - b * top) == 0
    grid = np.linspace(.5, 9, 850_001)                # and by search, without the derivation
    for beta, say in [(.5, 2.718), (.4, 4.482)]: close(grid[np.argmax(grid * (1 - beta * np.log(grid)))], say)


useful = lambda p, G: 1 - p ** G - (1 - p) ** G


@eq('r3-useful', 'The chance that a group teaches anything',
    tex=r'P(\text{useful}) = 1 - p^G - (1-p)^G', kind='derived', source='Our count: rewards of 0 or 1, answers sampled separately', url='',
    matters='A model that is almost never right wastes nearly every group, which is why RL needs a good base model.', at='how-often-does-a-group-teach-anything', main=True)
def _():
    for G in (2, 3, 7, 10):                           # list every group and keep those with both kinds of answer
        for p in (0, .01, .25, .5, .9, 1):
            got = sum(math.prod(p if v else 1 - p for v in g) for g in itertools.product([0, 1], repeat=G) if 0 < sum(g) < G)
            close(got, useful(p, G), 1e-12)
    close(useful(.5, 2), .5); close(useful(.25, 16), .990); close(useful(.01, 16), .149); close(useful(.01, 64), .474); close(useful(0, 64), 0)
    close(1 / useful(.01, 16), 7, .5); close(.99 ** 32, .725)
    # both rewards: a group is useless when all sums are equal
    for q in ([.5, .3, .2], [0, 1, 0]):
        got = sum(math.prod(q[v] for v in g) for g in itertools.product(range(3), repeat=5) if len(set(g)) > 1)
        close(got, 1 - sum(v ** 5 for v in q), 1e-12)
    g = np.array([0, 0, 1, 0, 2, 0, 0, 0.]); A = (g - g.mean()) / g.std(ddof=1)               # the real group of the article
    close(g.mean(), .375); close(A[4], 2.18, .006); close(A[2], .84, .006); close(A[0], -.5, .006)


@eq('r3-spray', 'The number spray on GSM8K', tex=[], kind='count', source='Our run, results/r1_part3_stdout.txt', url='',
    matters='A careless rule pays full reward to an answer that contains no maths at all.', at='hacking-a-weak-reward-on-purpose')
def _():
    out = (PART3.parent / 'results/r1_part3_stdout.txt').read_text()
    n, hit = map(int, re.search(r'number spray on all (\d+) GSM8K test questions: naive reward 1 on (\d+)', out).groups())
    close(100 * hit / n, 90.2, .05)
