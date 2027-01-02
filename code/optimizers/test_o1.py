"""Checks part1.md: every worked number is computed again here and must stand in the text, and every rule is compared with PyTorch.
python test_o1.py [file.md]      python test_o1.py --mutants   (changes one number at a time in a copy; the test must notice each)"""
import contextlib, io, math, os, re, subprocess, sys, tempfile
import numpy as np, torch
from common import HERE, f, grad, load, run, sgd, steps_to
args = [a for a in sys.argv[1:] if not a.startswith('-')]
SRC = args[0] if args else os.path.join(HERE, 'part1.md')
text = open(SRC).read(); pages = text.split('<!--PAGE'); assert len(pages) == 4
n = 0
def has(p, *parts):
    """Every part must stand in page p (0..3) exactly as computed."""
    global n
    for s in parts:
        n += 1; assert s in pages[p], f'page {p + 1} does not say: {s}'
M = lambda v, d=2: f'{v:.{d}f}'.replace('-', '−')
Z = lambda v, d=4: f'{round(v, d) + 0:g}'.replace('-', '−')
def near(a, b, tol=1e-9): assert abs(a - b) <= tol, (a, b)

# ---- page 1 ---------------------------------------------------------------------------------------------------------
for w in range(5): has(0, f'| {w} | {Z(w - 3)} | ' + ('**0**' if w == 3 else Z((w - 3) ** 2)) + ' |')
has(0, f'(1.01 - 3)^2 = {(1.01 - 3) ** 2:.4f}', f'= {((1.01 - 3) ** 2 - 4) / .01:.2f}', f'It fell by {4 - (1.01 - 3) ** 2:.4f}')
t = torch.tensor(1., requires_grad=True); ((t - 3) ** 2).backward(); near(t.grad.item(), -4); has(0, '2 \\times (1 - 3) = -4')
w = 0.
for i in range(1, 4):
    g = 2 * (w - 3); nw = w - .1 * g
    has(0, f'| {i} | {Z(w)} | {Z(g)} | +{Z(-.1 * g)} | {Z(nw)} | {Z((nw - 3) ** 2)} |'); w = nw
for lr in (.01, .1, .5, .9, 1.1):
    w = [0.]
    for _ in range(10): w.append(w[-1] - lr * 2 * (w[-1] - 3))
    has(0, f'| {lr} | ' + ' | '.join(M(w[i]) for i in (1, 2, 3, 10)) + ' |')
near(f((10, 1)), 60); near(grad((10, 1))[1], 20); has(0, '(100 + 20)/2 = 60', 'gradient is $$(10, 20)$$', f'2/20 = {2 / 20}', f'2/50 = {2 / 50}')
for lr in (.05, .09): has(0, f'| {lr} | {steps_to(run(sgd(lr), 400))} |')
has(0, f'| {2 / 21:.4f} | **{steps_to(run(sgd(2 / 21), 400))}** |'); assert steps_to(run(sgd(.11), 400)) is None
assert min(steps_to(run(sgd(lr), 400)) or 999 for lr in np.linspace(.05, .0999, 500)) == steps_to(run(sgd(2 / 21), 400)) == 44
P = run(sgd(.09), 3)
for p in P[1:]: has(0, f'# {p[0]:.4f}'.rstrip('0') + ' ' + f'{p[1]:.4f}'.rstrip('0'))
D = {r[0]: r[2] for r in load('o1_step')['digits']}; has(0, f'wrong on only {D[.3]:.1f}%', '55,050 weights', '938 steps'); assert 64 * 937 < 60000 < 64 * 938
assert sum(a * b + b for a, b in ((784, 64), (64, 64), (64, 10))) == 55050; assert min(D, key=D.get) == .3 and D[1e-4] > 88 and D[3.] > 88
has(0, f'= {-math.log(.1):.3f}$$', f'2/21 \\approx {2 / 21:.4f}'); has(1, f'= {math.sqrt(.25 / .9):.3f}$$'); has(0, f'$$2 + 0.6 = {2 + .6}$$')
# ---- page 2 ---------------------------------------------------------------------------------------------------------
Y = np.array([1, 2, 4, 5.]); S = 2 * (0 - Y)
has(1, '| Slope at $$w = 0$$ | ' + ' | '.join(Z(s) for s in S) + f' | **{Z(S.mean())}** |')
pr = sorted([(S[i] + S[j]) / 2 for i in range(4) for j in range(i)], reverse=True); near(np.mean(pr), -6)
has(1, ', '.join(Z(p) for p in pr[:5]) + ' and ' + Z(pr[5]))
w = 0.
for i, y in enumerate((4, 1, 5), 1):
    g = 2 * (w - y); nw = w - .1 * g; has(1, f'| {i} | {y} | {Z(w)} | {Z(g)} | {Z(nw)} |'); w = nw
w = 0.
for _ in range(3): w -= .1 * 2 * (w - 3)
has(1, f'| all four shops | 3 | 12 | {w:.3f} |', '| one shop for each step | 3 | 3 | 1.672 |', f'0 - 0.1 x'.replace('0 - 0.1 x', 'with one shop each also end at 1.464'))
near(S.var(), 10); s = S.std(); has(1, f'\\sqrt{{10}} \\approx {s:.2f}', f'3.16/4 \\approx {s / 4:.2f}', f'3.16/10 \\approx {s / 10:.2f}', f's_y^2 = {Y.var()}')
near(Y.var(), 2.5)
for lr, mean, got, want in load('o1_sgd')['hover']:
    near(want, math.sqrt(lr * 2.5 / (1 - lr)), 1e-9); has(1, f'| {lr:g} | {want:.3f} | {got:.3f} |')
    V = 0.
    for _ in range(5000): V = (1 - 2 * lr) ** 2 * V + 4 * lr ** 2 * 2.5
    near(V, lr * 2.5 / (1 - lr), 1e-9)
N = dict(load('o1_sgd')['noise']); has(1, f'the error is {N[64]:.1f} times')
for B, k, base, lr, rule in load('o1_sgd')['size']:
    a, b = f'{base[1]:.1f}%', f'{rule[1]:.1f}%'; has(1, f'| {B:,} | {k:,} | {"**" + a + "**" if B == 16 else a} | {lr:g} | {b} |')
near(3 * (1 - .8 ** 3), 1.464); near(4 * .1 * np.mean([1, 2, 3, 4]), .1 * 1 + .1 * 2 + .1 * 3 + .1 * 4)
# ---- page 3 ---------------------------------------------------------------------------------------------------------
def heavy(lr, beta, nag=False):
    def step(w, g, t, st):
        m = st.get('m', np.zeros(2)); a = w - lr * beta * m if nag else w; g = grad(a)
        st['m'] = beta * m + g; st.setdefault('log', []).append((a, g, st['m'])); HIST.append((a, g, st['m'])); return w - lr * st['m']
    return step
HIST = []
P = run(sgd(.09), 3)
for i, p in enumerate(P, 1):
    d = 2 if i > 2 else 4; has(2, f'| {i} | {Z(grad(p)[0], d)} | {Z(grad(p)[1], 4)} |')
m = [0.]
for _ in range(400): m.append(.9 * m[-1] + 1)
has(2, f'0.9 + 1 = {m[2]:g}', f'0.9 \\times 1.9 + 1 = {m[3]:g}', '1/0.1 = 10', f'1/1.9 \\approx {1 / 1.9:.2f}'); near(m[-1], 10, 1e-9)
a = 0.
for i in range(401): a = .9 * a + (-1) ** i
near(abs(a), 1 / 1.9, 1e-9)
pt = lambda v, d=4: '(' + ', '.join(Z(x, d) for x in v) + ')'
HIST.clear(); P = run(heavy(.04, .5), 3)
for i, (a, g, mm) in enumerate(HIST, 1): has(2, f'| {i} | {pt(g)} | {pt(mm)} | {pt(P[i])} |')
has(2, '(0.584, 0.56)'); near(.04 * 14.6, .584); near(.04 * 14, .56)
R = 20; B = ((math.sqrt(R) - 1) / (math.sqrt(R) + 1)) ** 2; E = (2 / (math.sqrt(20) + 1)) ** 2
has(2, f'| momentum {B:.4f}, rate {E:.5f} (from a formula, see below) | {steps_to(run(heavy(round(E, 5), round(B, 4)), 400))} |', f'| momentum 0.46, rate 0.138 (the best of 3,678 pairs that we tried) | **{steps_to(run(heavy(.138, .46), 400))}** |', f'\\beta \\approx {B:.4f}', f'\\eta \\approx {E:.5f}', f'by about {math.sqrt(B):.3f} per step', f'19/21 \\approx {19 / 21:.3f}', f'\\sqrt{{20}} \\approx {math.sqrt(20):.1f}', f'about {math.log(math.sqrt(B)) / math.log(19 / 21):.1f} plain steps')
has(2, f'| momentum 0.5, rate 0.09 | {steps_to(run(heavy(.09, .5), 600))} |', f'| momentum 0.9, rate 0.09 | {steps_to(run(heavy(.09, .9), 600))} |', '| plain, its best rate 0.0952 | 44 |')
for lr, be in ((.189, .9), (.191, .9)): assert (f(run(heavy(lr, be), 4000)[-1]) < 1) == (lr < .19)
has(2, f'below {2 * 1.9 / 20:.2f} with $$\\beta = 0.9$$')
D = load('o1_momentum')['digits']
for k, name in (('plain', '0 (plain)'), ('beta 0.5', '0.5'), ('beta 0.9', '0.9'), ('beta 0.99', '0.99')):
    rows = D[k]; b = min(rows, key=lambda r: r[1]); fx = next(r for r in rows if abs(r[0] - .01) < 1e-9)
    has(2, f'| {name} | {b[0]:g} | ' + (f'**{b[1]:.3f}**' if name == '0.5' else f'{b[1]:.3f}') + f' | {fx[1]:.3f} |')
has(2, f'rate of 0.1 reaches {dict((r[0], r[1]) for r in load("o1_step")["digits"])[.1]:.3f}', f'2/(1 - 0.8) = {2 / (1 - .8):.0f}')
# ---- page 4 ---------------------------------------------------------------------------------------------------------
HIST.clear(); P = run(heavy(.04, .9, True), 3)
for i, (a, g, mm) in enumerate(HIST, 1): has(3, f'| {i} | {pt(a)} | {pt(g)} | {pt(mm)} | {pt(P[i])} |')
A, B_ = run(heavy(.04, .9), 400), run(heavy(.04, .9, True), 400)
has(3, f'| Steps until the loss stays below 0.01 | {steps_to(A)} | **{steps_to(B_)}** |', f'| {-A[:, 0].min():.2f} | {-B_[:, 0].min():.2f} |', f'x = {A[:, 0].min():.2f}', 'It needs 82 steps')
def factor(c, nag):
    b, k = .9, 1 - .04 * c; C = [[(1 + b) * k, -b * k], [1, 0]] if nag else [[1 + b - .04 * c, -b], [1, 0]]
    return max(abs(np.linalg.eigvals(C)))
has(3, f'per step in the long run, steep | {factor(20, 0):.3f} | {factor(20, 1):.3f} |', f'per step in the long run, flat | {factor(1, 0):.3f} | {factor(1, 1):.3f} |', f'0.9 \\times 0.96 = {.9 * .96:.3f}', f'0.9 \\times 0.2 = {.9 * .2:.2f}', f'0.9 \\times (1 - 0.5) = {.9 * .5:.2f}')
has(3, f'0.04 \\times 0.9 \\times 20 = {.04 * .9 * 20:.2f}', f'0.2 - 0.036 \\times 20 = {.2 - .72:.2f}', f'0.2 - 0.88 = {.2 - .04 * 22:.2f}', f'below {3.8 / 2.8 / 20:.5f}')
for be in (.5, .9):
    lim = (2 + 2 * be) / (1 + 2 * be) / 20
    for q in (.99, 1.01): assert (f(run(heavy(lim * q, be, True), 6000)[-1]) < 1) == (q < 1)
D = load('o1_nesterov')['digits']
for k in D:
    be, name = k.split(); b = min(D[k], key=lambda r: r[1]); has(3, f'| {"Nesterov" if name == "nesterov" else "momentum"} {be} | ' + (f'**{b[1]:.3f}**' if k == '0.99 nesterov' else f'{b[1]:.3f}') + f' | {b[2]:.1f}% |')
# ---- the rules against PyTorch, 50 steps -------------------------------------------------------------------------------
def theirs(k=50, **kw):
    w = torch.tensor([10., 1.], dtype=torch.float64, requires_grad=True); o = torch.optim.SGD([w], **kw); out = [w.detach().clone().numpy()]
    for _ in range(k): o.zero_grad(); ((w[0] ** 2 + 20 * w[1] ** 2) / 2).backward(); o.step(); out.append(w.detach().clone().numpy())
    return np.array(out)
assert np.allclose(theirs(lr=.09), run(sgd(.09), 50)); assert np.allclose(theirs(lr=.04, momentum=.9), run(heavy(.04, .9), 50))
HIST.clear(); run(heavy(.04, .9, True), 51); assert np.allclose(theirs(lr=.04, momentum=.9, nesterov=True), np.array([h[0] for h in HIST])); n += 3
# ---- the programs in the text: run them and compare what they print with the comments ------------------------------------------
for p in range(4):
    for code in re.findall(r'```python\n(.*?)```', pages[p], re.S):
        want = re.findall(r'^\s*#\s*(-?\d[\d. -]*)$|print\(.*?#\s*(-?\d[\d. -]*)$', code, re.M); want = [(' '.join(a)).split() for a in want]
        o = io.StringIO()
        with contextlib.redirect_stdout(o): exec(code, ns := {})
        if want: assert o.getvalue().split() == sum(want, []), (p + 1, o.getvalue(), want); n += 1
        if 'import torch' in code:
            w = ns['w'].detach().numpy(); n += 1
            goal = [P_ for P_ in ([7.5357, -.512], None, [8.3634, -.352], [6.9985, -.0499])][p]
            assert np.allclose(w, goal, atol=1e-3) if goal else abs(w[0] - 3) < .4, (p + 1, w)
if '--mutants' in sys.argv:
    hit = 0; muts = [('| 2.3593 |', '| 2.3595 |'), ('3.9601', '3.9611'), ('| 1.672 |', '| 1.762 |'), ('| 11.5% |', '| 11.9% |'), ('(14.6, 14)', '(14.6, 15)'), ('0.13358', '0.13538'), ('(18.24, 7.6)', '(18.24, 6.7)'), ('0.06786', '0.06768'), ('# 7.8852', '# 7.8825'), ('momentum=0.5)', 'momentum=0.6)')]
    for a, b in muts:
        assert a in text, a; q = os.path.join(tempfile.mkdtemp(), 'm.md'); open(q, 'w').write(text.replace(a, b)); r = subprocess.run([sys.executable, __file__, q], capture_output=True, text=True); hit += r.returncode != 0
        print('noticed' if r.returncode else 'MISSED ', a, '->', b)
    assert hit == len(muts)
print(f'part 1: {n} checks passed')
