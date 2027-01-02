"""Checks part2.md: every worked number is computed again here and must stand in the text, and every rule is compared with PyTorch.
python test_o2.py [file.md]      python test_o2.py --mutants   (changes one number at a time in a copy; the test must notice each)"""
import contextlib, io, math, os, re, subprocess, sys, tempfile
import numpy as np, torch
from common import HERE, START, f, grad, load, run, sgd, steps_to
from o2_common import adagrad, rmsprop, adadelta, adam, adamax, nadam, radam, adabelief, adan, rectify, same_as_torch, torch_version
args = [a for a in sys.argv[1:] if not a.startswith('-')]
SRC = args[0] if args else os.path.join(HERE, 'part2.md')
text = open(SRC).read(); pages = text.split('<!--PAGE'); assert len(pages) == 5; n = 0
def has(p, *parts):
    global n
    for s in parts: n += 1; assert s in pages[p], f'page {p + 5} does not say: {s}'
M = lambda v, d=2: f'{v:.{d}f}'.replace('-', '−')
Z = lambda v, d=4: f'{round(float(v), d) + 0:g}'.replace('-', '−')
pair = lambda v, d=3: '(' + ', '.join(Z(x, d) for x in v) + ')'
row = lambda *c: '| ' + ' | '.join(c) + ' |'
def near(a, b, tol=1e-9): assert abs(a - b) <= tol, (a, b)
def col(p, rows): has(p, row(*rows))
# ---- AdaGrad ----------------------------------------------------------------------------------------------------------
c, r = [0.], [0.]
for t in range(1, 101): c.append(c[-1] - .05 * 2 * (c[-1] - 1)); r.append(r[-1] - .05 * 2 * (r[-1] - 1) * (t % 10 == 0))
for t in (10, 50, 100): col(0, [str(t), M(c[t]), M(r[t])])
c, r, s = np.zeros(2), [], {}
for t in range(1, 101): on = np.array([1., float(t % 10 == 0)]); c = adagrad(.5)(c, 2 * (c - 1) * on, t, s); r.append(c.copy())
for t in (10, 50, 100): col(0, [str(t), M(r[t - 1][0]), M(r[t - 1][1])])
q, G = np.array(START), np.full(2, 1000.)
for _ in range(3): g = grad(q); G = G + g * g; q = q - g / np.sqrt(G)
has(0, f'at {q[0]:.3f}, and without')
q, G = np.array(START), np.zeros(2)
for t in (1, 2, 3):
    g = grad(q); G = G + g * g; d = g / np.sqrt(G); q = q - d
    col(0, [str(t), pair(g), pair(G, 1), '(' + ', '.join(f'{x:.2f}'.rstrip('0').rstrip('.') for x in np.sqrt(G)) + ')', pair(d), pair(q)])
has(0, f'takes {steps_to(run(adagrad(1), 400))} steps', f'rate of 2 it takes {steps_to(run(adagrad(2), 400))}', '0.1 \\times 4/5 = 0.08')
es = np.geomspace(.001, 10, 200001); near(es[np.argmin(1 / (2 * es) + 50 * es)], .1, 1e-4)      # D = 1, sum of squares 100
A = load('o2_adagrad'); F = A['film']
for k, name in (('plain', 'plain SGD'), ('momentum 0.9', 'momentum 0.9'), ('AdaGrad', 'AdaGrad')):
    b = min(F[k], key=lambda x: x[2]); s = F[k + ' size']; B = '**' if k == 'AdaGrad' else ''
    col(0, [name, f'{b[0]:g}', f'{B}{b[1]:.1f}%{B}', f'{s[0]:.3f}', f'{B}{s[1]:.3f}{B}'])
has(0, f'{A["rareshare"]:.0%} of them', f'"Bad" is in {A["freq"][0]:,} reviews', f'"Unwatchable" is in {A["freq"][3]}'); assert 6.3 < F['AdaGrad size'][1] / F['plain size'][1] < 7.4
# ---- RMSProp, AdaDelta --------------------------------------------------------------------------------------------------
def sizes(rule):
    w, s, o = np.zeros(1), {}, []
    for t in range(1, 401): g = np.array([10. if t <= 100 else .1]); w2 = rule(w, g, t, s); o.append(float(w[0] - w2[0])); w = w2
    return o
a, b = sizes(adagrad(1)), sizes(rmsprop(1, .9))
for t in (1, 100, 101, 150, 200, 400): col(1, [str(t), '10' if t <= 100 else '0.1', M(a[t - 1], 3), M(round(b[t - 1], 3), 3)])
has(1, f'counts {.9 ** 10:.2f} times', f'counts {.9 ** 50:.3f} times', f'= {.9 * 4 + .1 * 9:g}', f'\\sqrt{{10}} \\approx {math.sqrt(10):.2f}')
def drift(rule, k):
    w, s = np.zeros(1), {}
    for t in range(1, k + 1): w = rule(w, np.array([-.9 if t % 10 == 0 else .1]), t, s)
    return float(w[0])
for name, rule in (('only the sign', lambda w, g, t, s: w - .01 * np.sign(g)), ('RMSProp, $$\\beta = 0.9$$', rmsprop(.01, .9)), ('RMSProp, $$\\beta = 0.99$$', rmsprop(.01, .99))): col(1, [name, M(drift(rule, 10)), M(drift(rule, 1000))])
near(drift(sgd(.01), 1000), 0)
q, v = np.array(START), np.zeros(2)
for t in (1, 2, 3): g = grad(q); v = .9 * v + .1 * g * g; d = .5 * g / np.sqrt(v); q = q - d; col(1, [str(t), pair(g), pair(v, 2), pair(d), pair(q)])
P = run(rmsprop(.5, .9), 60); has(1, f'the loss is {f(P[20]):.1f}', f'after 40 steps it is {f(P[40]):.2f}', f'after 60 steps it is {f(P[60]):.2f}')
P = run(adadelta(), 3000); d = -np.diff(P[:, 0]); has(1, f'\\approx {d[0]:.5f}', f'The next are {d[1]:.5f} and {d[2]:.5f}', f'needs {steps_to(P):,} steps')
D = load('o2_rmsprop')['digits']; n += 1; assert len(D) == 4
out = open(os.path.join(HERE, 'results/o2_rmsprop_stdout.txt')).read()
for name, lr in (('plain', '0.3'), ('AdaGrad', '0.03'), ('RMSProp', '0.003'), ('AdaDelta', '1.0')):
    v = re.search(rf'^{name}\s+rate {lr}\s+loss, 3 passes ([\d.]+);.*100 steps ([\d.]+), 300 steps ([\d.]+), 3 passes ([\d.]+)', out, re.M).groups()
    v = [x if (name, i) not in (('AdaDelta', 0), ('RMSProp', 3)) else f'**{x}**' for i, x in enumerate(v)]; col(1, [f'{name}, {lr}', *v])
# ---- Adam -----------------------------------------------------------------------------------------------------------------
q, m, v, rows = np.array(START), np.zeros(2), np.zeros(2), []
for t in (1, 2, 3):
    g = grad(q); m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; mh, vh = m / (1 - .9 ** t), v / (1 - .999 ** t); d = .5 * mh / (np.sqrt(vh) + 1e-8); q = q - d
    for i in (0, 1): col(2, [str(t), Z(g[i], 3), Z(m[i]), Z(v[i], 5), Z(mh[i], 3), Z(vh[i], 2), f'{d[i]:.3f}' if t > 1 else Z(d[i]), Z(q[i], 3)])
bias = lambda t: (1 - .9 ** t) / math.sqrt(1 - .999 ** t)
col(2, ['Step length / $$\\eta$$, not corrected'] + [f'{bias(t):.2f}' for t in (1, 2, 3, 10, 100, 1000)]); has(2, f'up to {max(map(bias, range(1, 99))):.1f} times', '1 - 0.999^2 = 0.001999', f'needs {steps_to(run(adam(.5), 400))} steps', '56 GB')
has(2, f'is at {run(adam(.5, correct=False), 3)[3][0]:.3f} and not at 8.503'); near(1 - .999 ** 2, .001999); near(7e9 * 2 * 4 / 1e9, 56); near(.9 * 2 + .1 * 10, 2.8)
def heavy(w, g, t, s): s['m'] = .9 * s.get('m', 0) + g; return w - .09 * s['m']
has(2, f'rolls {-run(heavy, 50)[:, 0].min():.1f} past the floor')
S = load('o2_adam')['snr']; col(2, ['Progress per step / $$\\eta$$, measured on average'] + [f'{x[1]:.3f}' for x in S])
rng = np.random.default_rng(1); m = v = np.zeros(20000); z = []
for t in range(1, 6001):
    g = 1 + 10 * rng.standard_normal(20000); m = .9 * m + .1 * g; v = .999 * v + .001 * g * g
    if t > 5000: z.append(np.abs(m / np.sqrt(v)).mean())
n += 1; assert .19 < np.mean(z) < .21                                   # a single step at noise 10 is about 0.2 rates long
m = v = top = 0
for t in range(1, 1101): g = 1 if t <= 1000 else 10; m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; top = max(top, m / (1 - .9 ** t) / math.sqrt(v / (1 - .999 ** t)))
has(2, f'about $$4.5\\,\\eta$$'); assert 4.45 < top < 4.55
L = load('o2_adam'); c = L['scale']
for k, a, b in (('Adam, rate 0.001', 'Adam, rate 0.001', 'Adam, slopes x 1,000'), ('plain SGD, rate 0.1', 'plain, rate 0.1', 'plain, slopes x 1,000')): col(2, [k, f'{c[a]:.1f}%', f'{c[b]:.1f}%'])
for k, name in (('plain', 'plain SGD'), ('momentum 0.9',) * 2, ('RMSProp',) * 2, ('Adam',) * 2): x = L['lm'][k]; B = '**' if k == 'Adam' else ''; col(2, [name, f'{x["best"]:g}', f'{B}{np.mean(x["seeds"]):.3f}{B}'])
# ---- AdamW ----------------------------------------------------------------------------------------------------------------
W = load('o2_adamw')
for k, name in (('no decay', 'no decay'), ('Adam with L2', 'Adam with L2'), ('AdamW', 'AdamW')): col(3, [name, f'{W["two"][k][-1][1]:.2f}', f'{W["two"][k][-1][2]:.2f}'])
w, s = np.ones(2), {}
for t in (1, 2, 3):
    p = .001 * w[0]; w2 = adam(.01, wd=.1)(w, np.array([10., .1]), t, s); col(3, [str(t), pair(w, 6), f'{p:.6f}', '0.01', '(' + ', '.join(f'{x:.6f}' for x in w2) + ')']); w = w2
has(3, f'{.9999 ** 3000:.3f}$$ is left', f'after {math.log(.5) / math.log(1 - 1e-4):,.0f} steps', f'takes {math.log(.5) / math.log(1 - 1e-5):,.0f} steps', f'0.01 \\times 0.1 = {.01 * .1:g}')
w, s = np.zeros(1), {}
for t in range(1, 20001): w = adam(.01, wd=.1)(w, np.array([-3.]), t, s)
near(float(w[0]), 10, 1e-3)                                        # a steady push comes to rest at 1 / decay
# ---- repairs ---------------------------------------------------------------------------------------------------------------
R = load('o2_repairs'); rd = R['ams']['round']; has(4, f'{M(rd[0], 3).replace("−", "-")} + {rd[1]:.3f} + {rd[2]:.3f} \\approx +{sum(rd):.3f}')
for k, name in (('Adam', '$$x$$ with Adam'), ('AMSGrad', '$$x$$ with AMSGrad')): col(4, [name] + [('**' if i == 3000 else '') + M(R['ams'][k][i], 3) + ('**' if i == 3000 else '') for i in (3, 30, 300, 3000)])
u = v = 0; us, vs = [], []
for t, g in enumerate((1, 1, 10, 1, 1), 1): u = max(.999 * u, g); v = .999 * v + .001 * g * g; us.append(Z(u, 2)); vs.append(Z(math.sqrt(v / (1 - .999 ** t)), 2))
has(4, '$$u$$ is ' + ', '.join(us), 'is ' + ', '.join(vs), f'0.9 \\times 0.8 - 0.1 = {.72 - .1:.2f}')
col(4, ['$$r_t$$ for $$\\beta_2 = 0.999$$', 'no $$v$$'] + [f'{rectify(t)[1]:.3f}' for t in (6, 10, 100, 1000, 10000)]); assert rectify(5)[1] is None and rectify(6)[1]
col(4, ['from'] + [f'{x[1]:.2f}' for x in R['spread']]); col(4, ['to'] + [f'{x[2]:.2f}' for x in R['spread']])
col(4, ['Adam, progress per step / $$\\eta$$'] + [f'{x[1]:.2f}' for x in R['belief']]); col(4, ['AdaBelief, progress per step / $$\\eta$$'] + [f'{x[2]:.2f}' for x in R['belief']])
near(2 / .001 - 1, 1999, 1e-6)
for name, rows in R['digits'].items(): b = min(rows, key=lambda r: r[1]); col(4, [name, f'{b[0]:g}', f'{b[1]:.3f}', f'{round(b[2], 4):.2f}%'])
has(4, f'0.0003 it gets {R["digits"]["Adam"][0][2]:.1f}% wrong, and with 0.03 it gets {R["digits"]["Adam"][-1][2]:.1f}%')
x, s = np.zeros(1), {}
for t in range(1, 301): x = np.clip(adam(.01, 0., 1 / 17, correct=False)(x, np.array([2. if t % 3 == 1 else -1.]), t, s), -1, 1)
has(4, f'After 300 steps it is at {x[0]:.2f}'); near(.1 / math.sqrt(.02), .7071, 1e-4); has(0, f'rate of 5 only {steps_to(run(adagrad(5), 400))}')
# ---- the rules against PyTorch -----------------------------------------------------------------------------------------------
O = torch.optim
for a, b in ((adagrad(.01), lambda p: O.Adagrad(p, .01)), (rmsprop(.01, .9), lambda p: O.RMSprop(p, .01, .9)), (adadelta(), lambda p: O.Adadelta(p, 1.0, .9)), (adam(.01), lambda p: O.Adam(p, .01)), (adam(.01, wd=.1), lambda p: O.AdamW(p, .01, weight_decay=.1)), (adam(.01, l2=.1), lambda p: O.Adam(p, .01, weight_decay=.1)),
             (adam(.01, amsgrad=True), lambda p: O.Adam(p, .01, amsgrad=True)), (adamax(.01), lambda p: O.Adamax(p, .01)), (nadam(.01), lambda p: O.NAdam(p, .01)), (radam(.01), lambda p: O.RAdam(p, .01))): n += 1; assert same_as_torch(a, b) < 1e-8
# ---- the programs in the text -------------------------------------------------------------------------------------------------
for p in range(5):
    for code in re.findall(r'```python\n(.*?)```', pages[p], re.S):
        want = re.findall(r'print\(.*?#\s*(-?\d[\d. -]*)$', code, re.M) + re.findall(r'^# (ada\w* [\d.]+|amsgrad [\d.]+)$', code, re.M); o = io.StringIO()
        with contextlib.redirect_stdout(o): exec(code, ns := {})
        if want: assert o.getvalue().split() == ' '.join(want).split(), (p + 5, o.getvalue(), want); n += 1
        if 'import torch' in code and 'w' in ns and p < 3: n += 1; assert abs(float(ns['w'][0]) - (7.805, 6.544, 8.503)[p]) < 6e-4, (p, ns['w'])
if '--mutants' in sys.argv:
    hit = 0; muts = [('| (250.4, 400) |', '| (254.0, 400) |'), ('| **11.7%** |', '| **11.3%** |'), ('| 0.138 |', '| 0.183 |'), ('(1.049, −0.826)', '(1.049, −0.862)'), ('1,795', '1,759'), ('| 14.737 |', '| 14.773 |'), ('6.53', '6.35'), ('| 0.97 | 0.07 |', '| 0.97 | 0.09 |'), ('0.967033', '0.967330'), ('+0.687', '+0.678'), ('| 10.79 |', '| 10.97 |'), ('alpha=0.9)', 'alpha=0.8)'), ('# adabelief 8.253', '# adabelief 8.235')]
    for a, b in muts:
        assert a in text, a; q = os.path.join(tempfile.mkdtemp(), 'm.md'); open(q, 'w').write(text.replace(a, b)); r = subprocess.run([sys.executable, __file__, q], capture_output=True, text=True); hit += r.returncode != 0
        print('noticed' if r.returncode else 'MISSED ', a, '->', b)
    assert hit == len(muts)
print(f'part 2: {n} checks passed')
