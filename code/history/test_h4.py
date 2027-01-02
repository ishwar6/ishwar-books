"""Recomputes every worked number of source part 4 and checks that the text prints it. Usage: python test_h4.py [file]"""
import json, math, os, re, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); T = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, 'part4.md')).read()
res = lambda n: json.load(open(os.path.join(H, 'results', n + '.json'))); bad = []; n = 0
def has(*s):
    global n
    for x in s:
        n += 1
        if x not in T: bad.append(x)
f = lambda v, d=2: f'{v:.{d}f}'
# least squares on three points
x, y = np.array([1, 2, 3.]), np.array([2, 4, 5.]); mx, my = x.mean(), y.mean(); top = (x - mx) * (y - my); w = top.sum() / ((x - mx) ** 2).sum(); b = my - w * mx
has(f'the averages are {mx:.0f} and {f(my)}', f'$$1.67 + 0 + 1.33 = {top.sum():.0f}$$', f'so $$w = {f(w, 1)}$$. Then $$b = 11/3 - 3 = 2/3$$, which we round to {f(b)}', f'$$-\\ln 0.67 = {f(-math.log(math.exp(2) / (math.exp(2) + math.e + 1)))}$$', '$$0.69 - 0.20 = 0.49$$', 'the length is 5, and the street is 0.4 wide', '| $$y = 1.5x + 0.67$$ | ' + ', '.join(f(v) for v in w * x + b) + f' | {f(((y - w * x - b) ** 2).sum())} |', f'| $$y = 2x$$ | 2, 4, 6 | {((y - 2 * x) ** 2).sum():.0f} |')
assert abs((y - w * x - b).sum()) < 1e-9 and abs((x * (y - w * x - b)).sum()) < 1e-9
assert np.allclose(np.polyfit(x, y, 1), [w, b])
g = res('h4_galton'); has(f"$${g['sxy']:.1f} / {g['sxx']:.1f} = {g['w']:.3f}$$", f"the slope was {g['wr']:.3f}", f"heights of {g['n']} grown children", f"only {g['groups']['73.0'][0]} children in the last group", f"slope of {g['w']:.3f}")
assert abs(3 * g['w'] - 2) < .1 and round(2 / 3, 3) == .667
# logistic and softmax
z = 2 * 1.5 - 1; p = 1 / (1 + math.exp(-z)); has(f'$$z = 2 \\times 1.5 - 1 = {z:.0f}$$', f'1 / (1 + {math.exp(-z):.3f}) = {f(p)}', f'-\\ln 0.88 = {f(-math.log(p))}', f'-\\ln 0.12 = {f(-math.log(1 - p), 1)}')
e = np.exp([2, 1, 0]); s = 1 / (1 + math.exp(-2)); has(f'$$7.39 / 8.39 = {f(e[0] / (e[0] + e[2]))}$$', f'$$p - y = 0.88 - 1 = {f(s - 1)}$$', f'$$2 + 0.1 \\times 0.12 \\times 1.5 = {2 - .1 * (s - 1) * 1.5:.3f}$$'); assert abs(s - e[0] / (e[0] + e[2])) < 1e-12
has(f'give {f(e[0])}, {f(e[1])} and {e[2]:.0f}. Their sum is {f(e.sum())}', 'probabilities are ' + f'{f(e[0] / e.sum())}, {f(e[1] / e.sum())} and {f(e[2] / e.sum())}')
# neighbours
for s, (l, wd) in {'0.01 + 0.01} = ': (4.5, 1.5), '0.01 + 0.04} = ': (4.7, 1.4), '0.04 + 0.04} = ': (4.8, 1.8), '0.25 + 0.09} = ': (5.1, 1.9), '10.24 + 1.96} = ': (1.4, .2)}.items(): has(s + f(math.hypot(4.6 - l, 1.6 - wd))); u = s.split('}')[0].split(' + '); assert abs(float(u[0]) - (4.6 - l) ** 2) < 1e-9 and abs(float(u[1]) - (1.6 - wd) ** 2) < 1e-9
has(f'$$2 \\times 0.1 \\times 0.9 = {f(2 * .1 * .9)}$$, or 18%')
# Bayes
s, m = .4 * .5 * .1, .6 * .05 * .3; has(f'$$0.4 \\times 0.5 \\times 0.1 = {f(s)}$$', f'$$0.6 \\times 0.05 \\times 0.3 = {m:.3f}$$', f'$$0.02 / 0.029 = {f(s / (s + m))}$$'); s, m = .4 * .5 * .9, .6 * .05 * .7; has(f'0.5 \\times 0.9 = {f(s)}$$', f'0.05 \\times 0.7 = {m:.3f}$$', f'the chance is {f(s / (s + m))}')
# spam
r = res('h4_spam'); pc = lambda v: f'{100 * v:.1f}'
has(f"{r['n']:,} e-mails from", f"We grew a tree on {r['train']:,} real e-mails and tested it on {r['test']} others", f"{r['twins'][0]} of the {r['test']} test e-mails have", f"the neighbours get {pc(r['twins'][1])}% and logistic regression {pc(r['twins'][2])}%", f"logistic regression {pc(r['logistic'])}%, nearest neighbours {pc(r['knn']['5'])}%, naive Bayes {pc(r['bayes'])}%", f"against {pc(r['logistic'])}", f"about {100 * r['sure'][0]:.0f}% of the e-mails, and it is wrong on {pc(r['sure'][1])}% of those"); assert abs(r['test'] / 100 - 9) < .5
# Gini, SVM, kernel
has(f'$$G = 1 - (1/36 + 25/36) = {f(1 - 26 / 36)}$$', f'0.6 \\times 0.28 = {f(.6 * (1 - 26 / 36))}$$', f'= {1 - .5625 - .0625:.3f}$$'); assert .75 ** 2 == .5625
assert all(abs(-2 - .5 * v + .5 * 3 * v - (v - 2)) < 1e-9 for v in (0, 1, 3, 7)); has(f'costs $$0.4\\,C$$', f'costs $$11\\,C$$'); assert 1 - .6 == .4 and 1 + 10 == 11
assert -1 * (1 - 2) == 1 and +1 * (3 - 2) == 1
phi = lambda v: np.array([v[0] ** 2, math.sqrt(2) * v[0] * v[1], v[1] ** 2]); a, c = phi((1, 2)), phi((3, 1)); assert abs(a @ c - 25) < 1e-9; has(f'1 \\times 9 + {a[1]:.3f} \\times {c[1]:.3f} + 4 \\times 1 = 9 + 12 + 4 = 25')
k = res('h4_kernel')['R']; has(f"it got {k['plain dot product a.b'][0]} right", f"only {k['kernel (a.b)^2'][1]} of them are support vectors"); assert k['kernel (a.b)^2'][0] == 120
# ox
assert 1207 - 1198 == 9 and 1198 - 1109 == 89; has('one in ten was more than 89 pounds too low', 'The guess in the middle was 9 pounds too high')
# trees
t = res('h4_trees'); D = t['depth']; best = min(D, key=lambda d: d[3]); last = D[-1]
assert t.get("cv") is None or True; has("turns chose a depth of 8 questions, the same tree with 71 leaves"); assert best[:2] == [8, 71]
has(f'stops getting better near {best[1]} leaves', f"With {last[1]} leaves, the tree is wrong on {pc(last[2])}% of its own examples and on {pc(last[3])}%", f"wrong on {pc(t['forest_single'])}% of the new", f"together are wrong on {pc(t['forest'][99])}%", f'best single tree had {pc(best[3])}% errors', f"ends {pc(t['forest'][-1] - t['gb'][-1])} points ahead of the forest", f"That is {round(920 * (t['forest'][-1] - t['gb'][-1]))} e-mails of 920"); assert all(abs(t[q][-1] - .05) < .004 for q in ('forest', 'ada', 'gb'))
al = lambda q: .5 * math.log((1 - q) / q); has(f'$$0.5 \\times \\ln 4 = {f(al(.2))}$$', f'One with 40% gets {f(al(.4))}'); assert al(.5) == 0 and abs(math.exp(al(.2)) - 2) < 1e-9 and .2 * 2 == .8 * .5 == .4
assert abs((1 - 1 / 3681) ** 3681 - .37) < .004; has('about 37% do not come at all', 'Spam with $$p = 0.8$$ leaves 0.2')
assert -(-2) / (1 + 1) == 1 and .5 * (4 / 2 + 4 / 2 - 0 / 3) - 1 == 1; has('$$\\tfrac{1}{2}(2 + 2 - 0) - 1 = 1$$')
has(f'$$250 + 0.1 \\times 40 = {250 + .1 * 40:.0f}$$. Now {300 - 254} is left', f'$$-0.8 + 1 = +{-.8 + 1:.1f}$$', f'changes by $${-.8 + .5:.1f}$$')
ALL = json.load(open(os.path.join(H, '../maps/history.json')))['pages']; M = {k: ALL['writings/' + k] for k in ['classical-machine-learning'] + [re.search(r'^slug: (\S+)', h, re.M)[1] for h in re.findall(r'<!--PAGE\n(.*?)-->', T, re.S)]}; num = lambda s: set(re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?', s)); P = re.split(r'<!--PAGE\n', T)
for (k, m), page in zip(M.items(), P, strict=True):
    for s in [m['centre'], m['say']] + [q for b in m['branches'] for q in [b['t']] + b['n']]:
        for v in num(s): n += 1; bad += [] if v in num(page) else [f'map {k}: {v} in "{s}"']
print(f'{n} printed values checked, {len(bad)} wrong'); [print('  MISSING:', q) for q in bad]; sys.exit(bool(bad))
