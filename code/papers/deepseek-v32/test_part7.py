"""Tests for Part 7: every equation and every worked number, computed from scratch and then looked up in the page.
Usage: python test_part7.py [another copy of part7.md]"""
import json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'part7.md')).read()
MAPS = open(os.path.join(HERE, 'maps_7.json')).read()
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part7_{n}.json')))
out = lambda n: open(os.path.join(HERE, 'results', f'v32_part7_{n}_stdout.txt')).read()
checks = 0


def near(a, b, tol=1e-9):
    global checks; checks += 1
    assert abs(a - b) <= tol, (a, b)


def says(pattern, *values):
    global checks; checks += 1
    s = pattern.format(*values)
    assert s in PAGE, f'not on the page: {s}'


# --- page 1: Equations 8 and 9
says('(0.1 + 1e20) - 1e20     # {}', (0.1 + 1e20) - 1e20); says('0.1 + (1e20 - 1e20)     # {}', 0.1 + (1e20 - 1e20))
says('$$\\log 2 = {:.2f}$$', math.log(2))
drift = lambda o, n: sum(math.log(a / b) for a, b in zip(o, n)) / len(o)
mask = lambda A, o, n, d: 0 if A < 0 and drift(o, n) > d else 1
clip = lambda r: max(.8, min(r, 1.2))
value = lambda A, o, n: sum(min(b / a * A, clip(b / a) * A) for a, b in zip(o, n)) / len(o)
G = [(.5, [.25, .4], [.2, .25]), (-.25, [.125, .8], [.12, .8]), (-.25, [.5, .2], [.1, .4])]
near(sum(g[0] for g in G), 0); says('$$0.75/3 = {:.2f}$$', .75 / 3); near(.75 - .25, G[0][0]); assert sum(g[1][0] for g in G) <= 1 and sum(g[2][0] for g in G) <= 1
for (A, o, n), row in zip(G, ('| {:.1f}, {:.3f} |', '| {:.2f}, {:.0f} |', '| {:.1f}, {:.0f} |')): says(row, *(b / a for a, b in zip(o, n)))
D = [drift(o, n) for _, o, n in G]; V = [value(*g) for g in G]; M = [mask(*g, .1) for g in G]
says('({:.3f} + {:.3f})/2 = {:.3f}$$', math.log(1.25), math.log(1.6), D[0]); says('({:.3f} + 0)/2 = {:.3f}$$', math.log(.25 / .24), D[1])
says('({:.3f} - {:.3f})/2 = {:.3f}$$', math.log(5), -math.log(.5), D[2]); assert M == [1, 1, 0] and [mask(*g, .5) for g in G] == [1, 1, 1]
says('average is $${:.4f}$$. The mask', V[2]); says('A gives {:.4f} and B gives $${:.4f}$$', *V[:2])
says('(-0.25) = {:.2f}$$. Clipped to 0.8: $${:.2f}$$', .2 * -.25, .8 * -.25); says('(-0.25) = {:.2f}$$. Clipped to 1.2: $${:.2f}$$', 2 * -.25, 1.2 * -.25)
code = PAGE.split('```python\n')[2].split('```')[0]; assert 'def drift' in code; exec(code.replace('print(', 'seen.append('), {'seen': (seen := [])}); near(round(seen[0], 3), .458); assert seen[1] == 0
says('\\log(0.2 \\times 10)/2 = {:.2f}$$', -(math.log(.2) + math.log(10)) / 2); says('$$2 \\times 0.25 = {:.1f}$$', 2 * .25)
says('/3 = {:.4f}$$', sum(V) / 3); says('the group gives $${:+.4f}$$', sum(m * v for m, v in zip(M, V)) / 3)
near(load('mask')['total'][0], sum(V) / 3, 1e-6)
says('The drift of C is {:.3f}', D[2]); says('| a | 0.5 | 0.1 | {:.1f} | {:.0f} |', .1 / .5, .5 / .1); says('| drawer | 0.2 | 0.4 | {:.0f} | {:.1f} |', .4 / .2, .2 / .4); assert mask(-.25, [math.exp(-.3)], [1], .1) == 1


def push(r, A, h=1e-6):                                     # slope for log(new)
    f = lambda r: min(r * A, clip(r) * A)
    return (f(r * math.exp(h)) - f(r * math.exp(-h))) / (2 * h)


for r in (.1, .5, .79, .81, 1.0, 1.19, 1.21, 2, 5, 10):
    near(push(r, 1), r if r < 1.2 else 0, 1e-6); near(push(r, -1), -r if r > .8 else 0, 1e-6)
d = load('drift'); a, b = d['no mask'][-1], d['mask'][-1]
says('mask off | {:.3f}', a[2]); says('mask on | {:.3f}', b[2]); near(a[1], -.049, 5e-4); says('{} of the 34 bad answers had a drift above 0.05', a[4]); says('to {:.3f}, and the good ones do not: they end at {:.3f}', a[2], a[1])
says('took {} update steps', a[0]); assert f'{151} times an answer' in out('drift'); says('{} of {} bad answers', 151, 34 * a[0] // 8); assert '64 answers, 14 right. Negative advantage: 34. Positive: 14.' in out('drift'); says('other {} came', 64 - 14 - 34)

# --- page 2: the toy router
OUT, S = [1, 3, -2, .5], [2.0, 1.3, 1.2999, .5]
def moe(s, keep=None):
    top = keep or sorted(range(4), key=lambda i: -s[i])[:2]
    e = [math.exp(s[i]) for i in top]; return top, [v / sum(e) for v in e], sum(v / sum(e) * OUT[i] for v, i in zip(e, top))
t0, w, y = moe(S); t1, w1, y1 = moe([2.0, 1.3, 1.2999 + .0002, .5])
assert t0 == [0, 1] and t1 == [0, 2]
says('= {:.3f}, \\qquad w_2 = 1 - w_1 = {:.3f}', *w); says('0.332 \\times 3 = {:.2f}$$', y); says('(-2) = {:.2f}$$', y1); says('moved the output by {:.2f}', y - y1); near(moe([2.0, 1.3, 1.3001, .5], t0)[2], y)
r = load('routing')
says('trainer is {:.5f}. With kept routes it is {:.5f}', *r['kl']); says('they are {:.2%} of all', r['far'][0]); says('kept routes they are {:.2%}', r['far'][1])
says('{:.1%} of these sets changed', sum(r['flip']) / 24); some = re.search(r'24 layers: (\S+)', out('routing'))[1]; says('and {} of the tokens had', some); assert some in MAPS; says('wrote {:,} tokens', r['n'])
assert 1 - r['kl'][1] / r['kl'][0] > .44 and r['far'][0] / r['far'][1] > 7
# --- page 2: top-p
P = [.5, .3, .12, .08]; near(sum(P), 1)
def keep(p, top):
    s, c = [], 0
    for i in sorted(range(len(p)), key=lambda i: -p[i]):
        if c >= top - 1e-12: break
        s.append(i); c += p[i]
    return s
k = keep(P, .8); z = sum(P[i] for i in k); q = [P[i] / z for i in k]
assert k == [0, 1] and keep(P, .9) == [0, 1, 2]
says('$$0.50 + 0.30 = {:.2f}$$', z); says('$$0.50/0.80 = {:.3f}$$', q[0]); says('"cup" with $${:.3f}$$', q[1])
says('\\frac{{0.50}}{{0.625}} = {:.1f}', P[0] / q[0]); near(P[0] / z / q[0], 1)
N = [.4, .4, .12, .08]; near(sum(N), 1); zn = sum(N[i] for i in k); p1 = [N[i] / q[i] for i in k]; p2 = [N[i] / zn / q[i] for i in k]
near(p1[0], .64, 1e-9); near(zn, .8)
says('0.40 + 0.40 = {:.2f}\n$$', sum(a * b for a, b in zip(q, p1))); says('0.50 + 0.50 = {:.2f}\n$$', sum(a * b for a, b in zip(q, p2))); near(sum(a * b for a, b in zip(q, p1)), zn)
g1 = [-.5 * (P[1] / q[1]) * ((j == 1) - P[j]) for j in range(4)]; g2 = [-.5 * ((j == 1) - q[j]) for j in k]
says('| {:+.3f} | {:+.3f} | {:+.3f} | {:+.3f} |', *g1); says('| {:+.3f} | {:+.3f} | 0 | 0 |', *g2); says('0.5 \\times 0.8 \\times 0.08 = {:+.3f}$$', g1[3])
says('0.30 = 0.80 is not enough, and {:.2f} is', sum(P[:3])); says('plain ratio is {:.2f}', P[0] / (P[0] / .92))
t = load('topp'); says('average ratio is {:.3f}', t['mean']); says('wrote {:,} tokens with top-p', t['n']); says('the average of log(old / new) is {:.3f}', t['drift']); says('median is {:.0f} allowed', t['size'])
for v in t['fixed']: near(v, 1, 5e-4)
for s in ('0.458', '0.020', '0.69', '0.188', '-0.049', f"{r['kl'][0]:.5f}", f"{r['kl'][1]:.5f}", f"{r['far'][0]:.2%}", f"{r['far'][1]:.2%}", '0.625', '1.66'): assert s in MAPS
print(f'Part 7: {checks} checks passed')
