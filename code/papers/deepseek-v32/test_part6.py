"""Tests for Part 6: every equation and every worked number, computed from scratch and then looked up in the page.
Usage: python test_part6.py [another copy of part6.md]"""
import json, math, os, re, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'part6.md')).read()
MAPS = open(os.path.join(HERE, 'maps_6.json')).read()
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part6_{n}.json')))
checks = 0


def near(a, b, tol=1e-9):
    global checks; checks += 1
    assert abs(a - b) <= tol, (a, b)


def says(pattern, *values, where=None):
    """The page prints this sentence with exactly these computed values ({} marks a value)."""
    global checks; checks += 1
    s = pattern.format(*values)
    assert s in (where or PAGE), f'not on the page: {s}'


# --- page 1: the group, Equations 5 and 6
def adv(R):
    m = sum(R) / len(R); return [r - m for r in R]


a = adv([1, 0, 0, 0])
says('$$(1 + 0 + 0 + 0)/4 = {}$$', sum([1, 0, 0, 0]) / 4); says('${}, {}, {}, {}$', *a); near(sum(a), 0)
says('advantages are {}, {}, {} and {}', *adv([1, 1, 0, 0])); near(max(map(abs, adv([1] * 4))), 0)
assert adv([0.9, 1.0])[0] < 0
for right in (1, 15, 8):
    x = [1] * right + [0] * (16 - right); v = adv(x); p = right / 16
    std = math.sqrt(sum(d * d for d in v) / 16); near(std, math.sqrt(p * (1 - p)))
    if right == 8: near(1 / std, 2); near(std * 2, 1)
    if right == 1:
        says('advantage is $${:.4f}$$', v[0]); says('= {:.3f}$$. Dividing gives $$0.9375 / 0.242 = {:.2f}$$', std, v[0] / std)
    if right == 15: says('multiplies the advantage by {:.2f}. With 8', 1 / std)
says('$$0.6 / 0.4 = {:.1f}$$', 0.6 / 0.4); says('0.3 / 0.5 = {:.1f}', 0.3 / 0.5)
clip = lambda r, e=0.2: max(1 - e, min(r, 1 + e))
val = lambda r, A: min(r * A, clip(r) * A)
says('$$1.1 \\times 0.75 = {:.3f}$$', 1.1 * .75); says('| ratio × advantage | {:.3f} | {:.2f} |', 1.5 * .75, .6 * -.25); says('| clipped ratio × advantage | {:.1f} | {:.1f} |', clip(1.5) * .75, clip(.6) * -.25); says('counts** | **{:.1f}** | **{:.1f}** |', val(1.5, .75), val(.6, -.25)); says('$$1.5 \\times (-0.25) = {:.3f}$$', val(1.5, -.25))
v1 = (val(1.1, .75) + val(1.5, .75)) / 2; v2 = (val(.9, -.25) + val(.6, -.25)) / 2
says('The average is {:.4f}', v1); says('The tokens give $${:.3f}$$ and $${:.1f}$$', val(.9, -.25), val(.6, -.25))
says('The average is $${:.4f}$$', v2); near(val(1, -.25), -.25)
says('$$({:.4f} - {:.4f} - 0.25 - 0.25)/4 = {:.4f}$$', v1, -v2, (v1 + v2 - .5) / 4); near(load('group')['J'], (v1 + v2 - .5) / 4, 1e-6)
says('0.0375 - 0.1 \\times 0.02 = {:.4f}$$', .0375 - .1 * .02); says('0.75/(4 \\times 2) = {:.5f}$$', .75 / 8); says('-0.25/8 = {:.5f}$$', -.25 / 8); near(2 * .75 / 8 - 6 * .25 / 8, 0)
says('$$0.4 \\times 1.5 = {:.1f}$$', .4 * 1.5); says('from {:.2f} to {:.2f}. GRPO', .5 * .5, .6 * .6); says('The values are {:.2f} and {:.1f}', .6 * .75, .8 * .75); near(val(.6, .75), .45)
code = PAGE.split('```python')[1].split('```')[0]                 # the code on the page runs and prints what it says
import contextlib, io
for src, want in ((code, '0.0375'), (code.replace('[1, 0, 0, 0]', '[1, 1, 1, 1]'), '0.0')):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): exec(src, {})
    checks += 1; assert buf.getvalue().strip() == want, buf.getvalue()
# the clipped tokens get no push; importance sampling keeps the average
for r, A in ((1.5, .75), (.6, -.25)):
    t = torch.tensor(r, requires_grad=True); torch.minimum(t * A, t.clamp(.8, 1.2) * A).backward(); near(t.grad.item(), 0)
says('$$R = 0.76 \\times 0.5 + 0.24 \\times 1 = {:.2f}$$', .76 * .5 + .24); says('$$R = {:.2f}$$. Honesty', .76 * .5 + .24 * .5)

# --- page 2: the KL and its estimates
new, old, ref = [.7, .25, .05], [.6, .3, .1], [.5, .25, .25]
W = range(3); x = [ref[i] / new[i] for i in W]
for p in (new, old, ref): near(sum(p), 1)
kl = sum(new[i] * math.log(new[i] / ref[i]) for i in W)
says('0.70 \\times {:.5f} \\approx {:.5f}$$', math.log(1.4), .7 * math.log(1.4)); says('0.05 \\times ({:.5f}) \\approx {:.5f}$$', math.log(.2), .05 * math.log(.2))
says('The sum is about **{:.4f}**', kl)
k1 = [-math.log(v) for v in x]; k2 = [.5 * math.log(v) ** 2 for v in x]; k3 = [v - math.log(v) - 1 for v in x]
E = lambda p, k: sum(p[i] * k[i] for i in W)
says('| $$-\\log x$$ | {:.4f} | 0 | {:.4f} | {:.4f}, correct', k1[0], k1[2], E(new, k1))
says('(\\log x)^2$$ | {:.4f} | 0 | {:.4f} | {:.4f}, wrong', k2[0], k2[2], E(new, k2))
says('| $$k_3$$ | {:.4f} | 0 | {:.4f} | {:.4f}, correct', k3[0], k3[2], E(new, k3))
near(E(new, k1), kl); near(E(new, k3), kl); near(E(new, x), 1)
for v in [10 ** (k / 20) for k in range(-80, 81)]: assert v - math.log(v) - 1 >= 0
says('2 - {:.2f} - 1 = {:.2f}', math.log(2), 2 - math.log(2) - 1); says('4 - {:.2f} - 1 = {:.2f}', math.log(4), 4 - math.log(4) - 1)
says('$$0.10 \\times 2.3906$$ | {:.4f}', .1 * k3[2]); says('$$0.05 \\times 2.3906$$ | {:.4f}', .05 * k3[2]); biased = E(old, k3)
says('0.10 \\times {:.4f} = {:.4f}', k3[2], biased); says('{:.0f}% too high', 100 * (biased / kl - 1)); near(old[2] / new[2], 2)
r = [new[i] / old[i] for i in W]; eq7 = [r[i] * k3[i] for i in W]
says('= {:.4f}$$, $${:.4f}$$ and $${:.1f}$$', *r); near(E(old, eq7), kl); says('0.10 \\times 0.5 \\times 2.3906 = {:.4f}$$. Correct', E(old, eq7))
for i in W: near(eq7[i], ref[i] / old[i] + r[i] * math.log(new[i] / ref[i]) - r[i])      # brackets multiplied out

# gradients, by finite differences on the logits and by the two formulas
soft = lambda z: [math.exp(v) / sum(math.exp(u) for u in z) for v in z]
Z = [math.log(p) for p in new]; h = 1e-5


def slope(f):
    out = []
    for j in W:
        v = []
        for s in (h, -h):
            z = list(Z); z[j] += s; v.append(f(soft(z)))
        out.append((v[0] - v[1]) / (2 * h))
    return out


K3 = lambda p, i: ref[i] / p[i] - math.log(ref[i] / p[i]) - 1
true = slope(lambda p: sum(p[i] * math.log(p[i] / ref[i]) for i in W))
g7 = slope(lambda p: sum(old[i] * p[i] / old[i] * K3(p, i) for i in W))
g3 = slope(lambda p: sum(old[i] * K3(p, i) for i in W)); fresh = slope(lambda p: sum(new[i] * K3(p, i) for i in W))
swap = slope(lambda p: sum(ref[i] * math.log(ref[i] / p[i]) for i in W)); froz = slope(lambda p: sum(old[i] * r[i] * K3(p, i) for i in W))
by = lambda w, mu: [mu[j] * w[j] - new[j] * sum(mu[i] * w[i] for i in W) for j in W]
w3 = [1 - v for v in x]; w7 = [r[i] * math.log(new[i] / ref[i]) for i in W]
saved = load('kl')['grads']
for j in W:
    near(g7[j], true[j], 1e-8); near(fresh[j], swap[j], 1e-8); near(froz[j], swap[j], 1e-8)
    near(g3[j], by(w3, old)[j], 1e-8); near(g7[j], by(w7, old)[j], 1e-8)
    near(saved['Equation 7'][j], g7[j], 1e-8); near(saved['k3, samples from old'][j], g3[j], 1e-8)
assert PAGE.count('$$+0.2, 0, -0.2$$') == 2 and [round(v, 6) + 0 for v in fresh] == [.2, 0, -.2]
assert true[1] < 0 < g3[1]                                      # the score of "cup" is pushed the wrong way
assert min(soft([z - .01 * v for z, v in zip(Z, g)])[1] for g in (true, g3)) > new[1]      # but its chance rises with both
a3 = lambda p: 1 - .25 / p
a7 = lambda p: p / .1 * math.log(p / .25)
says('$$1 - 0.25/0.05 = {:.0f}$$', a3(.05)); says('$$0.5 \\times \\log(0.2) = {:.3f}$$', a7(.05))
says('k3 has weight {:,.0f} and Equation 7 has {:.3f}', -a3(.00005), -a7(.00005))
top = max(-a7(k / 1e6) for k in range(1, 250001)); near(top, .25 / (math.e * .1), 1e-6); near(.25 / math.e, max(range(1, 250001), key=lambda k: -a7(k / 1e6)) / 1e6, 2e-6)
says('= {:.2f}\n$$', top); says('1 - 0.5 / 0.01 = {:.0f}', 1 - .5 / .01); near(E(new, k3), .1551, 5e-5)
# the real model: the page repeats the saved results
d = load('real'); f, s = d['0.9'], d['0.5']; m, q = f['means'], s['means']
says('error of the exact average | {:.1f}% | {:.1f}%', 100 * (m[1] / m[0] - 1), 100 * abs(m[2] / m[0] - 1)); says('error of the slope | {:.1f}% | {:.1f}%', 100 * m[6] / m[5], 100 * m[7] / m[5])
says('exact average | {:,.0f}% | {:.1f}%', 100 * (q[1] / q[0] - 1), 100 * abs(q[2] / q[0] - 1)); says('largest size of a weight, all 7,200 written tokens | {:,.0f} | {:.1f}', *s['max']); assert (s['n'], s['low']) == (7200, 28); says('the 28 written tokens far below the reference | {:,.0f} | {:.1f}', *s['low_max'])
says('gave {:.3f} where the truth is {:.3f}', m[4], m[0]); says('Equation 7 had the size {:.1f}, more than the {:.1f}', f['max'][1], f['max'][0])
o, n, r = f['tops']['Equation 7']; near(n / o * math.log(n / r), f['max'][1], 1e-3); says('new chance of {:.2f} that', n); says('about {:.0f} in 100 billion', r * 1e11)
assert 'TOPCAUSE' not in PAGE and s['tops']['k3'][1] < s['tops']['k3'][2] / 10      # the 7,278 belongs to a word far below the reference
for t in ('0.1551', '0.2695', '-4,999', '-0.004', '60.5%', '-7,278', '0.0375', '1.125', '-0.15'): assert t in MAPS
# the added worked numbers: the slope of "cup" from the weights, and a tiny old chance
says('0.25 \\times (0.60 \\times {:.4f} + 0.10 \\times (-4)) = {:+.4f}$$', w3[0], by(w3, old)[1]); near(w3[2], -4)
says('Equation 7 is about {:,.0f}. The weight of $$k_3$$ is only {:.0f} there', .01 / 1e-6 * math.log(.01 / .25), 1 - .25 / .01)
says('$$k_3$$ is {:.1f}% too high', 100 * (m[1] / m[0] - 1)); assert s['low_max'][1] < s['low_max'][0] and f['low_max'][1] < f['low_max'][0]
print(f'Part 6: {checks} checks passed')
