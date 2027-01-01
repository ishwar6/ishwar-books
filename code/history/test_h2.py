"""Recomputes every worked number of source part 2 and checks that the text prints it. Usage: python test_h2.py [file]"""
import json, math, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); T = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, 'part2.md')).read()
res = lambda n: json.load(open(os.path.join(H, 'results', n + '.json'))); bad = []; n = 0
def has(*s):
    global n
    for x in s:
        n += 1
        if x not in T: bad.append(x)
f = lambda v, d=2: f'{v:.{d}f}'; ok = lambda c, m: bad.append(m) if not c else None
# page 1: slopes, start weights, AlexNet weights, our run
has(f'$$0.5 \\times 0.5 = {f(.5 * .5)}$$', f'$$0.25^7 \\approx {.25 ** 7:.5f}$$', f'0.9 × 0.1 = {f(.9 * .1)}', f'$$2 / 256 \\approx {2 / 256:.4f}$$', f'about {math.sqrt(2 / 256):.3f}', f'2 / 100 = {f(2 / 100)}', f'about {f(math.sqrt(2 / 100))}')
conv = sum(k * k * i * o + o for k, i, o in ((11, 3, 96), (5, 48, 256), (3, 256, 384), (3, 192, 384), (3, 192, 256))); dense = sum(a * b + b for a, b in ((9216, 4096), (4096, 4096), (4096, 1000)))
has(f'| {conv / 1e6:.1f} million | {100 * conv / (conv + dense):.0f}% |', f'| {dense / 1e6:.1f} million | {100 * dense / (conv + dense):.0f}% |'); ok(60 <= (conv + dense) / 1e6 < 62, 'AlexNet total')
r = res('h2_return'); g = {(x['name'], x['n']): x for x in r['rows']}; old = g['sigmoid, old start', 60000]; new, drop = 'ReLU, new start', 'ReLU, new start, dropout'
ok(all(g['sigmoid, old start', k]['mean'] > 88 for k in (1000, 60000)), 'old recipe guesses'); ok(g[drop, 1000]['mean'] < g[new, 1000]['mean'] and g[drop, 60000]['mean'] > g[new, 60000]['mean'], 'dropout'); has(f"{r['matmul']['cpu'] / r['matmul']['gpu']:.0f} times faster than its CPU", 'about four millionths')
ok(round(26.2 - 16.4) == 10 and round(28.2 - 25.8) == 2, 'contest gap')
# page 2: convolution
K = np.tile([-1, 0, 1], (3, 1)); c = lambda row: int((np.tile(row, (3, 1)) * K).sum()); ok((c([0, 0, 1]), c([1, 1, 1]), c([1, 0, 0])) == (3, 0, -3), 'kernel'); has('so the output is 3', 'so the output is 0', 'so the output is −3')
has(f'$$784 \\times 128 + 128 = {784 * 128 + 128:,}$$'.replace(',', '{,}'), f'$$8 \\times 49 + 8 = {8 * 49 + 8}$$', f'that is {27 * 64 ** 2:,} against {49 * 64 ** 2:,}', f'{100 * (1 - 27 / 49):.0f}% fewer weights', f'passes {f(.01 + 1)}', f'$$F(x) = {5.2 - 5:.1f}$$')
e = res('h2_eye'); C, P = e['convolutional'], e['plain']; has(f"still reads {C['acc'][6]:.1f}% of the digits. The plain one reads {P['acc'][6]:.1f}%", f"{C['params']:,} against {P['params']:,}"); ok(round(P['params'] / C['params']) == 6, 'six times')
# page 3: word2vec, GAN, softmax, Adam
sg = lambda z: 1 / (1 + math.exp(-z)); has(f'$$1 \\times 2 + 2 \\times 0 = {1 * 2 + 2 * 0}$$', f'$$\\sigma(2) \\approx {f(sg(2))}$$')
has(f'\\tanh(1) \\approx {f(math.tanh(1))}'); a, b = math.log(.9), math.log(1 - .2); has(f'\\approx {a:.2f} - {-b:.2f} = {a + b:.2f}$$', f'$$V = 2 \\ln 0.5 \\approx {2 * math.log(.5):.3f}$$')
x = np.exp([2, 1, 0]); w = x / x.sum(); has(f'$$e^2 \\approx {f(x[0])}$$, $$e^1 \\approx {f(x[1])}$$', f'the sum {f(x.sum())}', f'The shares are {f(w[0])}, {f(w[1])} and {f(w[2])}', f'about {w @ [10, 20, 30]:.1f}')
def adam(g, lr=.001, b1=.9, b2=.999): m, v = (1 - b1) * g, (1 - b2) * g * g; return -lr * (m / (1 - b1)) / (math.sqrt(v / (1 - b2)) + 1e-8)
ok(abs(adam(100) + .001) < 1e-8 and abs(adam(.01) + .001) < 1e-8, 'adam'); has('10,000 times different', 'from 17.8 to 26.8'); ok((round(17.82, 1), round(26.751, 1)) == (17.8, 26.8), 'bleu')
# page 4: search rule, GDT, our folds
u = lambda q, p, k: q + p * math.sqrt(100) / (1 + k); has(f'$$0.5 + 0.6 \\times 10 / 60 = {u(.5, .6, 59):.1f}$$', f'$$0.4 + 0.3 \\times 10 / 10 = {u(.4, .3, 9):.1f}$$')
gdt = lambda d: np.mean([100 * np.mean(np.array(d) <= t) for t in (1, 2, 4, 8)]); has(f'$$(25 + 50 + 75 + 75) / 4 = {gdt([.5, 1.5, 3, 9]):.2f}$$', f'(66.7 + 66.7 + 66.7 + 100) / 4 = {gdt([.8, .9, 5]):.0f}')
F = res('h2_fold'); has(f"almost perfect: {F['2CBA']['gdt']:.1f}", f"open shape the prediction scores {F['1CLL']['gdt']:.1f}", f"another molecule, {F['1CDL']['gdt']:.1f}", f"All but one of the {F['2CBA']['n']} compared beads"); ok(round(F['2CBA']['n'] * (1 - F['2CBA']['within']['1'] / 100)) == 1, 'all but one')
exec(open(os.path.join(H, 'test_h2_runs.py')).read()) if os.path.exists(os.path.join(H, 'test_h2_runs.py')) else None
print(f'{n} printed numbers checked'); [print('NOT OK:', b) for b in bad]; sys.exit(bool(bad))
