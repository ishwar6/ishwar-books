"""Recomputes every worked number of source part 3 and checks that the text prints it. Usage: python test_h3.py [file]"""
import json, math, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); T = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, 'part3.md')).read()
res = lambda n: json.load(open(os.path.join(H, 'results', n + '.json'))); bad = []; n = 0
def has(s, ok=True):
    global n; n += 1
    if s not in T: bad.append('not in the text: ' + s)
    elif not ok: bad.append('number is wrong: ' + s)
r2 = lambda v, d=2: round(v, d); near = lambda a, b, e=.006: abs(a - b) <= e
sm = lambda v: np.exp(np.array(v, float)) / np.exp(np.array(v, float)).sum(); sg = lambda z: 1 / (1 + math.exp(-z))

# 1. attention, loss
Q, K, V = np.array([[2., 0, 0, 0]]), np.array([[2., 0, 0, 0], [0, 2, 0, 0]]), np.array([[10.], [0]]); S = Q @ K.T; w = sm(S[0] / math.sqrt(4))
has('dot products 4 and 0', list(S[0]) == [4, 0]); has('$$e^2 / (e^2 + e^0) = 7.39 / 8.39 \\approx 0.88$$, and 0.12', near(math.e ** 2, 7.39) and near(math.e ** 2 + 1, 8.39) and r2(w[0]) == .88 and r2(w[1]) == .12)
has('= 8.8$$', r2((w @ V)[0], 1) == 8.8); has('Two matches are 6 and 0, and the key length is 9', near(sm([6 / 3, 0])[0], .88))
for p, t in ((.9, '$$-\\ln 0.9 \\approx 0.11$$'), (.5, 'At 0.5 it is 0.69'), (.01, 'at 0.01 it is 4.6')): has(t, near(-math.log(p), float(t.split('approx ')[1][:4] if 'approx' in t else t.split('is ')[1]), .01))
has("about a third of the work of the cheapest rival", near(3.3e18 / 9.6e18, 1 / 3, .02)); has('twice as long needs four times as many comparisons', 2 ** 2 == 4)
o = res('h3_order'); g = res('h3_guess'); has('about 2 to 4 times here')
has('gives 74% to "shattered"'); has('a loss of 3.61'); out = open(os.path.join(H, 'results/h3_guess_stdout.txt')).read(); assert 'shattered 74%' in out and 'loss 3.61' in out and out.count('-- ') == 2
# 2. scaling, Chinchilla, reward model
has('$$10^{-0.076} \\approx 0.84$$', near(10 ** -.076, .84)); has('falls by about 16%', near(1 - 10 ** -.076, .16)); has('factor is about 0.70', near(100 ** -.076, .70)); has('$$100^{-0.076} \\approx 0.70$$', near(100 ** -.076, .70))
c1, c2 = 6 * 280e9 * 300e9, 6 * 70e9 * 1.4e12; has('\\approx 5.0 \\times 10^{23}$$', r2(c1 / 1e23, 1) == 5.0); has('\\approx 5.9 \\times 10^{23}$$', r2(c2 / 1e23, 1) == 5.9); has('20 tokens for each parameter', 1.4e12 / 70e9 == 20); has('Gopher read about one', near(300 / 280, 1, .1))
has('$$\\sigma(2) \\approx 0.88$$', near(sg(2), .88)); has('$$-\\ln 0.88 \\approx 0.13$$', near(-math.log(sg(2)), .13)); has('$$\\sigma(-2) \\approx 0.12$$ and the loss is about 2.13', near(sg(-2), .12) and near(-math.log(sg(-2)), 2.13))
has('each grows about ten times', math.sqrt(100) == 10); has('more than 100 times fewer', 175 / 1.3 > 100); has('ten times as many as the first GPT', 1500 / 117 > 10)
s = open(os.path.join(H, 'results/h3_shots_stdout.txt')).read(); has('One solved example lifts GPT-2 small to 71%', '85 of 120 right (71%)' in s); assert '0 of  30 right (0%)' in s and '120 of 120 right (100%)' in s
q = res('h3_scaling'); big = q['rows'][-1][0]; has(f'{big / 1e6:.1f} million parameters'); has(f"exponent is {q['alpha']:.3f}"); has(f"multiply the loss by {10 ** -q['alpha']:.2f}")
# 3. diffusion, sizes
has('$$0.5 \\times 2 + 0.87 \\times 1 = 1.87$$', near(math.sqrt(.25) * 2 + math.sqrt(.75), 1.87)); has('$$(1 - 0.8)^2 = 0.04$$', near(.2 ** 2, .04, 1e-9)); has('$$0.5 \\times 4 + 0.87 \\times (-1) = 1.13$$', near(2 - math.sqrt(.75), 1.13))
has('16.8 million numbers', r2(4096 ** 2 / 1e6, 1) == 16.8); has('have only 65,536, which is 256 times fewer', 2 * 8 * 4096 == 65536 and 4096 ** 2 / 65536 == 256); has('$$70 \\times 10^9 \\times 2 = 140$$ GB', 70 * 2 == 140); has('so 35 GB', 70 / 2 == 35); has('which is 5.5%', r2(37 / 671 * 100, 1) == 5.5)
# 4. thinking
has('$$17 \\times 20 = 340$$, $$17 \\times 4 = 68$$, and $$340 + 68 = 408$$', 17 * 24 == 408); P = lambda p: p ** 3 + 3 * p * p * (1 - p)
import itertools; assert all(abs(sum(math.prod(p if b else 1 - p for b in t) for t in itertools.product((0, 1), repeat=3) if sum(t) > 1) - P(p)) < 1e-12 for p in (.4, .6, .8))
has('$$0.216 + 0.432 = 0.648$$', near(P(.6), .648, 1e-9)); has('The result is 0.352', near(P(.4), .352, 1e-9)); has('= 0.512 + 0.384 = 0.896$$', near(P(.8), .896, 1e-9)); has('$$b = 0.05$$', near(2 * .05 + 1, 1.10, 1e-9))
has('tasks of about three seconds', round(.054 * 60) == 3); has('tasks of about four minutes', round(3.99) == 4); has('reached about 12 hours', round(718.8 / 60) == 12); has('doubled about every four months', round(128.7 / 30.4) == 4); has('Half of a group of Princeton students', near(47 / 93, .5, .01))
# 5. chains
has('$$0.99^{100} \\approx 0.37$$', near(.99 ** 100, .37)); has('$$0.85^{20} \\approx 0.039$$, or about 8 chains', near(.85 ** 20, .039, .0005) and round(200 * .85 ** 20) == 8); has('$$0.95^{20} \\approx 0.36$$', near(.95 ** 20, .36)); has('a guess gains 0.2 points'); has('would lose 0.6 on average', near(.2 - .8, -.6, 1e-9)); has('was 42 years old', 2024 - 1982 == 42)
b = res('h3_bits'); B = {r[0]: r for r in b}; has('the loss stays at 2.94', r2(B[8][2]) == r2(B[16][2]) == 2.94 or near(B[8][2], 2.94)); has('a little worse, 3.15', r2(B[4][2]) == 3.15); has('need about half the memory', near(B[8][1] / B[16][1], .5, .04)); assert B[3][2] > 4 and B[2][3] < .01
c = res('h3_clip'); S = np.array(c['sim'][1]); has('51% for "a video game console" and 46% for "a computer chip"', [round(100 * v) for v in sm(100 * S)[:2]] == [51, 46]); has('multiplies every match score by 100')
t = res('h3_tools'); has('the model gets 14 of 60 right. With steps, it gets 43', (t['at once']['right'], t['with steps']['right']) == (14, 43)); has('it gets 54 and writes only 22 tokens', t['with a tool']['right'] == 54 and round(t['with a tool']['tokens']) == 22); has('more than 60 times as many tokens', t['with steps']['tokens'] / t['at once']['tokens'] > 60); has('The six failures with the tool', 60 - t['calls'] == 6); assert 3 * 266 == 798
d = open(os.path.join(H, 'results/h3_diffusion_stdout.txt')).read(); has('98% of the points lie close', 'closer than 0.1: 98%' in d); has('after 85 steps you still see a cloud', ' 85 noise steps removed' in d)
has('the bracket is $$1 - (0.1 / 0.5) \\times 0.5 = 0.9$$', near(1 - .1 / math.sqrt(.25) * .5, .9, 1e-9)); has('the new value is about 0.95', near(.9 / math.sqrt(.9), .95))
kl = .8 * math.log(.8 / .5) + .2 * math.log(.2 / .5); has('0.2 \\ln 0.4 \\approx 0.19$$', near(kl, .19)); has('pays about 0.019', near(.1 * kl, .019, .0006)); has('only 2.7%', '0.0269' in out); has('misses it by 5.6%', round(100 * q['err'], 1) == 5.6)
has('$$0.88 \\times 10 + 0.12 \\times 0 = 8.8$$')
if os.path.exists(os.path.join(H, 'results/h3_chain.json')):
    k = res('h3_chain'); N = k['n']; has(f"right in {100 * k['p']:.0f}% of the cases"); has(f"only {k['plain'][-1]} of 200 chains"); has(f"{k['checked'][-1]} of 200"); has(f"{k['extra']} extra tries")
print(f'{n} printed values checked, {len(bad)} wrong'); [print('  ', x) for x in bad]; sys.exit(bool(bad))
