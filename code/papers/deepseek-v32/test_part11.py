"""Check every equation and worked number of Part 11 (both pages). Usage: python test_part11.py [page.md]
Each number is worked out again here, and must then stand in the text."""
import json, math, os, sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
MD = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'part11.md')).read()
load = lambda name: json.load(open(os.path.join(HERE, 'results', f'v32_part11_{name}.json')))
n = 0


def has(s, ok=True):
    global n
    assert ok, f'the sum behind {s!r} is wrong'
    assert s in MD, f'not on the page: {s!r}'
    n += 1


# 1. the length penalty: the formula against a search, the slope against a difference, and a maximum (not a minimum)
S, L = 8000, 10000
P = lambda x: 0.9 - 0.8 * math.exp(-x / S)
R = lambda x, k: P(x) - k * x / L
best = lambda k: S * math.log(0.8 * L / (k * S))
for k in (0.2, 0.1, 0.05, 0.025):
    b = best(k)
    assert abs(max(range(0, 60_000), key=lambda x: R(x, k)) - b) <= 1
    for x in (b - 5000, b, b + 5000):
        assert abs((R(x + 1, k) - R(x - 1, k)) / 2 - (0.8 / S * math.exp(-x / S) - k / L)) < 1e-9
    assert R(b + 10, k) < R(b, k) > R(b - 10, k)
has('the chance to solve a problem is 10%', abs(P(0) - 0.1) < 1e-12)
has('0.8 \\times 10{,}000 / 8{,}000 = 1', 0.8 * L / S == 1)
has('8{,}000 \\times 2.3026 \\approx 18{,}421$$ tokens, and a chance of 82%', round(best(.1)) == 18421 and round(math.log(10), 4) == 2.3026 and round(100 * P(best(.1))) == 82)
has('8{,}000 \\times 2.9957 \\approx 23{,}966$$ tokens, and a chance of 86%', round(best(.05)) == 23966 and round(math.log(20), 4) == 2.9957 and round(100 * P(best(.05))) == 86)
has('8{,}000 \\times \\ln 2 \\approx 5{,}545', round(best(.05) - best(.1)) == 5545 == round(S * math.log(2)))
gain = [1e5 * (P(best(a)) - P(best(b))) / (best(a) - best(b)) for a, b in ((.1, .2), (.05, .1), (.025, .05))]
has('Going from 0.2 to 0.1 buys 1.44 points', f'{gain[0]:.2f}' == '1.44'); has('From 0.1 to 0.05 it is 0.72, and from 0.05 to 0.025 only 0.36', [f'{g:.2f}' for g in gain[1:]] == ['0.72', '0.36'])

# 2. Table 3: (score, thousand tokens) of V3.2, Speciale, Gemini 3.0 Pro
T = {'AIME': ((93.1, 16), (96.0, 23), (95.0, 15)), 'Feb': ((92.5, 19), (99.2, 27), (97.5, 16)), 'Nov': ((90.2, 18), (94.4, 25), (93.3, 15)), 'IMOA': ((78.3, 27), (84.5, 45), (83.3, 18)),
     'LCB': ((83.3, 16), (88.7, 27), (90.7, 13)), 'CF': ((2386, 42), (2701, 77), (2708, 22)), 'GPQA': ((82.4, 7), (85.7, 16), (91.9, 8)), 'HLE': ((25.1, 21), (30.6, 35), (37.7, 15))}
c = {t: 1000 * (s[1] - v[1]) / (s[0] - v[0]) for t, (v, s, g) in T.items()}
has('\\frac{7{,}000}{2.9} \\approx 2{,}414', round(c['AIME']) == 2414)
no = {t: x for t, x in c.items() if t != 'CF'}
has('It is 1,194 tokens on HMMT February, and 2,903 on IMOAnswerBench', round(min(no.values())) == 1194 == round(c['Feb']) and round(max(no.values())) == 2903 == round(c['IMOA']))
ratio = [s[1] / v[1] for v, s, g in T.values()]
has('1.4 to 2.3 times the tokens of V3.2', f'{min(ratio):.1f}' == '1.4' and f'{max(ratio):.1f}' == '2.3')
has('beats it on four of the eight tests, but writes more on all eight', sum(s[0] > g[0] for v, s, g in T.values()) == 4 and all(s[1] > g[1] for v, s, g in T.values()))
has('\\frac{23{,}000}{0.96} \\approx 23{,}958', round(23000 / .96) == 23958)
assert 13000 / 5.6 < 8000 / 2.8 and 6000 / 3.0 < 15000 / 5.4                       # with the rounding, the HLE and AIME prices overlap
has('from about 2,000 to 2,860', round(6000 / 3.0, -1) == 2000 and round(8000 / 2.8, -1) == 2860)
g7 = [s[0] - v[0] for t, (v, s, g) in T.items() if t != 'CF']
has('gains 2.9 to 6.7 points on seven tests', round(min(g7), 1) == 2.9 and round(max(g7), 1) == 6.7)
has('V3.2 has 25.1 with 21,000 tokens, Speciale 30.6 with 35,000'); has('14{,}000 / 5.5 \\approx 2{,}545', round(c['HLE']) == 2545)

# 3. Table 4 and the contests
has('| IMO 2025 | 35 of 42 | 35;', 7 * 5 + 0 == 35 and 6 * 7 == 42)
has('102 of 126', 18 + 18 + 9 + 21 + 18 + 18 == 102 and 6 * 21 == 126)
has('492 of 600 | 438.30', 100 + 82 + 72 + 100 + 55 + 83 == 492)
tries = [3, 1, 1, 2, 2, 1, 1, 1, 1, 1]
has('has 14 tries for 10 problems, so 4 were rejected', sum(tries) == 14 and len(tries) == 10); has('4 \\times 20 = 80', True)
n_, h_ = 2025, 45                                            # IMO problem 6: the false answer and the known one
has('its answer is 4,048', 2 * n_ - 2 == 4048); has('is 2,112', h_ ** 2 == n_ and n_ + 2 * h_ - 3 == 2112)
hole = {1: 3, 2: 1, 3: 2}; name = {c: r for r, c in hole.items()}            # a column gets the number of the row whose open square it holds
has('Now the third column is called 1, and the first is called 2', name[3] == 1 and name[1] == 2)
has('30 points on the first part and 0 on the second', max(30, 0) + max(0, 70) == 100)
has('502.78 and the tenth 491.65', 491.65 < 492 < 502.78)
has('1 - 0.98^{50} \\approx 0.64', round(1 - .98 ** 50, 2) == .64)

# 4. the 80% rule
has('0.8 \\times 131{,}072 \\approx 104{,}858', round(.8 * 131072) == 104858)
m = (104858 - 1000) / 1200
has('\\frac{104{,}858 - 1{,}000}{1{,}200} \\approx 86.5', abs(m - 86.5) < .1)
has('86.5 \\times 3 = 259.5', 86.5 * 3 == 259.5); has('86.5 \\times 2.5 = 216.25', 86.5 * (1 + .75 * 2) == 216.25); has('it is 261 and 217')
for f in (1, .75):                                          # the formula against a step-by-step count
    used, k, full = 1000, 0, []
    while len(full) < 5:
        used += 1200; k += 1
        if used > 104858: full.append(k); used = 1000 + (1 - f) * (used - 1000)
    assert full[2] == {1: 261, .75: 217}[f] and full[0] == 87
    assert all(abs(x - m * (1 + f * r)) < 2 + r for r, x in enumerate(full)), full
has('140 + 60 + 95 = 295', 140 + 60 + 95 == 295)

# 5. Figure 6
F = load('fig6'); last = lambda k: (round(F[k][-1][0]), round(F[k][-1][1], 1))
has('67.7 with 411 steps', last('Discard-all') == (411, 67.7)); has('68.5**, for 874 steps', last('Parallel-fewest-step') == (874, 68.5)) if '68.5**, for 874' in MD else has('68.5, for 874 steps', last('Parallel-fewest-step') == (874, 68.5))
has('last dot is at 160 steps', last('Discard-75%')[0] == 160); has('We read 365 and 67.7', last('Summary')[0] == 365)
p8 = F['Parallel-fewest-step'][7]
has('about 700 steps for 67.8, which is 1.7 times', round(p8[0]) == 700 and round(p8[1], 1) == 67.8 and round(700 / 411, 1) == 1.7)
(x0, y0), (x1, y1) = F['Discard-all'][:2]; xp = F['Parallel-fewest-step'][1][0]
has('gives Discard-all about 57.5 there', round(2 * (y0 + (y1 - y0) * (xp - x0) / (x1 - x0))) / 2 == 57.5)
has('With 175 steps, Parallel has 58.9', round(F['Parallel-fewest-step'][1][1], 1) == 58.9)
has('\\frac{293}{16.7} \\approx 17.5', 411 - 118 == 293 and round(67.7 - 51, 1) == 16.7 and round(293 / 16.7, 1) == 17.5)
has('613 / 16.3 \\approx 37.6', 700 - 87 == 613 and round(67.8 - 51.5, 1) == 16.3 and round(613 / 16.3, 1) == 37.6)
has('| Discard-all | 67.6 | 16.2 |', round(60.2 - 51.4, 1) == 8.8 and round(67.6 - 51.4, 1) == 16.2)

# 6. the pretend agent
C = load('context')
pc = lambda w, r: f'{C[w][r][0]:.1%}'
assert (pc('A', 'stop'), pc('B', 'stop')) == ('69.9%', '34.7%')
has('Summary wins with 99.9%, and Discard-all comes last of the three with 97.0%', pc('A', 'summary') == '99.9%' and pc('A', 'discard-all') == '97.0%' and C['A']['discard-all'][0] < C['A']['discard-75'][0])
has('Discard-all wins with 76.2%, and Summary gets 50.7%', pc('B', 'discard-all') == '76.2%' and pc('B', 'summary') == '50.7%')
print(f'{n} printed statements checked, all right')
