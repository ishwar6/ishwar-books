"""Numbers of the Background pages. Run: python test_partb.py"""
from math import log, sqrt
from testlib import Page, load
B = load('partb')
p = Page('b', 1); p.outputs()
idf = lambda n, d: log((1 + n) / (1 + d)) + 1
a, c = idf(3, 1), idf(3, 3); cos = c / sqrt(a * a + c * c)
assert (round(a, 3), c, round(sqrt(a * a + 1), 3), round(cos, 3), round(idf(3, 2), 3)) == (1.693, 1, 1.966, .509, 1.288)
assert round(3 * 47.85, 2) == 143.55; p.says('3 times 47.85', '143.55', '1.693', '= 1.966$$ and 1', '$$1 / 1.966 = 0.509$$', '\\ln(4/3) + 1 = 1.288', '\\ln(4/2) + 1 = 1.693', '$$8 - 5 = 3$$, from 44 to 47 of 60')
for n, t in ((25, '41.7%'), (31, '51.7%'), (50, '83.3%'), (44, '73.3%'), (47, '78.3%')):
    assert f'{100 * n / 60:.1f}%' == t; p.says(t)
assert 60 * 771 == 46260 and round(100 / 60, 1) == 1.7 and round(120 / 1.5) == 80 and 50 - 47 == 3
p.says('771 labelled', '46,260 scores', 'one question is 1.7 points', 'is three questions', 'about 80 times larger')
p.explained('77 intents; 215 labels (LawBench); 120B; 32-bit', 1.693, 1.966, .509, 1.288, 47.85, 143.55, 46260, 1.7, 80)
p.done()

p = Page('b', 2); p.outputs()
assert round(3 * 47.85 + 2 * 118.4, 2) == 380.35 and round(1250.75 - 3 * 212.6, 2) == 612.95 and round(.029 * 845, 3) == 24.505
p.says('380.35', '360.4', '0 of 3', '3 of 3')
p.says('an error below 0.01', 'its 24.51 passes'); p.explained('2023 2025 0.01'); p.done()

p = Page('b', 3); p.outputs()
f = lambda Q, P, n, T: Q + P * sqrt(1 + T) / (1 + n)
for v, t in ((.6 * 3 / 8, '= 0.225$$'), (.5 * 3 / 2, '= 0.75$$'), (f(.8, .5, 1, 8), '1.55'), (f(.9, .6, 7, 8), '1.125'), (f(.8, .5, 3, 10), '= 1.215$$'), (f(.9, .6, 7, 10), '= 1.149$$')):
    assert round(v, 3) == float(t.strip('=$ ')); p.says(t)
assert 60 - 47 == 13; p.says('Agrawal et al. (2025), GEPA', 'which 13 questions', '2,000 tokens', '10,000,000', '26,000 tokens for TTT-Discover')
p.explained('2022 2023 2024 2025 2026; arXiv 2603.28052; Table 1: 0.002 MTok, 2,000 to 26,000 and 10,000,000 tokens; example 300; 75%; AlphaEvolve; Opus 4.6; best 20 prompts; 24.51', 13, .225, .75, 1.55, 1.149, 1.215, 11)
p.done()
