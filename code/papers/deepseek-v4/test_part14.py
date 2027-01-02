"""Checks each formula and number of Part 14 from scratch. Usage: python test_part14.py"""
import json, math, os, random
from v4_part14_wins import T, cut, rows, slips, luck
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part14.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
c = math.comb; assert [c(10, k) for k in (8, 9, 10)] == [45, 10, 1] and 2 * 56 == 112 and 2 ** 10 == 1024 and f'{112 / 1024:.0%}' == '11%' and abs(luck(8, 2) - 112 / 1024) < 1e-12; says('\\frac{112}{1{,}024} \\approx 11\\%', '= 45$$ places')
assert luck(5, 0) == 1 / 16; says('= 1/16 \\approx 6\\%')
random.seed(1); t = [sum(random.random() < .5 for _ in range(27)) for _ in range(40000)]; assert abs(sum(v >= 16 or v <= 11 for v in t) / 40000 - luck(16, 11)) < .01       # by trying
assert f'{luck(90, 102):.0%}' == '43%' and f'{luck(16, 11):.0%}' == '44%' and luck(1986, 1081) < 1e-9; says('or a larger one in 43% of cases', 'or a larger gap, in 44% of cases', '90 times and lost 102', '9 \\times 10^{-61}'); assert f'{luck(1986, 1081):.0e}' == '9e-61' and 1986 + 1081 == 3067
assert [round(100 * v / 30) for v in (16, 3, 11)] == [53, 10, 37]; says('won 53%, tied 10% and lost 37%')
# how many single decisions can give these whole percentages? (Figure 11: analysis, and all tasks together)
fit = lambda p: next(n for n in range(1, 200) if any(all(abs(100 * v / n - q) <= .5 for v, q in zip((w, t, n - w - t), p)) for w in range(n + 1) for t in range(n - w + 1))); assert fit((55, 8, 37)) == 38 and fit((53, 10, 37)) == 30; says('at least 38 decisions', 'invented example')
t12 = rows(cut('Table 12 | Comparative', 'Table 13 |')); assert t12[-1][0] == 3170 and t12[0] == (527, [[350, 162, 15]]); says('3,170 comparisons', '527 comparisons, so their 66%')
t11 = rows(cut('Table 11 | Comparative', 'Figure 14 |')); assert t11[-1] == (956, [[269, 99, 588]]) and f'{588 / 956:.1%}' == '61.5%'; says('588 of 956, or 61.5%')
assert slips(cut('Table 13 | Comparative', 'Table 14 |')) == [(836, 832), (662, 661), (410, 406)]; says('836, 662 and 410', '832, 661 and 406')
t13 = rows(cut('Table 13 | Comparative', 'Table 14 |'), 2); assert (30, [[8, 22, 0], [16, 14, 0]]) in t13 and f'{1703 / 2837:.1%}' == '60.0%' and f'{2198 / 2837:.1%}' == '77.5%'; says('8 of 30 cases', '11 to 12 and 2 to 4'); assert sorted((g[0][0], g[0][1]) for n, g in t13 if g[0][0] < g[0][1]) == [(2, 4), (8, 22), (11, 12)]; assert f'{1986 / 3170:.2%}' == '62.65%' and 1986 / 3170 < .6265; says('62.65%', '62.6%')
t9 = rows(cut('Table 9 | Agentic', 'Table 10 |')); assert t9[-1] == (869, [[536, 159, 174]]) and f'{536 / 869:.1%}' == '61.7%' and f'{126 / 184:.1%}' == '68.5%'; says('wins 61.7% and loses 18.3%', '68.5%')
assert f'{13649 / 10453:.2f}' == '1.31' and f'{1526 / 1308 - 1:.0%}' == '17%'; says('\\approx 1.31$$', '\\approx 1.17$$', '31% more tokens', '17% more')
assert [round(100 * v / 30) for v in (4, 14, 20, 21, 22, 24)] == [13, 47, 67, 70, 73, 80]; says('solved 67% of 30 tasks', 'Opus 4.5 solved 70%'); assert f'{1986 / 3067:.0%}' == '65%' and f'{16 / 27:.0%}' == '59%'
assert [round(100 * v / 85) for v in (44, 33)] == [52, 39] and 85 - 44 - 33 == 8 and f'{8 / 85:.1%}' == '9.4%'; says('44 and 33 people', 'would be 9.4%')     # the survey
assert f'{100 * 1986 / 3170:.4f}' == '62.6498'; says('62.6498')
print('part 14: all equations and numbers hold')
