"""Checks each formula and number of Part 13 from scratch. Usage: python test_part13.py"""
import math, os, random
from v4_part13_read import T6, T7, contest, margin
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part13.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
assert len(T6) == len(T7) == 22 and 22 * 6 == 132 and all(T6[k][5] == T7[k][5] for k in T6 if k in T7)             # both tables agree about V4-Pro-Max
top = lambda r: [i for i, v in enumerate(r) if v == max(x for x in r if x is not None)]
B = [top(r) for r in T6.values()]; assert sum(b == [5] for b in B) == 3 and sum(b[0] < 3 for b in B) == 17 and {k for k, r in T6.items() if top(r) == [5]} == {'LiveCodeBench', 'Codeforces', 'Apex Shortlist'}
O = [[v for v in r[3:] if v is not None] for r in T6.values()]; O = [o for o in O if len(o) > 1]; assert (sum(o[-1] == max(o) for o in O), len(O)) == (15, 19); says('17 of 22 tests', '15 of the 19 tests', '13 of 17', '13 of the 17'); A = [r[3:] for r in T6.values() if None not in r[3:]]; assert (sum(r[2] == max(r) for r in A), len(A)) == (13, 17)
m3 = lambda j: sum(T6[k][j] for k in ('MMLU-Pro', 'GPQA Diamond', 'HLE')) / 3; assert m3(5) > m3(3) > m3(4) and all(T6[k][5] > T6[k][3] for k in ('MMLU-Pro', 'HLE')) and T6['GDPval-AA'][5] == 1554 and sorted(v for v in T6['SWE Multilingual'] if v)[-3] == 76.2
q = T6['SimpleQA-Verified']; assert (q[5], max(q[3:5]), q[2]) == (57.9, 38.1, 75.6) and T7['SimpleQA-Verified'][2] == 34.1; says('57.9, the next open model 38.1, and Gemini 75.6', '57.9 against 34.1', '5.8, and then 5.2')
g = T6['GPQA Diamond']; assert (g[5], g[3]) == (90.1, 90.5) and .4 / 100 * 198 < 1 and abs(.2 / 100 * 500 - 1) < 1e-9 and (T6['SWE Verified'][5], T6['SWE Verified'][0]) == (80.6, 80.8)
se = math.sqrt(.901 * .099 / 198); assert f'{se:.4f}' == '0.0212' and f'{1.96 * se:.3f}' == '0.042' and f'{margin(90.1, 198):.1f}' == '4.2'; says('1.96 \\times 0.0212 \\approx 0.042')
random.seed(0); w = [sum(random.random() < .901 for _ in range(198)) / 198 for _ in range(20000)]; assert .93 < sum(abs(v - .901) < 1.96 * se for v in w) / 20000 < .97     # the 95%, by trying
assert abs(1.96 * math.sqrt(.8 * .2 / 100) - .0784) < 1e-4; says('1.96 \\times 0.04 \\approx 0.078')
p = math.comb(28, 10) / math.comb(32, 10); a, f = contest(4); assert f'{p:.3f}' == '0.203' and f'{1 - p:.0%}' == '80%' == f'{a:.0%}' and f'{f:.1f}' == '3.6'; says('1 - 0.203 \\approx 80\\%', '3.6 wrong tries')
n = [next((i for i, v in enumerate(random.sample([1] * 4 + [0] * 28, 10)) if v), None) for _ in range(40000)]; ok = [v for v in n if v is not None]; assert abs(len(ok) / 40000 - a) < .01 and abs(sum(ok) / len(ok) - f) < .06
h = T7['HMMT 2026 Feb']; assert h[3:] == [31.7, 94.0, 95.2] and h[2] == 94.8 and round(95.2 - 94, 1) == 1.2 and T7['SWE Verified'][3:5] == [73.6, 79.4]; says('from 31.7 to 94.0', 'only 1.2 more', '73.6 to 79.4', '94.8 against 95.2')
f = T7['SimpleQA-Verified']; assert f == [23.1, 28.9, 34.1, 45.0, 46.2, 57.9] and round(f[4] - f[3], 1) == 1.2 and round(f[5] - f[4], 1) == 11.7 and round(f[1] - f[0], 1) == 5.8 and round(f[2] - f[1], 1) == 5.2; says('from 23.1 without thinking to 34.1', 'High adds only 1.2', 'Max adds 11.7', 'which has 45.0')
assert max((r[5] - r[2], k) for k, r in T7.items() if None not in (r[2], r[5]) and r[5] < 100)[1] == 'SimpleQA-Verified' and T7['HLE'][4] == 34.5     # the quiz about Flash at Max
import json; d = json.load(open(os.path.join(H, 'results', 'v4_part13_read.json'))); assert d['gap']['HLE'][2] == 2158 and abs(d['gap']['HLE'][3] - 28.05) < .01 and d['open3'] == [13, 17]     # K2.6's 36.4 is for the text questions only
m = sum([.90, .85, .94, .90, .92, .82, .66, .59]) / 8; assert abs(m - .8225) < 1e-9 and m + .005 < .835 and T6['MRCR 1M'][5] == 83.5; says('eight points is 82.25', '0.82, 0.66, and 0.59')
C = math.comb; top, low = sum(k * C(31 - k, 3) for k in range(10)), sum(C(31 - k, 3) for k in range(10)); assert abs(top / low - contest(4)[1]) < 1e-9 and top * 28645 == 101892 * low and f'{101892 / 28645:.1f}' == '3.6'; says('101{,}892', '28{,}645')
out = open(os.path.join(H, 'results', 'v4_part13_read_stdout.txt')).read(); assert f'{contest(16)[0]:.3%}' == '99.988%' and '99.988% of the draws' in out and '100.0% of the draws' not in out and 'only if V4 also got' in out
lo, hi = max(90.1 - 4.2, 90.5 - 4.1), min(90.1 + 4.2, 90.5 + 4.1); assert f'{margin(90.5, 198):.1f}' == '4.1' and f'from {lo:.1f} to {hi:.1f}' == 'from 86.4 to 94.3' and 'overlap from 86.4 to 94.3' in json.load(open(os.path.join(H, 'results', 'sketches_13.json')))['rk13_margin']
says('V3.2-Speciale has 30.6')
assert [f'{k / 198:.1%}' for k in (178, 179, 180)] == ['89.9%', '90.4%', '90.9%'] and not {f'{k / 198:.1%}' for k in range(199)} & {'90.1%', '90.5%'} and 12 * 10 == 120; says('178 right answers give 89.9%, 179 give 90.4% and 180 give 90.9%', '12 problems with 10 points each')
print('part 13: all equations and numbers hold')
