"""Checks the pages of Part 5. Usage: python test_part5.py"""
from math import sqrt
import re, statistics as st
from testlib import OUT, Page
p = Page('part5'); says = p.says
assert round((.95 + .9 + .85 + .1) / 4, 2) == .7 and round((.9 + .8 + .1) / 3, 3) == .6; says('/ 4 = 0.70$$', '/ 3 = 0.600')
log = next(t for f, t in OUT.items() if 'part5_' in f)
rows = [l.split() for l in log.splitlines() if re.match(r'\s*\d+ .*\(\s*\d+, \d+\)', l)]; assert len(rows) == 40
top, best = [float(r[-5]) for r in rows], [max(map(float, r[-10:-7])) for r in rows]
assert abs(st.mean(top) - .601) < .0006 and abs(st.mean(best) - .789) < .0006 and round(st.stdev(top), 3) == .293 and round(st.stdev(top) / sqrt(40), 3) == .046 and round(.293 / sqrt(160), 3) == .023
says('a mean of 0.601 and a standard deviation of 0.293', r'\frac{0.293}{\sqrt{40}} = 0.046', r'0.293 / \sqrt{160} = 0.023', 'gets 0.789')
assert round(.601 - .555, 3) == .046 and round(2 / sqrt(1000), 3) == .063 and round(1.96 * .063, 2) == .12 and round(7.7 - 6.1, 1) == 1.6 and round((.9 + .8) / 2, 3) == .85 and round(.85 - .6, 3) == .25 and 4000 * 90 == 360000 == 100 * 3600; says('is also 0.046', r'2 / \sqrt{1000} = 0.063', r'1.96 \times 0.063 = 0.12', '7.7 - 6.1 = 1.6', 'a mean of 0.850, so one ambiguous click costs 0.250', 'by 1.2 to 2.2 points', r'= 360{,}000$$ seconds, which is 100 hours')
import json, os; from testlib import H
fig = json.load(open(os.path.join(H, 'results', 'figs_part5.json')))['p5_ratings']; assert 'OVIS, SAM: 7.7' in fig and 'OVIS, SAM, single output: 7.2' in fig and 'IBD, SAM: 8.3' in fig and 'IBD, RITM: 7.1' in fig
def F(P, R): return 2 * P * R / (P + R)
assert round(F(.6, .9), 2) == .72 and round(F(.45, .9), 2) == .6; says('1.50 = 0.72', '1.35 = 0.60')
best4 = (.97, .82, .66, .4); rec = [sum(b >= t / 100 for b in best4) / 4 for t in range(50, 100, 5)]; assert round(sum(rec) / 10, 3) == .525; says('AR = 0.525')
assert round((51 + 50 * 2 / 3) / 101, 3) == .835 and round(100 * 900 / 12288, 1) == 7.3; says('it prints 0.835', '7.3%')
assert round(.746 - .5046, 3) == .241 and round(.79118 - .55542, 3) == .236 and round(.78897 - .60134, 3) == .188; says('0.241, 0.236 and 0.188')
assert round(.5 + .5 * 2 / 3, 3) == .833 and round(2 / 3, 3) == .667; says('= 0.833', 'the AP is 0.667')
assert 64 * 64 * 3 == 12288 and round(59.3 - 54.9, 1) == 4.4 and round(51 - 46.5, 1) == 4.5 and round(46.6 - 44.7, 1) == 1.9; says('12,288', '4.5 points on COCO but only 1.9')
assert round(4 * .6 - 4 * .4, 1) == .8 and round(.823 - .808, 3) == .015; says('= 0.8$$', 'adds 0.015')
assert round(100 * 102 / (102 + 1129), 1) == 8.3 and round(100 * 10.2 / 1139.2, 1) == .9; says(r'= 8.3\%$$', 'only 0.9%')
says(r'/ 2 = (2, 1)')
assert max(.2, .9, .6) == .9; says('IoUs 0.20, 0.90 and 0.60', 'the best IoU, 0.90')
says('by 1.2 to 2.2 points', 'to 0.823', '101 recall levels, from 0 to 1', 'only about 0.5 lower', 'The mean of 1,000 marks', 'not 64 × 64', '0.95, 0.90, 0.85 and 0.10', '35, then 15, then 3', 'at most 9 points', 'people for 7 of them', '1.0 up to recall 0.5')
p.done(.241, .236, .188, 15000, 360000, 150, .525, 12288, 4.4, .45, 1.35, 4.5, .077, .835, 101, 7.3, .293, .023, .063, 2026, lines=[l for b in re.findall(r'```text\n(.*?)```', p.s, re.S) for l in b.splitlines() if re.fullmatch(r'[\d ]+', l) or '# object' in l or re.match(r' *(1 tv|9 stop|35 cell)', l)])
for l in re.findall(r'^ *(?:1 tv|9 stop|35 cell).*$', p.s, re.M): assert ' '.join(l.split()) in ' '.join(log.split()), l
