"""Checks each equation and number of Part 15. Usage: python test_part15.py"""
import math
from testlib import Page, load
from v41_part15_teams import JOB, READ, WRITE, cost, critical, team
p = Page('15'); says = p.says; d = load('v41_part15_teams'); c = load('v41_read_curves')
assert (READ, WRITE) == (10000, 50) and JOB['reports'][:3] == (30000, 42000, 237) and cost(JOB['reports']) == 3 + 840 + 237 == 1080; says('= 1{,}080')
t, way = critical(JOB); assert way == ['plan', 'reports', 'review'] and round(t / 60) == 26 and round(sum(map(cost, JOB.values())) / 60) == 41 and t == d['critical']; says('all events: 41 minutes', 'That is 26 minutes')
faster = dict(JOB, parser=(0, 0, 1, ['plan'])); assert critical(faster)[0] == t; split = dict(JOB, reports=(0, 0, 540, ['plan'])); assert critical(split) == (1060, ['plan', 'parser', 'review']) and round(1060 / 60) == 18; says('= 1{,}060')
assert [round(team(k)) for k in (2, 4, 5, 6, 8, 16, 24)] == [88, 66, 64, 64, 67, 92, 121] and team(0) == 140 and team(1) == 144 and min(range(1, 50), key=team) in (5, 6) and 5 < math.sqrt(120 / 4) < 6; says('| Minutes | 88 | 66 | 64 | 64 | 67 | 92 | 121 |', '20 + 120 = 140$$ minutes')
assert f'{100 * 155 / 516:.2f}' == '30.04' and f'{100 * 105 / 515:.2f}' == '20.39' and round(d['z'], 1) == 3.6 and round(d['z'] / 3 ** .5, 1) == 2.1 and round(100 * (155 / 516 - 105 / 515), 1) in (9.6, 9.7); says('30.04% and the single agent 20.39%', 'lead of 9.7 points would be 3.6 times', 'be about 2.1 times')
for k in ('10: ProgramBench', '10: FrontierSWE v2'): assert all(a > b for a, b in zip(c[k]['teams'], c[k]['single']))
v = c['10: ProgramBench']; assert v['teams'][4] < v['teams'][3] and v['single'][4] < v['single'][3]; says('go down a little from 8 to 12 hours')
says('120 that can be shared', r'\frac{120}{k}', '30,000 tokens read, 42,000 written, and 237 seconds', '+ 237 = 3 + 840 + 237')
import math as _m; e1, e2 = (100 * _m.sqrt(a / n * (1 - a / n) / n) for a, n in ((155, 516), (105, 515))); assert (f"{e1:.2f}", f"{e2:.2f}", f"{_m.hypot(e1, e2):.2f}") == ("2.02", "1.78", "2.69") and 172 * 3 == 516; says("155 successes in 516 tries, and 105 in 515", "2.02 and 1.78 points", r"\approx 2.69", "ends at 1,540", "700, 1,180 and 400 seconds"); assert 100 + 1080 + 360 == 1540
says('100 + 600 + 360')
says('only the 172 tasks', 'about 2.1 times its error')
p.done()
