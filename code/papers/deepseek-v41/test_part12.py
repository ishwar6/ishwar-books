"""Checks each equation and number of Part 12. Usage: python test_part12.py"""
import math
from testlib import Page, load
from v41_part12_dial import BMIN, CMAX, K0, LN, P, S, TAU, best, formula, k, r_len, solve
p = Page('12'); says = p.says; c = load('v41_read_curves'); f = load('v41_part12_dial')['fits']
# Equations 9 and 10
assert (K0, BMIN, TAU, LN, CMAX) == (.3, 25, 30, 10000, .5) and 1.2 * 25 == TAU; assert [round(float(-r_len(10000, b)), 3) for b in (25, 50, 100)] == [.3, .13, .025] and r_len(10 ** 6, 25) == -.5; says('= 0.3$$. The fee is 0.3.', '= 0.13$$. The fee is 0.13.', '= 0.025$$. The fee is 0.025.')
a = [1 + r_len(l, 25) for l in (5000, 10000)]; assert [round(float(x), 2) for x in a] == [.85, .7] and round(float(a[0] - sum(a) / 2), 3) == .075; h = [round(float(1 + r_len(l, 100)), 3) for l in (5000, 10000)]; assert h == [.988, .975]; says('0.85 and 0.7', 'average is 0.775', '0.075 above', '0.988 and 0.975')
# Equations 13 to 17
for b in range(25, 101, 5): assert abs(best(b) - formula(b)) < 1; l = formula(b); assert abs(P / S * math.exp(-l / S) - k(b) / LN) < 1e-12
assert round(best(25)) == 9657 and round(best(50) - best(25)) == 5000 == S / TAU * 25 and round(best(40)) == 12657 and math.isclose(P / S, .00015); says('9,657 at effort 25', '5,000 more for each 25 steps', '= 0.00015', 'effort 40.')
# Figure 9
g = {n: c[n] for n in ('9: reasoning', '9: DeepSWE', '9: Terminal-Bench')}; t = {n: [x / v['tokens'][-1] for x in v['tokens']] for n, v in g.items()}; assert [round(1 / v[0], 1) for v in t.values()] == [2.7, 2.4, 5.0]; says('2.7 times for reasoning, 2.4 for DeepSWE and 5.0')
i, j = 4, 7; assert [(round(100 * min(v[g[n]["effort"].index(60):g[n]["effort"].index(80) + 1])), round(100 * max(v[g[n]["effort"].index(60):g[n]["effort"].index(80) + 1]))) for n, v in t.items()] == [(63, 85), (50, 61), (36, 62)]
says("63% to 85% for reasoning, 50% to 61% for DeepSWE, and 36% to 62%")
d = g['9: DeepSWE']; assert round(d['score'][2], 1) == 68.5 and round(d['score'][4], 1) == 66.2; says('68.5% at effort 40 to 66.2% at effort 60'); assert round(100 * f['9: reasoning']['r2']) == 96; says('explains 96%')
# Figures 11 and 12
q = c['11: DeepSWE, framework 1']['score']; assert 65 <= min(q) and max(q) <= 70; e = {n: v['score'] for n, v in c.items() if n[:2] == '12'}; down = {n: sum(y < x - .05 for x, y in zip(v, v[1:])) for n, v in e.items()}; print(down); assert len(e) == 8 and all(v > 0 for v in down.values()) and all(v[-1] > v[0] for v in e.values())
m, s = e['12: MathArena Apex 2025'], e['12: SimpleQA-Verified']; assert 25 <= m[0] < 26 and round(m[-1]) == 66 and 41.5 < min(s) and max(s) < 44; says('about 25% to 66%', 'between 42% and 44%')
assert f'{(.85 + .7 + .9875 + .975) / 4:.3f}' == '0.878' and round(6000 * math.log(.00015 * 10000 / .3)) == 9657; says('average is 0.878', r'\approx 9{,}657'); assert math.isclose(.3 * .5, .15); says('fees are 0.15 and 0.3', 'up to 60,000 tokens')
assert round(best(40) - best(25)) == 3000 == 15 * S / TAU and S / TAU == 200; says('3,000 more than at effort 25', '= 200$$ tokens', 'roughly 2.5×')
import math as _m; assert .9 * (1 - _m.exp(-1)) - .5 > 0 and 2 / 10000 > .9 / 6000; assert f"{load('v41_read_curves')['12: HLE-Text']['score'][-1]:.1f}" == '40.1'; says('near 40.1%', 'says 39.1%', 'zero is better than any short answer')   # with k0 = 2 and the limit 0.5, a long answer beats none
p.done()
