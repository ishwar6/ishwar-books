"""Checks each number of Part 2: runs the simulation again. Usage: python test_part2.py"""
from checks import page, res
from superagent_sim import SEEDS, morning, pct, run_single, run_two_level
s, says = page(2); d = res('sa_part2_morning')
ms = [morning(k) for k in SEEDS]; assert all(len(m) == 300 and sum(x['kind'] == 'request' for x in m) == 20 for m in ms); says('300 messages, and 20 of them ask for work', 'The one hour is our choice')
one, two = [run_single(morning(k)) for k in SEEDS], [run_two_level(morning(k), True) for k in SEEDS]
f = lambda R: [f'{pct([x for r in R for x in r["minutes"]], q):.1f}' for q in (.5, .95)]
assert f(one) == ['20.2', '36.4'] and f(two) == ['3.5', '4.3']
c = [round(sum(r['calls'] for r in R) / 5) for R in (one, two)]; assert c == [184, 367] and round(c[1] / c[0]) == 2
says('needs 20.2 minutes for the middle task, and Router and Workers need 3.5', '367 model calls in place of 184', '3.5 minutes in place of 20.2, for twice as many')
work = [x['work'] / 60 for m in ms for x in m if x['kind'] == 'request']; S = sum(work) / len(work)
assert f'{S:.2f}' == '3.16' and 2 <= min(work) and max(work) <= 4 and round(20 * S) == 63 and f'{20 / 44:.2f}' == '0.45' and f'{20 / 44 * S:.1f}' == '1.4'
t = [x['t'] / 60 for m in ms for x in m if x['kind'] == 'request']; assert 1 <= min(t) and max(t) <= 45
says('need 3.16 minutes each on average', 'L = \\lambda \\, S\n', '63 minutes of work for 44 minutes', '0.45 \\times 3.16 \\approx 1.4$$', '$$S = 3.16$$', '= 20 / 44 \\approx 0.45$$')
caps = {k: f([run_two_level(morning(x), True, k) for x in SEEDS]) for k in (1, 2, 3, 4)}
assert caps[1] == ['16.2', '31.7'] and caps[2] == ['4.2', '7.3'] and caps[3] == ['3.6', '5.5'] and caps[4] == ['3.6', '4.4']
assert [[f'{x:.1f}' for x in r[1:]] for r in d['caps'][:4]] == list(caps.values())
assert 30 / 60 * 6 == 3; says('0.5 \\times 6 = 3$$'); says('4.4 minutes and not 4.3', 'has three places unless you change the setting', '30 tasks in an hour, and each needs 6 minutes')
for n, R in (('one session does all', one), ('Router and Workers', two)): assert d['designs'][n]['minutes'] == sorted(x for r in R for x in r['minutes'])      # the curve of the chart
print('part 2: all checks passed')
