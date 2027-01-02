"""Checks each number of Part 7: the ratios of the essay's table, and our simulation again. Usage: python test_part7.py"""
from checks import page, res
from superagent_sim import SEEDS, morning, pct, run_single, run_two_level
s, says = page(7)
says('| Super-agent | 12.4 | 15.7 | 23.2 million |', '| Without pass-through | 12.6 | 15.5 | 31.8 million |', '| One session, neutral | 20.4 | 29.5 | 6.1 million |', '| One session, delegation-first | 13.8 | 29.0 | 10.8 million |', '23.23, 31.77, 6.05 and 10.82 million')
assert round((1 - 12.4 / 20.4) * 100) == 39 and round((1 - 12.4 / 13.8) * 100) == 10; says('needs 39% less time', 'only 10% less', 'it was 10%')
assert f'{23.23 / 6.05:.2f}' == '3.84' and f'{23.23 / 10.82:.2f}' == '2.15' and round((31.8 / 23.2 - 1) * 100) == 37; says('23.23 / 6.05 = 3.84$$', '23.23 / 10.82 = 2.15$$', '31.8 / 23.2 - 1 = 37\\%')
good, bad = [run_two_level(morning(k), True)['minutes'] for k in SEEDS], [run_single(morning(k))['minutes'] for k in SEEDS]
f = lambda n: [f'{pct([x for k in range(5) for x in (bad[k] if k >= 5 - n else good[k])], q):.1f}' for q in (.5, .95)]
assert f(0) == ['3.5', '4.3'] and f(1) == ['3.7', '28.1']; says('from 4.3 to 28.1 minutes', '= \\frac{1}{5} = 20\\% \\; > \\; 5\\%')
T = res('sa_part7_tail')['rows']; assert [[f'{x:.1f}' for x in r[1:3]] for r in T] == [f(n) for n in range(6)] and [r[0] for r in T] == list(range(6))
assert all(abs(r[3] - max(x for k in range(5) for x in (bad[k] if k >= 5 - r[0] else good[k]))) < 1e-9 for r in T)
says('holds 20% of the tasks. The p95 cuts off the slowest 5%', '12.4 minutes for the middle task, 15.7 for the p95', '20.4 and 29.5', 'middle, 13.8, and a bad p95, 29.0', '15.7 against 29.0 minutes', 'Why are 12.4 and 13.8 so close, while 15.7 and 29.0')
t = [1.0] * 980 + [100.0] * 20; assert pct(t, .95) == 1 and pct(t, .99) == 100; says('holds 2% of the tasks', 'run a test 50 times', 'has 20 tasks, and you put all 1,000 times', '18 of the 20 tasks of the bad run are slower than every good task', 'takes 1 minute, and each task of the bad run takes 100'); assert 1 / 50 == .02      # the exercise
says('12.6 and 12.4 minutes are nearly the same', 'about 30% more decisions', 'about minute 50')
b4 = bad[4]; assert sum(x > max(v for g in good[:4] for v in g) for x in b4) == 18 and len(b4) == 20
print('part 7: all checks passed')
