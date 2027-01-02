"""Checks each number of Part 6: kills a real process again, and works out the guard's delay. Usage: python test_part6.py"""
import os, subprocess, sys, tempfile, shutil
from checks import H, again, page, res
s, says = page(6)
with tempfile.TemporaryDirectory() as t:                                             # run the crash test again, in a copy
    for f in ('sa_part6_crash.py', 'common.py'): shutil.copy(os.path.join(H, f), t)
    os.makedirs(os.path.join(t, 'results')); o = subprocess.run([sys.executable, os.path.join(t, 'sa_part6_crash.py')], capture_output=True, text=True, check=True).stdout
assert o.count('exit code -9') == 2 and o.count('starts at step 7, finished 4 steps') == 1 and '16 for a task of 10' in o and '10 for a task of 10' in o
assert res('sa_part6_crash') == {'memory': [6, 10], 'database': [6, 4]}; says('begins again at step 1. With notes in a database, it begins at step 7', 'after step 6', 'went on at step 7', 'does ten steps')
N = 20000; V = 20; crash = sum((i + .5) * V / N for i in range(N)) / N               # trouble at any moment between two visits
assert abs(crash - V / 2) < 1e-9 and crash + V == 30 and (10 + 30) / 2 == 20; says('crash costs 10 minutes and a loop costs 30', '(10 + 30) / 2 = 20$$', '\\frac{3V}{2}')
d = res('sa_part6_watchdog'); assert d['n'] == 600 and d['length'] == 120 and [r[0] for r in d['rows']] == [1, 5, 10, 20, 30]
says('simulated 600 workers. Of these, 100 crash and 100 fall', 'over the 200 bad cases', 'V / 2 on average, and a loop for 3V / 2', '\\frac{V}{2} \\qquad', 'comes every 10 minutes. Three crashes and one loop')
for v, lost, a, missed, b in d['rows']: assert lost == 100 and missed == 0 and abs(b - v) < .5 + .03 * v and abs(a - (45 + v / 4)) < 1.5
assert 3 * 5 + 15 == 30; says('3 \\times 5 + 15 = 30$$'); says('fell by about 60%')
assert d == again('sa_part6_watchdog')                                          # the whole script, played again
print('part 6: all checks passed')
