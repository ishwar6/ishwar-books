"""Our simulation: why one bad run in five hides in the median and shows in the p95. Two kinds of run on the busy morning of Part 2:
the session delegates every task to a helper of its own, or it does every task itself. We pool five runs, as a test with five runs might.
Timers only; not DeepSeek's experiment.   python sa_part7_tail.py"""
from common import Log, save
from superagent_sim import SEEDS, morning, pct, run_single, run_two_level
log = Log('sa_part7_tail')
good = [run_two_level(morning(s), True)['minutes'] for s in SEEDS]
alone = [run_single(morning(s))['minutes'] for s in SEEDS]
log('Our simulation: 5 runs with 20 tasks each, all 100 times in one list. Timers only.')
log('')
log(f'  {"runs that do not delegate":<27}{"p50 min":>9}{"p95 min":>9}{"slowest":>9}')
rows = []
for bad in range(6):
    t = [x for k in range(5) for x in (alone[k] if k >= 5 - bad else good[k])]
    rows.append([bad, pct(t, .5), pct(t, .95), max(t)]); log(f'  {f"{bad} of 5":<27}{rows[-1][1]:9.1f}{rows[-1][2]:9.1f}{rows[-1][3]:9.1f}')
save('sa_part7_tail', dict(rows=rows))
