"""Our simulation of a watchdog. 600 workers start on a task. Some crash, some fall into a loop: alive, busy, and getting nowhere.
Check 1 asks "is the process alive?". Check 2 also asks "did anything new happen since my last visit?".
Timers only, and the progress signal is perfect here. The essay lets a model judge progress.   python sa_part6_watchdog.py"""
import random
from common import Log, save
log = Log('sa_part6_watchdog')
N, LENGTH = 600, 120.0         # workers, minutes of one run


def run(every, progress, seed=0):
    rng = random.Random(seed); lost = []; missed = 0
    for i in range(N):
        kind = ('healthy', 'healthy', 'healthy', 'healthy', 'crash', 'loop')[i % 6]
        if kind == 'healthy': continue
        t = rng.uniform(0, LENGTH / 2); visit = (int(t / every) + 1) * every          # the first visit after the trouble starts
        if kind == 'loop' and progress: visit += every                                 # it needs two visits with no news in between
        if kind == 'loop' and not progress: missed += 1; lost.append(LENGTH - t)        # alive, so nobody looks
        else: lost.append(visit - t)
    return missed, sum(lost) / len(lost)


log(f'Our simulation: {N} workers, {N // 6} crash and {N // 6} get stuck in a loop. Timers only.')
log('')
log(f'  {"visit every":>12}{"stuck, never found":>21}{"lost time":>12}   |{"never found":>13}{"lost time":>12}')
log(f'  {"":>12}{"only: is it alive?":>33}   |{"also: any progress?":>25}')
rows = []
for every in (1, 5, 10, 20, 30):
    a, b = run(every, False), run(every, True); rows.append([every, *a, *b])
    log(f'  {every:8d} min{a[0]:21d}{a[1]:8.1f} min   |{b[0]:13d}{b[1]:8.1f} min')
save('sa_part6_watchdog', dict(n=N, length=LENGTH, rows=rows))
