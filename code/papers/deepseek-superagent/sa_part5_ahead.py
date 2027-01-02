"""Our simulation: work that starts before anybody asks. A bug report comes in. With chance p, people will want a fix; they ask 30 minutes later
on average. The fix takes 20 minutes. Timers only.   python sa_part5_ahead.py"""
import random
from common import Log, save
log = Log('sa_part5_ahead')
WORK, ASK, N = 20.0, 30.0, 20000       # minutes of agent work, mean minutes until somebody asks, reports for each row


def run(p, seed=0):
    rng = random.Random(seed); wait_normal = wait_ahead = spent = wanted = 0.0
    for _ in range(N):
        spent += WORK                                   # acting ahead works on every report
        if rng.random() < p:
            wanted += 1; ask = rng.expovariate(1 / ASK)
            wait_normal += WORK                         # start when asked: people wait for the whole work
            wait_ahead += max(0.0, WORK - ask)          # start at once: only the rest of the work is left
    return wait_normal / wanted, wait_ahead / wanted, spent / wanted


log('Our simulation: a fix takes 20 minutes. If people want it, they ask 30 minutes after the report on average.')
log('')
log(f'  {"wanted":>7}{"wait, start when asked":>24}{"wait, start at once":>21}{"work for each wanted fix":>26}')
rows = []
for p in (1.0, 0.5, 0.25, 0.1):
    a, b, c = run(p); rows.append([p, a, b, c]); log(f'  {p:7.0%}{a:20.1f} min{b:17.1f} min{c:22.0f} min')
save('sa_part5_ahead', dict(work=WORK, ask=ASK, rows=rows))
