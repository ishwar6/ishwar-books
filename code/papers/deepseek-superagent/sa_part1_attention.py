"""Our simulation: one person looks after N agent sessions. Each session works alone for a while, then needs the person for a while.
A session that needs the person waits until the person is free. How many tasks are finished in an hour?
No model is called. The times are our choice, and they say nothing about real people.   python sa_part1_attention.py"""
import heapq, random
from common import Log, save
WORK, CARE, HOURS = 8.0, 2.0, 200      # minutes alone, minutes with the person (means), length of a run


def run(n, care=CARE, seed=0):
    """Each session: work alone (random, mean WORK), then wait for the person, then take `care` minutes (random) of them."""
    rng, end = random.Random(seed), HOURS * 60
    ready = [(rng.expovariate(1 / WORK), i) for i in range(n)]      # when each session next needs the person
    heapq.heapify(ready)
    free = busy = waited = 0.0; done = served = 0
    while True:
        t, i = heapq.heappop(ready)
        start = max(t, free)
        if start >= end: break
        took = rng.expovariate(1 / care)
        waited += start - t; served += 1; busy += min(took, end - start); free = start + took
        done += free <= end                                 # only what is finished in time counts
        heapq.heappush(ready, (free + rng.expovariate(1 / WORK), i))
    return done / HOURS, busy / end, waited / served


def table(care):
    rows = []
    for n in range(1, 13):
        R = [run(n, care, s) for s in range(5)]
        rows.append([n] + [sum(r[k] for r in R) / 5 for k in range(3)] + [60 * min(n / (WORK + care), 1 / care)])
    return rows


if __name__ == '__main__':
    log = Log('sa_part1_attention')
    log('Our simulation: timers only. The times are our choice, not a measurement of people.')
    out = {}
    for care in (2.0, 4.0):
        log('')
        log(f'== {WORK:.0f} minutes alone, then {care:.0f} minutes with the person (means).  Knee: ({WORK:.0f} + {care:.0f}) / {care:.0f} = {(WORK + care) / care:.0f} sessions')
        log(f'  {"sessions":>9}{"tasks/hour":>12}{"upper limit":>13}{"person busy":>13}{"a session waits":>17}')
        out[f'{care:.0f}'] = rows = table(care)
        for n, x, b, w, top in rows:
            if n in (1, 2, 3, 4, 5, 6, 8, 10, 12): log(f'  {n:9d}{x:12.1f}{top:13.1f}{b:13.0%}{w:13.1f} min')
    save('sa_part1_attention', dict(work=WORK, rows=out))
