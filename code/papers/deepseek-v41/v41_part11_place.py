"""Part 11: who decides where a new sandbox runs? 200 machines with room for 40 each, 16 planners that do not talk to each other, 7,000 running sandboxes that
end and are replaced. Each planner sees the machines as they were a while ago, and picks the emptiest of 5 random ones. A machine may say no if it is full.
We also build a task check: a test suite must fail before the repair and pass after it. All sizes are our examples."""
import numpy as np
from common import Log, save

NODES, ROOM, PLANNERS, LIVE = 200, 40, 16, 7000


def run(delay, check, seed=0, steps=400, per_step=320):
    """delay: how many steps old the planners' view is. check: machines refuse when they are full."""
    g = np.random.default_rng(seed); load = np.zeros(NODES, int)
    for _ in range(LIVE): load[g.choice(np.flatnonzero(load < ROOM))] += 1
    views = [load.copy()] * delay; over = refused = placed = 0; worst = 0; shots = []
    for s in range(steps):
        where = np.repeat(np.arange(NODES), load); gone = g.choice(where, per_step, replace=False); load = load - np.bincount(gone, minlength=NODES); seen = views[0]
        for _ in range(per_step // PLANNERS):
            for p in range(PLANNERS):
                while True:
                    c = g.integers(0, NODES, 5); n = c[seen[c].argmin()]
                    if check and load[n] >= ROOM: refused += 1; continue
                    load[n] += 1; placed += 1; break
        views = (views + [load.copy()])[1:]; assert load.sum() == LIVE
        over += (load > ROOM).sum() / NODES / steps; worst = max(worst, load.max())
        if s in (0, 20, 60, 399): shots.append(load.tolist())
    return {'over': float(over), 'worst': int(worst), 'refused': refused / placed, 'shots': shots}


TASK = 'def mean(v): return sum(v) / (len(v) - 1)'; FIX = 'def mean(v): return sum(v) / len(v)'
TESTS = {'mean of 2, 4, 6 is 4': lambda f: f([2, 4, 6]) == 4, 'mean of 5, 5 is 5': lambda f: f([5, 5]) == 5, 'mean of 0, 0, 0 is 0': lambda f: f([0, 0, 0]) == 0}


def check_task():
    out = {}
    for n, t in TESTS.items():
        r = []
        for src in (TASK, FIX): e = {}; exec(src, e); r.append(bool(t(e['mean'])))
        out[n] = {(False, True): 'fail-to-pass', (True, True): 'pass-to-pass'}.get(tuple(r), 'useless')
    return out


if __name__ == '__main__':
    log, out = Log('v41_part11_place'), {}
    log(f'{NODES} machines x {ROOM} places, {LIVE:,} running sandboxes, {PLANNERS} planners'); log(f'{"what the planners see":30}{"machines may refuse":>21}{"overfull machines":>19}{"fullest machine":>17}{"refused for each placed":>25}')
    for name, d in (('the state of the last step', 1), ('the state of 5 steps ago', 5), ('the state of 20 steps ago', 20)):
        for c in (False, True):
            r = run(d, c); out[f'{d} {c}'] = r; log(f'{name:30}{"yes" if c else "no":>21}{100 * r["over"]:>18.1f}%{r["worst"]:>17}{r["refused"]:>25.3f}')
    t = check_task(); log('a small repair task, its tests before and after the repair:'); [log(f'  {k:24}{v}') for k, v in t.items()]; save('v41_part11_place', {'runs': out, 'task': t})
