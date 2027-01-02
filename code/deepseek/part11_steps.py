"""Part 11: two small simulations of an agent. No model runs here.

1. The time of six tool calls. Each turn starts (4 s), writes its calls (1 s each), then waits for its tools (2 s, all at once).
   The tools are real threads that sleep; the clock runs 20 times faster, and the times below are scaled back.
2. The chance to finish a task of n steps, when each step is right with chance 0.95. 200,000 tasks for each line.
Run: python part11_steps.py
"""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import Log, save

log = Log('part11_steps')
START, WRITE, TOOL, FAST = 4, 1, 2, 20
NAMES = 'find, read a, read b, read c, edit, test'
PLANS = {  # call -> the calls whose results it needs
    'no call needs another': {i: [] for i in range(6)},
    'find, 3 reads, edit, test': {0: [], 1: [0], 2: [0], 3: [0], 4: [1, 2, 3], 5: [4]},
    'every call needs the last': {i: [i - 1] if i else [] for i in range(6)},
}


def turns_of(needs):
    """Each turn asks for every call whose inputs are ready."""
    done, turns = set(), []
    while len(done) < len(needs):
        ready = [c for c in needs if c not in done and set(needs[c]) <= done]
        turns.append(ready); done |= set(ready)
    return turns


def play(turns):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        for calls in turns:
            time.sleep((START + WRITE * len(calls)) / FAST)
            list(pool.map(lambda _: time.sleep(TOOL / FAST), calls))
    return (time.perf_counter() - t0) * FAST


log('Six tool calls: start 4 s, write 1 s for each call, tools 2 s')
log(f'{"what depends on what":<28}{"turns":>6}{"formula":>9}{"measured":>10}')
calls = []
for name, needs in PLANS.items():
    turns = turns_of(needs)
    formula = len(turns) * (START + TOOL) + len(needs) * WRITE
    got = play(turns)
    calls.append(dict(name=name, turns=len(turns), formula=formula, measured=got))
    log(f'{name:<28}{len(turns):>6}{formula:>7} s{got:>8.1f} s')

log('')
log('A task of n steps, each right with chance 0.95 (200,000 tasks)')
log('"check": a check finds 80% of the wrong steps and gives one more try')
log(f'{"n":>4}{"no check":>11}{"0.95^n":>9}{"with check":>13}{"0.988^n":>10}')
rng = np.random.default_rng(0)
P, FIND, TASKS = 0.95, 0.80, 200_000
steps = []
for n in (1, 5, 10, 20, 50):
    first = rng.random((TASKS, n)) < P
    again = (rng.random((TASKS, n)) < FIND) & (rng.random((TASKS, n)) < P)
    plain, checked = first.all(1).mean(), (first | again).all(1).mean()
    q = P + (1 - P) * FIND * P
    steps.append(dict(n=n, plain=float(plain), plain_formula=P ** n, checked=float(checked), checked_formula=q ** n))
    log(f'{n:>4}{plain:>11.1%}{P ** n:>9.1%}{checked:>13.1%}{q ** n:>10.1%}')
save('part11_steps', dict(calls=calls, steps=steps, q=P + (1 - P) * FIND * P))
