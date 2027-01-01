"""Part 8: why "occasionally able" is enough. A toy of reinforcement learning with one yes-or-no habit.
The model has one number, x. It uses tools inside its thinking with probability p = 1 / (1 + e^-x). Reward: 1 if it does, 0 if not.
Each step: GROUP tries, the group average is the baseline (as in GRPO), and the gradient of log p moves x. Real random tries, not the average."""
import math, random, statistics as st
from common import Log, save

log = Log('v32_part8_cold')
GROUP, LR, STEPS, RUNS = 16, 1.0, 3000, 200


def run(p0, seed):
    """Steps until the habit is used in 90 of 100 tries, or None."""
    rng, curve = random.Random(seed), []
    if p0 == 0:
        return None, [0.0] * (STEPS + 1)               # never tried, never rewarded: nothing to learn from
    x = math.log(p0 / (1 - p0)); done = None
    for t in range(STEPS + 1):
        p = 1 / (1 + math.exp(-x)); curve.append(p)
        if done is None and p >= 0.9:
            done = t
        tries = [rng.random() < p for _ in range(GROUP)]
        mean = sum(tries) / GROUP
        x += LR * sum((r - mean) * (r - p) for r in tries) / GROUP      # advantage x slope of log-probability, averaged
    return done, curve


log(f'{GROUP} tries a step, {RUNS} runs, at most {STEPS:,} steps')
log()
log('start p   a group has at least   median steps   runs that')
log('          one good try           to p = 0.9     got there')
rows, curves = [], {}
for p0 in (0.0, 0.0001, 0.001, 0.01, 0.05, 0.2):
    out = [run(p0, s) for s in range(RUNS)]
    ok = [d for d, _ in out if d is not None]
    hit = 1 - (1 - p0) ** GROUP
    med = st.median([d if d is not None else STEPS + 1 for d, _ in out])
    rows.append([p0, hit, med if med <= STEPS else None, len(ok)])
    curves[str(p0)] = [st.mean(c[t] for _, c in out) for t in range(0, STEPS + 1, 50)]
    log(f'{p0:<10.4f}{hit:>14.2%}{(f"{med:,.0f}" if med <= STEPS else "over 3,000") if p0 else "never":>20}{len(ok):>8} of {RUNS}')
save('v32_part8_cold', dict(group=GROUP, steps=STEPS, runs=RUNS, rows=rows, curves=curves))
