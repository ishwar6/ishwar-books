"""How often does a method that does nothing look like a gain? No model is trained: we draw test scores from a bell curve.

The numbers come from arXiv 2605.15394: 22 extra losses, and a spread of 1.68 points between seeds of the plain model (TURK)."""
import numpy as np
from common import Log, save

log = Log('g8_seeds')
SPREAD, LOSSES, GAIN, STUDIES = 1.68, 22, 2.5, 20000
# one-sided limits of Student's t for n-1 degrees of freedom: for 5%, and for 5% / 22 (Bonferroni)
T05 = {3: 2.920, 5: 2.132, 10: 1.833}
TBON = {3: 14.782, 5: 5.747, 10: 3.751}


def study(rng, n):
    """One paper that tries 22 useless losses, n seeds each. The plain model and every loss have the same true score, 0."""
    plain = rng.normal(0, SPREAD, (STUDIES, 1, n))
    extra = rng.normal(0, SPREAD, (STUDIES, LOSSES, n))
    d = extra - plain                       # gain of every loss, seed by seed
    mean = d.mean(2)
    t = mean / (d.std(2, ddof=1) / np.sqrt(n)) if n > 1 else None
    return mean, t


out = {'spread': SPREAD, 'losses': LOSSES, 'gain': GAIN, 'studies': STUDIES, 'rows': []}
log(f'{LOSSES} useless losses, seed spread {SPREAD} points, {STUDIES:,} invented papers, 5 random streams')
log('seeds | one loss gains 2.5+ | best of 22 gains 2.5+ | typical best gain | some p < 0.05 | some p < 0.05/22')
for n in (1, 3, 5, 10):
    runs = []
    for s in range(5):
        mean, t = study(np.random.default_rng(s), n)
        best = mean.max(1)
        runs.append([(mean >= GAIN).mean(), (best >= GAIN).mean(), np.median(best),
                     np.nan if t is None else (t.max(1) >= T05[n]).mean(), np.nan if t is None else (t.max(1) >= TBON[n]).mean()])
    r, sd = np.mean(runs, 0), np.std(runs, 0)
    row = dict(n=n, one=r[0], best=r[1], typical=r[2], p05=None if n == 1 else r[3], bonferroni=None if n == 1 else r[4], spread_of_best=sd[1])
    out['rows'].append({k: (float(x) if isinstance(x, (float, np.floating)) else x) for k, x in row.items()})
    log(f'{n:5d} | {r[0]:19.1%} | {r[1]:21.1%} | {r[2]:+17.2f} | {"-" if n == 1 else f"{r[3]:.1%}":>13} | {"-" if n == 1 else f"{r[4]:.1%}":>16}')
save('g8_seeds', out)
