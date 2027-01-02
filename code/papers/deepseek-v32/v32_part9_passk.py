"""Part 9: pass@k. What independent tries of equal tasks would give, what Table 5 says, and which task mixes fit Table 5."""
import itertools, random
from math import comb
from common import Log, save

log = Log('v32_part9_passk')
T5 = {'V3.2-Exp': (12, 18, 26), 'Sonnet 4.5': (34, 47, 62), 'Gemini 3.0 Pro': (51, 65, 74), 'GPT-5-Thinking': (62, 75, 82)}
passk = lambda p, k: 1 - (1 - p) ** k

log('== The filter "at least one pass in 100 tries" (independent tries)')
log('chance of one try    task is kept')
keep = {p: passk(p, 100) for p in (0.0, 0.0001, 0.001, 0.01, 0.03, 0.05, 0.1)}
for p, v in keep.items():
    log(f'{p:<21.2%}{v:.1%}')
lim = 1 - 0.05 ** (1 / 100)
log(f'0 passes in 100 tries still allows a true chance up to {lim:.2%} (95% bound)')

log()
log('== Table 5 against equal, independent tasks')
log('model              pass@1   pass@2: paper / formula   pass@4: paper / formula')
rows = {}
for m, (a, b, c) in T5.items():
    e2, e4 = 100 * passk(a / 100, 2), 100 * passk(a / 100, 4)
    rows[m] = [a, b, c, e2, e4]
    log(f'{m:<19}{a:>4}%{b:>12}% / {e2:.1f}%{c:>19}% / {e4:.1f}%')

log()
log('== Which mixes of 50 tasks fit, if each task was tried exactly 4 times? (our assumption)')
log('model              never solved   solved 1 to 3 times   solved 4 of 4   mixes that fit')


def near(x, pct):
    return abs(100 * x - pct) <= 0.5 + 1e-9


mix = {}
for m, (a, b, c) in T5.items():
    fits = []
    for n0 in range(51):
        if not near((50 - n0) / 50, c):
            continue
        for n1 in range(51 - n0):
            for n2 in range(51 - n0 - n1):
                for n3 in range(51 - n0 - n1 - n2):
                    n4 = 50 - n0 - n1 - n2 - n3
                    n = (n0, n1, n2, n3, n4)
                    p1 = sum(j * x for j, x in enumerate(n)) / 200
                    p2 = sum((1 - comb(4 - j, 2) / 6) * x for j, x in enumerate(n)) / 50
                    if near(p1, a) and near(p2, b):
                        fits.append(n)
    mix[m] = fits
    rng = lambda v: f'{min(v)}' if min(v) == max(v) else f'{min(v)} to {max(v)}'
    log(f'{m:<19}{rng([f[0] for f in fits]):>12}{rng([sum(f[1:4]) for f in fits]):>22}{rng([f[4] for f in fits]):>16}{len(fits):>17}')
log('equal tasks with GPT-5-Thinking\'s 62%: 1 task never solved, 7 solved 4 of 4 (average)')
eq = [50 * comb(4, j) * 0.62 ** j * 0.38 ** (4 - j) for j in range(5)]
assert round(eq[0]) == 1 and round(eq[4]) == 7

log()
log('== How sure is a score from 50 tasks? (95% range)')
for m, (a, _, _) in T5.items():
    log(f'{m:<19}{a}% give or take {196 * (a / 100 * (1 - a / 100) / 50) ** 0.5:.0f} points (one try for each task)')
save('v32_part9_passk', dict(keep={str(k): v for k, v in keep.items()}, limit=lim, table5=rows, mix=mix, equal=eq))
