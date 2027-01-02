"""Part 5a: Elo from zero. The formula, one game by hand, two EQUAL models who get different ratings by luck,
and what the public arena snapshot of 9 November 2025 can and cannot tell apart.
Arena numbers: rating, 95% interval and votes, from the dataset lmarena-ai/leaderboard-dataset (config "text",
category "overall", publish date 2025-11-09), rounded to one decimal."""
import math, random
from common import Log, save

log = Log('v32_part5_elo')
random.seed(0)


def expected(a, b):
    """The expected score of a against b: the chance to win, if there are no draws."""
    return 1 / (1 + 10 ** ((b - a) / 400))


def update(a, b, score, K=32):
    """Player a won (score 1), drew (0.5) or lost (0). Return both new ratings."""
    step = K * (score - expected(a, b))
    return a + step, b - step


log('-- the formula, if there are no draws')
for gap in (0, 4, 100, 200, 400):
    log(f'rating gap {gap:>3}: the stronger one wins {expected(gap, 0):.1%} of the games')
log(f'1600 loses to 1400, K = 32: new ratings {update(1600, 1400, 0)[0]:.1f} and {update(1600, 1400, 0)[1]:.1f}')
log(f'1600 beats 1400, K = 32:    new ratings {update(1600, 1400, 1)[0]:.1f} and {update(1600, 1400, 1)[1]:.1f}')

log()
log('-- two models that are EXACTLY equal, 1,000 arenas each')
rows = []
for votes in (100, 1000, 3500, 25000):
    gaps = []
    for _ in range(1000):
        wins = sum(random.getrandbits(1) for _ in range(votes))
        p = min(max(wins / votes, 1e-3), 1 - 1e-3)
        gaps.append(abs(400 * math.log10(p / (1 - p))))       # the rating gap that explains this share of wins
    gaps.sort()
    log(f'{votes:>6,} votes: median false gap {gaps[500]:>5.1f} points, 95th percentile {gaps[950]:>5.1f}')
    rows.append([votes, gaps[500], gaps[950]])

log()
log('-- the real arena, 9 November 2025 (rating, 95% interval, votes)')
A = {'V3.2-Exp thinking': (1421.6, 1415.1, 1428.2, 9277), 'V3.1-Terminus thinking': (1417.3, 1407.4, 1427.2, 3533),
     'V3.2-Exp': (1428.8, 1401.1, 1456.6, 434), 'V3.1-Terminus': (1418.0, 1408.4, 1427.7, 3763)}
for n, (r, lo, hi, v) in A.items():
    log(f'{n:<23} {r:.1f}  [{lo:.1f}, {hi:.1f}]  {v:>5,} votes')
out = {}
for a, b in (('V3.2-Exp thinking', 'V3.1-Terminus thinking'), ('V3.2-Exp', 'V3.1-Terminus')):
    gap = A[a][0] - A[b][0]
    half = math.hypot((A[a][2] - A[a][1]) / 2, (A[b][2] - A[b][1]) / 2)
    log(f'{a} minus {b}: {gap:+.1f}, 95% margin {half:.1f} if independent: from {gap - half:+.1f} to {gap + half:+.1f}')
    log(f'   expected score in 100 votes: {100 * expected(gap, 0):.1f}, somewhere from {100 * expected(gap - half, 0):.1f} to {100 * expected(gap + half, 0):.1f}')
    out[a] = [gap, half]
save('v32_part5_elo', {'equal': rows, 'arena': A, 'gaps': out})
