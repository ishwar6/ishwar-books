"""The small worked examples of three pages: state and picture, the loss terms of PLDM, teacher forcing and rollout.
Output: results/g6_examples.json and results/g6_examples_stdout.txt"""
import numpy as np
from common import Log, save

log, R = Log('g6_examples'), {}

# 1. World models: the same picture, another speed ---------------------------------------------------------------------
now, speeds = 5.0, np.array([1.0, -1.0])
truth = now + speeds                                            # where the ball really goes
guess = np.linspace(3, 7, 401)
err = ((guess[:, None] - truth) ** 2).mean(1)
g = guess[err.argmin()]
two = now + (now - (now - speeds))                              # with the picture before: position plus the last move
R['state'] = dict(truth=truth.tolist(), one_guess=float(g), one_error=float(err.min()), two_guess=two.tolist(), two_error=float(((two - truth) ** 2).mean()))
log('one picture: best guess', round(float(g), 2), 'mean squared error', round(float(err.min()), 2), '| two pictures: guesses', two.tolist(), 'error', R['state']['two_error'])
R['controller'] = (32 + 256) * 3 + 3
log('the controller of Ha and Schmidhuber: (32 + 256) x 3 + 3 =', R['controller'], 'numbers')

# 2. PLDM: an eye that sees only the colour of the wall ------------------------------------------------------------------
# four films, three pictures each; each agent does one step to the right (+1) and one to the left (-1), so the colour says nothing about the action
acts = np.array([[1, -1], [-1, 1], [1, -1], [-1, 1]], float)    # film, time
place = np.concatenate([np.zeros((4, 1)), acts.cumsum(1)], 1)   # where the agent is, 3 pictures
colour = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], float)  # two numbers that stay the same for the whole film


def terms(s, predict, inverse):
    """s: film, time, d. The five terms of PLDM, with gamma = 1 and the N - 1 in variance and covariance."""
    N, T, d = s.shape
    sim = np.mean([((predict(s[:, t], acts[:, t]) - s[:, t + 1]) ** 2).sum(-1).mean() for t in range(T - 1)])
    var = np.mean([np.maximum(0, 1 - s[:, t].std(0, ddof=1)).mean() for t in range(T)])
    cov = 0.0
    for t in range(T):
        c = np.cov(s[:, t].T).reshape(d, d); cov += ((c ** 2).sum() - (np.diag(c) ** 2).sum()) / d / T
    smooth = np.mean([((s[:, t] - s[:, t + 1]) ** 2).sum(-1).mean() for t in range(T - 1)])
    idm = np.mean([((inverse(s[:, t], s[:, t + 1]) - acts[:, t]) ** 2).mean() for t in range(T - 1)])
    return dict(prediction=sim, variance=var, covariance=cov, smoothness=smooth, inverse=idm)


wall = terms(np.repeat(colour[:, None], 3, 1), lambda s, a: s, lambda s, n: acts.mean(1))   # the best guess from the colour alone: the mean action of that film, which is 0
where = terms((np.array([0, 3, 6, 9.])[:, None] + place)[..., None], lambda s, a: s + a[:, None], lambda s, n: (n - s)[:, 0])   # one number: where the agent is
R['pldm'] = dict(wall={k: float(v) for k, v in wall.items()}, where={k: float(v) for k, v in where.items()}, wall_std=float(colour[:, 0].std(ddof=1)))
over_time = lambda s: float(np.maximum(0, 1 - np.sqrt(s.var(1, ddof=1) + 1e-4)).mean())      # the variance term of the released code, along each film
R['pldm']['over_time'] = dict(wall=over_time(np.repeat(colour[:, None], 3, 1)), best_guess=acts.mean(1).tolist())
log('the variance term along the film, for the wall:', round(R['pldm']['over_time']['wall'], 3))
log('eye that sees only the wall:      ', {k: round(float(v), 3) for k, v in wall.items()})
log('eye that sees only the agent:     ', {k: round(float(v), 3) for k, v in where.items()})

# 3. Robots: teacher forcing, rollout, and the bug -------------------------------------------------------------------------
# world s' = s + a, model g(s, a) = s + w a, start 1, every action 1
def chain(w, n):
    true = 1.0 + np.arange(n + 1)
    forced = true[:-1] + w
    free = 1.0 + w * np.arange(1, n + 1)
    return true, forced, free


true, forced, free = chain(0.9, 6)
R['chain'] = dict(true=true.tolist(), forced=forced.tolist(), free=free.tolist(), forced_error=np.abs(forced - true[1:]).tolist(), free_error=np.abs(free - true[1:]).tolist())
log('truth', true.tolist(), '\nteacher forcing', forced.round(1).tolist(), 'errors', np.abs(forced - true[1:]).round(1).tolist(), '\nown guesses    ', free.round(1).tolist(), 'errors', np.abs(free - true[1:]).round(1).tolist())


def losses(w):
    true, forced, free = chain(w, 2)
    tf = float(np.abs(forced - true[1:]).mean())
    return tf, float(abs(free[1] - true[2])), float(abs(free[1] - true[1]))   # teacher forcing, rollout, rollout with the wrong target


R['loss'] = {str(w): losses(w) for w in (0.5, 0.9, 1.0)}
for w, (a, b, c) in R['loss'].items():
    log(f'w = {w}: teacher forcing {a:.2f}, rollout {b:.2f}, sum {a + b:.2f} | with the wrong target {c:.2f}, sum {a + c:.2f}')
grid = np.linspace(0, 1.5, 1501)
L = np.array([losses(w) for w in grid])
R['best'] = dict(right=float(grid[(L[:, 0] + L[:, 1]).argmin()]), wrong=float(grid[(L[:, 0] + L[:, 2]).argmin()]))
log('the best w with the right target:', R['best']['right'], ' with the wrong one:', R['best']['wrong'])


def old_code(w):
    """The public code of V-JEPA 2-AC before the fix of 20 June 2025 (app/vjepa_droid/train.py), in our small world: states 1, 2, 3.
    In the place of guess 2 it puts guess 3, and grades it with state 2. The second guess starts from there and is graded with state 3."""
    tf = [1 + w, 2 + w]                                          # guesses 2 and 3, each from the true state before
    rolled = [tf[1], tf[1] + w]                                  # the code took tf[1]; the fix takes tf[0]
    return (abs(tf[0] - 2) + abs(tf[1] - 3)) / 2 + (abs(rolled[0] - 2) + abs(rolled[1] - 3)) / 2


R['best']['old_code'] = float(grid[np.argmin([old_code(w) for w in grid])])
log('the best w with the old public code:', R['best']['old_code'])


def fisher(a, b, n=10):
    """Two-sided exact test of Fisher: a of n against b of n."""
    from math import comb
    p = [comb(n, k) * comb(n, a + b - k) / comb(2 * n, a + b) if 0 <= a + b - k <= n else 0 for k in range(n + 1)]
    return sum(x for x in p if x <= p[a] * (1 + 1e-9))


R['fisher'] = {'8 and 1': fisher(8, 1)}
log('Fisher test, 8 of 10 against 1 of 10: p =', round(R['fisher']['8 and 1'], 4))
save('g6_examples', R)
