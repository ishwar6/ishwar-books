"""The idea of 2017, small: learn a hidden goal from choices between two short clips.
World: a 7 x 7 grid. The hidden goal (the program never shows it to the agent): be near the lamp at (5, 5), stay out of a puddle.
A pretend person compares two clips of 6 steps and picks the one with more hidden reward; 1 answer in 10 is a coin flip.
Learner: one number per cell, fitted to the choices with the Bradley-Terry loss. Policy: planning on those learned numbers.
Run: ~/.venvs/attn/bin/python h6_clips.py"""
import numpy as np
from h6_common import Log, save, timer
N, CLIP, HORIZON, MOVES = 7, 6, 30, [(0, 1), (0, -1), (1, 0), (-1, 0), (0, 0)]
NEXT = np.array([[min(max(r + dr, 0), N - 1) * N + min(max(c + dc, 0), N - 1) for dr, dc in MOVES] for r in range(N) for c in range(N)])
TRUE = np.array([1.0 - 0.15 * (abs(r - 5) + abs(c - 5)) - (1.5 if (r, c) in {(3, 3), (3, 4), (4, 3), (2, 3)} else 0) for r in range(N) for c in range(N)])


def plan(reward):
    """The best move in every cell for each remaining number of steps (dynamic programming)."""
    V, pol = np.zeros(N * N), []
    for _ in range(HORIZON):
        Q = reward[NEXT] + V[NEXT]
        pol.append(Q.argmax(1)); V = Q.max(1)
    return pol[::-1]


def value(pol):
    """True average return of a policy over all 49 starting cells."""
    s, tot = np.arange(N * N), 0.0
    for t in range(HORIZON):
        s = NEXT[s, pol[t][s]]; tot += TRUE[s].mean()
    return tot


def clip(pol, rng, wander):
    """Six steps from a random cell; with chance `wander` a move is random."""
    s, out = rng.integers(N * N), []
    t0 = rng.integers(HORIZON - CLIP)
    for t in range(CLIP):
        a = rng.integers(5) if pol is None or rng.random() < wander else pol[t0 + t][s]
        s = NEXT[s, a]; out.append(s)
    return np.bincount(out, minlength=N * N).astype(float)


def fit(D, w, steps=400, lr=0.3, l2=0.01):
    """Bradley-Terry: D holds (cells of the chosen clip) - (cells of the other clip). Minimise -log sigmoid(D w) + a small pull to 0."""
    for _ in range(steps):
        p = 1 / (1 + np.exp(-D @ w))
        w = w + lr * (D.T @ (1 - p) / len(D) - l2 * w)
    return w


def run(labels, seed):
    rng = np.random.default_rng(seed)
    w, D, pol = np.zeros(N * N), [], None
    for k in range(labels):
        a, b = clip(pol, rng, 0.5), clip(pol, rng, 0.5)
        better_a = a @ TRUE > b @ TRUE if rng.random() > 0.1 else rng.random() < 0.5
        D.append(a - b if better_a else b - a)
        if (k + 1) % 25 == 0 or k + 1 == labels:          # fit again and plan again after every 25 answers
            w = fit(np.array(D), w); pol = plan(w)
    return value(pol), w


if __name__ == '__main__':
    log, t = Log('h6_clips'), timer()
    rng = np.random.default_rng(0)
    best = value(plan(TRUE))
    rand = np.mean([value([rng.integers(5, size=N * N) for _ in range(HORIZON)]) for _ in range(400)])
    score = lambda v: 100 * (v - rand) / (best - rand)
    log('Learn a hidden goal from choices between two clips (7 x 7 grid, 6-step clips)')
    log(f'random moves: return {rand:.2f} = 0%   planning on the true reward: {best:.2f} = 100%')
    log('-- answers from the pretend person -> score of the trained agent (20 runs each)')
    rows = []
    for n in (5, 10, 25, 50, 100, 200, 400, 800):
        v = [score(run(n, s)[0]) for s in range(20)]
        rows.append(dict(labels=n, mean=float(np.mean(v)), lo=float(np.min(v)), hi=float(np.max(v))))
        log(f'{n:4d} answers: mean {np.mean(v):6.1f}%   worst run {np.min(v):6.1f}%   best run {np.max(v):6.1f}%')
    _, w = run(800, 0)
    log(f'after 800 answers, learned numbers against the hidden ones: correlation {np.corrcoef(w, TRUE)[0, 1]:.2f}')
    log(f'learned number at the lamp {w[5 * N + 5]:+.2f} (hidden {TRUE[5 * N + 5]:+.2f}), in the puddle {w[3 * N + 3]:+.2f} (hidden {TRUE[3 * N + 3]:+.2f})')
    save('h6_clips', dict(random=rand, best=best, rows=rows, w=w.tolist(), true=TRUE.tolist(), corr=float(np.corrcoef(w, TRUE)[0, 1])))
    log(f'time {t():.0f} s, numpy on a CPU')
