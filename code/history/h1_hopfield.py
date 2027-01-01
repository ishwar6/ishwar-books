"""A Hopfield network of 100 neurons: it repairs a damaged picture, and it forgets when it must store too many."""
import numpy as np
from h1_common import Log, save
log = Log('h1_hopfield')
ART = {'H': ['##......##'] * 4 + ['##########'] * 2 + ['##......##'] * 4,
       'O': ['..######..', '.########.', '##......##', '##......##', '##......##', '##......##', '##......##', '##......##', '.########.', '..######..'],
       'X': ['##......##', '###....###', '.###..###.', '..######..', '...####...', '...####...', '..######..', '.###..###.', '###....###', '##......##']}
pic = lambda a: np.array([1 if c == '#' else -1 for r in a for c in r])
rows = lambda v: [''.join('#' if c > 0 else '.' for c in v[i:i + 10]) for i in range(0, 100, 10)]


def weights(P):
    W = (P.T @ P) / P.shape[1]; np.fill_diagonal(W, 0); return W


energy = lambda W, s: float(-0.5 * s @ W @ s)


def settle(W, s, rng, track=None):
    s = s.copy()
    while True:
        changed = 0
        for i in rng.permutation(len(s)):
            new = 1 if W[i] @ s > 0 else -1 if W[i] @ s < 0 else s[i]
            if new != s[i]:
                s[i] = new; changed += 1
                if track is not None: track.append(energy(W, s))
        if not changed: return s


rng = np.random.default_rng(1982)
P = np.array([pic(a) for a in ART.values()]); W = weights(P)
log('== Three letters stored in one set of weights. Then H with 25 of 100 dots flipped')
bad = P[0].copy(); flip = rng.choice(100, 25, replace=False); bad[flip] *= -1
track = [energy(W, bad)]; good = settle(W, bad, rng, track)
log('   damaged        after settling')
for a, b in zip(rows(bad), rows(good)): log(f'   {a}     {b}')
log(f'dots wrong: 25 -> {int((good != P[0]).sum())}   energy: {track[0]:.1f} -> {track[-1]:.1f} in {len(track) - 1} flips, never up: {all(b <= a + 1e-9 for a, b in zip(track, track[1:]))}')

log('\n== How many random patterns fit? 100 neurons, start at a stored pattern, 100 networks each')
cap = []
for n in (5, 10, 15, 20, 25, 30):
    err = []
    for _ in range(100):
        Q = rng.choice([-1, 1], (n, 100)); V = weights(Q); q = settle(V, Q[0], rng); err.append(int((q != Q[0]).sum()))
    e = np.array(err); cap.append([n, float((e == 0).mean()), float((e < 5).mean()), float(e.mean())])
    log(f'{n:>2} patterns: {cap[-1][1]:>4.0%} come back perfect, {cap[-1][2]:>4.0%} with fewer than 5 wrong dots, {e.mean():>4.1f} wrong on average')
save('h1_hopfield', dict(damaged=rows(bad), repaired=rows(good), track=track, wrong=int((good != P[0]).sum()), cap=cap))
