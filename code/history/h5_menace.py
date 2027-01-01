"""MENACE, Donald Michie's matchbox machine of 1961, rebuilt in software. It plays noughts and crosses and always starts.
One box for each position that looks different (turned or mirrored boards share a box). Beads per move: 4, 3, 2, 1 at its 1st to 4th move.
After a win every box that was used gets 3 more beads of its move, after a draw 1 more, after a loss the bead is taken away."""
import numpy as np
from functools import lru_cache
from h4_common import Log, save
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
G = np.arange(9).reshape(3, 3); SYM = [tuple(np.rot90(g, k).ravel()) for g in (G, G.T) for k in range(4)]
won = lambda b, p: any(b[i] == b[j] == b[k] == p for i, j, k in LINES)
free = lambda b: [i for i in range(9) if b[i] == '.']
put = lambda b, i, p: b[:i] + p + b[i + 1:]


@lru_cache(None)
def canon(b):
    """The smallest of the 8 turned and mirrored copies, and the map of its squares back to this board."""
    return min((''.join(b[i] for i in s), s) for s in SYM)


@lru_cache(None)
def best(b, me, turn):
    """Value of the position for `me` with perfect play of both sides: 1 win, 0 draw, -1 loss."""
    other = 'O' if me == 'X' else 'X'
    if won(b, me): return 1
    if won(b, other): return -1
    if not free(b): return 0
    v = [best(put(b, i, turn), me, 'O' if turn == 'X' else 'X') for i in free(b)]
    return max(v) if turn == me else min(v)


def count():
    """Positions in which X is to move, nobody has won and there is still a choice, without turned and mirrored copies."""
    seen, todo = {}, ['.' * 9]
    while todo:
        b = todo.pop(); c = canon(b)[0]
        if c in seen or won(b, 'O') or len(free(b)) < 3: continue
        seen[c] = len(free(b))
        for i in free(b):
            n = put(b, i, 'X')
            if not won(n, 'X'): todo += [put(n, j, 'O') for j in free(n)]
    return seen


class Menace:
    def __init__(self, rng): self.box, self.rng = {}, rng

    def move(self, b):
        c, s = canon(b)
        if c not in self.box:
            moves = []                                   # moves that are mirror images of each other count once
            for i in free(c):
                if all(canon(put(c, i, 'X'))[0] != canon(put(c, j, 'X'))[0] for j in moves): moves.append(i)
            self.box[c] = {i: {9: 4, 7: 3, 5: 2, 3: 1, 1: 1}[len(free(c))] for i in moves}
        w = np.array(list(self.box[c].values()), float)
        if w.sum() == 0: return None, None               # the box is empty: the machine resigns
        i = list(self.box[c])[self.rng.choice(len(w), p=w / w.sum())]
        return s[i], (c, i)

    def learn(self, used, result):
        for c, i in used: self.box[c][i] = max(0, self.box[c][i] + {1: 3, 0: 1, -1: -1}[result])


def play(m, opponent, rng):
    b, used = '.' * 9, []
    while True:
        i, u = m.move(b)
        if i is None: return -1, used
        used.append(u); b = put(b, i, 'X')
        if won(b, 'X'): return 1, used
        if not free(b): return 0, used
        f = free(b)
        if opponent == 'perfect':
            v = [best(put(b, j, 'O'), 'O', 'X') for j in f]; f = [j for j, x in zip(f, v) if x == max(v)]
        b = put(b, int(rng.choice(f)), 'O')
        if won(b, 'O'): return -1, used


if __name__ == '__main__':
    log = Log('h5_menace'); c = count(); R = dict(boxes=len(c), by_free={k: list(c.values()).count(k) for k in (9, 7, 5, 3)})
    log(f'positions that need a box: {len(c)}   (1st move {R["by_free"][9]}, 2nd {R["by_free"][7]}, 3rd {R["by_free"][5]}, 4th {R["by_free"][3]})')
    M, N = 200, 300
    for opp in ('random', 'perfect'):
        res = np.zeros((M, N), int); empty = 0
        for k in range(M):
            rng = np.random.default_rng(k); m = Menace(rng)
            for g in range(N):
                r, used = play(m, opp, rng); m.learn(used, r); res[k, g] = r
            empty += sum(m.box['.' * 9].values()) == 0
            if k == 0 and opp == 'random': first = {'corner': m.box['.' * 9].get(0), 'edge': m.box['.' * 9].get(1), 'centre': m.box['.' * 9].get(4)}
        log(''); log(f'== {M} machines, each plays {N} games against a {opp} player')
        log('games        won   drawn    lost')
        R[opp] = []
        for a, z in ((0, 10), (10, 50), (50, 100), (100, 200), (200, 300)):
            q = res[:, a:z]; row = [float((q == v).mean()) for v in (1, 0, -1)]; R[opp].append([a + 1, z] + row)
            log(f'{a + 1:3d} to {z:3d}  {100 * row[0]:5.1f}%  {100 * row[1]:5.1f}%  {100 * row[2]:5.1f}%')
        log(f'machines with no beads left in the first box: {empty} of {M}'); R[opp + '_empty'] = empty
        R[opp + '_curve'] = [[float((res[:, max(0, g - 4):g + 6] == v).mean()) for v in (1, 0, -1)] for g in range(0, N, 5)]
    log(''); log('first box of machine 1 after 300 games against the random player (4 beads for each move at the start):'); log('   ' + ', '.join(f'{k} {v}' for k, v in first.items())); R['first'] = first
    save('h5_menace', R)
