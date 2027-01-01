"""AlphaGo's recipe on a board that fits a laptop: Connect Four (7 columns, 6 rows).
1. Collect games of a slow teacher.  2. A small network learns the teacher's moves (policy) and who won (value).
3. Play with the network alone, with tree search alone, and with a tree search that the network guides."""
import math, os, random, time
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[k] = '1'      # twelve workers, one thread each
import numpy as np
from multiprocessing import Pool
from h2_common import Log, save, heavy
TEACH, SIMS, GAMES = 600, 50, 200
COL = [0x3F << (7 * c) for c in range(7)]; TOP = [1 << (7 * c + 5) for c in range(7)]; BOT = [1 << (7 * c) for c in range(7)]; FULL = sum(COL)


def won(b):
    for s in (1, 7, 6, 8):
        m = b & (b >> s)
        if m & (m >> (2 * s)): return True
    return False


moves = lambda mask: [c for c in range(7) if not mask & TOP[c]]
def play(me, mask, c): return mask ^ me, mask | (mask + BOT[c])        # the boards as the next player sees them


def rollout(me, mask):                                                   # random moves to the end; +1 if the player to move wins
    sign = 1
    while mask != FULL:
        c = random.choice(moves(mask)); new = mask | (mask + BOT[c]); mine = me | (new ^ mask)
        if won(mine): return sign
        me, mask, sign = mask ^ me, new, -sign
    return 0


SHIFT = np.array([7 * c + r for c in range(7) for r in range(6)], dtype=np.int64)
def planes(me, mask): a = (np.int64(me) >> SHIFT) & 1; b = (np.int64(mask ^ me) >> SHIFT) & 1; return np.concatenate([a, b]).astype(np.float32)


NET = None
def net(me, mask):
    h = np.maximum(0, planes(me, mask) @ NET[0] + NET[1]); h = np.maximum(0, h @ NET[2] + NET[3]); p = h @ NET[4] + NET[5]
    ok = moves(mask); q = np.exp(p[ok] - p[ok].max()); return dict(zip(ok, (q / q.sum()).tolist())), math.tanh(float(h @ NET[6][:, 0] + NET[7][0]))


class Node:
    __slots__ = ('P', 'N', 'W', 'kids')
    def __init__(s, P): s.P, s.N, s.W, s.kids = P, {c: 0 for c in P}, {c: 0. for c in P}, {}


def grow(me, mask): 
    if NET_ON: return net(me, mask)
    ok = moves(mask); return {c: 1 / len(ok) for c in ok}, rollout(me, mask)


NET_ON = False
def search(me, mask, sims):
    root = Node(grow(me, mask)[0])
    for _ in range(sims):
        n, a, b, path = root, me, mask, []
        while True:
            tot = math.sqrt(1 + sum(n.N.values())); c = max(n.P, key=lambda k: (n.W[k] / n.N[k] if n.N[k] else 0) + 1.5 * n.P[k] * tot / (1 + n.N[k]))
            path.append((n, c)); new = b | (b + BOT[c]); mine = a | (new ^ b)
            if won(mine): v = 1.; break
            if new == FULL: v = 0.; break
            a, b = b ^ a, new
            if c not in n.kids: P, v = grow(a, b); n.kids[c] = Node(P); v = -v; break
            n = n.kids[c]
        for n, c in reversed(path): n.N[c] += 1; n.W[c] += v; v = -v
    return root.N


def pick(kind, me, mask):
    global NET_ON
    if kind == 'network': p, _ = net(me, mask); return max(p, key=p.get)
    NET_ON = kind == 'both'; N = search(me, mask, SIMS); return max(N, key=N.get)


def teach(seed):
    random.seed(seed); me = mask = 0; rows = []; res = 0
    for ply in range(42):
        N = search(me, mask, TEACH); ok = list(N); best = max(N, key=N.get); rows.append((me, mask, best))
        c = best if ply > 6 and random.random() < .9 else random.choices(ok, [N[k] + 1 for k in ok])[0]
        new = mask | (mask + BOT[c])
        if won(me | (new ^ mask)): res = ply + 1; break
        me, mask = mask ^ me, new
    return [(a, b, c, 0 if not res else (1 if (res - 1 - i) % 2 == 0 else -1)) for i, (a, b, c) in enumerate(rows)]


def duel(a):
    global NET
    seed, x, y, NET = a; random.seed(10_000 + seed); me = mask = 0; who = [x, y] if seed % 2 == 0 else [y, x]
    for _ in range(2): c = random.choice(moves(mask)); me, mask = play(me, mask, c)     # two random moves, so that games differ
    for ply in range(40):
        k = who[ply % 2]; c = pick(k, me, mask); new = mask | (mask + BOT[c])
        if won(me | (new ^ mask)): return 1. if k == x else 0.
        me, mask = mask ^ me, new
        if mask == FULL: return .5
    return .5


def train(rows):
    import torch
    torch.manual_seed(0); torch.set_num_threads(6); X = torch.tensor(np.stack([planes(a, b) for a, b, _, _ in rows])); M = torch.tensor([r[2] for r in rows]); Z = torch.tensor([float(r[3]) for r in rows])
    flip = lambda x: x.view(-1, 2, 7, 6).flip(2).reshape(-1, 84); cut = int(.9 * len(X)); l1, l2, p, v = torch.nn.Linear(84, 256), torch.nn.Linear(256, 128), torch.nn.Linear(128, 7), torch.nn.Linear(128, 1)
    ps = [q for l in (l1, l2, p, v) for q in l.parameters()]; opt = torch.optim.AdamW(ps, 1e-3, weight_decay=.05); f = lambda x: (lambda h: (p(h), torch.tanh(v(h))[:, 0]))(torch.relu(l2(torch.relu(l1(x)))))
    Xt, Mt, Zt = torch.cat([X[:cut], flip(X[:cut])]), torch.cat([M[:cut], 6 - M[:cut]]), torch.cat([Z[:cut]] * 2)
    for s in range(4000):
        i = torch.randint(0, len(Xt), (256,)); a, b = f(Xt[i]); l = torch.nn.functional.cross_entropy(a, Mt[i]) + (b - Zt[i]).pow(2).mean(); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): a, b = f(X[cut:]); acc = (a.argmax(1) == M[cut:]).float().mean().item(); w = ((b > 0) == (Z[cut:] > 0))[Z[cut:] != 0].float().mean().item()
    return [x.detach().numpy().T if x.ndim == 2 else x.detach().numpy() for x in ps], 100 * acc, 100 * w


if __name__ == '__main__':
    log = Log('h2_four')
    with heavy('h2_four'), Pool(12) as pool:
        t0 = time.time(); games = pool.map(teach, range(1500), chunksize=5); rows = [r for g in games for r in g]; print('teacher', time.time() - t0)
        W, acc, val = train(rows); print('train', time.time() - t0)
        log(f'teacher: {len(games):,} games, {TEACH} looks ahead for each move, {len(rows):,} positions'); log(f'network: names the teacher\'s move {acc:.1f} % of the time, names the winner {val:.1f} % (positions of new games)'); log('')
        out = dict(games=len(games), positions=len(rows), acc=acc, value=val, teach=TEACH, sims=SIMS, n=GAMES, duels={})
        names = {'network': 'network alone, no search', 'search': f'search alone, {SIMS} looks', 'both': f'network + search, {SIMS} looks'}
        log(f'{GAMES} games for each pair, each side starts half of them. A draw counts as half a win.'); log('')
        for x, y in (('search', 'network'), ('both', 'network'), ('both', 'search')):
            r = pool.map(duel, [(s, x, y, W) for s in range(GAMES)], chunksize=5); s = 100 * sum(r) / GAMES; out['duels'][f'{x} v {y}'] = s; log(f'{names[x]:30s} against {names[y]:27s} {s:5.1f} %')
    save('h2_four', out); print('total', time.time() - t0)
