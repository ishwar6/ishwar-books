"""AlphaZero in miniature, for noughts and crosses. One small network with two outputs (moves and value), a tree search with the PUCT rule,
and games against itself. It gets the rules and nothing else. After each round we test it against a perfect player."""
import numpy as np, torch, torch.nn as nn
from h4_common import Log, heavy, save
from h5_menace import best, free, put, won
torch.set_num_threads(4); C, SIMS = 1.5, 50
other = {'X': 'O', 'O': 'X'}
code = lambda b, p: np.array([[c == p for c in b], [c == other[p] for c in b]], np.float32).ravel()


class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.body = nn.Sequential(nn.Linear(18, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU()); self.p = nn.Linear(64, 9); self.v = nn.Linear(64, 1)

    def forward(self, x): h = self.body(x); return self.p(h), torch.tanh(self.v(h))[:, 0]


class Brain:
    """The network, with a memory of what it said about a position (cleared when the network changes)."""
    def __init__(self, net): self.net, self.mem = net, {}

    def __call__(self, b, p):
        if (b, p) not in self.mem:
            with torch.no_grad(): l, v = self.net(torch.from_numpy(code(b, p))[None])
            l = l[0].numpy(); f = free(b); e = np.exp(l[f] - l[f].max()); self.mem[b, p] = dict(zip(f, e / e.sum())), float(v)
        return self.mem[b, p]


def search(brain, b, p, rng, noise=True, sims=SIMS):
    T = {}                                                                     # position -> move -> [visits, total value, prior]

    def go(b, p):                                                              # value for the player to move
        if won(b, other[p]): return -1.0
        if not free(b): return 0.0
        if b not in T:
            pri, v = brain(b, p); T[b] = {i: [0, 0.0, q] for i, q in pri.items()}; return v
        n = sum(x[0] for x in T[b].values())
        i = max(T[b], key=lambda i: (T[b][i][1] / T[b][i][0] if T[b][i][0] else 0) + C * T[b][i][2] * np.sqrt(n + 1e-9) / (1 + T[b][i][0]))
        v = -go(put(b, i, p), other[p]); T[b][i][0] += 1; T[b][i][1] += v; return v
    go(b, p)
    if noise:
        for x, d in zip(T[b].values(), rng.dirichlet([1.0] * len(T[b]))): x[2] = .75 * x[2] + .25 * d
    for _ in range(sims): go(b, p)
    n = np.zeros(9)
    for i, x in T[b].items(): n[i] = x[0]
    return n / n.sum()


def exam(brain, rng, sims, games=100):
    """Losses in 100 games against a perfect player, 50 as X and 50 as O. sims = 0: the network alone."""
    lost = 0
    for g in range(games):
        me, b, p = 'XO'[g % 2], '.' * 9, 'X'
        while free(b) and not won(b, other[p]):
            if p == me:
                if sims: i = int(search(brain, b, p, rng, False, sims).argmax())
                else: pr = brain(b, p)[0]; i = max(pr, key=pr.get)
            else:
                v = {i: best(put(b, i, p), p, other[p]) for i in free(b)}; i = int(rng.choice([k for k in v if v[k] == max(v.values())]))
            b = put(b, i, p); p = other[p]
        lost += won(b, other[me])
    return lost / games


if __name__ == '__main__':
    log = Log('h5_selfplay'); ROUNDS, GAMES, SEEDS = 12, 50, 3; O = dict(rounds=ROUNDS, games=GAMES, sims=SIMS, net=[], full=[])
    with heavy('h5_selfplay'):
        for seed in range(SEEDS):
            torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Net(); opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4); data = []
            a, c = [exam(Brain(net), rng, 0)], [exam(Brain(net), rng, SIMS)]
            for r in range(ROUNDS):
                brain = Brain(net)
                for _ in range(GAMES):
                    b, p, game = '.' * 9, 'X', []
                    while free(b) and not won(b, other[p]):
                        pi = search(brain, b, p, rng); game.append((b, p, pi)); i = int(rng.choice(9, p=pi)); b = put(b, i, p); p = other[p]
                    z = -1 if won(b, other[p]) else 0                          # for the player who would move now
                    data += [(code(b_, q), pi, z if q == p else -z) for b_, q, pi in game]
                data = data[-3000:]; X, Pi, Z = (torch.tensor(np.array(v), dtype=torch.float32) for v in zip(*data))
                for _ in range(150):
                    k = torch.randint(len(X), (64,)); l, v = net(X[k]); loss = ((Z[k] - v) ** 2).mean() - (Pi[k] * torch.log_softmax(l, 1)).sum(1).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                a.append(exam(Brain(net), rng, 0)); c.append(exam(Brain(net), rng, SIMS))
            O['net'].append(a); O['full'].append(c)
    A, B = np.array(O['net']).mean(0), np.array(O['full']).mean(0)
    log(f'{SEEDS} runs, {GAMES} games against itself in each round, {SIMS} simulations for each move')
    log('lost against a perfect player, % of 100 games (average of the runs)'); log('games against itself   the network alone   network + search')
    for r in (0, 1, 2, 4, 6, 8, 10, 12): log(f'{r * GAMES:20d}   {100 * A[r]:17.1f}   {100 * B[r]:16.1f}')
    save('h5_selfplay', O)
