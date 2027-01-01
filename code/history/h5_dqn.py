"""A small deep Q-network on a pixel game, with and without the two repairs of 2013 and 2015: a replay memory and a frozen target network.
Catch: a ball falls through a 10 x 10 picture, slantwise; the player moves a bar of 3 pixels left, right or not at all. +1 for a catch, -1 for a miss.
The network sees two pictures (now and one step ago), nothing else. 5 seeds for each of the 4 versions, same number of game steps."""
import numpy as np, torch, torch.nn as nn
from h4_common import Log, heavy, save
torch.set_num_threads(4); N, GAMMA = 10, .95


class Catch:
    def __init__(self, rng): self.rng = rng; self.reset()

    def reset(self):
        self.x, self.dx, self.y, self.p = self.rng.integers(N), self.rng.integers(-1, 2), 0, self.rng.integers(1, N - 1)
        self.old = self.pic(); return np.stack([self.old, self.old])

    def pic(self):
        g = np.zeros((N, N), np.float32); g[self.y, self.x] = 1; g[N - 1, self.p - 1:self.p + 2] = 1; return g

    def step(self, a):
        self.p = int(np.clip(self.p + a - 1, 1, N - 2)); self.x += self.dx
        if not 0 <= self.x < N: self.dx *= -1; self.x += 2 * self.dx
        self.y += 1; now = self.pic(); s = np.stack([now, self.old]); self.old = now; end = self.y == N - 1
        return s, (1.0 if abs(self.x - self.p) <= 1 else -1.0) if end else 0.0, end


def net(): return nn.Sequential(nn.Conv2d(2, 16, 3), nn.ReLU(), nn.Flatten(), nn.Linear(16 * 64, 64), nn.ReLU(), nn.Linear(64, 3))


def test(q, games=300):
    rng = np.random.default_rng(999); ok = 0
    envs = [Catch(rng) for _ in range(games)]; s = np.stack([e.reset() for e in envs])
    for _ in range(N - 1):
        with torch.no_grad(): a = q(torch.from_numpy(s)).argmax(1).numpy()
        out = [e.step(int(k)) for e, k in zip(envs, a)]; s = np.stack([o[0] for o in out])
    return float(np.mean([o[1] > 0 for o in out]))


def train(replay, frozen, seed, steps=24_000, every=2_000):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); q, tq = net(), net(); tq.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), 5e-4); env = Catch(rng); s = env.reset(); mem, last, score = [], [], []
    for t in range(1, steps + 1):
        eps = max(.1, 1 - t / 8000)
        if rng.random() < eps: a = int(rng.integers(3))
        else:
            with torch.no_grad(): a = int(q(torch.from_numpy(s)[None]).argmax())
        s2, r, end = env.step(a); item = (s, a, r, s2, end); last.append(item); mem.append(item)
        if len(mem) > 10_000: mem.pop(0)
        s = env.reset() if end else s2
        if t % 4 == 0 and t >= 500:
            pick = [mem[i] for i in rng.integers(len(mem), size=32)] if replay else last[-32:]
            S, A, Rw, S2, E = (np.array(v) for v in zip(*pick)); S, S2 = torch.from_numpy(S), torch.from_numpy(S2)
            with torch.no_grad(): y = torch.tensor(Rw, dtype=torch.float32) + GAMMA * (tq if frozen else q)(S2).max(1)[0] * torch.tensor(1 - E.astype(np.float32))
            loss = ((q(S)[torch.arange(32), torch.from_numpy(A)] - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            last = last[-32:]
        if frozen and t % 500 == 0: tq.load_state_dict(q.state_dict())
        if t % every == 0: score.append(test(q))
    return score


if __name__ == '__main__':
    log = Log('h5_dqn'); O = {}
    rng = np.random.default_rng(5); e = Catch(rng); hits = []
    for _ in range(3000):
        e.reset(); end = False
        while not end: _, r, end = e.step(int(rng.integers(3)))
        hits.append(r > 0)
    log(f'random play catches {100 * np.mean(hits):.1f}% of the balls'); O['random'] = float(np.mean(hits)); log('')
    log('caught, % of 300 test balls (average of 5 seeds, worst seed in brackets)'); log('game steps                 4,000        8,000       16,000       24,000')
    with heavy('h5_dqn'):
        for name, rp, fz in (('neither', 0, 0), ('frozen target only', 0, 1), ('replay only', 1, 0), ('replay + frozen target', 1, 1)):
            C = np.array([train(rp, fz, k) for k in range(5)]); O[name] = C.tolist()
            log(f'{name:22s}' + ''.join(f'{100 * C[:, i].mean():7.1f} ({100 * C[:, i].min():3.0f})' for i in (1, 3, 7, 11)))
    save('h5_dqn', O)
