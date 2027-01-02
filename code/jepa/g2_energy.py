"""Two small networks learn y = x^2 by energy, as in the 2006 tutorial (LeCun et al., Section 5.1, Figures 9 to 12).

E(x, y) = || G1(x) - G2(y) ||_1, both networks 1-10-10 with tanh, 200 pairs, x uniform in [-1, 1].
Loss 1, "energy only": make E(x, y) small for the true pairs. Loss 2, "square-square": E(x, y)^2 + max(0, 1 - E(x, wrong y))^2,
where the wrong y is the one with the lowest energy among 20 grid points that are at least 0.3 from the true y.
Curve error: mean distance between x^2 and the y with the lowest energy, for 101 values of x.

run: ~/.venvs/attn/bin/python code/jepa/g2_energy.py      (CPU, about 2 minutes)"""
import torch, torch.nn as nn, statistics as st
from common import Log, save, timer
torch.set_num_threads(3)
MARKS, SEEDS = [0, 5, 20, 60, 150, 300, 500, 700, 1000, 1500], 5
GRID = torch.linspace(-1, 1, 20)[:, None]

def net(): return nn.Sequential(nn.Linear(1, 10), nn.Tanh(), nn.Linear(10, 10))

@torch.no_grad()
def look(G1, G2, x, y):
    xs, ys = torch.linspace(-1, 1, 101)[:, None], torch.linspace(-1, 1, 201)[:, None]
    E = (G1(xs)[:, None] - G2(ys)[None]).abs().sum(-1)            # every x with every y
    return dict(data=(G1(x) - G2(y)).abs().sum(1).mean().item(), everywhere=E.mean().item(),
                error=(ys[E.argmin(1)] - xs ** 2).abs().mean().item())

def train(kind, seed):
    torch.manual_seed(seed)
    x = torch.rand(200, 1) * 2 - 1; y = x ** 2; G1, G2 = net(), net()
    opt, rows = torch.optim.Adam([*G1.parameters(), *G2.parameters()], lr=3e-3), []
    for epoch in range(MARKS[-1] + 1):
        if epoch in MARKS: rows.append(dict(epoch=epoch, **look(G1, G2, x, y)))
        for i in torch.randperm(200).split(10):
            sx = G1(x[i]); E = (sx - G2(y[i])).abs().sum(1)
            if kind == 'energy': loss = E.mean()
            else:
                W = (sx[:, None] - G2(GRID)[None]).abs().sum(-1)  # energy of 20 answers for every x
                W = W.masked_fill((GRID.T - y[i]).abs() < .3, 1e9).min(1).values
                loss = (E ** 2 + torch.relu(1 - W) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return rows

if __name__ == '__main__':
    log, out, t = Log('g2_energy'), {}, timer()
    for kind, name in (('energy', 'energy only'), ('square', 'square-square')):
        out[kind] = runs = [train(kind, s) for s in range(SEEDS)]
        log(name); log(' epoch  energy of true pairs  mean energy of all pairs  curve error   each seed')
        for k, e in enumerate(MARKS):
            m = {q: st.mean(r[k][q] for r in runs) for q in ('data', 'everywhere', 'error')}
            log(f'{e:6d}  {m["data"]:20.3f}  {m["everywhere"]:24.3f}  {m["error"]:11.3f}   ' + ' '.join(f'{r[k]["error"]:.3f}' for r in runs))
    save('g2_energy', out); log(f'{t():.0f} s')
