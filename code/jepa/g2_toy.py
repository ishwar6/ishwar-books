"""The toy world of pages 7 to 10: one small network, trained in many ways.

A ball has 4 hidden numbers (two for its place, two for its speed). 32 sensors look at it. Each look mixes in 16 other
numbers that are new every time (light, dust, shadows) and twice as strong. Two looks at one ball are a pair (x, y).
What can the network say about the ball after training? Score: R^2 of a linear probe for the 4 numbers, on new balls.

run: ~/.venvs/attn/bin/python code/jepa/g2_toy.py        (CPU, about 3 minutes)
writes results/g2_toy.json, results/g2_toy_stdout.txt, results/g2_cloud.json (the clouds of the 3D scenes)"""
import copy, math, statistics as st
import torch, torch.nn as nn, torch.nn.functional as F
from common import Log, save, timer
torch.set_num_threads(3)

BALL, OTHER, SENSORS, BATCH, STEPS, SEEDS = 4, 16, 32, 256, 2000, 5
g0 = torch.Generator().manual_seed(1)
A = torch.randn(BALL, SENSORS, generator=g0) / 2                 # how the ball reaches the sensors
B = torch.randn(OTHER, SENSORS, generator=g0) / OTHER ** .5      # how the rest reaches them

def balls(n, g): return torch.randn(n, BALL, generator=g)
def look(u, g):  return u @ A + 2 * torch.randn(len(u), OTHER, generator=g) @ B + .1 * torch.randn(len(u), SENSORS, generator=g)

def dist(a, b): return (a - b).square().sum(1).mean()            # mean squared distance of the pairs
def cosd(a, b): return 2 - 2 * F.cosine_similarity(a, b, dim=1).mean()

def vicreg(a, b, lam, mu, nu):
    def reg(z):
        z = z - z.mean(0)
        c = z.T @ z / (len(z) - 1)
        return F.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean(), (c - torch.diag(torch.diag(c))).square().sum() / z.size(1)
    (va, ca), (vb, cb) = reg(a), reg(b)
    return lam * dist(a, b) + mu * (va + vb) + nu * (ca + cb)

def infonce(a, b, tau=.2):
    z = F.normalize(torch.cat([a, b]), dim=1); n = len(a)
    s = (z @ z.T / tau).fill_diagonal_(-1e9)
    return F.cross_entropy(s, torch.cat([torch.arange(n) + n, torch.arange(n)]))

def smooth_rank(v):                                              # the RankMe formula on any list of sizes >= 0
    p = v / (v.sum() + 1e-30) + 1e-7
    return torch.exp(-(p * p.log()).sum()).item()

@torch.no_grad()
def measure(net, d):
    g = torch.Generator().manual_seed(99); u = balls(4000, g)
    v = [net(look(u, g)) for _ in range(4)]; z = v[0]; n = len(u)
    s = torch.linalg.svdvals((z - z.mean(0)).double()); lam = s.square() / n
    mu = torch.stack(v).mean(0).double(); within = sum((q - mu).T @ (q - mu) for q in v) / (4 * n)
    c = mu - mu.mean(0); between = c.T @ c / n
    e, Q = torch.linalg.eigh(within + 1e-12 * torch.eye(d)); w = Q @ torch.diag(e.clamp_min(1e-14) ** -.5) @ Q.T
    x = torch.arange(1, d + 1).double().log(); y = (lam + 1e-30).log()
    alpha = -((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum()
    lid = torch.linalg.eigvalsh(w @ between @ w).clamp_min(0)
    # linear probe: least squares on 2000 balls, scored on 2000 others. First every main direction of the cloud gets the
    # size 1, so the size of the cloud does not matter (a probe with a fixed penalty would punish small embeddings)
    f = z.double() - z[:2000].double().mean(0); u = u.double(); y = u - u[:2000].mean(0)
    S, V = torch.linalg.svd(f[:2000], full_matrices=False)[1:]; S = S / 2000 ** .5
    ok = S > 1e-5 * (z.double().norm(dim=1).mean() + 1e-30)          # smaller directions are only rounding noise of float32
    f = (f @ V.T / S.clamp_min(1e-300))[:, ok]
    def probe(k):                                                # k: how many of the main directions it may use
        k = min(k, f.size(1)); h = f[:, :k]; W = torch.linalg.solve(h[:2000].T @ h[:2000] + 1e-9 * torch.eye(k).double(), h[:2000].T @ y[:2000])
        return (1 - (h[2000:] @ W - y[2000:]).square().mean(0) / u[2000:].var(0, correction=0)).mean().item()
    # dust: the share of the variance that differs between looks at one ball (4 looks, so the divisor is 3)
    return dict(std=z.std(0).mean().item(), rank=smooth_rank(s), part=(lam.sum() ** 2 / lam.square().sum()).item(),
                lidar=smooth_rank(lid), lidar_top=lid.max().item(), alpha=alpha.item(), r2=probe(d), r2_first=probe(1),
                dust=(within.trace() * 4 / 3 / (within.trace() + between.trace())).item())

ARMS = {   # name: what the loss does with the embeddings za, zb; P predictor; ta, tb from the slow copy
    'agree':      lambda za, zb, P, ta, tb: dist(za, zb),
    'vicreg':     lambda za, zb, P, ta, tb: vicreg(za, zb, 25, 25, 1),
    'no_inv':     lambda za, zb, P, ta, tb: vicreg(za, zb, 0, 25, 1),
    'no_var':     lambda za, zb, P, ta, tb: vicreg(za, zb, 25, 0, 1),
    'no_cov':     lambda za, zb, P, ta, tb: vicreg(za, zb, 25, 25, 0),
    'weak_var':   lambda za, zb, P, ta, tb: vicreg(za, zb, 25, 1, 1),
    'infonce':    lambda za, zb, P, ta, tb: infonce(za, zb),
    'cosine':     lambda za, zb, P, ta, tb: cosd(za, zb),
    'pred_sg':    lambda za, zb, P, ta, tb: (dist(P(za), zb.detach()) + dist(P(zb), za.detach())) / 2,
    'pred_ema':   lambda za, zb, P, ta, tb: (dist(P(za), tb) + dist(P(zb), ta)) / 2,
    'pred_only':  lambda za, zb, P, ta, tb: (dist(P(za), zb) + dist(P(zb), za)) / 2,
    'sg_only':    lambda za, zb, P, ta, tb: (dist(za, zb.detach()) + dist(zb, za.detach())) / 2,
    'ema_only':   lambda za, zb, P, ta, tb: (dist(za, tb) + dist(zb, ta)) / 2,
}
MARKS = [0, 25, 50, 100, 200, 400, 800, 1200, 2000]

def train(arm, seed, d=8, marks=MARKS, cloud=None, steps=STEPS, ema=.99):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(1000 + seed)
    net = nn.Sequential(nn.Linear(SENSORS, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, d))
    P = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, d))
    slow = copy.deepcopy(net)
    opt = torch.optim.AdamW([*net.parameters(), *P.parameters()], lr=1e-3, weight_decay=1e-4)
    rows = []
    for t in range(steps + 1):
        u = balls(BATCH, g); a, b = look(u, g), look(u, g); za, zb = net(a), net(b)
        with torch.no_grad(): ta, tb = slow(a), slow(b)
        loss = ARMS[arm](za, zb, P, ta, tb)
        if t in marks:
            rows.append(dict(step=t, loss=loss.item(), **measure(net, d)))
            if cloud is not None: cloud.append(clouds(net))
        if t == steps: break
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for p, q in zip(slow.parameters(), net.parameters()): p.lerp_(q, 1 - ema)   # the slow copy
    return rows, net

@torch.no_grad()
def clouds(net):                                                 # 60 balls, two looks each, for the pictures
    g = torch.Generator().manual_seed(7); u = balls(60, g)
    return dict(u=u[:, 0], a=net(look(u, g)), b=net(look(u, g)))

if __name__ == '__main__':
    log, out, t = Log('g2_toy'), {}, timer()
    log(f'32 sensors, 4 hidden numbers, embedding of 8 numbers, batch {BATCH}, {STEPS} steps, {SEEDS} seeds, CPU')
    log(f'{"arm":10s} {"loss":>9s} {"std":>8s} {"RankMe":>7s} {"part.":>6s} {"LiDAR":>6s} {"alpha":>6s} {"dust":>5s} {"top":>6s} {"1 dir":>6s}   R^2 mean (lowest to highest)')
    for arm in ARMS:
        runs = [train(arm, s)[0] for s in range(SEEDS)]
        out[arm] = runs
        for when in ([0, -1] if arm == 'agree' else [-1]):
            m = {k: st.mean(r[when][k] for r in runs) for k in runs[0][0]}; r2 = [r[when]['r2'] for r in runs]
            log(f'{"untrained" if when == 0 else arm:10s} {m["loss"]:9.5f} {m["std"]:8.4f} {m["rank"]:7.2f} {m["part"]:6.2f} {m["lidar"]:6.2f} {m["alpha"]:6.2f} {m["dust"]:5.2f} {m["lidar_top"]:6.1f} {m["r2_first"]:6.2f}   {m["r2"]:.2f} ({min(r2):.2f} to {max(r2):.2f})')
    save('g2_toy', out)
    log(f'{t():.0f} s')
