"""Two rooms, one door, from pixels: a small world model that predicts well, and a planner that still gets lost.

    python g7_rooms.py                 all settings, 3 seeds (Apple GPU) -> results/g7_rooms.json, results/g7_rooms_stdout.txt
    python g7_rooms.py sigreg4 0       one setting, one seed

The agent sees a 64 x 64 picture: a soft dot and a wall with a door. An action is a move of at most 3 pixels.
No reward, no goal and no coordinate in training. Coordinates are used only to draw the world and to measure.
"""
import json, math, os, sys
import torch, torch.nn as nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from common import RESULTS, Log, save, timer

torch.set_num_threads(3)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
S, WALL, HALF, DOOR, DHALF, REACH, HIT = 64, 32.0, 1.5, 20.0, 5.0, 3.0, 3.0         # all in pixels
SETTINGS = dict(alone32=(32, 0.0), sigreg32=(32, 0.1), sigreg4=(4, 0.1))             # numbers in the embedding, weight of SIGReg


# ---------- the world ----------
def step(s, a):
    """Move the dot by a. The wall stops it, except in the door."""
    a = a * (REACH / a.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1.)
    t = (s + a).clamp(2., S - 3.)
    stop = torch.where(s[..., 0] < WALL, t[..., 0].clamp(max=WALL - HALF - 1), t[..., 0].clamp(min=WALL + HALF + 1))
    door = ((s[..., 1] - DOOR).abs() < DHALF) & ((t[..., 1] - DOOR).abs() < DHALF)
    return torch.stack([torch.where(door, t[..., 0], stop), t[..., 1]], -1)


g = torch.arange(S, device=dev).float(); YY, XX = torch.meshgrid(g, g, indexing='ij')
wall = (((XX - WALL).abs() <= HALF) & ((YY - DOOR).abs() > DHALF)).float()


def render(s):
    """Positions in, pictures out: channel 0 is the dot, channel 1 the wall."""
    p = s.reshape(-1, 2)
    d2 = (XX[None] - p[:, 0, None, None])**2 + (YY[None] - p[:, 1, None, None])**2
    return torch.stack([torch.exp(-d2 / (2 * 1.5**2)), wall.expand(len(p), S, S)], 1).reshape(*s.shape[:-1], 2, S, S)


def places(n):
    s = torch.rand(n, 2, device=dev) * (S - 5) + 2
    bad = (s[:, 0] - WALL).abs() < HALF + 1
    s[bad, 0] = WALL - HALF - 1 - torch.rand(int(bad.sum()), device=dev) * 20
    return s


def wander(n, T):
    """Aimless walks: a heading that turns slowly, a random speed."""
    s, head, acts = [places(n)], torch.rand(n, device=dev) * 2 * math.pi, []
    for _ in range(T):
        head = head + 0.5 * torch.randn(n, device=dev); speed = REACH * torch.rand(n, device=dev).sqrt()
        acts.append(torch.stack([head.cos() * speed, head.sin() * speed], -1)); s.append(step(s[-1], acts[-1]))
    return torch.stack(s, 1), torch.stack(acts, 1)


def walking(p, q):
    """The true walking distance: straight inside a room, through the middle of the door to the other room."""
    door = torch.tensor([WALL, DOOR], device=dev)
    same = (p[..., 0] < WALL) == (q[..., 0] < WALL)
    return torch.where(same, (p - q).norm(dim=-1), (p - door).norm(dim=-1) + (q - door).norm(dim=-1))


# ---------- the model ----------
def conv(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.GELU())


def encoder(D):
    return nn.Sequential(conv(2, 32), conv(32, 64), conv(64, 64), conv(64, 64), nn.Flatten(),
                         nn.Linear(64 * 16, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Linear(256, D)).to(dev)


class Predictor(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D + 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, D))

    def forward(self, s, a): return s + self.net(torch.cat([s, a / REACH], -1))


t = torch.linspace(0, 3, 17, device=dev); bell = torch.exp(-t**2 / 2)
area = torch.full((17,), 3 / 8, device=dev); area[[0, -1]] /= 2; area = area * bell


def sigreg(z, slices=256):
    side = torch.randn(z.size(1), slices, device=dev); x = (z @ (side / side.norm(dim=0)))[..., None] * t
    return (((x.cos().mean(0) - bell)**2 + x.sin().mean(0)**2) @ area).mean() * z.size(0)


def train(D, lam, updates=800, batch=128, T=4):
    enc, pred = encoder(D), Predictor(D).to(dev)
    opt = torch.optim.AdamW([*enc.parameters(), *pred.parameters()], lr=1e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=updates, pct_start=0.05)
    curve = []
    for k in range(updates):
        s, a = wander(batch, T)
        z = enc(render(s).flatten(0, 1)).view(batch, T + 1, D)
        guess, error = z[:, 0], 0.
        for i in range(T):                                          # four steps in the head, without looking again
            guess = pred(guess, a[:, i]); error = error + (guess - z[:, i + 1]).pow(2).mean() / T
        loss = error
        if lam: loss = loss + lam * sum(sigreg(z[:, i]) for i in range(T + 1)) / (T + 1)
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
        if k % 50 == 0 or k == updates - 1: curve.append([k, error.item(), z[:, 0].std(0).mean().item()])
    return enc.eval(), pred.eval(), curve


# ---------- measures ----------
def embed(enc, s): return torch.cat([enc(render(c)) for c in s.split(2048)])


def rank(x, y):
    r = torch.stack([v.argsort().argsort().float() for v in (x, y)]); return torch.corrcoef(r)[0, 1].item()


def probe(Z, P):
    """A small network that reads the position from the embedding: 8,000 places to learn from."""
    mid, width = Z.mean(0), Z.std(0) + 1e-8
    m = nn.Sequential(nn.Linear(Z.size(1), 128), nn.GELU(), nn.Linear(128, 2)).to(dev); o = torch.optim.Adam(m.parameters(), 3e-3)
    with torch.enable_grad():
        for _ in range(1500):
            i = torch.randint(0, len(Z), (512,), device=dev)
            l = (m((Z[i] - mid) / width) * 20 + 32 - P[i]).pow(2).mean(); o.zero_grad(); l.backward(); o.step()
    return lambda z: m((z - mid) / width) * 20 + 32


def neighbour_map(enc, n=2000, k=15):
    """A ruler along the cloud, as in arXiv 2610.25013: 2,000 embeddings from the training walks are stones. Two stones are
    linked if each is among the 15 nearest of the other. The distance of two stones is the shortest way over links."""
    s, _ = wander(n, 1); stones = embed(enc, s[:, 1]); apart = torch.cdist(stones, stones)
    near = apart.topk(k + 1, largest=False).indices[:, 1:]
    link = torch.zeros(n, n, device=dev, dtype=torch.bool).scatter_(1, near, True); link = link & link.T
    i, j = link.cpu().nonzero(as_tuple=True)
    ways = shortest_path(csr_matrix((apart.cpu()[i, j].numpy(), (i.numpy(), j.numpy())), (n, n)), directed=False)
    ways = torch.from_numpy(ways).float(); missing = ways.isinf().float().mean().item(); ways[ways.isinf()] = 1e4

    def along(z, goal, m=4):                                        # z (B, N, D), goal (B, D): the shortest way over the 4 nearest stones of each end
        B, N, D = z.shape; ends = torch.cdist(goal, stones).topk(m, largest=False)
        home = (table[ends.indices] + ends.values[..., None]).min(1).values                       # from every stone to this goal
        gap, best = torch.cdist(z.reshape(1, B * N, D), stones[None])[0], torch.full((B, N), 1e9, device=dev)
        for _ in range(m):
            length, stone = gap.min(1, keepdim=True); gap.scatter_(1, stone, 1e9)
            best = torch.minimum(best, length.view(B, N) + home.gather(1, stone.view(B, N)))
        return best
    table = ways.to(dev)
    return along, missing


# ---------- acting: search with the cross-entropy method, do one step, look again ----------
def cem(start, H, mean, roll, score, N=300, K=30, rounds=10):
    B = len(start); width = torch.full((B, H, 2), 1.5, device=dev)
    for _ in range(rounds):
        U = mean[:, None] + width[:, None] * torch.randn(B, N, H, 2, device=dev); U[:, 0] = mean
        U = U * (REACH / U.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1.)
        x = start[:, None].expand(B, N, -1)
        for k in range(H): x = roll(x, U[:, :, k])
        best = score(x).topk(K, largest=False).indices
        elite = U.gather(1, best[..., None, None].expand(B, K, H, 2)); mean = elite.mean(1); width = elite.std(1) + 0.05
    return mean


def trips(see, roll, ruler, H, cross, seed, B=100, budget=40, film=None):
    """`see` turns a position into what the planner gets, `ruler(goal)` gives the score of an imagined end."""
    torch.manual_seed(1000 + seed); s, goal = places(B * 8), places(B * 8)
    other = (s[:, 0] < WALL) != (goal[:, 0] < WALL)
    ok = (other if cross else ~other) & ((s - goal).norm(dim=-1) > 12); s, goal = s[ok][:B], goal[ok][:B]
    if film: s, goal = (torch.tensor([p], device=dev) for p in film)
    B = len(s); hit = torch.zeros(B, device=dev, dtype=torch.bool); mean = torch.zeros(B, H, 2, device=dev); path = [s]
    head = torch.rand(B, device=dev) * 2 * math.pi
    for _ in range(budget):
        on = (~hit).nonzero()[:, 0]                                 # the trips that are still going
        if not len(on): break
        if ruler is None:
            head = head + .5 * torch.randn(B, device=dev); a = REACH * torch.stack([head.cos(), head.sin()], -1)
        else:
            plan = cem(see(s[on]), H, mean[on], roll, ruler(goal[on])); a = torch.zeros_like(s); a[on] = plan[:, 0]
            mean[on] = torch.cat([plan[:, 1:], torch.zeros(len(on), 1, 2, device=dev)], 1)
        s = torch.where(hit[:, None], s, step(s, a)); hit = hit | ((s - goal).norm(dim=-1) < HIT); path.append(s)
    return [[round(v, 1) for v in p[0].tolist()] for p in path] if film else 100 * hit.float().mean().item()


TRIP = ([14., 46.], [50., 46.])                                     # the trip of the pictures: same height, the door is far up


def study(name, seed):
    D, lam = SETTINGS[name]; torch.manual_seed(seed); clock = timer()
    enc, pred, curve = train(D, lam); torch.set_grad_enabled(False); trained = clock()
    P, Q = places(8000), places(2000); ZP, ZQ = embed(enc, P), embed(enc, Q); read = probe(ZP, P)
    a, b, za, zb = Q[:1000], Q[1000:], ZQ[:1000], ZQ[1000:]; same = (a[:, 0] < WALL) == (b[:, 0] < WALL)
    flat, true = (za - zb).norm(dim=-1), walking(a, b)
    r = dict(name=name, seed=seed, D=D, lam=lam, loss=sum(c[1] for c in curve[-3:]) / 3, spread=ZP.std(0).mean().item(), curve=curve,
             probe_px=(read(ZQ) - Q).pow(2).sum(-1).mean().sqrt().item(), rank_same=rank(flat[same], true[same]), rank_all=rank(flat, true))
    s, u = wander(1000, 10); z0 = h = embed(enc, s[:, 0]); r['ahead'] = {}
    for k in range(10):
        h = pred(h, u[:, k]); zt = embed(enc, s[:, k + 1])
        if k + 1 in (1, 5, 10):
            r['ahead'][k + 1] = dict(error=(h - zt).pow(2).mean().item(), stay=(z0 - zt).pow(2).mean().item(),
                                     px=(read(h) - s[:, k + 1]).norm(dim=-1).mean().item(), moved=(s[:, k + 1] - s[:, 0]).norm(dim=-1).mean().item())
    see = lambda s: enc(render(s))
    straight = lambda goal: (lambda zg: lambda z: (z - zg[:, None]).pow(2).sum(-1))(see(goal))
    along, r['missing'] = neighbour_map(enc); ruler = lambda goal: (lambda zg: lambda z: along(z, zg))(see(goal))
    r['along_rank'] = rank(along(za[:, None], zb)[:, 0], true)
    for key, score in (('straight', straight), ('along', ruler)): r[key] = [trips(see, pred, score, 10, cross, seed) for cross in (False, True)]
    if seed == 0:                                                   # for the pictures: the score of every place, for one goal
        n = 30; c = torch.linspace(3, 60, n, device=dev); grid = torch.stack(torch.meshgrid(c, c, indexing='xy'), -1).view(-1, 2)
        goal = torch.tensor([TRIP[1]], device=dev); z = embed(enc, grid)[None]
        r['land'] = {k: [round(v, 3) for v in f(goal)(z)[0].tolist()] for k, f in (('straight', lambda goal: lambda z: straight(goal)(z).sqrt()), ('along', ruler))}
        r['land']['walk'] = [round(v, 2) for v in walking(grid, goal).tolist()]
        r['paths'] = {k: trips(see, pred, f, 10, True, 0, film=TRIP) for k, f in (('straight', straight), ('along', ruler))}
    torch.set_grad_enabled(True); r['seconds'] = [trained, clock()]
    return r


def no_model(seed):
    """The same trips without a learned model: a random walk, and the same search inside the true world."""
    torch.set_grad_enabled(False); me = lambda s: s; out = dict(random=[trips(me, None, None, 1, c, seed) for c in (False, True)])
    line = lambda goal: lambda x: (x - goal[:, None]).norm(dim=-1)
    walk = lambda goal: lambda x: walking(x, goal[:, None])
    for H in (5, 10, 20): out[f'line{H}'] = [trips(me, step, line, H, c, seed) for c in (False, True)]
    out['walk10'] = [trips(me, step, walk, 10, c, seed) for c in (False, True)]
    if seed == 0: out['path'] = trips(me, step, line, 10, True, 0, film=TRIP)
    torch.set_grad_enabled(True)
    return out


def report(data):
    say = Log('g7_rooms'); m = lambda v: sum(v) / len(v)
    say('Two rooms from pixels: 800 updates, plans of 10 steps, at most 40 actions. Mean of 3 seeds, 100 trips per seed and column.\n')
    say(f'{"":34s}{"loss":>9s}{"spread":>8s}{"probe":>8s}{"rank":>7s}{"trips that arrive, %":>24s}'); say(f'{"":34s}{"":17s}{"px":>8s}{"":7s}{"same room":>12s}{"other room":>12s}')
    T = list(data['true'].values())
    for key, name in (('random', 'random walk'), ('line10', 'true world, straight distance'), ('walk10', 'true world, walking distance')):
        say(f'{name:34s}{"":32s}{m([t[key][0] for t in T]):12.0f}{m([t[key][1] for t in T]):12.0f}')
    for n in SETTINGS:
        R = [data['runs'][f'{n}_{s}'] for s in range(3)]; g = lambda k: m([r[k] for r in R])
        name = {'alone32': 'prediction alone, 32 numbers', 'sigreg32': '+ SIGReg, 32 numbers', 'sigreg4': '+ SIGReg, 4 numbers'}[n]
        say(f'{name:34s}{g("loss"):9.1e}{g("spread"):8.3f}{g("probe_px"):8.2f}{g("rank_all"):7.2f}{m([r["straight"][0] for r in R]):12.0f}{m([r["straight"][1] for r in R]):12.0f}')
        say(f'{"   the same, ruler along the cloud":34s}{"":25s}{g("along_rank"):7.2f}{m([r["along"][0] for r in R]):12.0f}{m([r["along"][1] for r in R]):12.0f}')


if __name__ == '__main__':
    f = os.path.join(RESULTS, 'g7_rooms.json'); data = json.load(open(f)) if os.path.exists(f) else dict(runs={}, true={})
    clock = timer(); todo = [(sys.argv[1], int(sys.argv[2]))] if len(sys.argv) > 2 else [(n, s) for s in range(3) for n in SETTINGS]
    for seed in range(3):
        if str(seed) not in data['true']: data['true'][str(seed)] = no_model(seed); save('g7_rooms', data); print('true', seed, data['true'][str(seed)]['line10'], f'{clock():.0f} s', flush=True)
    for n, s in todo:
        if f'{n}_{s}' not in data['runs']:
            r = data['runs'][f'{n}_{s}'] = study(n, s); save('g7_rooms', data)
            print({k: r[k] for k in ('name', 'seed', 'loss', 'spread', 'probe_px', 'rank_all', 'along_rank', 'missing', 'straight', 'along', 'seconds')}, flush=True)
    if len(data['runs']) == 3 * len(SETTINGS): report(data)
