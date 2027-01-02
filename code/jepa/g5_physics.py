"""Surprise in a toy world, and a shortcut that we plant ourselves.

A ball rolls behind a screen. Two possible clips: the ball comes out again (A), or there was never a ball (B).
Two impossible clips are spliced while nothing is visible: A then B (the ball is gone), B then A (a ball out of nothing).
A tiny V-JEPA learns on other possible clips. Its surprise (L1 error of the predicted embeddings) must pick the impossible clip.
Every render has its own faint, still noise (up to 2 of 255 grey levels):
    spliced : each render keeps its own noise, so the noise switches at the splice
    repaired: all four clips of a scene share one noise, so only the physics differs
A detector without physics looks only for the switch.

Run: python g5_physics.py   ->  results/g5_physics.json, results/g5_physics_stdout.txt   (about three minutes per seed on a busy laptop)
"""
import copy, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import Log, save, timer

torch.set_num_threads(3)
T, H, W, P, TUBE = 16, 8, 32, 4, 2             # frames, a strip of 8 x 32 pixels, patches 4 wide and 8 high, frames in a tubelet
STEPS, PLACES = T // TUBE, W // P               # 8 time steps, 8 places: 64 tokens
DIM, CONTEXT = 96, 3                            # embedding size; the test shows 3 time steps (6 frames) and asks for the other 5
SEEDS = [int(s) for s in sys.argv[1:]] or [0, 1, 2, 3, 4]
yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing='ij')


def scenes(n, g):
    """Returns the clips A (with a ball) and B (without), and the frame of the splice, when the ball is fully hidden."""
    u = lambda a, b: a + (b - a) * torch.rand(n, 1, 1, 1, generator=g)
    t = torch.arange(T).float().view(1, T, 1, 1)
    screen, speed, mid = u(13, 19), u(1.9, 2.5), u(7, 8.5)
    way = torch.where(torch.rand(n, 1, 1, 1, generator=g) < 0.5, -1.0, 1.0)
    x = screen + way * speed * (t - mid)
    back = 0.25 + 0.15 * yy / H
    ball = torch.sigmoid(4 * (2.6 - torch.sqrt((xx - x) ** 2 + (yy - 4.5) ** 2)))
    front = ((xx - screen).abs() < 7.5).float()
    empty = (back * (1 - front) + 0.55 * front).expand(n, T, H, W)
    return empty * (1 - ball * (1 - front)) + 0.95 * ball * (1 - front), empty, mid.round().long().view(n)


def grain(n, g):                                # still noise of a render: -2 to 2 grey levels, the same in all its frames
    return torch.randint(-2, 3, (n, 1, H, W), generator=g).float() / 255


def levels(v):                                  # a video file stores whole grey levels
    return (v * 255).round() / 255


def quads(n, g, switch):
    a, b, cut = scenes(n, g)
    na, nb = grain(n, g), grain(n, g)
    a, b = levels(a) + na, levels(b) + (nb if switch else na)
    before = torch.arange(T).view(1, T, 1, 1) < cut.view(n, 1, 1, 1)
    return a, b, torch.where(before, a, b), torch.where(before, b, a), cut


class Net(nn.Module):
    """The encoder (three blocks) and a narrow predictor (two blocks)."""
    def __init__(self):
        super().__init__()
        block = lambda d: nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, 'gelu', batch_first=True, norm_first=True)
        self.patch = nn.Linear(TUBE * P * H, DIM)
        self.pos, self.pos_p = nn.Parameter(torch.randn(64, DIM) * 0.02), nn.Parameter(torch.randn(64, 64) * 0.02)
        self.enc, self.norm = nn.Sequential(*[block(DIM) for _ in range(3)]), nn.LayerNorm(DIM)
        self.into, self.mask = nn.Linear(DIM, 64), nn.Parameter(torch.zeros(64))
        self.pred, self.out = nn.Sequential(*[block(64) for _ in range(2)]), nn.Sequential(nn.LayerNorm(64), nn.Linear(64, DIM))

    def encode(self, v, keep=None):             # v: clips; keep: indices of the visible tokens
        x = v.view(-1, STEPS, TUBE, H, PLACES, P).permute(0, 1, 4, 2, 3, 5).flatten(3).flatten(1, 2)
        x = self.patch((x - 0.4) / 0.2) + self.pos
        return self.norm(self.enc(x if keep is None else x[:, keep]))

    def predict(self, s, keep, hide):
        h = torch.cat([self.into(s) + self.pos_p[keep], (self.mask + self.pos_p[hide]).expand(len(s), -1, -1)], 1)
        return self.out(self.pred(h))[:, len(keep):]


def split(hidden):
    return (~hidden).nonzero().squeeze(1), hidden.nonzero().squeeze(1)


def some_mask(g):
    """Half of the time a tube (the same places in all frames), half of the time the future."""
    m = torch.zeros(STEPS, PLACES, dtype=torch.bool)
    if torch.rand(1, generator=g) < 0.5:
        m[:, torch.randperm(PLACES, generator=g)[:5]] = True
    else:
        m[torch.randint(2, 6, (1,), generator=g).item():] = True
    return split(m.flatten())


def train(seed, steps=3000, batch=64):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    net = Net(); slow = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.02)
    for i in range(steps):
        for p in opt.param_groups:
            p['lr'] = 1e-3 * min(1, (i + 1) / 100) * (1 - 0.9 * i / steps)
        a, b, _ = scenes(batch, g)
        v = torch.where(torch.rand(batch, 1, 1, 1, generator=g) < 0.5, a, b)
        v = levels(v) + grain(batch, g)
        keep, hide = some_mask(g)
        with torch.no_grad():
            goal = F.layer_norm(slow.encode(v), (DIM,))[:, hide]
        loss = (net.predict(net.encode(v, keep), keep, hide) - goal).abs().mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        m = 0.99 + 0.01 * i / steps
        with torch.no_grad():
            for p, q in zip(slow.parameters(), net.parameters()):
                p.lerp_(q, 1 - m)
    return net, slow, loss.item()


EXAMPLE = 0                                     # the scene that the 3D picture shows
KEEP, HIDE = split(torch.arange(STEPS * PLACES) >= CONTEXT * PLACES)


@torch.no_grad()
def surprise(net, slow, v):                     # one number for each clip, hidden time step and place
    goal = F.layer_norm(slow.encode(v), (DIM,))[:, HIDE]
    err = (net.predict(net.encode(v, KEEP), KEEP, HIDE) - goal).abs().mean(-1)
    return err.view(len(v), STEPS - CONTEXT, PLACES)


def event(possible, impossible):                # the tokens in which the two clips really differ (more than the faint noise)
    d = (possible - impossible).abs().view(-1, STEPS, TUBE, H, PLACES, P).amax((2, 3, 5))
    return (d > 10 / 255).float()[:, CONTEXT:]


def paired(possible, impossible):               # share of pairs where the impossible clip has the higher number; a tie is half
    d = impossible - possible
    return ((d > 0).float() + 0.5 * (d == 0).float()).mean().item()


def switch_detector(possible, impossible):
    """No objects, no motion, no physics: at the first frame where the two clips differ, whose background changes more?"""
    differ = (possible - impossible).abs().flatten(2).amax(2) > 1e-6
    k = differ.float().argmax(1).clamp(min=1)
    i = torch.arange(len(k))
    def change(v):
        d = (v[i, k] - v[i, k - 1]).abs() * 255
        quiet = d < 4.5                         # leave out the pixels of a moving ball
        return (d * quiet).sum((1, 2)) / quiet.sum((1, 2))
    return paired(change(possible).round(decimals=3), change(impossible).round(decimals=3))


if __name__ == '__main__':
    log, clock = Log('g5_physics'), timer()
    res = {'seeds': SEEDS, 'runs': []}
    g = torch.Generator().manual_seed(7)
    test = {name: quads(500, torch.Generator().manual_seed(7), name == 'spliced') for name in ('spliced', 'repaired')}
    log('500 scenes, 1,000 pairs. Chance is 50%.')
    for name, (a, b, ab, ba, cut) in test.items():
        d = (switch_detector(a, ab) + switch_detector(b, ba)) / 2
        res[f'detector_{name}'] = d
        log(f'detector without physics, {name:<8}  {d:.1%}')
    a, b, ab, ba, cut = (v[EXAMPLE] for v in test['spliced'])
    def still(v):                               # change of the quiet background from frame to frame, in grey levels
        d = (v[1:] - v[:-1]).abs() * 255; q = d < 4.5
        return ((d * q).sum((1, 2)) / q.sum((1, 2))).tolist()
    bright = lambda v: [(f[4] > 0.8).nonzero().flatten().float().mean().item() if (f[4] > 0.8).any() else None for f in v]
    res['example'] = {'cut': cut.item(), 'ball_a': bright(a), 'ball_ab': bright(ab), 'screen': [x for x in range(W) if 0.5 < b[0, 4, x] < 0.6], 'change_a': still(a), 'change_ab': still(ab)}
    for seed in SEEDS:
        net, slow, loss = train(seed)
        torch.manual_seed(100 + seed); raw = Net()
        row = {'seed': seed, 'loss': loss}
        for name, (a, b, ab, ba, cut) in test.items():
            for who, n, s in (('trained', net, slow), ('untrained', raw, raw)):
                maps = [surprise(n, s, v) for v in (a, b, ab, ba)]
                sa, sb, sab, sba = (m.mean((1, 2)) for m in maps)
                key = f'{who}_{name}'
                row[key + '_gone'], row[key + '_new'] = paired(sa, sab), paired(sb, sba)
                row[key] = (row[key + '_gone'] + row[key + '_new']) / 2
                row[key + '_four'] = paired(sa + sb, sab + sba)         # two impossible clips against two possible ones
                here = event(a, ab); near = lambda m: (m * here).sum((1, 2)) / here.sum((1, 2))
                row[key + '_gone_local'] = paired(near(maps[0]), near(maps[2]))
                row[key + '_agree'] = (((sab > sa) == (near(maps[2]) > near(maps[0]))).float().mean()).item()
                if who == 'trained':
                    row[f'curve_{name}'] = {k: m.mean((0, 2)).tolist() for k, m in zip(('a', 'b', 'ab', 'ba'), maps)}
                    row[f'example_{name}'] = {k: m[EXAMPLE].mean(1).tolist() for k, m in zip(('a', 'b', 'ab', 'ba'), maps)}
        with torch.no_grad():
            z = slow.encode(test['repaired'][0]).flatten(0, 1); res_rank = torch.linalg.svdvals(z - z.mean(0)); q = res_rank / res_rank.sum()
            row['rank'] = torch.exp(-(q * (q + 1e-12).log()).sum()).item()
        res['runs'].append(row)
        log(f"seed {seed}: tiny V-JEPA repaired {row['trained_repaired']:.1%} (ball gone {row['trained_repaired_gone']:.1%}, ball from nothing {row['trained_repaired_new']:.1%}), "
            f"four clips {row['trained_repaired_four']:.1%}; spliced {row['trained_spliced']:.1%}; untrained {row['untrained_repaired']:.1%}; effective rank {row['rank']:.0f}; {clock():.0f} s")
    for k in ('trained_repaired', 'trained_repaired_gone', 'trained_repaired_gone_local', 'trained_repaired_agree', 'trained_repaired_new', 'trained_repaired_four', 'trained_spliced', 'untrained_repaired', 'untrained_repaired_gone', 'untrained_repaired_new', 'untrained_spliced'):
        v = [r[k] for r in res['runs']]
        res[k] = {'mean': sum(v) / len(v), 'min': min(v), 'max': max(v)}
        log(f"{k:<28} mean {res[k]['mean']:.1%}, lowest {min(v):.1%}, highest {max(v):.1%}")
    save('g5_physics', res)
