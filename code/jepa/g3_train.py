"""One small encoder on CIFAR-10, two views, with and without SIGReg. Only the weight lambda changes. For jepa-lejepa-tested and jepa-start-here.
Usage: python g3_train.py            about two minutes for a run on a shared Apple GPU, 6 settings with 3 seeds each
LeJEPA in small: no predictor, no slow copy, no stop-gradient. Encoder 6 convolutions -> h (256 numbers) -> projector -> z (64 numbers)."""
import glob, io, math, os, sys, time
import numpy as np
import pyarrow.parquet as pq
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from common import Log, save, timer

torch.set_num_threads(3)
dev, STEPS, BATCH = 'mps', int(os.environ.get('STEPS', 1000)), 256
SEEDS = [int(s) for s in os.environ.get('SEEDS', '0,1,2').split(',')]
ARMS = {'lambda 0': 0, 'lambda 0.002': .002, 'lambda 0.02': .02, 'lambda 0.2': .2, 'lambda 0.8': .8, 'late': .02}   # late: 0 for the first half, then 0.02
LOOK = [0, 50, 100, 200, 300, 500, 750, 1000]


def cifar(split):
    f = glob.glob(os.path.expanduser(f'~/.cache/huggingface/hub/datasets--uoft-cs--cifar10/snapshots/*/*/{split}-*.parquet'))[0]
    t = pq.read_table(f).to_pydict()
    x = np.stack([np.asarray(Image.open(io.BytesIO(d['bytes'])).convert('RGB')) for d in t['img']])
    return torch.from_numpy(x).permute(0, 3, 1, 2).to(dev), torch.tensor(t['label']).to(dev)


def view(x):
    """A random crop, flip, brightness, contrast and colour: the same object, seen another way."""
    n, u = len(x), lambda lo, hi, *s: torch.empty(len(x), *s, device=dev).uniform_(lo, hi)
    x = x.float() / 255
    size = u(.25, 1).sqrt(); room = 1 - size
    flip, zero = torch.where(u(0, 1) < .5, -1., 1.), torch.zeros(n, device=dev)
    grid = torch.stack([torch.stack([size * flip, zero, u(-1, 1) * room], 1), torch.stack([zero, size, u(-1, 1) * room], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(grid, x.shape, align_corners=False), align_corners=False, padding_mode='border')
    x = x * u(.6, 1.4, 1, 1, 1); mid = x.mean((1, 2, 3), keepdim=True); x = (x - mid) * u(.6, 1.4, 1, 1, 1) + mid
    grey = x.mean(1, keepdim=True); x = (x - grey) * u(.6, 1.4, 1, 1, 1) + grey
    x = torch.where(u(0, 1, 1, 1, 1) < .2, grey.expand_as(x), x)
    return (x.clamp(0, 1) - .5) / .25


def conv(i, o, s): return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(conv(3, 32, 1), conv(32, 64, 2), conv(64, 64, 1), conv(64, 128, 2), conv(128, 128, 1), conv(128, 256, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.projector = nn.Sequential(nn.Linear(256, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 64))

    def forward(self, x):
        h = self.encoder(x)
        return h, self.projector(h)


def sigreg(z, slices=256, t_max=3.0, points=17):        # as in g3_sigreg.py
    t = torch.linspace(0, t_max, points, device=dev); bell = torch.exp(-t ** 2 / 2)
    angle = (z @ F.normalize(torch.randn(z.shape[1], slices, device=dev), dim=0))[:, :, None] * t
    gap = (angle.cos().mean(0) - bell) ** 2 + angle.sin().mean(0) ** 2
    return 2 * len(z) * torch.trapezoid(gap * bell, t, dim=1).mean()


def rank(z):
    """Effective rank: exp of the entropy of the singular values of the centred matrix (RankMe formula)."""
    s = torch.linalg.svdvals((z - z.mean(0)).float().cpu()); p = s / s.sum().clamp_min(1e-12) + 1e-7
    return float(torch.exp(-(p * p.log()).sum()))


def knn(bank, by, query, qy, k=20):
    m = bank.mean(0); bank, query, hit = F.normalize(bank - m, dim=1), F.normalize(query - m, dim=1), 0
    for i in range(0, len(query), 1000):
        near = (query[i:i + 1000] @ bank.T).topk(k, 1).indices
        hit += int((F.one_hot(by[near], 10).sum(1).argmax(1) == qy[i:i + 1000]).sum())
    return 100 * hit / len(query)


@torch.no_grad()
def look(net):
    net.eval()
    run = lambda x: [torch.cat(v) for v in zip(*[net((x[i:i + 1000].float() / 255 - .5) / .25) for i in range(0, len(x), 1000)])]
    hb, _ = run(xtr[:10000]); h, z = run(xte); net.train()
    return dict(knn=knn(hb, ytr[:10000], h, yte), std_z=float(z.std(0).mean()), rank_z=rank(z), rank_h=rank(h), sigreg=float(sigreg(z[:256])))


def train(arm, seed):
    torch.manual_seed(seed); net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4); rows, t0 = [], time.time()
    with torch.no_grad():
        for _ in range(30): net(view(xtr[torch.randint(0, len(xtr), (BATCH,), device=dev)]))     # settle BatchNorm
    for step in range(STEPS + 1):
        if step in LOOK or step == STEPS: rows.append(dict(step=step, agree=float(agree.detach()) if step else None, **look(net)))
        if step == STEPS: break
        for g in opt.param_groups: g['lr'] = 1e-3 * min(1, (step + 1) / 100) * .5 * (1 + math.cos(math.pi * step / STEPS))
        x = xtr[torch.randint(0, len(xtr), (BATCH,), device=dev)]
        za, zb = net(view(x))[1], net(view(x))[1]; centre = (za + zb) / 2
        agree = ((za - centre) ** 2 + (zb - centre) ** 2).sum(1).mean() / 2 / za.shape[1]
        lam = 0 if arm == 'late' and step < STEPS // 2 else ARMS[arm]
        loss = (1 - lam) * agree + (lam * (sigreg(za) + sigreg(zb)) / 2 if lam else 0)
        opt.zero_grad(); loss.backward(); opt.step()
    return rows, time.time() - t0


if __name__ == '__main__':
    log, clock = Log('g3_train'), timer()
    (xtr, ytr), (xte, yte) = cifar('train'), cifar('test')
    px = lambda x: F.avg_pool2d(x.float() / 255, 4).flatten(1)
    pixels = knn(px(xtr[:10000]), ytr[:10000], px(xte), yte)
    out = dict(steps=STEPS, batch=BATCH, seeds=SEEDS, pixels=pixels, runs={})
    log(f'CIFAR-10, {STEPS} steps of {BATCH} images, {len(SEEDS)} seeds. k-NN with 10000 labels on h, chance 10%. k-NN on small pixels (8 x 8): {pixels:.1f}%')
    for arm in ARMS:
        for seed in SEEDS:
            rows, sec = train(arm, seed); out['runs'].setdefault(arm, []).append(rows); e = rows[-1]
            log(f'{arm:<13} seed {seed}: agreement {e["agree"]:.6f}  std z {e["std_z"]:.4f}  rank z {e["rank_z"]:5.1f} of 64  rank h {e["rank_h"]:5.1f} of 256  k-NN {rows[0]["knn"]:.1f} -> {e["knn"]:.1f}%   {sec:.0f} s')
            save('g3_train', out)
    log(f'{"":<13}{"k-NN, mean (lowest to highest)":<34}{"rank z":<9}{"rank h"}')
    for arm, runs in out['runs'].items():
        k = [r[-1]['knn'] for r in runs]; m = lambda f: np.mean([r[-1][f] for r in runs])
        log(f'{arm:<13}{np.mean(k):.1f}  ({min(k):.1f} to {max(k):.1f}){"":<14}{m("rank_z"):<9.1f}{m("rank_h"):.1f}')
    out['seconds'] = clock(); save('g3_train', out)
