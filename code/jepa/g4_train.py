"""A small I-JEPA that trains on a laptop: CIFAR-10, no labels, one file.

    python g4_train.py --epochs 20                   # the real recipe, seed 0
    python g4_train.py --arm collapse --epochs 5     # no stop-gradient and no slow copy: watch it die
    python g4_train.py --arm sigreg                  # SIGReg in place of the slow copy
    python g4_train.py --arm labels                  # the same encoder, trained with the labels
    python g4_train.py --arm pixels --epochs 0       # raw pixels, no network

It needs torch, numpy, pyarrow, Pillow, and CIFAR-10:   hf download uoft-cs/cifar10 --repo-type dataset
Each run prints one line per check and writes results/g4_<arm>_e<epochs>_s<seed>.json.
"""
import argparse, copy, glob, io, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--arm', default='ijepa', choices=['ijepa', 'collapse', 'sigreg', 'labels', 'pixels'])
ap.add_argument('--epochs', type=int, default=60)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--masks', default='blocks', choices=['blocks', 'random'])   # random: the same number of hidden patches, scattered
ap.add_argument('--init', default='default', choices=['default', 'small'])   # small: normal(0.02) for the patch layer
ap.add_argument('--batch', type=int, default=128)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--ema', type=float, default=0.996)
ap.add_argument('--lam', type=float, default=0.05)      # weight of SIGReg
ap.add_argument('--checks', type=int, default=12)       # how often we stop and measure
ap.add_argument('--tag', default='')
A = ap.parse_args()

dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(3); torch.manual_seed(A.seed); np.random.seed(A.seed)
GRID, PATCH = 8, 4                        # 32 pixels = 8 x 8 patches of 4 pixels: 64 tokens
DIM, DEPTH, HEADS = 192, 6, 3             # the encoder
P_DIM, P_DEPTH = 96, 3                    # the predictor: half as wide, half as deep


# ---------- 1. The data ----------
def load(split):
    from PIL import Image; import pyarrow.parquet as pq
    path = glob.glob(os.path.expanduser(f'~/.cache/huggingface/hub/datasets--uoft-cs--cifar10/snapshots/*/plain_text/{split}-*.parquet'))
    if not path: raise SystemExit('CIFAR-10 is not in the cache. Run: hf download uoft-cs/cifar10 --repo-type dataset')
    table = pq.read_table(path[0]).to_pydict()
    x = np.stack([np.asarray(Image.open(io.BytesIO(i['bytes'])).convert('RGB')) for i in table['img']])
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255, torch.tensor(table['label'])

def crop(x):
    """Cut a random part (30% to 100% of the picture) and scale it back to 32 pixels. No flip, no colour change."""
    n = len(x); area = torch.empty(n).uniform_(.3, 1); ratio = torch.exp(torch.empty(n).uniform_(math.log(3/4), math.log(4/3)))
    w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    at = torch.zeros(n, 2, 3); at[:, 0, 0], at[:, 1, 1] = w, h
    at[:, 0, 2], at[:, 1, 2] = (1 - w) * (2 * torch.rand(n) - 1), (1 - h) * (2 * torch.rand(n) - 1)
    return F.grid_sample(x, F.affine_grid(at, x.shape, align_corners=False).to(dev), align_corners=False, padding_mode='border')


# ---------- 2. The masks ----------
def block_size(area, aspect):
    n = int(GRID * GRID * np.random.uniform(*area)); a = np.random.uniform(*aspect)
    return min(GRID, round(math.sqrt(n * a))), min(GRID, round(math.sqrt(n / a)))          # height, width

def place(n, h, w):
    """n blocks of h x w at random places, as a yes/no grid [n, GRID, GRID]."""
    top, left = torch.randint(GRID - h + 1, (n, 1)), torch.randint(GRID - w + 1, (n, 1)); i = torch.arange(GRID)
    return ((i >= top) & (i < top + h))[:, :, None] & ((i >= left) & (i < left + w))[:, None, :]

def sample_masks(n, m=4):
    """Patch numbers for a batch: the context [n, c] and the targets [m, n, h*w]. One block size per batch, free places."""
    h, w = block_size((.15, .2), (.75, 1.5)); H, W = block_size((.85, 1.), (1., 1.))
    while True:
        targets = place(m * n, h, w).flatten(1)
        if A.masks == 'random':                                     # the same count, scattered over the grid
            targets = torch.zeros(m * n, GRID * GRID).scatter_(1, torch.rand(m * n, GRID * GRID).topk(h * w).indices, 1.).bool()
        context = place(n, H, W).flatten(1) & ~targets.view(m, n, -1).any(0)                # no target patch may stay
        c = int(context.sum(1).min())                               # all pictures of a batch keep the same number
        if c >= 6: break
    keep = (torch.rand(n, GRID * GRID) + context).topk(c).indices   # a random choice, so the cut has no favourite corner
    return keep.to(dev), targets.nonzero()[:, 1].view(m, n, h * w).to(dev)


# ---------- 3. The networks ----------
def positions(d):
    """Fixed sine-cosine position codes for the grid [1, 64, d]: one half for the column, one half for the row."""
    def line(p):
        a = np.outer(p, 1 / 10000 ** (np.arange(d // 4) / (d / 4))); return np.concatenate([np.sin(a), np.cos(a)], 1)
    row, col = np.meshgrid(np.arange(GRID), np.arange(GRID), indexing='ij')
    return torch.tensor(np.concatenate([line(col.ravel()), line(row.ravel())], 1)).float()[None]

def pick(x, idx): return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.size(-1)))     # x [n, t, d], idx [n, k] -> [n, k, d]

class Block(nn.Module):
    def __init__(self, d):
        super().__init__(); self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d); self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        n, t, d = x.shape; q, k, v = self.qkv(self.n1(x)).view(n, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d)); return x + self.mlp(self.n2(x))

def init(m):
    if isinstance(m, nn.Linear): nn.init.trunc_normal_(m.weight, std=.02); nn.init.zeros_(m.bias)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__(); self.patch = nn.Conv2d(3, DIM, PATCH, PATCH); self.register_buffer('pos', positions(DIM))
        self.blocks = nn.Sequential(*[Block(DIM) for _ in range(DEPTH)]); self.norm = nn.LayerNorm(DIM); self.apply(init)
        if A.init == 'small': nn.init.trunc_normal_(self.patch.weight, std=.02); nn.init.zeros_(self.patch.bias)
    def forward(self, x, keep=None):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos     # the address goes in first ...
        if keep is not None: x = pick(x, keep)                      # ... then the hidden patches go out
        return self.norm(self.blocks(x))

class Predictor(nn.Module):
    def __init__(self):
        super().__init__(); self.inp, self.out = nn.Linear(DIM, P_DIM), nn.Linear(P_DIM, DIM); self.register_buffer('pos', positions(P_DIM))
        self.blocks = nn.Sequential(*[Block(P_DIM) for _ in range(P_DEPTH)]); self.norm = nn.LayerNorm(P_DIM); self.apply(init)
        self.hole = nn.Parameter(.02 * torch.randn(1, 1, P_DIM))    # one learned vector: "something is missing here"
    def forward(self, s_x, context, targets):
        m, n, k = targets.shape; pos = self.pos.expand(n, -1, -1)
        seen = self.inp(s_x) + pick(pos, context)
        ask = self.hole + torch.cat([pick(pos, t) for t in targets])                       # [m*n, k, d]: the address of each hole
        x = self.blocks(torch.cat([seen.repeat(m, 1, 1), ask], 1))                         # each target block is guessed alone
        return self.out(self.norm(x[:, -k:]))


# ---------- 4. The losses ----------
T = torch.linspace(0, 3, 17, device=dev); BELL = torch.exp(-T ** 2 / 2); W = torch.full((17,), 2 * 3 / 16, device=dev); W[[0, -1]] = 3 / 16

def sigreg(z, slices=256):
    """z [groups, n, d]. Look at each cloud from random sides; each shadow must look like a bell curve (Epps-Pulley test)."""
    a = torch.randn(z.size(-1), slices, device=dev); xt = (z @ (a / a.norm(dim=0)))[..., None] * T
    return (((xt.cos().mean(1) - BELL) ** 2 + xt.sin().mean(1) ** 2) @ (W * BELL)).mean() * z.size(1)

def jepa_loss(x, enc, pred, slow):
    context, targets = sample_masks(len(x)); flat = targets.flatten(0, 1)
    if A.arm == 'ijepa':
        with torch.no_grad(): s_y = F.layer_norm(slow(x), (DIM,))   # the slow copy sees the FULL picture; no gradient
    else: s_y = enc(x)                                              # the two other arms: same network, gradient flows
    goal = pick(s_y.repeat(4, 1, 1), flat)                          # cut the targets out of the OUTPUT
    guess = pred(enc(x, context), context, targets)
    if A.arm != 'sigreg': return F.smooth_l1_loss(guess, goal)
    some = torch.randperm(GRID * GRID, device=dev)[:8]              # 8 places; at each place, one cloud over the batch
    return (1 - A.lam) * F.mse_loss(guess, goal) + A.lam * sigreg(s_y[:, some].transpose(0, 1))


# ---------- 5. Is it alive, and is it any good? ----------
@torch.no_grad()
def embed(f, x): return torch.cat([f(x[i:i + 1000]) for i in range(0, len(x), 1000)])

@torch.no_grad()
def health(net):
    """Spread, effective rank, and the share of the patch variance that is only the address. 2000 test pictures."""
    s = embed(net, Xte[:2000]); share = s.mean(0).var(0, unbiased=False).sum() / s.flatten(0, 1).var(0, unbiased=False).sum()
    z = s.mean(1).cpu().double(); z = z - z.mean(0); e = torch.linalg.svdvals(z) ** 2; p = e / e.sum()
    return dict(std=z.std(0).mean().item(), rank=torch.exp(-(p * (p + 1e-12).log()).sum()).item(), position=share.item())

def probe(f):
    """Two exams on frozen embeddings, in % of the 10,000 test pictures: 20 nearest neighbours, and one linear layer."""
    a, b = embed(f, Xtr), embed(f, Xte); na, nb = F.normalize(a, dim=1), F.normalize(b, dim=1); hit = 0
    for i in range(0, len(nb), 1000):
        near, j = (nb[i:i + 1000] @ na.T).topk(20); vote = torch.zeros(len(near), 10, device=dev).scatter_add_(1, Ytr[j], (near / .07).exp())
        hit += (vote.argmax(1) == Yte[i:i + 1000]).sum().item()
    mean, std = a.mean(0), a.std(0) + 1e-6; a, b = (a - mean) / std, (b - mean) / std
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1); lin = nn.Linear(a.size(1), 10).to(dev); steps = 20 * (len(a) // 512)
        opt = torch.optim.AdamW(lin.parameters(), 1e-3, weight_decay=1e-4); cool = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(20):
            for j in torch.randperm(len(a)).to(dev)[:len(a) // 512 * 512].view(-1, 512):
                opt.zero_grad(); F.cross_entropy(lin(a[j]), Ytr[j]).backward(); opt.step(); cool.step()
    return dict(knn=100 * hit / len(Xte), linear=100 * (lin(b).argmax(1) == Yte).float().mean().item())


# ---------- 6. Training ----------
def groups(nets):
    """Weight decay pulls on the matrices only, not on biases and norms."""
    ps = [p for net in nets for p in net.parameters()]
    return [{'params': [p for p in ps if p.ndim > 1], 'weight_decay': .05}, {'params': [p for p in ps if p.ndim <= 1], 'weight_decay': 0.}]

def train():
    enc, pred, head = Encoder().to(dev), Predictor().to(dev), nn.Linear(DIM, 10).to(dev); slow = copy.deepcopy(enc).requires_grad_(False)
    judged = slow if A.arm == 'ijepa' else enc                      # I-JEPA keeps the slow copy
    opt = torch.optim.AdamW(groups([enc, head] if A.arm == 'labels' else [enc, pred]), A.lr)
    per_epoch = len(Xtr) // A.batch; total = A.epochs * per_epoch; warm = total // 10; every = max(1, total // A.checks)
    size = lambda net: sum(p.numel() for p in net.parameters()) / 1e6
    say(f'arm {A.arm}, seed {A.seed}, {A.epochs} epochs = {total} steps; encoder {size(enc):.2f}M, predictor {size(pred):.2f}M parameters, {dev}')
    log, losses, clouds, spent = [], [], [], 0.
    def check(step):
        row = dict(step=step, epoch=step / per_epoch, loss=torch.stack(losses[-100:]).mean().item() if losses else None, **health(judged),
                   **probe(lambda x: judged(x).mean(1)), seconds=spent); log.append(row)
        clouds.append(embed(lambda x: judged(x).mean(1), Xte[:2000]).cpu())      # kept for the pictures of the page
        say(f"epoch {row['epoch']:5.1f}  loss {row['loss'] or float('nan'):.5f}  std {row['std']:.4f}  rank {row['rank']:5.1f}  "
            f"position {row['position']:.2f}  kNN {row['knn']:.1f}  linear {row['linear']:.1f}  {spent:5.0f} s")
    check(0); clock = time.time()
    for step in range(total):
        if step % per_epoch == 0: order = torch.randperm(len(Xtr), device=dev)
        i = order[step % per_epoch * A.batch:][:A.batch]; x = crop(Xtr[i])
        rate = (.2 + .8 * step / warm) if step < warm else .001 + .999 * .5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
        for g in opt.param_groups: g['lr'] = A.lr * rate            # warm-up, then a cosine down
        loss = F.cross_entropy(head(enc(x).mean(1)), Ytr[i]) if A.arm == 'labels' else jepa_loss(x, enc, pred, slow)
        opt.zero_grad(); loss.backward(); opt.step()
        m = A.ema + (1 - A.ema) * step / total                      # from 0.996 up to 1
        with torch.no_grad(): torch._foreach_lerp_(list(slow.parameters()), list(enc.parameters()), 1 - m)
        losses.append(loss.detach())
        if (step + 1) % every == 0 or step + 1 == total:
            loss.item(); spent += time.time() - clock; check(step + 1); clock = time.time()
    return log, judged, torch.stack(clouds)


if __name__ == '__main__':
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'); os.makedirs(here, exist_ok=True); name = f'g4_{A.arm}{A.tag}_e{A.epochs}_s{A.seed}'; lines = []
    def say(s): print(s, flush=True); lines.append(s)
    Xtr, Ytr = load('train'); Xte, Yte = load('test'); mean, std = Xtr.mean((0, 2, 3), keepdim=True), Xtr.std((0, 2, 3), keepdim=True)
    Xtr, Xte, Ytr, Yte = ((Xtr - mean) / std).to(dev), ((Xte - mean) / std).to(dev), Ytr.to(dev), Yte.to(dev)
    if A.arm == 'pixels': log = [probe(lambda x: x.flatten(1))]; say(f"raw pixels  kNN {log[0]['knn']:.1f}  linear {log[0]['linear']:.1f}")
    else: log, net, clouds = train()
    json.dump(dict(args=vars(A), log=log), open(f'{here}/{name}.json', 'w'), indent=1); open(f'{here}/{name}.txt', 'w').write('\n'.join(lines) + '\n')
    if A.arm != 'pixels': torch.save(dict(net=net.state_dict(), clouds=clouds), os.path.expanduser(f'~/.cache/jepa_{name}.pt'))
