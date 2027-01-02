"""Shared by the scripts of source part 3: update rules written from scratch, the digits, a small letter model, the training loops.

Every rule works on a list of weight tensors `W` and a list of gradients `G` and changes W in place. Its memory is the dict `s`.
"""
import glob, gzip, math, os, re, tempfile, time, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import Log, save, load, RESULTS, run, f, grad, START   # noqa: F401

DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
DATA = os.path.join(tempfile.gettempdir(), 'optimizer_dl', 'o3')


# ---- the update rules ---------------------------------------------------------------------------------------------
@torch.no_grad()
def momentum(W, G, s, lr, beta=0.9, wd=0.0):
    for i, (w, g) in enumerate(zip(W, G)):
        v = s.setdefault(i, torch.zeros_like(w))
        v.mul_(beta).add_(g + wd * w)
        w.sub_(lr * v)


@torch.no_grad()
def lars(W, G, s, lr, beta=0.9, wd=0.0):
    """You, Gitman and Ginsburg 2017, Algorithm 1. Here lr already holds the trust coefficient. Bias vectors get plain momentum's rule."""
    for i, (w, g) in enumerate(zip(W, G)):
        v = s.setdefault(i, torch.zeros_like(w))
        local = w.norm() / (g.norm() + wd * w.norm() + 1e-12) if w.dim() > 1 else 1.0
        v.mul_(beta).add_(lr * local * (g + wd * w))
        w.sub_(v)


@torch.no_grad()
def adam(W, G, s, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
    """AdamW. With wd = 0 this is Adam."""
    s['t'] = t = s.get('t', 0) + 1
    for i, (w, g) in enumerate(zip(W, G)):
        m, v = s.setdefault(i, (torch.zeros_like(w), torch.zeros_like(w)))
        m.mul_(b1).add_(g, alpha=1 - b1)
        v.mul_(b2).addcmul_(g, g, value=1 - b2)
        w.mul_(1 - lr * wd)
        w.sub_(lr * (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + eps))


@torch.no_grad()
def lamb(W, G, s, lr, b1=0.9, b2=0.999, eps=1e-6, wd=0.0, ratio=True):
    """You et al. 2019, Algorithm 2. ratio=False leaves out the trust ratio, and what is left is AdamW."""
    s['t'] = t = s.get('t', 0) + 1
    for i, (w, g) in enumerate(zip(W, G)):
        m, v = s.setdefault(i, (torch.zeros_like(w), torch.zeros_like(w)))
        m.mul_(b1).add_(g, alpha=1 - b1)
        v.mul_(b2).addcmul_(g, g, value=1 - b2)
        u = (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + eps) + wd * w
        trust = w.norm() / (u.norm() + 1e-12) if ratio and w.dim() > 1 else 1.0
        w.sub_(lr * trust * u)


@torch.no_grad()
def adafactor(W, G, s, lr, c=0.8, eps1=None, eps2=1e-3, d=1.0, wd=0.0):
    """Shazeer and Stern 2018, Algorithms 4 and 5, with the small differences of torch.optim.Adafactor (where eps1 is added, lr as a cap)."""
    s['t'] = t = s.get('t', 0) + 1
    new = t ** -c                                                  # 1 - beta2 at this step
    for i, (w, g) in enumerate(zip(W, G)):
        e = eps1 or torch.finfo(w.dtype).eps
        rms = lambda a: a.norm() / a.numel() ** 0.5
        alpha = max(eps2, rms(w).item()) * min(lr, t ** -0.5)      # a step relative to the size of the weights
        w.mul_(1 - lr * wd)
        if g.dim() > 1:
            r, k = s.setdefault(i, (torch.zeros_like(g[:, :1]), torch.zeros_like(g[:1])))
            r.lerp_((g * g).mean(1, keepdim=True), new)            # one number for each row
            k.lerp_((g * g).mean(0, keepdim=True), new)            # one number for each column
            v = r @ k / r.mean().clamp(min=e)
        else:
            v = s.setdefault(i, torch.zeros_like(g)).lerp_(g * g, new).clone()
        u = g / v.clamp(min=e * e).sqrt()
        w.sub_(alpha * u / max(1.0, rms(u).item() / d))            # clip the update, not the gradient


@torch.no_grad()
def lion(W, G, s, lr, b1=0.9, b2=0.99, wd=0.0):
    """Chen et al. 2023, Program 1."""
    for i, (w, g) in enumerate(zip(W, G)):
        m = s.setdefault(i, torch.zeros_like(w))
        u = torch.sign(b1 * m + (1 - b1) * g)
        m.mul_(b2).add_(g, alpha=1 - b2)
        w.sub_(lr * (u + wd * w))


@torch.no_grad()
def signum(W, G, s, lr, beta=0.9, wd=0.0):
    """Bernstein et al. 2018, Algorithm 2. With beta = 0 this is signSGD."""
    for i, (w, g) in enumerate(zip(W, G)):
        m = s.setdefault(i, torch.zeros_like(w)).mul_(beta).add_(g, alpha=1 - beta)
        w.sub_(lr * (torch.sign(m) + wd * w))


@torch.no_grad()
def sophia(W, G, s, lr, b1=0.965, b2=0.99, gamma=0.05, eps=1e-15, wd=0.0, h_new=None):
    """Liu et al. 2023, Algorithm 3. h_new: a fresh estimate of the curvature, given on every tenth step, else None."""
    free = n = 0
    for i, (w, g) in enumerate(zip(W, G)):
        m, h = s.setdefault(i, (torch.zeros_like(w), torch.zeros_like(w)))
        m.mul_(b1).add_(g, alpha=1 - b1)
        if h_new is not None:
            h.mul_(b2).add_(h_new[i], alpha=1 - b2)
        w.mul_(1 - lr * wd)
        u = m / (gamma * h).clamp(min=eps)
        free += (u.abs() < 1).sum(); n += u.numel()
        w.sub_(lr * u.clamp(-1, 1))
    s['free'] = free / n                                           # share of the weights that the clip leaves alone


# ---- numbers in 8 bits --------------------------------------------------------------------------------------------
def dynamic_codes(signed=True):
    """256 levels between -1 and 1 (or 0 and 1) that are dense near zero, in the spirit of Dettmers et al. 2022: a run of zero bits
    sets the power of ten, the bits that are left set the fraction. With a sign the smallest level is 1e-6, without one it is 1e-7."""
    out, bits = [], 7 if signed else 8
    for z in range(bits):                                          # z zero bits, then a one, then a fraction of `k` bits
        k = bits - 1 - z
        for j in range(2 ** k):
            out.append(10.0 ** -z * (0.1 + 0.9 * (j + 1) / 2 ** k))
    out = sorted(set(out))
    q = [0.0] + out
    if signed: q = [-a for a in out[::-1]] + q
    return torch.tensor(q)


def linear_codes(signed=True):
    return torch.arange(-127, 128) / 127 if signed else torch.arange(256) / 255


def pack(x, codes, block=2048):
    """Cut x in blocks, divide each block by its largest size, and keep for each number only the index of the nearest level (1 byte)."""
    a = x.flatten()
    n, block = a.numel(), block or a.numel()
    a = F.pad(a, (0, -n % block)).view(-1, block)
    top = a.abs().amax(1, keepdim=True).clamp(min=1e-38)
    mid = (codes[1:] + codes[:-1]) / 2
    return torch.bucketize(a / top, mid).to(torch.uint8), top, n


def unpack(p, codes, shape):
    idx, top, n = p
    return (codes[idx.long()] * top).flatten()[:n].view(shape)


@torch.no_grad()
def adam8(W, G, s, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, block=2048, codes=dynamic_codes, keep=4096):
    """Adam with both averages stored in one byte for each weight. The step itself is done in 32 bits. Small tensors stay in 32 bits."""
    s['t'] = t = s.get('t', 0) + 1
    if 'c' not in s: s['c'] = (codes(True).to(W[0].device), codes(False).to(W[0].device))
    cm, cv = s['c']
    for i, (w, g) in enumerate(zip(W, G)):
        small = w.numel() < keep
        if i not in s: m, v = torch.zeros_like(w), torch.zeros_like(w)
        elif small: m, v = s[i]
        else: m, v = unpack(s[i][0], cm, w.shape), unpack(s[i][1], cv, w.shape)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        s[i] = (m, v) if small else (pack(m, cm, block), pack(v, cv, block))
        w.mul_(1 - lr * wd)
        w.sub_(lr * (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + eps))


def state_bytes(s):
    """Bytes of every tensor that the optimizer keeps between two steps (the table of 8-bit levels is left out)."""
    def size(o):
        if torch.is_tensor(o): return o.numel() * o.element_size()
        return sum(size(a) for a in o) if isinstance(o, (tuple, list)) else 0
    return sum(size(v) for k, v in s.items() if isinstance(k, int))


# ---- the digits ------------------------------------------------------------------------------------------------------
def mnist():
    """60,000 training and 10,000 test pictures of digits as flat vectors, and their labels."""
    os.makedirs(DATA, exist_ok=True)
    base = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
    def get(n, skip):
        p = os.path.join(DATA, n)
        if not os.path.exists(p):
            open(p, 'wb').write(urllib.request.urlopen(urllib.request.Request(base + n, headers={'User-Agent': 'optimizer-article/1.0'}), timeout=120).read())
        return np.frombuffer(gzip.open(p).read(), np.uint8, offset=skip)
    x = lambda n: torch.tensor((get(n, 16).reshape(-1, 784).astype('float32') / 255 - 0.1307) / 0.3081)
    y = lambda n: torch.tensor(get(n, 8).astype('int64'))
    return x('train-images-idx3-ubyte.gz'), y('train-labels-idx1-ubyte.gz'), x('t10k-images-idx3-ubyte.gz'), y('t10k-labels-idx1-ubyte.gz')


def net(widths, seed):
    """A plain network of full layers with ReLU between them, with PyTorch's own start."""
    torch.manual_seed(seed)
    L = []
    for a, b in zip(widths, widths[1:]): L += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*L[:-1])


# ---- the letter model -----------------------------------------------------------------------------------------------
def letters(chars):
    """Text of WikiText-103 in 27 signs, a to z and the space, as numbers. Training text and held-out text."""
    import pyarrow.parquet as pq
    root = os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots')
    def read(split, n):
        t = ''
        for p in sorted(glob.glob(f'{root}/*/wikitext-103-raw-v1/{split}-*.parquet')):
            for b in pq.ParquetFile(p).iter_batches(20000):
                t += ''.join(b.column('text').to_pylist())
                if len(t) > 1.3 * n: break
            if len(t) > 1.3 * n: break
        t = re.sub(r'[^a-z]+', ' ', t.lower())[:n].encode()
        a = np.frombuffer(t, np.uint8).astype('int64')
        return torch.tensor(np.where(a == 32, 0, a - 96))
    return read('train', chars), read('validation', 200_000)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class Letters(nn.Module):
    """A small GPT: 2 layers, width 128, 27 signs, 64 signs of context, 409,600 weights."""
    def __init__(self, seed, d=128, layers=2, heads=4, T=64):
        super().__init__()
        torch.manual_seed(seed)
        self.tok, self.pos = nn.Embedding(27, d), nn.Embedding(T, d)
        self.blocks, self.norm, self.head = nn.ModuleList(Block(d, heads) for _ in range(layers)), nn.LayerNorm(d), nn.Linear(d, 27, bias=False)
        for p in self.parameters():
            if p.dim() > 1: nn.init.normal_(p, 0, 0.02)

    def forward(self, x):
        h = self.tok(x) + self.pos.weight[:x.shape[1]]
        for b in self.blocks: h = b(h)
        return self.head(self.norm(h))


TEXT = {}
def train_letters(rule, lr, seed=0, steps=400, batch=64, warm=25, curvature=False, log_every=0, T=64, **kw):
    """Trains the letter model with one rule: warm-up, then a cosine down to 10% of the peak. Returns held-out loss, time, memory."""
    if not TEXT:
        a, b = letters(8_000_000)
        TEXT['train'], TEXT['val'] = a.to(DEV), b.to(DEV)
    tr, va = TEXT['train'], TEXT['val']
    model = Letters(seed).to(DEV)
    W, s, g = list(model.parameters()), {}, torch.Generator().manual_seed(1000 + seed)
    at = lambda: torch.randint(0, len(tr) - T - 1, (batch,), generator=g).to(DEV)
    span = torch.arange(T + 1, device=DEV)
    vb = va[: 256 * (T + 1)].view(256, T + 1)

    def held_out():
        with torch.no_grad():
            return sum(F.cross_entropy(model(b[:, :-1]).flatten(0, 1), b[:, 1:].flatten()).item() for b in vb.split(64)) / 4
    curve, spent, free = [], 0.0, []
    for t in range(steps):
        if log_every and t % log_every == 0: curve.append((t, held_out()))
        b = tr[at()[:, None] + span]
        t0 = time.perf_counter()
        k = min((t + 1) / warm, 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, t - warm) / (steps - warm))))
        loss = F.cross_entropy(model(b[:, :-1]).flatten(0, 1), b[:, 1:].flatten())
        G = torch.autograd.grad(loss, W)
        extra = {}
        if curvature and t % 10 == 0:                              # Gauss-Newton-Bartlett: labels drawn from the model itself
            logits = model(b[:, :-1]).flatten(0, 1)
            drawn = torch.multinomial(logits.detach().softmax(-1), 1)[:, 0]
            n = len(drawn)
            extra['h_new'] = [n * a * a for a in torch.autograd.grad(F.cross_entropy(logits, drawn), W)]
        rule(W, G, s, lr * k, **extra, **kw)
        if DEV == 'mps': torch.mps.synchronize()
        spent += time.perf_counter() - t0
        if 'free' in s: free.append(float(s['free']))
        if t % 100 == 99 and not math.isfinite(loss.item()): return dict(loss=float('inf'), seconds=spent, bytes=state_bytes(s), curve=curve, free=free)
    end = held_out()
    curve.append((steps, end))
    return dict(loss=end if math.isfinite(end) else float('inf'), seconds=spent, bytes=state_bytes(s), curve=curve, free=free, weights=sum(w.numel() for w in W))


RUNS = os.path.join(DATA, 'runs')                                  # every finished training run, so that a long script can stop and go on
BEGAN = time.time()


def once(key, go):
    """The saved result of a run, or the run itself. After about five minutes of work the script ends with code 75; start it again to go on."""
    import json, sys
    p = os.path.join(RUNS, re.sub(r'[^\w.-]+', '_', key) + '.json')
    if os.path.exists(p): return json.load(open(p))
    if time.time() - BEGAN > 330: sys.exit(75)
    r = go(); os.makedirs(RUNS, exist_ok=True); json.dump(r, open(p, 'w')); return r


def tune(name, rule, lrs, log, seeds=(1, 2, 3), **kw):
    """The same budget for every rule: each learning rate on two seeds, then the one with the best average on fresh seeds."""
    first = [(lr, sum(once(f'{name} {lr} {q}', lambda: train_letters(rule, lr, q, **kw))['loss'] for q in (0, 10)) / 2) for lr in lrs]
    lr = min(first, key=lambda a: a[1])[0]
    runs = [once(f'{name} {lr} {q}', lambda: train_letters(rule, lr, q, log_every=50, **kw)) for q in seeds]
    L = [r['loss'] for r in runs]
    out = dict(sweep=first, lr=lr, losses=L, mean=sum(L) / len(L), bytes=runs[0]['bytes'], curve=runs[0]['curve'], free=runs[0]['free'], edge=lr in (lrs[0], lrs[-1]), weights=runs[0]['weights'])
    log(f'{name:<22} best lr {lr:<8g} held-out loss {out["mean"]:.3f}  ({min(L):.3f} to {max(L):.3f})' + ('   (largest or smallest lr)' if out['edge'] else ''))
    return out
