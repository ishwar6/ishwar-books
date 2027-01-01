"""Five tiny transformers that differ in one thing only: how they know the position. Each is trained on pieces of 256
characters and then reads up to 2,048. Then the RoPE model is stretched with the known methods, with and without a short
extra training. Pages: attention-position-before-rope and attention-longer-than-trained.

    python part5_tiny.py train rope      # one model: rope, alibi, sine, learned or none (about 3 minutes each)
    python part5_tiny.py stretch         # position interpolation, NTK-aware and YaRN on the RoPE model
Weights go to $TMPDIR; results to results/part5_tiny.json."""
import json, math, os, sys, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset

L, D, H, LAYERS, BATCH, STEPS = 256, 256, 4, 4, 24, 1500
LONG, DH = 8 * L, D // H
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
OUT = Path(__file__).parent / 'results/part5_tiny.json'
KEEP = Path(os.environ.get('TMPDIR', '/tmp')) / 'ib/at5'


def data(split, chars):
    t = load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split=split)
    out, n = [], 0
    for row in t:
        b = row['text'].encode(); out.append(b); n += len(b)
        if n >= chars: break
    return torch.frombuffer(bytearray(b''.join(out)[:chars]), dtype=torch.uint8).long()


def speeds(base=10000.0):
    return base ** (-torch.arange(0, DH, 2).float() / DH)


def rotate(x, pos, theta):
    """x: [batch, heads, places, d_h]. Neighbours form a pair; pair i turns by pos * theta_i."""
    a = pos[:, None].float() * theta[None]
    c, s = a.cos(), a.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.o = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x, rope=None, bias=None, temp=1.0):
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, H, DH).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        if rope is not None: q, k = rotate(q, *rope) * temp, rotate(k, *rope) * temp
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias) if bias is not None else F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class Tiny(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.emb, self.blocks, self.n = nn.Embedding(256, D), nn.ModuleList(Block() for _ in range(LAYERS)), nn.LayerNorm(D)
        if kind == 'learned': self.place = nn.Embedding(L, D)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, theta=None, temp=1.0):
        T, x, rope, bias = idx.shape[1], self.emb(idx), None, None
        pos = torch.arange(T, device=idx.device)
        if self.kind == 'learned': x = x + self.place(pos)
        if self.kind == 'sine':
            a = pos[:, None].float() * (10000.0 ** (-torch.arange(0, D, 2, device=idx.device).float() / D))[None]
            x = x + 0.02 * torch.stack([a.sin(), a.cos()], -1).flatten(-2)      # the size of the word vectors at the start
        if self.kind == 'rope': rope = (pos, speeds().to(idx.device) if theta is None else theta)
        if self.kind == 'alibi':
            slope = torch.tensor([2.0 ** (-8 * (h + 1) / H) for h in range(H)], device=idx.device)
            gap = pos[None, :] - pos[:, None]
            bias = (slope[:, None, None] * gap).masked_fill(gap > 0, float('-inf'))[None]
        for b in self.blocks: x = b(x, rope, bias, temp)
        return self.n(x) @ self.emb.weight.T


def batch(text, n, T, g):
    at = torch.randint(0, len(text) - T - 1, (n,), generator=g)
    s = torch.stack([text[i:i + T + 1] for i in at]).to(dev)
    return s[:, :-1], s[:, 1:]


@torch.no_grad()
def by_place(model, text, T, n=48, **kw):
    """Mean loss of each block of 256 places, on n fixed pieces of T characters."""
    step, tot = len(text) // n, torch.zeros(T)
    for i in range(0, n, 4):
        s = torch.stack([text[j * step:j * step + T + 1] for j in range(i, i + 4)]).to(dev)
        loss = F.cross_entropy(model(s[:, :-1], **kw).flatten(0, 1).float(), s[:, 1:].flatten(), reduction='none')
        tot += loss.view(4, T).sum(0).cpu()
    return [round(math.exp(v), 3) for v in (tot / n).view(-1, L).mean(1).tolist()]


def save(key, value):
    r = json.loads(OUT.read_text()) if OUT.exists() else {'setup': dict(train_length=L, width=D, heads=H, layers=LAYERS, batch=BATCH, steps=STEPS,
        text='WikiText-103, bytes', test='48 pieces of the test set', hardware='Apple M5 Pro, MPS', torch=torch.__version__)}
    r[key] = value
    OUT.write_text(json.dumps(r, indent=1))


def fit(model, text, steps, T, n, lr, **kw):
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    for i in range(steps):
        for p in opt.param_groups: p['lr'] = lr * min(1, (i + 1) / 100) * (0.5 * (1 + math.cos(math.pi * i / steps)) * 0.95 + 0.05)
        x, y = batch(text, n, T, g)
        loss = F.cross_entropy(model(x, **kw).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if i % 500 == 0 or i == steps - 1: print(f'   step {i:5}  loss {loss.item():.3f}', flush=True)


def train(kind):
    torch.manual_seed(0); t0 = time.time()
    model = Tiny(kind).to(dev)
    fit(model, data('train', 20_000_000), STEPS, L, BATCH, 1e-3)
    KEEP.mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), KEEP / f'{kind}.pt')
    model.eval()
    ppl = by_place(model, data('test', 1_200_000), L if kind == 'learned' else LONG)
    print(kind, 'perplexity per character, for each block of 256 places:', ppl, f'({time.time() - t0:.0f} s)')
    save(kind, dict(perplexity=ppl, seconds=round(time.time() - t0)))


def yarn(s, lo=1.0, hi=32.0):
    th = speeds(); turns = L * th / (2 * math.pi)
    g = ((turns - lo) / (hi - lo)).clamp(0, 1)
    return (1 - g) * th / s + g * th


def stretch():
    test, s = data('test', 1_200_000), LONG // L
    def fresh():
        m = Tiny('rope'); m.load_state_dict(torch.load(KEEP / 'rope.pt')); return m.to(dev)
    ways = {'none': (speeds(), 1.0), 'pi': (speeds() / s, 1.0), 'ntk': (speeds(10000 * s ** (DH / (DH - 2))), 1.0),
            'parts': (yarn(s), 1.0), 'yarn': (yarn(s), 0.1 * math.log(s) + 1)}
    res = {'scale': s, 'zero_shot': {}, 'after_training': {}}
    m = fresh().eval()
    for k, (th, t) in ways.items():
        res['zero_shot'][k] = by_place(m, test, LONG, theta=th.to(dev), temp=t); print('no training  ', k, res['zero_shot'][k], flush=True)
    # the cheap honest baseline: read only the last 256 characters
    text = data('train', 20_000_000)
    for k in ('none', 'pi', 'yarn'):
        torch.manual_seed(0); m = fresh(); t0 = time.time(); th, t = ways[k]
        fit(m, text, 100, LONG, 6, 3e-4, theta=th.to(dev), temp=t); m.eval()
        res['after_training'][k] = by_place(m, test, LONG, theta=th.to(dev), temp=t); print('100 steps    ', k, res['after_training'][k], f'{time.time() - t0:.0f} s', flush=True)
    save('stretch', res)


if __name__ == '__main__':
    train(sys.argv[2]) if sys.argv[1] == 'train' else stretch()
