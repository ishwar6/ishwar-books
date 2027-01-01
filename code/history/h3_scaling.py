"""Page 2: a scaling law in miniature. Small Transformers of growing size learn to predict the next character of the same text.
Text: WikiText-2 (Wikipedia articles), from the Hugging Face cache. Every size gets the same number of training steps, and the best
of two learning rates is kept. Loss is measured on text the models never trained on. Then a power law L = (Nc / N) ^ alpha is fitted.
What it does not show: the exponent of Kaplan et al. They used word pieces, far more data, and models up to about a billion parameters."""
import glob, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F
from h3_common import Log, heavy, save

CTX, BATCH, STEPS = 128, 48, 700


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o, self.f = nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (z.view(b, t, self.h, d // self.h).transpose(1, 2) for z in self.qkv(self.n1(x)).chunk(3, -1))
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d))
        return x + self.f(self.n2(x))


class GPT(nn.Module):
    def __init__(self, vocab, d, layers):
        super().__init__()
        self.t, self.p = nn.Embedding(vocab, d), nn.Embedding(CTX, d)
        self.b, self.n, self.out = nn.Sequential(*[Block(d, max(1, d // 16)) for _ in range(layers)]), nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, x):
        return self.out(self.n(self.b(self.t(x) + self.p(torch.arange(x.shape[1], device=x.device)))))


def text():
    import pyarrow.parquet as pq
    root = os.path.expanduser('~/.cache/huggingface/hub')
    f = sorted(glob.glob(f'{root}/datasets--*wikitext/snapshots/*/wikitext-2-raw-v1/train*.parquet'))
    return ''.join(pq.read_table(f[0])['text'].to_pylist())


if __name__ == '__main__':
    log = Log('h3_scaling'); dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    s = ''.join(c if ord(c) < 127 else '#' for c in text())
    chars = sorted(set(s)); ix = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([ix[c] for c in s]); cut = int(len(data) * .95); tr, va = data[:cut], data[cut:]
    log(f'{len(s) / 1e6:.1f} million characters, {len(chars)} different ones; a pure guess has loss ln({len(chars)}) = {math.log(len(chars)):.2f}')
    log(f'{STEPS} steps of {BATCH} x {CTX} characters for every model'); log()
    log(f'{"parameters":>12s} {"width":>6s} {"layers":>7s} {"test loss":>10s} {"seconds":>8s}')
    rows = []
    def batch(d, g, n=BATCH):
        i = torch.randint(len(d) - CTX - 1, (n,), generator=g)
        x = torch.stack([d[j:j + CTX + 1] for j in i]).to(dev); return x[:, :-1], x[:, 1:]
    with heavy('h3_scaling'):
        for d, layers in ((16, 1), (32, 1), (32, 2), (64, 2), (96, 3), (160, 4), (256, 4)):
            best = None; t0 = time.time()
            for lr in (3e-3, 1e-3):
                torch.manual_seed(0); g = torch.Generator().manual_seed(0)
                m = GPT(len(chars), d, layers).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.01)
                n = sum(p.numel() for p in m.b.parameters()) + sum(p.numel() for p in m.out.parameters())   # without the embedding tables, as in the paper
                for k in range(STEPS):
                    for q in opt.param_groups: q['lr'] = lr * min(1, (k + 1) / 50) * (.05 + .95 * (1 + math.cos(math.pi * k / STEPS)) / 2)
                    x, y = batch(tr, g); loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
                with torch.no_grad():
                    gv = torch.Generator().manual_seed(1)
                    L = sum(F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item() for x, y in (batch(va, gv, 64) for _ in range(25))) / 25
                best = L if best is None else min(best, L)
            rows.append([n, d, layers, best]); log(f'{n:12,d} {d:6d} {layers:7d} {best:10.3f} {time.time() - t0:8.0f}')
    X, Y = torch.tensor([math.log(r[0]) for r in rows]), torch.tensor([math.log(r[3]) for r in rows])
    a = -(((X - X.mean()) * (Y - Y.mean())).sum() / ((X - X.mean()) ** 2).sum()).item()
    c = (Y.mean() + a * X.mean()).item(); err = max(abs(math.exp(c - a * x) / math.exp(y) - 1) for x, y in zip(X.tolist(), Y.tolist()))
    log(); log(f'fitted power law: alpha = {a:.3f}; ten times more parameters multiply the loss by {10 ** -a:.2f}')
    log(f'largest distance between the line and a measured loss: {err:.1%}')
    save('h3_scaling', {'rows': rows, 'alpha': a, 'c': c, 'err': err, 'steps': STEPS})
