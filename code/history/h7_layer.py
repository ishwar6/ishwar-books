"""Page 3, from the layer of 2017 to the layer of 2026, one change at a time.
A next-letter Transformer (6 layers, width 128, 4 heads, context 128) on Wikipedia text. Each version trains for the same steps with two seeds.
It shows how these parts behave in one tiny model. It does not show what they do at the size of a real model."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from h7_common import Log, heavy, letters, save, timer, wikitext

D, HEADS, LAYERS, CTX, BATCH, STEPS = 128, 4, 6, 128, 48, 1200
STAGES = ['the layer of 2017', '+ norm before the block', '+ RMSNorm', '+ SwiGLU', '+ RoPE']


class RMS(nn.Module):
    def __init__(s, d): super().__init__(); s.g = nn.Parameter(torch.ones(d))
    def forward(s, x): return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * s.g


def rope(x):
    T, d = x.shape[-2], x.shape[-1]
    th = 10000 ** (-torch.arange(0, d, 2, device=x.device) / d)
    a = torch.arange(T, device=x.device)[:, None] * th
    p, q = x[..., ::2], x[..., 1::2]
    return torch.stack((p * a.cos() - q * a.sin(), p * a.sin() + q * a.cos()), -1).flatten(-2)


class Block(nn.Module):
    def __init__(s, k):
        super().__init__()
        N = RMS if k >= 2 else nn.LayerNorm
        s.k, s.n1, s.n2 = k, N(D), N(D)
        s.qkv, s.o = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        f = round(8 * D / 3) if k >= 3 else 4 * D
        s.w, s.w2 = nn.Linear(D, f, bias=False), nn.Linear(f, D, bias=False)
        s.v = nn.Linear(D, f, bias=False) if k >= 3 else None

    def att(s, x):
        B, T, _ = x.shape
        q, k, v = (a.view(B, T, HEADS, -1).transpose(1, 2) for a in s.qkv(x).chunk(3, -1))
        if s.k >= 4: q, k = rope(q), rope(k)
        return s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))

    def ff(s, x):
        return s.w2(F.silu(s.w(x)) * s.v(x) if s.v else F.relu(s.w(x)))

    def forward(s, x):
        if s.k == 0:
            x = s.n1(x + s.att(x)); return s.n2(x + s.ff(x))
        x = x + s.att(s.n1(x)); return x + s.ff(s.n2(x))


class Net(nn.Module):
    def __init__(s, k):
        super().__init__()
        s.k, s.e = k, nn.Embedding(27, D)
        nn.init.normal_(s.e.weight, std=D ** -0.5)
        s.b = nn.Sequential(*[Block(k) for _ in range(LAYERS)])
        s.n = nn.Identity() if k == 0 else RMS(D) if k >= 2 else nn.LayerNorm(D)
        s.out = nn.Linear(D, 27, bias=False)
        t, w = torch.arange(CTX)[:, None], 10000 ** (-torch.arange(0, D, 2) / D)
        s.register_buffer('wave', torch.stack(((t * w).sin(), (t * w).cos()), -1).flatten(-2))

    def forward(s, x):
        h = s.e(x) * math.sqrt(D)
        if s.k < 4: h = h + s.wave[:x.shape[1]]
        return s.out(s.n(s.b(h)))


def batch(data, g):
    i = torch.randint(len(data) - CTX - 1, (BATCH,), generator=g)
    b = torch.stack([data[j:j + CTX + 1] for j in i]).to('mps')
    return b[:, :-1], b[:, 1:]


def train(k, seed, data, test, lr=2e-3, warm=100):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    m = Net(k).to('mps'); opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    for i in range(STEPS):
        r = min(1, (i + 1) / warm) if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / (STEPS - warm)))
        for p in opt.param_groups: p['lr'] = lr * r
        x, y = batch(data, g); loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1); opt.step()
    m.eval(); g = torch.Generator().manual_seed(99)
    with torch.no_grad():
        L = sum(F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item() for x, y in (batch(test, g) for _ in range(60))) / 60
    return L, sum(p.numel() for p in m.parameters())


if __name__ == '__main__':
    log, rows, t = Log('h7_layer'), [], timer()
    code = lambda s: torch.tensor([0 if c == ' ' else ord(c) - 96 for c in s])
    with heavy('h7_layer'):
        t = timer()          # the wait for the lock does not count
        data, test = code(letters(wikitext('train', 20_000_000))), code(letters(wikitext('test', 1_000_000)))
        log(f'next letter of Wikipedia text; {LAYERS} layers, width {D}, {STEPS} steps, 2 seeds')
        log('version                      weights    loss, seed 0    loss, seed 1    mean')
        for k, name in enumerate(STAGES):
            r = [train(k, s, data, test) for s in (0, 1)]
            log(f'{name:26s} {r[0][1]:9,}        {r[0][0]:.3f}           {r[1][0]:.3f}       {(r[0][0] + r[1][0]) / 2:.3f}')
            rows.append([name, r[0][1], r[0][0], r[1][0]])
    log(f'({t():.0f} seconds on the GPU of this Mac)'); save('h7_layer', rows)
