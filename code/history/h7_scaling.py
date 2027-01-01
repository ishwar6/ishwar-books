"""Page 1, a scaling law on a laptop. Small Transformers of five widths learn to predict the next letter of Wikipedia text.
Every model reads the same number of letters. We fit a straight line to log(loss) against log(parameters).
This is a toy: 5 sizes, one seed, one short training length, 27 signs."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from h7_common import Log, heavy, letters, save, timer, wikitext

CTX, BATCH, STEPS, WIDTHS = 128, 64, 1500, (16, 32, 64, 128, 256)


class Block(nn.Module):
    def __init__(s, d, heads):
        super().__init__()
        s.h, s.n1, s.n2 = heads, nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x):
        B, T, d = x.shape
        q, k, v = (a.view(B, T, s.h, -1).transpose(1, 2) for a in s.qkv(s.n1(x)).chunk(3, -1))
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d))
        return x + s.ff(s.n2(x))


class Small(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.e, s.p = nn.Embedding(27, d), nn.Embedding(CTX, d)
        s.b = nn.Sequential(*[Block(d, max(1, d // 32)) for _ in range(3)])
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 27))

    def forward(s, x):
        return s.out(s.b(s.e(x) + s.p.weight[:x.shape[1]]))


def batch(data, g):
    i = torch.randint(len(data) - CTX - 1, (BATCH,), generator=g)
    b = torch.stack([data[j:j + CTX + 1] for j in i]).to('mps')
    return b[:, :-1], b[:, 1:]


if __name__ == '__main__':
    log, rows, t = Log('h7_scaling'), [], timer()
    code = lambda s: torch.tensor([0 if c == ' ' else ord(c) - 96 for c in s])
    with heavy('h7_scaling'):
        t = timer()          # the wait for the lock does not count
        train, test = code(letters(wikitext('train', 20_000_000))), code(letters(wikitext('test', 1_000_000)))
        log(f'next-letter Transformers, 3 layers; each reads {STEPS * BATCH * CTX / 1e6:.1f} million letters')
        log('width   parameters   loss (nats)   perplexity')
        for d in WIDTHS:
            torch.manual_seed(0); g = torch.Generator().manual_seed(1)
            m = Small(d).to('mps'); opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, STEPS, pct_start=0.1)
            for _ in range(STEPS):
                x, y = batch(train, g)
                loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1); opt.step(); sch.step()
            m.eval(); g = torch.Generator().manual_seed(2)
            with torch.no_grad():
                L = sum(F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item() for x, y in (batch(test, g) for _ in range(60))) / 60
            n = sum(p.numel() for p in m.parameters())
            log(f'{d:4d}   {n:11,}   {L:9.3f}   {math.exp(L):10.2f}'); rows.append([d, n, L])
    xs, ys = [math.log(r[1]) for r in rows], [math.log(r[2]) for r in rows]
    mx, my = sum(xs) / 5, sum(ys) / 5
    k = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); a = math.exp(my - k * mx)
    log(f'straight line in log-log: loss = {a:.2f} x N^({k:.3f})')
    worst = max(abs(a * r[1] ** k / r[2] - 1) for r in rows)
    log(f'the line misses the five points by at most {100 * worst:.1f}%')
    four = rows[:4]; xs, ys = [math.log(r[1]) for r in four], [math.log(r[2]) for r in four]; mx, my = sum(xs) / 4, sum(ys) / 4
    k4 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); a4 = math.exp(my - k4 * mx)
    log(f'a guess for the largest from the four smaller ones: {a4 * rows[4][1] ** k4:.3f}; measured: {rows[4][2]:.3f}')
    log(f'({t():.0f} seconds on the GPU of this Mac)')
    save('h7_scaling', dict(rows=rows, a=a, k=k, worst=worst, guess=a4 * rows[4][1] ** k4, letters=STEPS * BATCH * CTX))
