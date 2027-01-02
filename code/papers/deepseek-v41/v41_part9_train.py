"""Part 9: a small language model with a large word table, trained with three rules for its two tables (input list and output list). The rest always uses AdamW.
The model sees 4 tokens and predicts the next one. 20,000 kinds of tokens, 128 numbers each: the tables hold 5.1 of its 5.3 million weights."""
import math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import Log, heavy, save
from v41_part8_table import TOK
from v41_part9_sinkhorn import SinkhornMomentum
from v41_tiny import text

V, D, C, DEV = 20000, 128, 4, 'mps' if torch.backends.mps.is_available() else 'cpu'


class Net(nn.Module):
    def __init__(s): super().__init__(); s.emb = nn.Embedding(V, D); s.a = nn.Linear(C * D, 256); s.b = nn.Linear(256, D); s.head = nn.Linear(D, V, bias=False); nn.init.normal_(s.emb.weight, 0, .02); nn.init.normal_(s.head.weight, 0, .02)
    def forward(s, x): h = s.emb(x).flatten(1); return s.head(F.rms_norm(s.b(F.gelu(s.a(h * 10))), (D,)))


def data():
    ids = lambda split: np.array(TOK.encode(bytes(text(split).tolist()).decode(errors='ignore')).ids); a, b = ids('train'), ids('test'); top = np.bincount(a).argsort()[::-1][:V - 1]
    m = np.full(200000, V - 1); m[top] = np.arange(V - 1); return torch.tensor(m[a]), torch.tensor(m[b])


if __name__ == '__main__':
    log = Log('v41_part9_train'); tr, te = data(); STEPS, BS, res = 3000, 1024, {}; off = torch.arange(C + 1)
    t = te[torch.arange(0, len(te) - C - 1, 3)[:, None] + off].to(DEV); log(f'{len(tr):,} tokens to learn from, {len(t):,} places for the test, {STEPS:,} steps')
    log(f'{"rule for the tables":30}{"numbers stored":>16}{"test loss at four learning rates":>36}')
    with heavy('tables'):
        for name, rates in (('momentum only', (.1, .3, 1., 3.)), ('Adam', (.0003, .001, .003, .01)), ('Sinkhorn (Algorithm 1)', (.0003, .001, .003, .01))):
            out = []
            for lr in rates:
                torch.manual_seed(0); m = Net().to(DEV); g = torch.Generator().manual_seed(0); big = [m.emb.weight, m.head.weight]; small = torch.optim.AdamW([*m.a.parameters(), *m.b.parameters()], .001)
                o = torch.optim.Adam(big, lr) if name == 'Adam' else torch.optim.SGD(big, lr, momentum=.95, dampening=.05) if name == 'momentum only' else SinkhornMomentum(big)
                for i in range(STEPS):
                    k = min(1, (i + 1) / 100) * (1 - .95 * i / STEPS); b = tr[torch.randint(len(tr) - C - 1, (BS, 1), generator=g) + off].to(DEV); F.cross_entropy(m(b[:, :C]), b[:, C]).backward()
                    for p in small.param_groups: p['lr'] = .001 * k
                    small.step()
                    if isinstance(o, SinkhornMomentum): o.step(lr * k)
                    else:
                        for p in o.param_groups: p['lr'] = lr * k
                        o.step()
                    m.zero_grad()
                with torch.no_grad(): out.append(sum(F.cross_entropy(m(x[:, :C]), x[:, C], reduction='sum').item() for x in t.split(4096)) / len(t))
            n = (2 if name == 'Adam' else 1) * 2 * V * D; res[name] = {'rates': rates, 'loss': out, 'stored': n}; log(f'{name:30}{n:>16,}' + ' ' * 6 + '  '.join(f'{r:g}: {v:.3f}' for r, v in zip(rates, out)))
    save('v41_part9_train', res)
