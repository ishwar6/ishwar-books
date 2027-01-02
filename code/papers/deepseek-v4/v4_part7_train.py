"""Part 7: Muon against AdamW on a small language model (4 layers, width 192, single bytes of Wikipedia). Muon is Algorithm 1 of the paper for
all matrices inside the layers; the tables and norms stay with AdamW, as in the paper. These
keep a fixed peak rate of 0.003. Each setup first gets its best rate out of four, then runs with three seeds. The same held-out bytes choose the rate and give the
final loss. Lower loss is better."""
import sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from common import Log, save, heavy
from v4_part7_schulz import schulz

D, LAYERS, HEADS, CTX, BATCH, STEPS, MU, GAMMA, WD = 192, 4, 6, 128, 32, 600, .95, .18, .1


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2, self.nq, self.nk = nn.RMSNorm(D), nn.RMSNorm(D), nn.RMSNorm(D // HEADS), nn.RMSNorm(D // HEADS)
        self.q, self.k, self.v, self.o = (nn.Linear(D, D, False) for _ in range(4)); self.up, self.gate, self.down = nn.Linear(D, 512, False), nn.Linear(D, 512, False), nn.Linear(512, D, False)

    def forward(self, x):
        h = self.n1(x); q, k, v = (f(h).unflatten(-1, (HEADS, -1)).transpose(1, 2) for f in (self.q, self.k, self.v))
        x = x + self.o(F.scaled_dot_product_attention(self.nq(q), self.nk(k), v, is_causal=True).transpose(1, 2).flatten(2))
        h = self.n2(x); return x + self.down(F.silu(self.gate(h)) * self.up(h))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.e, self.p, self.b, self.n, self.head = nn.Embedding(256, D), nn.Embedding(CTX, D), nn.ModuleList(Block() for _ in range(LAYERS)), nn.RMSNorm(D), nn.Linear(D, 256, False)

    def forward(self, x):
        h = self.e(x) + self.p.weight[:x.shape[1]]
        for b in self.b: h = b(h)
        return self.head(self.n(h))


class Muon:
    """Algorithm 1. Lines 4 to 7."""
    def __init__(self, ws): self.ws, self.M = ws, [torch.zeros_like(w) for w in ws]

    @torch.no_grad()
    def step(self, lr):
        for w, M in zip(self.ws, self.M):
            M.mul_(MU).add_(w.grad); O = schulz(MU * M + w.grad) * max(w.shape) ** .5 * GAMMA
            w.mul_(1 - lr * WD).sub_(O, alpha=lr); w.grad = None


def train(how, lr, seed, data, test, dev):
    torch.manual_seed(seed); net = LM().to(dev); g = torch.Generator().manual_seed(seed)
    inside = [p for p in net.b.parameters() if p.ndim == 2]; rest = [p for p in net.parameters() if not any(p is q for q in inside)]
    adam = torch.optim.AdamW(rest if how == 'Muon' else net.parameters(), lr, betas=(.9, .95), weight_decay=WD); muon = Muon(inside) if how == 'Muon' else None; curve = []
    for t in range(STEPS):
        f = min(1, (t + 1) / 50) * (1 if t < STEPS * .5 else max(.1, 2 * (1 - t / STEPS))); i = torch.randint(len(data) - CTX - 1, (BATCH,), generator=g)
        x = torch.stack([data[j:j + CTX + 1] for j in i]).to(dev); loss = F.cross_entropy(net(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()); loss.backward()
        for q in adam.param_groups: q['lr'] = (3e-3 if how == 'Muon' else lr) * f
        adam.step(); muon and muon.step(lr * f); adam.zero_grad()
        if (t + 1) % 100 == 0:
            with torch.no_grad(): curve.append(F.cross_entropy(net(test[:, :-1]).flatten(0, 1), test[:, 1:].flatten()).item())
    return curve


if __name__ == '__main__':
    log, dev = Log('v4_part7_train'), 'mps' if torch.backends.mps.is_available() else 'cpu'
    get = lambda s: torch.tensor(list('\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split=s)['text']).encode()[:4_000_000]))
    data, t = get('train'), get('test'); test = t[:256 * (CTX + 1)].view(256, -1).to(dev); res = {'grid': {}, 'best': {}}
    with heavy('v4 part7 train'):
        for how, rates in (('AdamW', (4e-3, 8e-3, 1.6e-2, 3.2e-2)), ('Muon', (6e-3, 1.2e-2, 2.4e-2, 4.8e-2))):
            t0 = time.time(); row = {lr: train(how, lr, 0, data, test, dev)[-1] for lr in rates}; best = min(row, key=row.get); res['grid'][how] = {str(k): v for k, v in row.items()}
            log(f'{how:6} loss for four learning rates: ' + '  '.join(f'{k:g}: {v:.3f}' for k, v in row.items()) + f'   best: {best:g}')
            runs = [train(how, best, s, data, test, dev) for s in (1, 2, 3)]; res['best'][how] = {'lr': best, 'runs': runs}
        log(f'{"step":>10}' + ''.join(f'{100 * (i + 1):>8}' for i in range(6)))
        for how, b in res['best'].items():
            m = torch.tensor(b['runs']).mean(0); log(f'{how:10}' + ''.join(f'{x:8.3f}' for x in m) + f'   last: {min(r[-1] for r in b["runs"]):.3f} to {max(r[-1] for r in b["runs"]):.3f}')
    save('v4_part7_train', res)
