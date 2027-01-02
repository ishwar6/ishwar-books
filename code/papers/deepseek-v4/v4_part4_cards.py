"""Part 4: what must a card be able to do? A tiny attention layer learns to look up facts. Each token is one fact (a key and its value).
We press m facts into one entry in two ways: a plain average, or V4's learned weights, one for each number (equations 9 to 12,
without the overlap). Then we ask for one value. Chance is 1 in 32. We count right answers. We do not measure what is left on a card.
The plain average cannot keep the pairs: if two values on a card change places, the card stays the same (see test_part4.py)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import Log, save, heavy

KEYS, VALS, FACTS, D, HEADS, STEPS = 64, 32, 64, 128, 8, 1500


class Lookup(nn.Module):
    def __init__(self, m, how):
        super().__init__()
        self.m, self.how = m, how
        self.k, self.v, self.q = nn.Embedding(KEYS, D), nn.Embedding(VALS, D), nn.Embedding(KEYS, D * HEADS)
        self.W_C, self.W_Z, self.B = nn.Linear(D, D, False), nn.Linear(D, D, False), nn.Parameter(torch.randn(m, D) * 0.5)
        self.out = nn.Sequential(nn.Linear(D * HEADS, 256), nn.GELU(), nn.Linear(256, VALS))

    def forward(self, k, v, q):
        h = self.k(k) + self.v(v)
        C = self.W_C(h).unflatten(1, (-1, self.m))                                   # equation 9
        Z = self.W_Z(h).unflatten(1, (-1, self.m)) + self.B                          # equation 10, and the bias
        S = Z.softmax(2) if self.how == 'learned' else torch.full_like(Z, 1 / self.m)   # equation 11
        cards = F.normalize((S * C).sum(2), dim=-1) * D ** .5                        # equation 12
        qs = F.normalize(self.q(q).unflatten(-1, (HEADS, D)), dim=-1) * D ** .5
        w = (torch.einsum('bhd,bsd->bhs', qs, cards) / D ** .5).softmax(-1)          # equation 19: a card is key and value
        return self.out(torch.einsum('bhs,bsd->bhd', w, cards).flatten(1))


def batch(n, g, dev):
    k = torch.rand(n, KEYS, generator=g).argsort(1)[:, :FACTS]; v = torch.randint(VALS, (n, FACTS), generator=g)
    i = torch.randint(FACTS, (n, 1), generator=g)
    return k.to(dev), v.to(dev), k.gather(1, i)[:, 0].to(dev), v.gather(1, i)[:, 0].to(dev)


def train(m, how, seed, dev):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    net = Lookup(m, how).to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, STEPS)
    for _ in range(STEPS):
        k, v, q, y = batch(256, g, dev); loss = F.cross_entropy(net(k, v, q), y)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        k, v, q, y = batch(4096, torch.Generator().manual_seed(999), dev)
        return (net(k, v, q).argmax(-1) == y).float().mean().item()


if __name__ == '__main__':
    log, dev, res = Log('v4_part4_cards'), 'mps' if torch.backends.mps.is_available() else 'cpu', {}
    log(f'{FACTS} facts, each entry holds {D} numbers. Share of right answers, mean of 3 runs (lowest to highest)')
    with heavy('v4 part4 cards'):
        for m, how in ((1, 'plain'), (4, 'plain'), (4, 'learned'), (16, 'plain'), (16, 'learned')):
            a = [train(m, how, s, dev) for s in range(3)]; res[f'{m} {how}'] = a
            name = 'no cards' if m == 1 else f'{m} facts on a card, ' + ('plain average' if how == 'plain' else 'learned weights')
            log(f'  {name:40}{sum(a) / 3:>7.1%}   ({min(a):.1%} to {max(a):.1%})')
    save('v4_part4_cards', res)
