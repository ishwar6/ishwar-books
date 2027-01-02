"""Part 4: does a shared list still find old things? The three small models of v41_tiny.py learn 6,000 steps more. Half of the texts are now a memory test: 96 letters of
one article, 64 letters of another, then the first 96 again. The repeated part is at least 160 letters away, far outside the window of 16. Only a list can help."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from common import Log, heavy, save
from v41_tiny import batch, load, text, DEV

A, B = 96, 64


def recall(data, n, g):
    x, y = batch(data, n, g, A); z, _ = batch(data, n, g, B); s = torch.cat((x, z, x), 1); return s[:, :-1], s[:, 1:]


def check(m, te):
    """loss in the first part, loss in the repeated part, share of letters right in the repeated part"""
    m.eval(); g = torch.Generator().manual_seed(9); a = b = c = 0.; r = slice(A + B + 8, None)
    with torch.no_grad():
        for _ in range(16):
            x, y = recall(te, 64, g); o = m(x); a += F.cross_entropy(o[:, 24:A - 1].flatten(0, 1), y[:, 24:A - 1].flatten()).item() / 16
            b += F.cross_entropy(o[:, r].flatten(0, 1), y[:, r].flatten()).item() / 16; c += (o[:, r].argmax(-1) == y[:, r]).float().mean().item() / 16
    m.train(); return a, b, c


if __name__ == '__main__':
    log, res, tr, te = Log('v41_part4_recall'), {}, text('train'), text('test'); STEPS, EACH = 6000, 500
    log(f'{"version":10}{"lists":>7}{"loss, first time":>19}{"loss, repeated part":>22}{"letters right, repeated part":>31}')
    with heavy('recall'):
        for kind, lists in (('own', 7), ('shared', 2), ('window', 0)):
            torch.manual_seed(0); m = load(kind).train(); g = torch.Generator().manual_seed(5); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); curve = []
            for i in range(STEPS):
                for p in opt.param_groups: p['lr'] = 1e-3 * min(1, (i + 1) / 50) * (1 - .95 * i / STEPS)
                loss = 0
                for f in (recall, lambda d, n, g: batch(d, n, g)): x, y = f(tr, 16, g); loss = loss + F.cross_entropy(m(x).flatten(0, 1), y.flatten()) / 2
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
                if (i + 1) % EACH == 0: curve.append(check(m, te))
            a, b, c = curve[-1]; res[kind] = {'lists': lists, 'first': a, 'again': b, 'right': c, 'steps': [EACH * (q + 1) for q in range(len(curve))], 'curve': [100 * q[2] for q in curve]}; log(f'{kind:10}{lists:>7}{a:>19.3f}{b:>22.3f}{100 * c:>30.1f}%')
    save('v41_part4_recall', res)
