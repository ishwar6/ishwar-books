"""Checks each equation and number of Part 9. Usage: python test_part9.py"""
import torch
from testlib import Page, load
from v41_part9_sinkhorn import SinkhornMomentum, sinkhorn
p = Page('9'); says = p.says; assert 2 * 196 == 392; says('2 \\times 196 = 392$$ billion')
G = torch.tensor([[6., 8.], [.3, .1], [.02, .06]], dtype=torch.float64); n = G.norm(dim=1); assert round(n[0].item(), 9) == 10 and n[0] / n[2] > 100
r = G / n[:, None]; f = lambda v: tuple(round(x, 2) for x in v.tolist()); assert f(r[0]) == (.6, .8) and f(r[2]) == (.32, .95); says('(0.6, 0.8)', '(0.32, 0.95)')
D = sinkhorn(G); rms = lambda a, d: a.pow(2).mean(d).sqrt(); assert torch.allclose(rms(D, 1), torch.ones(3, dtype=torch.float64)) and f(rms(D, 0)) == (.98, 1.02) and torch.allclose(rms(sinkhorn(G, 21), 0), torch.ones(2, dtype=torch.float64), atol=1e-4); says('each row has the size 1.00', '0.98 and 1.02')
# Eq. 7: the result is the update with one volume for each row and one for each column
Q = D / G; assert torch.allclose(Q[0, 0] * Q[1, 1], Q[0, 1] * Q[1, 0]) and torch.allclose(Q[0, 0] * Q[2, 1], Q[0, 1] * Q[2, 0])
z = torch.randn(6, 4); z[2] = 1e-9; assert sinkhorn(z)[2].abs().max() == 0
t = torch.tensor([[3., 4.], [0, 2.]]); t = t / t.norm(dim=1, keepdim=True); c = t.norm(dim=0); t = t / c; assert [round(v, 3) for v in t.flatten().tolist()] == [1, .625, 0, .781] and round(c[1].item(), 3) == 1.281; says('= 1.281', '(1, 0.625)', '(0, 0.781)')
# one step of the whole algorithm against its lines, written out
w = torch.randn(5, 3); w.grad = torch.randn(5, 3); o = SinkhornMomentum([w]); M = .05 * w.grad; want = w - .18 * .1 * sinkhorn(.95 * M + .05 * w.grad); o.step(.1); assert torch.allclose(w, want, atol=1e-6)
h = load('v41_part9_sinkhorn')['heads']; assert round(h['before'][0] / h['before'][1]) == 20 and f"{h['one'][0] / h['one'][1]:.1f}" == '3.9' and abs(h['two'][0] - h['two'][1]) < 1e-9; says('still 3.9 times smaller', '20 times smaller')
d = load('v41_part9_train'); m, a, s = (min(d[k]['loss']) for k in ('momentum only', 'Adam', 'Sinkhorn (Algorithm 1)')); says(f'{m:.3f}', f'{a:.3f}', f'{s:.3f}'); assert a < m < s and all(d[k]['rates'][d[k]['loss'].index(min(d[k]['loss']))] == .003 for k in ('Adam', 'Sinkhorn (Algorithm 1)')) and all(0 < d[k]['loss'].index(min(d[k]['loss'])) < 3 for k in d); says('0.003 was the best for Adam'); assert d['Adam']['stored'] == 2 * d['momentum only']['stored'] == 2 * 2 * 20000 * 128
says('more than 100 times weaker', '20,000 rows each')
says('has 768 million rows', 'only 3,000 steps')
p.done()
