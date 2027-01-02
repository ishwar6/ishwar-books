"""Part 6.1, the next steps after ViT, as small calculations that run anywhere.
1. DeiT: the loss with a hard teacher label, by hand on three classes.
2. Swin: the cost of attention in full and in windows (Equations 1 and 2 of the Swin paper), and how far one patch
   can spread its news with fixed windows and with shifted windows.
3. ViT-22B: the parallel block against the block of ViT, and why huge scores break softmax (query-key normalisation).
Writes results/part6_after.json."""
import math
import torch
from common import Log, save

torch.manual_seed(0)
log = Log('part6_after')
R = {}
log('== 1. DeiT: learn from the label and from the teacher ==')
p = torch.tensor([2.0, 1.0, 0.0]).softmax(0)                       # the student: three scores -> probabilities
ce = -p.log()
loss = 0.5 * ce[0] + 0.5 * ce[1]                                    # the label says class 0, the teacher says class 1
log(f'  student {[round(v, 3) for v in p.tolist()]}; the label says cat, the teacher says dog')
log(f'  loss = 0.5 x {ce[0]:.3f} + 0.5 x {ce[1]:.3f} = {loss:.3f};  if both say cat: {ce[0]:.3f}')
R['deit'] = dict(p=p.tolist(), ce=ce.tolist(), loss=loss.item())
log('')
log('== 2. Swin: attention in windows of 7 x 7 ==')
full = lambda h, w, C: 4 * h * w * C * C + 2 * (h * w) ** 2 * C
win = lambda h, w, C, M=7: 4 * h * w * C * C + 2 * M * M * h * w * C
R['swin'] = []
for n in (14, 28, 56, 112):
    a, b = full(n, n, 96), win(n, n, 96)
    log(f'  {n:>3} x {n:<3} = {n * n:>6,} patches, C = 96: full {a / 1e6:>10,.0f} million, windows {b / 1e6:>6,.0f} million, {a / b:6.1f} times')
    R['swin'].append([n, a / 1e6, b / 1e6, a / b])


def spread(shift, layers=6, n=56, M=7):
    """start with one patch that knows something; every layer shares it inside each window. Returns how many know it."""
    know = torch.zeros(n, n, dtype=bool); know[24, 24] = True; out = []
    for l in range(layers):
        s = M // 2 if shift and l % 2 else 0
        r = (torch.arange(n) - s) // M - (-s) // M                  # the window number of each row (and column)
        new = know.clone()
        for a in r.unique():
            for b in r.unique():
                w = (r[:, None] == a) & (r[None] == b)
                if (know & w).any(): new |= w
        know = new; out.append(int(know.sum()))
    return out


R['spread'] = dict(fixed=spread(False), shifted=spread(True))
log(f"  on a 56 x 56 grid, patches that one patch can reach after 1 to 6 layers: fixed windows {R['spread']['fixed']}, shifted windows {R['spread']['shifted']}")
log('')
log('== 3. ViT-22B ==')
D = 4
x = torch.randn(3, D); Wa, Wm = torch.randn(D, D), torch.randn(D, D)
ln = lambda t: t / t.pow(2).mean(-1, keepdim=True).sqrt()                     # LayerNorm of ViT-22B: no centring, no bias (learned scale left out)
att = lambda t: (t @ t.T / D ** 0.5).softmax(-1) @ t @ Wa
mlp = lambda t: torch.relu(t @ Wm)
serial = (lambda y: y + mlp(ln(y)))(x + att(ln(x)))
parallel = x + mlp(ln(x)) + att(ln(x))
log(f'  one block in series and in parallel give different numbers: largest difference {(serial - parallel).abs().max():.2f}. It is a change of the model, not only of the order of work')
R['parallel'] = (serial - parallel).abs().max().item()
R['hot'] = []
for k in (1, 10, 100):
    s = torch.tensor([2.0, 1.0, 0.0]) * k; q = s.softmax(0); h = -(q * q.clamp_min(1e-30).log()).sum().item()
    log(f'  scores 2, 1, 0 times {k:>3}: weights {[round(v, 3) for v in q.tolist()]}, entropy {h:.3f}')
    R['hot'].append([k, q.tolist(), h])
q, k = torch.tensor([300., -100., 200., 0.]), torch.tensor([150., 50., -250., 50.])
a, b = ln(q), ln(k); R['qk'] = dict(raw=(q @ k / 2).item(), norm=(a @ b / 2).item(), bound=D / 2)
log(f"  one big query and key of 4 numbers: score {R['qk']['raw']:,.0f} as they are, {R['qk']['norm']:.2f} after LayerNorm. Its size can never pass {D} / sqrt({D}) = {D / 2:.0f}")
save('part6_after', R)
