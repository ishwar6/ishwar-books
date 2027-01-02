"""Part 9: Algorithm 1 of the paper in code, a small example by hand, and head-wise Muon on two unequal heads. Numbers only, no training."""
import torch
from common import Log, save


def sinkhorn(g, steps=3, tau=1e-3, eps=1e-12):
    """lines 3 to 17: rows and columns in turn, an odd number of steps, then times the root of n"""
    rho = g.norm(dim=1, keepdim=True); u = torch.where(rho <= tau * rho.mean(), torch.zeros_like(g), g)
    for k in range(1, steps + 1): u = u / (u.norm(dim=1 if k % 2 else 0, keepdim=True) + eps)
    return g.shape[1] ** .5 * u


class SinkhornMomentum:
    """lines 1, 2, 18 and 19: one stored matrix for each weight matrix"""
    def __init__(s, params, beta=.95, gamma=.18, steps=3): s.p = list(params); s.m = [torch.zeros_like(q) for q in s.p]; s.b, s.g, s.k = beta, gamma, steps

    @torch.no_grad()
    def step(s, lr):
        for w, m in zip(s.p, s.m):
            m.mul_(s.b).add_(w.grad, alpha=1 - s.b); ahead = s.b * m + (1 - s.b) * w.grad; w.sub_(s.g * lr * sinkhorn(ahead, s.k))


def polar(a):
    """what Muon aims at: the matrix with all strengths (singular values) set to 1"""
    u, _, v = torch.linalg.svd(a, full_matrices=False); return u @ v


rms = lambda a, d=None: a.pow(2).mean().sqrt() if d is None else a.pow(2).mean(d).sqrt()

if __name__ == '__main__':
    log = Log('v41_part9_sinkhorn'); G = torch.tensor([[6., 8.], [.3, .1], [.02, .06]], dtype=torch.float64); u = G.clone(); show = lambda a: '   '.join('[' + '  '.join(f'{v:5.2f}' for v in r) + ']' for r in a.tolist())
    log('three rows (tokens), two columns (features)'); log(f'{"the update before":26}{show(G)}')
    for k in (1, 2, 3): u = u / u.norm(dim=1 if k % 2 else 0, keepdim=True); log(f'{f"step {k}: " + ("rows" if k % 2 else "columns") + " to length 1":26}{show(u)}')
    D = sinkhorn(G); log(f'{"times the root of 2":26}{show(D)}'); log(f'size (RMS) of each row: {"  ".join(f"{v:.2f}" for v in rms(D, 1))}   of each column: {"  ".join(f"{v:.2f}" for v in rms(D, 0))}')
    for k in (5, 9, 21): log(f'after {k:>2} steps, columns: {"  ".join(f"{v:.3f}" for v in rms(sinkhorn(G, k), 0))}')
    g = torch.Generator().manual_seed(0); r, h = 32, 32; A = torch.randn(r, h, generator=g, dtype=torch.float64) * 1.; B = torch.randn(r, h, generator=g, dtype=torch.float64) * .05
    one, two = polar(torch.cat((A, B), 1)), torch.cat((polar(A), polar(B)), 1); f = lambda m: (rms(m[:, :h]).item(), rms(m[:, h:]).item())
    log('two heads, the second one has a 20 times smaller update'); log(f'{"":26}{"head 1":>10}{"head 2":>10}{"ratio":>9}')
    for n, m in (('before', torch.cat((A, B), 1)), ('Muon on both together', one), ('Muon on each head', two)): a, b = f(m); log(f'{n:26}{a:>10.3f}{b:>10.3f}{a / b:>9.1f}')
    save('v41_part9_sinkhorn', {'delta': D.tolist(), 'rows': rms(D, 1).tolist(), 'cols': rms(D, 0).tolist(), 'cols21': rms(sinkhorn(G, 21), 0).tolist(), 'heads': {'before': f(torch.cat((A, B), 1)), 'one': f(one), 'two': f(two)}})
