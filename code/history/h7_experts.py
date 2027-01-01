"""Page 4, experts small and real.
1. The idea of Jacobs, Jordan, Nowlan and Hinton (1991): four groups of points, each with its own rule; eight linear experts and a gate.
   Error A (their equation 1.1) blends the experts. Error B (their equation 1.3) lets them compete.
2. The problem of every router: eight experts, one chosen for each token, two experts with a head start.
   No help, then the balance loss of Switch (2021), then the bias rule of Wang et al. (2024), used in DeepSeek-V3."""
import torch, torch.nn.functional as F
from h7_common import Log, save, timer


torch.set_num_threads(1)     # the same numbers in every run


def groups(n, k, d, seed):
    g = torch.Generator().manual_seed(seed)
    centre = F.normalize(torch.randn(k, d, generator=g), dim=1) * 4
    rule = torch.randn(k, d, d, generator=g)
    c = torch.randint(k, (n,), generator=g)
    x = centre[c] + torch.randn(n, d, generator=g)
    return x, torch.einsum('nd,nde->ne', x, rule[c]) / d ** 0.5, c


def mix(compete, seed, m=8):
    """returns the error of the whole system and how many experts share one case (2 to the power of the gate's entropy)"""
    x, y, c = groups(4000, 4, 6, 5)
    torch.manual_seed(seed)
    W = (torch.randn(m, 6, 6) * 0.3).requires_grad_(); G = (torch.randn(6, m) * 0.01).requires_grad_(); b = torch.zeros(m, requires_grad=True)
    opt = torch.optim.Adam([W, G, b], lr=0.01)
    for _ in range(3000):
        p = (x @ G + b).softmax(-1); o = torch.einsum('nd,kde->nke', x, W)
        e = ((y[:, None] - o) ** 2).sum(-1)
        loss = -(p * torch.exp(-e / 2)).sum(-1).clamp_min(1e-30).log().mean() if compete else ((y - (p[..., None] * o).sum(1)) ** 2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = (x @ G + b).softmax(-1); o = torch.einsum('nd,kde->nke', x, W)
        share = (2 ** -(p * p.clamp_min(1e-12).log2()).sum(-1)).mean().item()
        err = ((y - (p[..., None] * o).sum(1)) ** 2).sum(-1).mean().item()
    return err, share


def route(mode, seed=0, n=8, steps=1500):
    x, y, _ = groups(16000, n, 8, 7)
    torch.manual_seed(seed)
    W = (torch.randn(n, 8, 8) * 0.3).requires_grad_(); G = (torch.randn(8, n) * 0.05).requires_grad_()
    b = torch.zeros(n); start = torch.tensor([1.5, 1.0] + [0.0] * (n - 2)); opt = torch.optim.Adam([W, G], lr=0.005)
    for s in range(steps):
        i = torch.randint(len(x), (512,)); p = (x[i] @ G + start).softmax(-1)
        pick = (p + b).argmax(-1); gate = p.gather(1, pick[:, None])
        o = torch.einsum('nd,nde->ne', x[i], W[pick]) * (1 + gate - gate.detach())     # the router learns through the gate
        f = F.one_hot(pick, n).float().mean(0)
        loss = ((y[i] - o) ** 2).sum(-1).mean() + (1.0 * n * (f * p.mean(0)).sum() if mode == 'loss' else 0)
        opt.zero_grad(); loss.backward(); opt.step()
        if mode == 'bias': b -= 0.01 * torch.sign(f - 1 / n)
    with torch.no_grad():
        p = (x @ G + start).softmax(-1); pick = (p + b).argmax(-1); f = F.one_hot(pick, n).float().mean(0)
        err = ((y - torch.einsum('nd,nde->ne', x, W[pick])) ** 2).sum(-1).mean().item()
    return sorted((100 * f).tolist(), reverse=True), err


if __name__ == '__main__':
    log, out, t = Log('h7_experts'), {}, timer()
    log('-- 1991: four rules, eight small experts (mean of 3 starts)')
    for name, k in (('A. blend the experts', False), ('B. let them compete', True)):
        r = [mix(k, s) for s in range(3)]; e, n = (sum(a[i] for a in r) / 3 for i in (0, 1))
        log(f'{name:22s} error {e:6.3f}   experts that share one case: {n:.2f}'); out[name[0]] = [e, n]
    log('-- a router with two favourites: share of tokens for each of 8 experts, in %')
    for name, mode in (('no help', ''), ('balance loss', 'loss'), ('moving bias', 'bias')):
        f, e = route(mode)
        log(f'{name:13s}', ' '.join(f'{v:5.1f}' for v in f), f'  error {e:5.2f}'); out[mode or 'none'] = [f, e]
    log('(even would be 12.5 for each expert)'); log(f'({t():.0f} seconds)'); save('h7_experts', out)
