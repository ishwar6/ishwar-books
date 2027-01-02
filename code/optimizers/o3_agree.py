"""Do the rules written from scratch take the same steps as PyTorch's own optimizers? 25 steps on a small network in 64-bit numbers."""
from o3_common import *
log = Log('o3_agree')
torch.set_default_dtype(torch.float64)
SIZES, x, y = [6, 9, 3], torch.randn(32, 6, generator=torch.Generator().manual_seed(1)), torch.arange(32) % 3
T = torch.optim


def ours(rule, **kw):
    m = net(SIZES, 3); W, s = list(m.parameters()), {}
    for _ in range(25): rule(W, torch.autograd.grad(F.cross_entropy(m(x), y), W), s, **kw)
    return torch.cat([w.detach().flatten() for w in W])


def torchs(make):
    m = net(SIZES, 3); opt = make(m.parameters())
    for _ in range(25):
        opt.zero_grad(); F.cross_entropy(m(x), y).backward(); opt.step()
    return torch.cat([w.detach().flatten() for w in m.parameters()])


def check(name, a, b):
    d = (a - b).abs().max().item(); log(f'{name:<48} largest difference {d:.1e}'); assert d < 1e-9, name
    return d


if __name__ == '__main__':
    log(f'25 steps, our rule against torch.optim')
    check('AdamW', ours(adam, lr=.01, wd=.1), torchs(lambda p: T.AdamW(p, .01, weight_decay=.1)))
    check('LAMB, trust ratio fixed at 1  = Adam', ours(lamb, lr=.01, eps=1e-8, ratio=False), torchs(lambda p: T.Adam(p, .01)))
    check('Adafactor', ours(adafactor, lr=.05, wd=.01), torchs(lambda p: T.Adafactor(p, .05, weight_decay=.01)))
    check('signSGD  = Adam with both betas 0 and eps 0', ours(signum, lr=.01, beta=0.0), torchs(lambda p: T.Adam(p, .01, betas=(0.0, 0.0), eps=0.0)))
    check('momentum, the base of LARS and of our SAM', ours(momentum, lr=.05), torchs(lambda p: T.SGD(p, .05, momentum=.9)))
