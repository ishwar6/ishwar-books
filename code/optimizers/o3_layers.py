"""LARS and LAMB: one step size for every layer, as a share of the layer's own length.
1. the valley, each weight as a layer   2. how different the layers of a small network are   3. digits with a batch of 8,192."""
from o3_common import *
log, R = Log('o3_layers'), {}

log('== the valley, each weight is its own layer, step = 10% of its length')
rows = {}
for name, step in (('GD 0.09', lambda w, g, t, s: w - 0.09 * g), ('GD 0.15', lambda w, g, t, s: w - 0.15 * g), ('LARS 0.1', lambda w, g, t, s: w - 0.1 * abs(w) * np.sign(g))):
    P = run(step, 3); rows[name] = P.tolist()
    log(f'{name:<9}' + '  '.join(f'({x:.3f}, {y:.3f}) loss {f((x, y)):.2f}' for x, y in P[1:]))
R['valley'] = rows

xa, ya, xt, yt = [a.to(DEV) for a in mnist()]
xv, yv, xa, ya = xa[50000:], ya[50000:], xa[:50000], ya[:50000]
WIDTHS = [784, 512, 512, 512, 512, 10]

net0 = net(WIDTHS, 0).to(DEV); W = list(net0.parameters())
G = torch.autograd.grad(F.cross_entropy(net0(xa[:8192]), ya[:8192]), W)
log('\n== a network with five layers at its first step: length of the weights, of the gradient, and their ratio')
R['ratio'] = []
for i in range(0, len(W), 2):
    a, b = W[i].norm().item(), G[i].norm().item(); R['ratio'].append((a, b, a / b))
    log(f'layer {i // 2 + 1}  {tuple(W[i].shape)!s:<11} |w| {a:6.2f}   |g| {b:7.4f}   |w|/|g| {a / b:7.0f}')


def fit(rule, lr, batch, steps, seed, **kw):
    m = net(WIDTHS, seed).to(DEV); W, s, warm = list(m.parameters()), {}, max(1, steps // 10)
    g = torch.Generator().manual_seed(seed); order = torch.cat([torch.randperm(50000, generator=g) for _ in range(1 + steps * batch // 50000)]).to(DEV)
    for t in range(steps):
        i = order[t * batch:(t + 1) * batch]
        k = min((t + 1) / warm, 0.5 * (1 + math.cos(math.pi * max(0, t - warm) / (steps - warm))))
        loss = F.cross_entropy(m(xa[i]), ya[i]); rule(W, torch.autograd.grad(loss, W), s, lr * k, **kw)
    with torch.no_grad(): return [(m(x).argmax(1) == y).float().mean().item() * 100 for x, y in ((xv, yv), (xt, yt))]


RULES = dict(momentum=(momentum, [.01, .03, .1, .3, 1., 3.]), LARS=(lars, [.003, .01, .03, .1, .3, 1.]), AdamW=(adam, [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]), LAMB=(lamb, [.001, .003, .01, .03, .1, .3]))
R['runs'] = {}
for batch, steps in ((128, 1950), (8192, 30), (8192, 120)):
    log(f'\n== digits, batch {batch}, {steps} steps ({batch * steps / 50000:.1f} passes over the data), best of {6 if batch == 128 else 9} rates, 5 new seeds')
    for name, (rule, lrs) in RULES.items():
        if batch == 128: lrs = [lrs[0] / 3.0] + lrs[:-1]
        else: lrs = [lrs[1] * 1.8 ** k for k in range(9)]           # a large batch has a narrow best place, so look with smaller jumps
        sw = [(lr, fit(rule, lr, batch, steps, 0)[0]) for lr in lrs]; lr = max(sw, key=lambda a: a[1])[0]
        T = [fit(rule, lr, batch, steps, q)[1] for q in range(1, 6)]
        near = sum(v > max(a[1] for a in sw) - 1 for _, v in sw)
        R['runs'][f'{name} {batch} {steps}'] = dict(sweep=sw, lr=lr, test=T, mean=sum(T) / 5, near=near)
        log(f'{name:<9} best lr {lr:<7.4g} test {sum(T) / 5:.2f}%  ({min(T):.2f} to {max(T):.2f})   rates within 1 point of the best: {near} of {len(lrs)}' + ('  (edge)' if lr in (lrs[0], lrs[-1]) else ''))
save('o3_layers', R)
