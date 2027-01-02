"""SAM: step with the slope from a slightly worse place.
1. the shared valley, and a valley with a flat floor   2. digits with wrong labels: the same number of gradients for both."""
import sys
from o3_common import *
log, R = Log('o3_sharp'), {}

SAM = lambda w, g, rho: w + rho * g / (np.linalg.norm(g) + 1e-12)
log('== the shared valley, lr 0.05, rho 0.5')
P, R['valley'] = [np.array(START)], []
for t in range(3):
    w = P[-1]; g = grad(w); up = SAM(w, g, 0.5); g2 = grad(up); P.append(w - 0.05 * g2); R['valley'].append([a.tolist() for a in (w, g, up, g2, P[-1])])
    log(f'step {t + 1}: slope ({g[0]:.2f}, {g[1]:.2f})  up ({up[0]:.2f}, {up[1]:.2f})  slope there ({g2[0]:.2f}, {g2[1]:.2f})  new ({P[-1][0]:.2f}, {P[-1][1]:.2f})  loss {f(P[-1]):.2f}')

log('\n== a level floor: loss = (1 + y^2) x^2 / 2. The place (x, y) after k steps, and the curvature 1 + y^2')
g_floor = lambda w: np.array([(1 + w[1] ** 2) * w[0], w[1] * w[0] ** 2])
R['floor'] = {}
for n, rho in (('plain', 0.0), ('SAM 0.5', 0.5)):
    P = [np.array([1.0, 2.0])]
    for _ in range(200): P.append(P[-1] - 0.1 * g_floor(SAM(P[-1], g_floor(P[-1]), rho)))
    R['floor'][n] = [q.tolist() for q in P]; log(f'{n:<8}' + '  '.join(f'{k}: ({P[k][0]:.2f}, {P[k][1]:.2f})' for k in (1, 10, 50, 200)) + f'   curvature {1 + P[-1][1] ** 2:.2f}')

xa, ya, xt, yt = [a.to(DEV) for a in mnist()]
n = 4000; xs, ys = xa[:n], ya[:n].clone(); xv, yv = xa[50000:], ya[50000:]
g = torch.Generator().manual_seed(7); flip = torch.randperm(n, generator=g)[:int(0.4 * n)].to(DEV); wrong = ys.clone(); wrong[flip] = (ys[flip] + torch.randint(1, 10, (len(flip),), generator=g).to(DEV)) % 10


def fit(labels, rho, epochs, seed, lr=0.05, trace=False):
    """Momentum 0.9 with a cosine. With rho > 0 every step takes a second gradient at w + rho g / |g|."""
    m = net([784, 512, 512, 10], seed).to(DEV); W, s, q = list(m.parameters()), {}, torch.Generator().manual_seed(seed); steps = epochs * (n // 100); t = 0; tr = []
    acc = lambda x, y: (m(x).argmax(1) == y).float().mean().item() * 100
    for e in range(epochs):
        o = torch.randperm(n, generator=q).to(DEV)
        if trace: 
            with torch.no_grad(): tr.append((t * (2 if rho else 1), acc(xt, yt), acc(xs, labels)))
        for i in o.view(-1, 100):
            G = torch.autograd.grad(F.cross_entropy(m(xs[i]), labels[i]), W)
            if rho:
                with torch.no_grad():
                    size = torch.sqrt(sum((a * a).sum() for a in G)) + 1e-12; E = [rho * a / size for a in G]
                    for w, e_ in zip(W, E): w.add_(e_)
                G = torch.autograd.grad(F.cross_entropy(m(xs[i]), labels[i]), W)
                with torch.no_grad():
                    for w, e_ in zip(W, E): w.sub_(e_)
            momentum(W, G, s, lr * 0.5 * (1 + math.cos(math.pi * t / steps))); t += 1
    # sharpness: how much the training loss rises at the worst point that one uphill step of length 0.1 finds
    loss = lambda: F.cross_entropy(m(xs), labels); a = loss(); G = torch.autograd.grad(a, W)
    with torch.no_grad():
        size = torch.sqrt(sum((x * x).sum() for x in G)) + 1e-12
        out = dict(val=acc(xv, yv), test=acc(xt, yt), train=acc(xs, labels), trace=tr)
        for w, x in zip(W, G): w.add_(0.1 * x / size)
        out['rise'] = (loss() - a).item()
    return out


for name, lab in (('correct labels', ys), ('40% wrong labels', wrong)) if '--show' not in sys.argv else ():
    full = [(rho, fit(lab, rho, 50, 0)['val']) for rho in (.02, .05, .1, .2, .5, 1., 2.)]; rho = max(full, key=lambda a: a[1])[0]
    base = [(e, fit(lab, 0, e, 0)['val']) for e in (4, 10, 24, 50, 100)]; ep = max(base, key=lambda a: a[1])[0]
    both = [(r_, e, fit(lab, r_, e, 0)['val']) for r_ in (.05, .1, .2, .5, 1., 2.) for e in (2, 5, 12, 25, 50)]; br, be, _ = max(both, key=lambda a: a[2])
    R[name] = dict(sweep=full, rho=rho, plain_sweep=base, epochs=ep, sam_sweep=both, sam_best=(br, be))
    for key, k, r_, e in (('plain', 'plain, 100 passes', 0, 100), ('SAM', f'SAM rho {rho}, 50 passes', rho, 50), ('plain best', f'plain, best length: {ep}', 0, ep), ('SAM best', f'SAM rho {br}, best length: {be}', br, be)):
        o = [fit(lab, r_, e, q, trace=q == 1) for q in (1, 2, 3, 4, 5)]; T = [a['test'] for a in o]
        R[name][key] = dict(title=k, test=T, mean=sum(T) / 5, train=sum(a['train'] for a in o) / 5, rise=sum(a['rise'] for a in o) / 5, trace=o[0]['trace'])

if '--show' in sys.argv: R = load('o3_sharp')                       # only print the saved results again
for name in ('correct labels', '40% wrong labels'):
    log(f'\n== {n:,} digits, {name}. 100 passes plain, or 50 with SAM, cost the same')
    for key in ('plain', 'SAM', 'plain best', 'SAM best'):
        o = R[name][key]; T = o['test']
        log(f'{o["title"]:<29} test {o["mean"]:.2f}% ({min(T):.2f} to {max(T):.2f})  training labels repeated {o["train"]:.1f}%  rise nearby {o["rise"]:.4f}')
save('o3_sharp', R)
