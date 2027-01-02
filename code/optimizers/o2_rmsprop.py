"""Page 6. RMSProp and AdaDelta: forget the old slopes."""
import math
import numpy as np, torch
from common import Log, save, f, grad, run, steps_to, START
from o1_common import mnist, net, sweep, best, CE
from o2_common import adagrad, rmsprop, adadelta, same_as_torch
log = Log('o2_rmsprop'); R = {}
log('== 1. A slope of 10 for 100 steps, then a slope of 0.1. Size of each step, rate 1')
def sizes(rule, n=400):
    w, s, p = np.zeros(1), {}, []
    for t in range(1, n + 1): q = rule(w, np.array([10. if t <= 100 else .1]), t, s); p.append(float(w[0] - q[0])); w = q
    return p
for name, r in (('AdaGrad', adagrad(1)), ('RMSProp, beta 0.9', rmsprop(1, .9))):
    p = sizes(r); R[name] = p; log(f'{name:<18} step 1: {p[0]:.3f}   100: {p[99]:.3f}   101: {p[100]:.4f}   150: {p[149]:.4f}   200: {p[199]:.4f}   400: {p[399]:.4f}')
log('\n== 2. Nine slopes of +0.1, then one of -0.9 (they add up to 0). Weight after 10 and 1,000 steps, rate 0.01')
g10 = [.1] * 9 + [-.9]; far = {}
for name, r in (('only the sign', lambda w, g, t, s: w - .01 * np.sign(g)), ('RMSProp, beta 0.9', rmsprop(.01, .9)), ('RMSProp, beta 0.99', rmsprop(.01, .99)), ('plain', lambda w, g, t, s: w - .01 * g)):
    w, s, k = np.zeros(1), {}, []
    for t in range(1, 1001):
        w = r(w, np.array([g10[(t - 1) % 10]]), t, s)
        if t in (10, 1000): k.append(float(w[0]))
    far[name] = k; log(f'{name:<20} {k[0]:8.4f} {k[1]:9.4f}')
log('\n== 3. Three steps in the valley. RMSProp, rate 0.5, beta 0.9'); q, v, hand = np.array(START), np.zeros(2), []
for t in (1, 2, 3):
    g = grad(q); v = .9 * v + .1 * g * g; d = .5 * g / np.sqrt(v); q = q - d; hand.append([g.tolist(), v.tolist(), d.tolist(), q.tolist()])
    log(f'step {t}: g ({g[0]:.3f}, {g[1]:.3f})  v ({v[0]:.2f}, {v[1]:.2f})  step ({d[0]:.3f}, {d[1]:.3f})  w ({q[0]:.3f}, {q[1]:.3f})')
log('AdaDelta, rho 0.9, eps 1e-6, no rate'); q, v, u, hd = np.array(START), np.zeros(2), np.zeros(2), []
for t in (1, 2, 3):
    g = grad(q); v = .9 * v + .1 * g * g; d = np.sqrt(u + 1e-6) / np.sqrt(v + 1e-6) * g; u = .9 * u + .1 * d * d; q = q - d; hd.append([d.tolist(), u.tolist(), q.tolist()])
    log(f'step {t}: step ({d[0]:.5f}, {d[1]:.5f})  w ({q[0]:.5f}, {q[1]:.5f})')
log(f'largest difference to PyTorch: RMSprop {same_as_torch(rmsprop(.01), lambda p: torch.optim.RMSprop(p, lr=.01)):.0e}, Adadelta {same_as_torch(adadelta(), lambda p: torch.optim.Adadelta(p)):.0e}')
P, D = run(rmsprop(.5, .9), 60), run(adadelta(), 3000); val = dict(rms=P, rest=[float(f(P[k])) for k in (20, 40, 60)], delta=steps_to(D)); log(f'valley: RMSProp loss after 20, 40, 60 steps: ' + ', '.join(f'{v:.3g}' for v in val['rest']) + f';  AdaDelta reaches 0.01 after {val["delta"]} steps')
log('\n== 4. Digits: 3 passes, then the job changes (each picture gets the next name), 3 more. 3 seeds')
data = mnist(); xa, ya, xt, yt = data; M = {'plain': (lambda p, lr: torch.optim.SGD(p, lr), (.03, .1, .3)), 'AdaGrad': (lambda p, lr: torch.optim.Adagrad(p, lr), (.003, .01, .03)), 'RMSProp': (lambda p, lr: torch.optim.RMSprop(p, lr), (.0003, .001, .003)), 'AdaDelta': (lambda p, lr: torch.optim.Adadelta(p, lr), (1.,))}
def both(mk, seed):
    m = net(seed); o = mk(m.parameters()); G = torch.Generator().manual_seed(seed); out = []
    look = lambda y: float(CE(m(xa[:10000]), y[:10000]).detach())
    for part, y in ((0, ya), (1, (ya + 1) % 10)):
        t = 0; out.append([0, look(y)])
        for _ in range(3):
            for i in torch.randperm(60000, generator=G).split(64):
                o.zero_grad(); CE(m(xa[i]), y[i]).backward(); o.step(); t += 1
                if t in (100, 300) or t % 938 == 0: out.append([t, look(y)])
    return out
dig = {}
for name, (mk, lrs) in M.items():
    c = []
    for lr in lrs: r = [both(lambda p: mk(p, lr), s) for s in range(3)]; c.append((float(np.mean([q[5][1] for q in r])), lr, [[a[0], float(np.mean([q[k][1] for q in r]))] for k, a in enumerate(r[0])]))
    L, lr, cur = min(c); dig[name] = dict(lr=lr, curve=cur); n = len(cur) // 2
    log(f'{name:<9} rate {lr:<6} loss, 3 passes {cur[n - 1][1]:.3f};   new job: 100 steps {cur[n + 1][1]:.3f}, 300 steps {cur[n + 2][1]:.3f}, 3 passes {cur[-1][1]:.3f}')
save('o2_rmsprop', dict(sizes=R, far=far, hand=hand, delta=hd, valley=val, digits=dig))
