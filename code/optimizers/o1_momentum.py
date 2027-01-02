"""Page 3. Momentum: the valley, the three steps, the width of the safe range, the noise, and the digits."""
import math
import numpy as np, torch
from common import Log, save, f, grad, run, sgd, steps_to, START, CURVE
from o1_common import mnist, sweep, best
log = Log('o1_momentum')


def momentum(lr, beta):
    def step(w, g, t, s):
        s['m'] = beta * s.get('m', 0) + g
        return w - lr * s['m']
    return step


if __name__ == '__main__':
    log('== 1. A steady slope of 1: how large does m get? (beta = 0.9)')
    m, ms = 0, []
    for t in range(1, 51): m = .9 * m + 1; ms.append(m)
    log('m after 1, 2, 3, 10, 50 steps: ' + ', '.join(f'{ms[i - 1]:.2f}' for i in (1, 2, 3, 10, 50)) + '   limit 1 / (1 - 0.9) = 10')
    m, alt = 0, []
    for t in range(1, 51): m = .9 * m + (-1) ** (t + 1); alt.append(m)
    log(f'a slope that flips, +1, -1, +1 ...: after 50 steps m = {alt[-1]:.2f}, limit in size 1 / 1.9 = {1 / 1.9:.2f}')
    log('\n== 2. Three steps in the valley, rate 0.04, beta 0.5')
    p = run(momentum(.04, .5), 3); w = torch.tensor([10., 1.], requires_grad=True); o = torch.optim.SGD([w], lr=.04, momentum=.5); hand = []; mm = np.zeros(2); q = np.array(START)
    for t in (1, 2, 3):
        g = grad(q); mm = .5 * mm + g; q = q - .04 * mm; hand.append([g.tolist(), mm.tolist(), q.tolist()])
        L = (w[0] ** 2 + 20 * w[1] ** 2) / 2; o.zero_grad(); L.backward(); o.step()
        log(f'step {t}: g ({g[0]:.3f}, {g[1]:.3f})  m ({mm[0]:.3f}, {mm[1]:.3f})  w ({q[0]:.4f}, {q[1]:.4f})   PyTorch ({w[0].item():.4f}, {w[1].item():.4f})')
    assert np.allclose(w.detach().numpy(), q, atol=1e-5) and np.allclose(p[3], q)
    log('\n== 3. Steps until the loss stays below 0.01')
    R = math.sqrt(20); blr, bb = (2 / (1 + R)) ** 2, ((R - 1) / (R + 1)) ** 2; race = {}
    for name, st in (('plain, rate 0.09', sgd(.09)), ('plain, best rate 2/21 = 0.0952', sgd(2 / 21)), ('momentum 0.5, rate 0.09', momentum(.09, .5)), (f'momentum {bb:.3f}, rate {blr:.4f} (Polyak)', momentum(blr, bb)), ('momentum 0.9, rate 0.09', momentum(.09, .9)), ('momentum 0.9, rate 0.01', momentum(.01, .9))):
        P = run(st, 600); race[name] = dict(steps=steps_to(P), path=P[:61]); log(f'{name:<42} {race[name]["steps"]:>4} steps')
    lrs, bs = np.linspace(.002, .3, 150), np.linspace(0, .98, 50); g = [(steps_to(run(momentum(a, b), 300)) or 999, a, b) for a in lrs for b in bs if a * 20 < 2 * (1 + b)]
    n, a, b = top = min(g); log(f'best of {len(g):,} settings on a grid: {n} steps, rate {a:.3f}, beta {b:.2f}')
    log('\n== 4. The largest safe rate for the steep weight (curvature 20)')
    def safe(b):
        lo, hi = 0, 1
        for _ in range(40):
            mid = (lo + hi) / 2; rho = max(abs(np.linalg.eigvals([[1 + b - mid * 20, -b], [1, 0]]))); lo, hi = (mid, hi) if rho < 1 else (lo, mid)
        return lo
    lim = []
    for b in (0, .5, .9): lim.append([b, safe(b), 2 * (1 + b) / 20]); log(f'beta {b}: measured {lim[-1][1]:.4f}   2(1 + beta) / 20 = {lim[-1][2]:.4f}')
    log('\n== 5. Digits, one pass, batch 64, 3 seeds, each with its best rate')
    data = mnist(); G = [.003, .01, .03, .1, .3, 1.0]; dig = {}
    for name, b in (('plain', 0), ('beta 0.5', .5), ('beta 0.9', .9), ('beta 0.99', .99)):
        r = sweep(lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=b), G if b < .95 else [.0003, .001] + G, data); dig[name] = r; k = best(r)
        log(f'{name:<10} best rate {k[0]:<6} loss {k[1]:.3f}  wrong {k[2]:.1f}%     at rate 0.01: loss {[q for q in r if q[0] == .01][0][1]:.3f}')
    save('o1_momentum', dict(ms=ms, hand=hand, race=race, polyak=[blr, bb], grid=[*top, len(g)], limit=lim, digits=dig))
