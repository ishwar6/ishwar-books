"""Page 4. Nesterov: look ahead, then correct."""
import math
import numpy as np, torch
from common import Log, save, f, grad, run, sgd, steps_to, START
from o1_common import mnist, sweep, best
from o1_momentum import momentum
log = Log('o1_nesterov')


def nesterov(lr, beta):
    """The slope is measured at the place where the old speed alone would land. `g` of the runner is not used."""
    def step(w, g, t, s):
        m = s.get('m', np.zeros(2)); ahead = w - lr * beta * m
        s['m'] = beta * m + grad(ahead)
        return w - lr * s['m']
    return step


if __name__ == '__main__':
    log('== 1. Three steps in the valley, rate 0.04, beta 0.9')
    q, m, hand = np.array(START), np.zeros(2), []; w = torch.tensor([10., 1.], requires_grad=True); o = torch.optim.SGD([w], lr=.04, momentum=.9, nesterov=True)
    for t in (1, 2, 3):
        a = q - .04 * .9 * m; g = grad(a); m = .9 * m + g; q = q - .04 * m; u = q - .04 * .9 * m
        L = (w[0] ** 2 + 20 * w[1] ** 2) / 2; o.zero_grad(); L.backward(); o.step(); hand.append([a.tolist(), g.tolist(), m.tolist(), q.tolist(), u.tolist()])
        log(f'step {t}: look at ({a[0]:.4f}, {a[1]:.4f})  g ({g[0]:.3f}, {g[1]:.3f})  m ({m[0]:.3f}, {m[1]:.3f})  w ({q[0]:.4f}, {q[1]:.4f})')
        log(f'        next look-ahead point ({u[0]:.4f}, {u[1]:.4f})   PyTorch weight ({w[0].item():.4f}, {w[1].item():.4f})')
        assert np.allclose(w.detach().numpy(), u, atol=1e-5)
    log('\n== 2. The same settings for both: rate 0.04, beta 0.9'); val = {}
    for name, st in (('momentum', momentum(.04, .9)), ('nesterov', nesterov(.04, .9))):
        P = run(st, 400); val[name] = dict(path=P[:81], steps=steps_to(P)); val[name]['far'] = float(P[:, 0].min()); val[name]['y10'] = float(abs(P[10:, 1]).max()); log(f'{name}: below 0.01 after {val[name]["steps"]} steps;  farthest x on the other side {P[:, 0].min():.2f};  largest |y| after step 10: {val[name]["y10"]:.4f}')
    eff = .9 * (1 - .04 * np.array([1, 20.])); log(f'beta that each weight feels, 0.9 x (1 - 0.04 x curvature): flat {eff[0]:.3f}, steep {eff[1]:.3f}')
    cm = lambda b, c: max(abs(np.linalg.eigvals([[1 + b - .04 * c, -b], [1, 0]])))
    def nag(b, c): e = b * (1 - .04 * c); return max(abs(np.linalg.eigvals([[(1 + b) * (1 - .04 * c), -e], [1, 0]])))
    rate = [[c, cm(.9, c), nag(.9, c)] for c in (1, 20)]
    for c, x, y in rate: log(f'curvature {c:>2}: part of the distance left after each step, momentum {x:.3f}, nesterov {y:.3f}')
    log('\n== 3. The price: a smaller safe range (steep weight, curvature 20)'); lim = []
    for b in (.5, .9):
        lo, hi = 0, 1
        for _ in range(40):
            mid = (lo + hi) / 2; k = 1 - mid * 20; r = max(abs(np.linalg.eigvals([[(1 + b) * k, -b * k], [1, 0]]))); lo, hi = (mid, hi) if r < 1 else (lo, mid)
        lim.append([b, lo, (2 * (1 + b) / (1 + 2 * b)) / 20, 2 * (1 + b) / 20]); log(f'beta {b}: nesterov {lo:.4f} (formula {lim[-1][2]:.4f}), momentum {lim[-1][3]:.4f}')
    log('\n== 4. Digits, one pass, batch 64, 3 seeds'); data = mnist(); dig = {}
    for b in (.9, .99):
        for nes in (False, True):
            r = sweep(lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=b, nesterov=nes), [.0003, .001, .003, .01, .03, .1, .3], data); k = best(r); dig[f'{b} {"nesterov" if nes else "momentum"}'] = r
            log(f'beta {b:<4} {"nesterov" if nes else "momentum"}: best rate {k[0]:<6} loss {k[1]:.3f}  wrong {k[2]:.1f}%     at rate 0.1: loss {r[5][1]:.3f}')
    save('o1_nesterov', dict(hand=hand, valley=val, eff=eff, rate=rate, limit=lim, digits=dig))
