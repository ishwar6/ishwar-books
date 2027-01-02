"""Page 8. AdamW: pull every weight back by the same share."""
import math
import numpy as np, torch
from common import Log, save
from o1_common import mnist, train
from o2_common import adam, same_as_torch
log = Log('o2_adamw'); R = {}
log('== 1. One step without any slope from the loss. w = 2, rate 0.1, decay 0.01'); w = 2.
log(f'plain with L2: {w - .1 * (.01 * w):.4f}    plain with weight decay: {w * (1 - .1 * .01):.4f}    Adam with L2: {float(adam(.1, l2=.01)(np.array([w]), np.zeros(1), 1, {})[0]):.4f}    AdamW: {float(adam(.1, wd=.01)(np.array([w]), np.zeros(1), 1, {})[0]):.4f}')
log('\n== 2. Two weights start at 1. Slopes: only noise, size 10 and 0.1. rate 0.001, decay 0.1, 3,000 steps')
n, two = 3000, {}
for name, k in (('Adam with L2', dict(l2=.1)), ('AdamW', dict(wd=.1)), ('no decay', {})):
    rng = np.random.default_rng(0); w, s, p = np.ones((2, 2000)), {}, []; st = adam(.001, **k)
    for t in range(1, n + 1):
        w = st(w, rng.normal(size=(2, 2000)) * np.array([[10.], [.1]]), t, s)
        if t % 100 == 0: p.append([t, *w.mean(1).tolist()])
    two[name] = p; log(f'{name:<13} loud weight {p[-1][1]:.3f}   quiet weight {p[-1][2]:.3f}   (mean of 2,000 repeats)')
log(f'rule of AdamW alone: (1 - 0.001 x 0.1)^3000 = {(1 - 1e-4) ** 3000:.3f}')
log(f'steps until half is left, rate 0.001: decay 0.01 {math.log(.5) / math.log(1 - 1e-5):,.0f}, decay 0.1 {math.log(.5) / math.log(1 - 1e-4):,.0f}')
log('\n== 3. Three steps of AdamW by hand. w = (1, 1), slopes (10, 0.1) each time, rate 0.01, decay 0.1'); w, s, h = np.ones(2), {}, []
for t in (1, 2, 3): d = .01 * .1 * w; w2 = adam(.01, wd=.1)(w, np.array([10., .1]), t, s); h.append([d.tolist(), w2.tolist()]); log(f'step {t}: pull ({d[0]:.6f}, {d[1]:.6f})  step of Adam (0.01, 0.01)  w ({w2[0]:.6f}, {w2[1]:.6f})'); w = w2
g = .1 * 1; l2 = [x * .1 / math.hypot(x, 0) for x in (10., .1)]; log(f'Adam with L2: the pull 0.1 is divided by the typical slope: {.1 / 10:.3f} and {.1 / .1:.3f}')
log(f'largest difference to PyTorch: AdamW {same_as_torch(adam(.01, wd=.1), lambda p: torch.optim.AdamW(p, lr=.01, weight_decay=.1)):.0e}, Adam with weight_decay {same_as_torch(adam(.01, l2=.1), lambda p: torch.optim.Adam(p, lr=.01, weight_decay=.1)):.0e}')
log('\n== 4. Only 1,000 digits to learn from, 1,000 steps, 3 seeds. Wrong on 10,000 new digits, in percent'); xa, ya, xt, yt = mnist(); data = (xa[:1000], ya[:1000], xt, yt)
LR, grid = (.0003, .001, .003, .01), {}
for name, cls, W in (('Adam with L2', torch.optim.Adam, (0, 1e-4, 1e-3, 1e-2, 1e-1)), ('AdamW', torch.optim.AdamW, (0, .03, .1, .3, 1., 3.))):
    log(f'{name:<13} decay: ' + ''.join(f'{w:>8g}' for w in W)); G = []
    for lr in LR:
        r = [float(np.mean([train(lambda p: cls(p, lr=lr, weight_decay=w), data, s, steps=1000)['err'] for s in range(3)])) for w in W]; G.append(r); log(f'   rate {lr:<7}       ' + ''.join(f'{x:8.2f}' for x in r))
    grid[name] = dict(W=W, err=G); b = min((e, LR[i], W[j]) for i, r in enumerate(G) for j, e in enumerate(r)); grid[name]['best'] = b; log(f'   best {b[0]:.2f}% at rate {b[1]}, decay {b[2]}')
save('o2_adamw', dict(two=two, hand=h, LR=LR, grid=grid))
