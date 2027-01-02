"""Page 9. Six repairs of Adam: each failure small, each repair, then all of them on the digits."""
import math
import numpy as np, torch
from common import Log, save, f, grad, run, steps_to, START
from o1_common import mnist, sweep, best
from o2_common import adam, adamax, nadam, radam, adabelief, adan, rectify, same_as_torch, torch_version
log = Log('o2_repairs'); R = {}
log('== 1. AMSGrad. Slopes 4, -1, -1, 4, -1, -1 ..., x from -1 to 1, best -1. beta1 = 0, beta2 = 1/17, rate 0.01')
ams = {}
for name, k in (('Adam', False), ('AMSGrad', True)):
    x, s, p, st = np.zeros(1), {}, [0.], adam(.01, 0., 1 / 17, amsgrad=k, correct=False)
    for t in range(1, 3001): x = np.clip(st(x, np.array([4. if t % 3 == 1 else -1.]), t, s), -1, 1); p.append(float(x[0]))
    ams[name] = p; log(f'{name:<8} x after 3, 30, 300, 3,000 steps: ' + ', '.join(f'{p[i]:.3f}' for i in (3, 30, 300, 3000)))
v, three = 0, []
for t in range(1, 31): g = 4. if t % 3 == 1 else -1.; v = v / 17 + 16 / 17 * g * g; three.append(-g / math.sqrt(v))
log('moves of Adam in one round of three, in rates: ' + ', '.join(f'{x:+.3f}' for x in three[-3:]) + f'   sum {sum(three[-3:]):+.3f}'); ams['round'] = three[-3:]
log('\n== 2. AdaMax. Slopes 1, 1, 10, 1, 1'); u = v = 0; mx = []
for g in (1, 1, 10, 1, 1): u = max(.999 * u, g); v = .999 * v + .001 * g * g; mx.append([g, u, math.sqrt(v / (1 - .999 ** (len(mx) + 1)))]); 
log('u: ' + ', '.join(f'{r[1]:.3f}' for r in mx) + '    root of v^: ' + ', '.join(f'{r[2]:.3f}' for r in mx))
log('\n== 3. RAdam. Part of the step that is allowed (beta2 = 0.999)'); ra = [[t, *rectify(t)] for t in (1, 5, 6, 10, 100, 1000, 10000)]
log('step 1 to 5: no v  ' + '  '.join(f'step {t}: {r:.3f}' for t, _, r in ra if r)); rng = np.random.default_rng(0); g = rng.normal(size=(1000, 20000)); cs = np.cumsum(g ** 2, 0); sp = []
for t in (1, 2, 5, 10, 100, 1000): q = 1 / np.sqrt(cs[t - 1] / t); sp.append([t, float(np.quantile(q, .05)), float(np.quantile(q, .95))]); log(f'   1 / root of the mean of {t:>4} squared slopes of size 1: 90 of 100 lie between {sp[-1][1]:.2f} and {sp[-1][2]:.2f}')
log('\n== 4. AdaBelief. Step / rate after 5,000 slopes with mean 1'); bel = []
for s_ in (.1, 1., 3.):
    a = {}; x = np.zeros(4000); y = np.zeros(4000); A, B, sa, sb = adam(1.), adabelief(1.), {}, {}; tot = np.zeros(2)
    for t in range(1, 5001):
        q = 1 + s_ * rng.normal(size=4000); x2, y2 = A(x, q, t, sa), B(y, q, t, sb)
        if t > 4000: tot += [(x - x2).mean(), (y - y2).mean()]
        x, y = x2, y2
    bel.append([s_, *(tot / 1000).tolist()]); log(f'noise {s_}: Adam {bel[-1][1]:.2f}   AdaBelief {bel[-1][2]:.2f}')
log('\n== 5. Same rule as PyTorch? Largest difference in 50 random steps')
log('   '.join(f'{n} {same_as_torch(a, b):.0e}' for n, a, b in (('AMSGrad', adam(.01, amsgrad=True), lambda p: torch.optim.Adam(p, .01, amsgrad=True)), ('Adamax', adamax(.01), lambda p: torch.optim.Adamax(p, .01)), ('NAdam', nadam(.01), lambda p: torch.optim.NAdam(p, .01)), ('RAdam', radam(.01), lambda p: torch.optim.RAdam(p, .01)))) + '   (AdaBelief and Adan are not in torch.optim)')
log('\n== 6. The valley, rate 0.5: steps until the loss stays below 0.01'); val = {}
for n, st in (('Adam', adam(.5)), ('AMSGrad', adam(.5, amsgrad=True)), ('AdaMax', adamax(.5)), ('NAdam', nadam(.5)), ('RAdam', radam(.5)), ('AdaBelief', adabelief(.5)), ('Adan', adan(.5))): val[n] = steps_to(run(st, 2000))
log('   '.join(f'{n} {k}' for n, k in val.items()))
log('\n== 7. Digits, one pass, batch 64, 3 seeds, the same five rates for each'); data = mnist(); O = torch.optim; dig = {}
for n, mk in (('Adam', lambda p, lr: O.Adam(p, lr)), ('AMSGrad', lambda p, lr: O.Adam(p, lr, amsgrad=True)), ('AdaMax', lambda p, lr: O.Adamax(p, lr)), ('NAdam', lambda p, lr: O.NAdam(p, lr)), ('RAdam', lambda p, lr: O.RAdam(p, lr)), ('AdaBelief', torch_version(adabelief)), ('Adan', torch_version(adan))):
    r = sweep(mk, [.0003, .001, .003, .01, .03], data); dig[n] = r; k = best(r); log(f'{n:<10} best rate {k[0]:<6} loss {k[1]:.3f}  wrong {k[2]:.2f}%    wrong at 0.0003: {r[0][2]:.1f}%   at 0.03: {r[4][2]:.1f}%')
save('o2_repairs', dict(ams=ams, adamax=mx, rect=ra, spread=sp, belief=bel, valley=val, digits=dig))
