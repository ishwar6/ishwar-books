"""Page 1. One weight, two weights, and a small network: what the learning rate does."""
import numpy as np, torch
from common import Log, save, f, grad, run, sgd, steps_to, START
from o1_common import mnist, sweep
log = Log('o1_step')
loss, slope = (lambda w: (w - 3) ** 2), (lambda w: 2 * (w - 3))
log('== 1. One weight. loss = (w - 3)^2, start at w = 0')
h = 0.01
log(f'nudge w = 1 by {h}: loss {loss(1):.4f} -> {loss(1 + h):.4f}, change / nudge = {(loss(1 + h) - loss(1)) / h:.2f};  rule 2(w - 3) = {slope(1)}')
one = {}
for lr in (0.01, 0.1, 0.5, 0.9, 1.0, 1.1):
    w, p = 0.0, [0.0]
    for _ in range(10): w = w - lr * slope(w); p.append(w)
    one[lr] = p; log(f'rate {lr:<4}  w: ' + '  '.join(f'{v:6.2f}' for v in p[:6]) + f'  ...  after 10: {p[10]:7.2f}')
log('\n== 2. Two weights. loss = (x^2 + 20 y^2) / 2, start (10, 1), loss 60')
val = {}
for lr in (0.01, 0.05, 0.09, 0.0952, 0.101, 0.11):
    p = run(sgd(lr), 400); n = steps_to(p); val[lr] = dict(path=p[:41], steps=n)
    log(f'rate {lr:<6} after 20 steps: x = {p[20][0]:7.3f}  y = {p[20][1]:9.3g}  loss {f(p[20]):9.3g}   below 0.01 after: {n if n else ("not in 400" if f(p[20]) < 60 and lr < .1 else "never")}')
log('\n== 3. The same three steps, by hand and by PyTorch', torch.__version__.split('+')[0])
w = torch.tensor([10.0, 1.0], requires_grad=True); opt = torch.optim.SGD([w], lr=0.09); mine = np.array(START)
for t in (1, 2, 3):
    L = (w[0] ** 2 + 20 * w[1] ** 2) / 2
    opt.zero_grad(); L.backward(); opt.step(); mine = mine - 0.09 * grad(mine)
    log(f'step {t}: PyTorch ({w[0].item():.4f}, {w[1].item():.4f})   by hand ({mine[0]:.4f}, {mine[1]:.4f})')
assert np.allclose(w.detach().numpy(), mine, atol=1e-5)
log('\n== 4. A network of 55,050 weights learns to read digits (one pass, 938 steps, 3 seeds)')
data = mnist(); rows = sweep(lambda p, lr: torch.optim.SGD(p, lr=lr), [0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0], data)
for lr, L, e in rows: log(f'rate {lr:<7} loss {L:6.3f}   wrong on new digits {e:5.1f}%')
save('o1_step', dict(one={str(k): v for k, v in one.items()}, valley={str(k): v for k, v in val.items()}, digits=rows))
