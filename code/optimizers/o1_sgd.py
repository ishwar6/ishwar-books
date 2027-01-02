"""Page 2. Slopes from a few examples: how large the noise is, where it leaves the weight, and what the batch size buys."""
import itertools, math, time
import numpy as np, torch
from common import Log, save
from o1_common import mnist, net, train, CE
log = Log('o1_sgd'); Y = np.array([1., 2., 4., 5.]); R = {}
log('== 1. Four examples, one weight. loss = average of (w - y)^2, y = 1, 2, 4, 5')
g = 2 * (0 - Y); log(f'at w = 0 the four slopes are {g.tolist()}, their average is {g.mean()}')
pairs = [(a + b) / 2 for a, b in itertools.combinations(g, 2)]
log(f'all batches of two: {pairs}   average {np.mean(pairs)}')
for B in (1, 2, 4, 16, 100): log(f'batch {B:>3}, drawn with replacement: spread of the slope = {g.std() / math.sqrt(B):.3f}')
w = 0.0; hand = []
for y in (4., 1., 5.): s = 2 * (w - y); w2 = w - .1 * s; hand.append([y, w, s, w2]); w = w2
log('three steps, rate 0.1, examples 4, 1, 5: w = 0 -> ' + ' -> '.join(f'{r[3]:.3f}' for r in hand))
log('\n== 2. It never rests: w after many steps of one example each')
rng = np.random.default_rng(0); hov = []
for lr in (.3, .1, .01):
    w = np.full(4000, 3.0); keep = []
    for t in range(3000):
        w = w - lr * 2 * (w - rng.choice(Y, 4000))
        if t > 2000: keep.append(w.copy())
    hov.append([lr, float(np.mean(keep)), float(np.std(keep)), math.sqrt(lr * Y.var() / (1 - lr))])
    log(f'rate {lr:<4}: centre {hov[-1][1]:.3f}, typical distance from 3: measured {hov[-1][2]:.3f}, formula {hov[-1][3]:.3f}')
w, traj = 0.0, [0.0]; r2 = np.random.default_rng(3)
for _ in range(120): w = w - .1 * 2 * (w - r2.choice(Y)); traj.append(float(w))
log('\n== 3. Noise in a real network (digits, 55,050 weights, after 200 steps of training)')
data = mnist(); xa, ya, xt, yt = data; m = net(0); opt = torch.optim.SGD(m.parameters(), .1); G = torch.Generator().manual_seed(0)
for _ in range(200):
    i = torch.randint(0, 60000, (64,), generator=G); opt.zero_grad(); CE(m(xa[i]), ya[i]).backward(); opt.step()
def slope(i): m.zero_grad(); CE(m(xa[i]), ya[i]).backward(); return torch.cat([p.grad.ravel() for p in m.parameters()]).clone()
full = slope(torch.arange(60000)); noise = []
for B in (1, 4, 16, 64, 256, 1024, 4096):
    d = [float((slope(torch.randint(0, 60000, (B,), generator=G)) - full).pow(2).sum()) for _ in range(300 if B < 1000 else 60)]
    noise.append([B, math.sqrt(np.mean(d)) / float(full.norm())]); log(f'batch {B:>4}: error / true slope = {noise[-1][1]:6.2f}   error x sqrt(batch) = {noise[-1][1] * math.sqrt(B):.2f}')
log('\n== 4. One pass over 60,000 digits, 3 seeds')
def go(B, lr): r = [train(lambda p: torch.optim.SGD(p, lr), data, s, batch=B, steps=60000 // B) for s in range(3)]; return [float(np.mean([q[k] for q in r])) for k in ('loss', 'err', 'secs')]
size = []
for B in (16, 64, 256, 1024, 4096):
    a, b = go(B, .1), go(B, .1 * B / 64); size.append([B, 60000 // B, a, .1 * B / 64, b])
    log(f'batch {B:>4}, {60000 // B:>4} steps: rate 0.1 -> {a[1]:5.1f}% wrong   rate {.1 * B / 64:<6.4g} -> {b[1]:5.1f}% wrong   ({a[2]:.1f} s)')
save('o1_sgd', dict(hand=hand, pairs=pairs, hover=hov, traj=traj, noise=noise, size=size))
