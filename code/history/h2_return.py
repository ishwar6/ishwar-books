"""What changed between 1990 and 2012? One network, eight hidden layers of 256 units, on the MNIST digits.
Old recipe: sigmoid units and the start weights of that time. New recipe: ReLU units, He's start weights, dropout.
Each recipe learns from 1,000 images and from 60,000. Then one large matrix product runs on the CPU and on the GPU."""
import time
import numpy as np, torch
from torch import nn
from h2_common import Log, save, heavy, mnist
log = Log('h2_return'); dev = 'mps'; DEPTH, W, STEPS, BATCH = 8, 256, 3000, 128
xa, ya, xt, yt = [torch.tensor(a) for a in mnist()]
xa, xt = [(x.view(len(x), -1) - 0.1307) / 0.3081 for x in (xa, xt)]
xa, ya, xt, yt = xa.to(dev), ya.to(dev), xt.to(dev), yt.to(dev)


def net(new, drop):
    layers, n = [], 784
    for _ in range(DEPTH):
        l = nn.Linear(n, W)
        if new: nn.init.kaiming_normal_(l.weight, nonlinearity='relu')
        else: nn.init.uniform_(l.weight, -n ** -0.5, n ** -0.5)      # the usual start before 2010 (Glorot and Bengio, eq. 1)
        nn.init.zeros_(l.bias)
        layers += [l, nn.ReLU() if new else nn.Sigmoid()] + ([nn.Dropout(0.2)] if drop else []); n = W
    return nn.Sequential(*layers, nn.Linear(n, 10)).to(dev)


def run(new, n, drop, lr, seed):
    torch.manual_seed(seed); m = net(new, drop); opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9); loss = nn.CrossEntropyLoss()
    pick = torch.randperm(60000, device=dev)[:n]; X, Y = xa[pick], ya[pick]
    loss(m(X[:512]), Y[:512]).backward()
    lin = [l for l in m if isinstance(l, nn.Linear)]; first, last = [l.weight.grad.pow(2).mean().sqrt().item() for l in (lin[0], lin[-2])]
    for s in range(STEPS):
        i = torch.randint(0, n, (BATCH,), device=dev); opt.zero_grad(); loss(m(X[i]), Y[i]).backward(); opt.step()
    m.eval()
    with torch.no_grad(): err = 100 * (m(xt).argmax(1) != yt).float().mean().item()
    return err, first / last


out = {'rows': [], 'matmul': {}}
with heavy('h2_return'):
    log(f'8 hidden layers of {W}, {STEPS} steps of {BATCH} images, 3 seeds, test error on 10,000 digits'); log('')
    log('recipe                      images    test error    first-layer gradient / last hidden layer')
    for name, new, drop in (('sigmoid, old start', 0, 0), ('ReLU, new start', 1, 0), ('ReLU, new start, dropout', 1, 1)):
        for n in (1000, 60000):
            best = None
            for lr in ((0.01, 0.1) if new == 0 else (0.01, 0.03)):   # each recipe gets its better step size of two
                r = [run(new, n, drop, lr, s) for s in range(3)]; e = [a for a, _ in r]
                if best is None or np.mean(e) < np.mean(best[0]): best = (e, float(np.mean([b for _, b in r])), lr)
            e, g, lr = best; out['rows'].append(dict(name=name, n=n, err=e, mean=float(np.mean(e)), ratio=g, lr=lr))
            log(f'{name:26s}  {n:6,d}    {np.mean(e):6.2f} %      {g:.1e}')
    log(''); log('One product of two 4,096 x 4,096 matrices (float32), best of 5')
    a = torch.randn(4096, 4096); b = a.to(dev)
    torch.set_num_threads(1); t = []
    for _ in range(5): t0 = time.perf_counter(); a @ a; t.append(time.perf_counter() - t0)
    out['matmul']['cpu'] = min(t); g = []
    for _ in range(5): t0 = time.perf_counter(); (b @ b); torch.mps.synchronize(); g.append(time.perf_counter() - t0)
    out['matmul']['gpu'] = min(g)
    log(f'CPU: {1000 * min(t):7.1f} ms     GPU: {1000 * min(g):7.1f} ms     {min(t) / min(g):.1f} times faster')
save('h2_return', out)
