"""Shared by the o1_*.py and o2_*.py scripts: the digits (MNIST) and one small network, trained with any optimizer on the CPU."""
import gzip, os, time, urllib.request
import numpy as np
import torch
from common import HERE

DATA = __import__('os').path.join(__import__('tempfile').gettempdir(), 'optimizer_dl/mnist')
torch.set_num_threads(4)


def mnist():
    """Training images, training labels, test images, test labels, as tensors. Pixels: 0 to 1, minus the mean 0.13."""
    os.makedirs(DATA, exist_ok=True)
    def read(n, skip):
        p = os.path.join(DATA, n)
        if not os.path.exists(p):
            r = urllib.request.Request('https://ossci-datasets.s3.amazonaws.com/mnist/' + n, headers={'User-Agent': 'optimizer-article/1.0'})
            open(p, 'wb').write(urllib.request.urlopen(r, timeout=120).read())
        return np.frombuffer(gzip.open(p).read(), np.uint8, offset=skip)
    x = lambda n: torch.tensor(read(n, 16).reshape(-1, 784).astype('float32') / 255 - 0.1307)
    y = lambda n: torch.tensor(read(n, 8).astype('int64'))
    return x('train-images-idx3-ubyte.gz'), y('train-labels-idx1-ubyte.gz'), x('t10k-images-idx3-ubyte.gz'), y('t10k-labels-idx1-ubyte.gz')


def net(seed, hidden=64):
    """784 pixels -> 64 -> 64 -> 10 digits: 55,050 weights."""
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(784, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 10))


CE = torch.nn.functional.cross_entropy


def train(make_opt, data, seed=0, batch=64, steps=938, every=None, hidden=64):
    """Trains a fresh net. Returns dict(loss = training loss on the first 10,000 training images at the end, err = test error in percent, curve)."""
    xa, ya, xt, yt = data
    m = net(seed, hidden); opt = make_opt(m.parameters()); g = torch.Generator().manual_seed(1000 + seed)
    order, k, curve, t0 = torch.randperm(len(xa), generator=g), 0, [], time.time()
    def look():
        with torch.no_grad(): return float(CE(m(xa[:10000]), ya[:10000]))
    for t in range(steps):
        if every and t % every == 0: curve.append([t, look()])
        if k + batch > len(xa): order, k = torch.randperm(len(xa), generator=g), 0
        i = order[k:k + batch]; k += batch
        loss = CE(m(xa[i]), ya[i])
        if not torch.isfinite(loss): return dict(loss=float('inf'), err=90.2, curve=curve, secs=time.time() - t0)
        opt.zero_grad(); loss.backward(); opt.step()
    secs = time.time() - t0
    L = look(); curve.append([steps, L])
    with torch.no_grad(): err = float((m(xt).argmax(1) != yt).float().mean()) * 100
    return dict(loss=L if np.isfinite(L) else float('inf'), err=err, curve=curve, secs=secs)


def sweep(make, lrs, data, seeds=(0, 1, 2), **kw):
    """make(params, lr) -> optimizer. Mean over the seeds for every learning rate: [(lr, loss, err)]."""
    out = []
    for lr in lrs:
        r = [train(lambda p: make(p, lr), data, s, **kw) for s in seeds]
        out.append([lr, float(np.mean([q['loss'] for q in r])), float(np.mean([q['err'] for q in r]))])
    return out


def best(rows):
    return min(rows, key=lambda r: r[1])
