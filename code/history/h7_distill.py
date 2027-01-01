"""Page 6, the experiment of Hinton, Vinyals and Dean (2015), made small: a big net teaches a small one to read digits (MNIST).
The small net (two hidden layers of 30) learns in three ways: from the labels, from the teacher's shares, and from the teacher's shares
when every picture of a 3 has been taken away, so that it never sees a 3. We do it with 1,000 pictures and with all 60,000. Three starts; the mean is printed."""
import gzip, os
import torch, torch.nn as nn, torch.nn.functional as F
from h7_common import DATA, Log, heavy, save, timer

T = 4.0


def mnist(kind):
    d = os.path.join(DATA, 'mnist')
    x = torch.frombuffer(bytearray(gzip.open(f'{d}/{kind}-images-idx3-ubyte.gz').read()), dtype=torch.uint8, offset=16).view(-1, 784).float() / 255
    return x, torch.frombuffer(bytearray(gzip.open(f'{d}/{kind}-labels-idx1-ubyte.gz').read()), dtype=torch.uint8, offset=8).long()


def net(w): return nn.Sequential(nn.Linear(784, w), nn.ReLU(), nn.Dropout(0.3 if w > 500 else 0.0), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 10))


def fit(m, x, target, steps, loss):
    opt = torch.optim.Adam(m.parameters(), lr=1e-3); m.train()
    for _ in range(steps):
        i = torch.randint(len(x), (128,)); opt.zero_grad(); loss(m(x[i]), target[i]).backward(); opt.step()
    return m.eval()


soft = lambda z, p: -(p * (z / T).log_softmax(-1)).sum(-1).mean() * T * T

if __name__ == '__main__':
    log, t = Log('h7_distill'), timer()
    with heavy('h7_distill'):
        t = timer()          # the wait for the lock does not count
        (x, y), (xt, yt) = mnist('train'), mnist('t10k')
        torch.manual_seed(0)
        big = fit(net(1200), x, y, 6000, F.cross_entropy)
        with torch.no_grad(): acc = (big(xt).argmax(-1) == yt).float().mean().item(); P = (big(x) / T).softmax(-1)
        count = lambda m: sum(p.numel() for p in m.parameters())
        log(f'teacher: {count(big):,} weights, 60,000 pictures: {acc:.1%} right on 10,000 test pictures')
        pic = next(i for i in range(len(y)) if y[i] == 2 and P[i, 3] > 0.03)
        log('what the teacher says about one picture of a 2:', ', '.join(f'{d}: {P[pic, d]:.0%}' for d in P[pic].topk(4).indices.tolist()))
        log(f'student: {count(net(30)):,} weights; mean of 3 starts'); out, three = {}, yt == 3
        log('                                            a student that never saw a 3:'); log('pictures   from labels   from the teacher   its 3s   3s, bias raised   all digits, bias raised')
        for size, steps in ((1000, 3000), (60000, 12000)):
            R = {k: [] for k in ('labels', 'teacher', 'no3', 'raw3', 'on3')}
            for s in range(3):
                torch.manual_seed(s); i = torch.randperm(len(x))[:size]; j = i[y[i] != 3]
                for name, idx, tar, l in (('labels', i, y, F.cross_entropy), ('teacher', i, P, soft), ('no3', j, P, soft)):
                    m = fit(net(30), x[idx], tar[idx], steps, l)
                    with torch.no_grad():
                        z = m(xt)
                        if name == 'no3':
                            R['raw3'].append((z.argmax(-1) == yt)[three].float().mean().item())
                            lo, hi, share = 0.0, 40.0, P[i].mean(0)[3]           # raise the bias of the 3 until it gets its usual share of the answers
                            for _ in range(40):
                                b = (lo + hi) / 2; w = m(x[i]); w[:, 3] += b
                                lo, hi = (b, hi) if (w / T).softmax(-1).mean(0)[3] < share else (lo, b)
                            z[:, 3] += b; R['on3'].append((z.argmax(-1) == yt)[three].float().mean().item())
                        R[name].append((z.argmax(-1) == yt).float().mean().item())
            M = out[str(size)] = {k: sum(v) / 3 for k, v in R.items()}
            log(f'{size:8,}   {M["labels"]:10.1%}   {M["teacher"]:16.1%}   {M["raw3"]:6.1%}   {M["on3"]:15.1%}   {M["no3"]:23.1%}')
    log(f'({t():.0f} seconds)'); save('h7_distill', dict(teacher=acc, mean=out, weights=[count(big), count(net(30))], two=P[pic].tolist()))
