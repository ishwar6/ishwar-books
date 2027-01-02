"""Page 7. Adam: two running averages and the repair of their start. Then a small language model."""
import glob, math, os, sys, time
import numpy as np, torch
from common import HERE, Log, save, f, grad, run, steps_to, START
from o1_common import mnist, train
from o2_common import adam, same_as_torch
log = Log('o2_adam'); R = {}
log('== 1. A steady slope. Step size / rate, with and without the correction')
b = [[t, (1 - .9 ** t) / math.sqrt(1 - .999 ** t)] for t in range(1, 5001)]; top = max(b, key=lambda r: r[1])
log('without: ' + '  '.join(f'step {t}: {b[t - 1][1]:.2f}' for t in (1, 2, 3, 10, 100, 1000)) + f'\n         largest: {top[1]:.2f} at step {top[0]}'); log('with:    1.00 at every step')
log('\n== 2. Three steps in the valley, rate 0.5'); q, m, v, hand = np.array(START), np.zeros(2), np.zeros(2), []
for t in (1, 2, 3):
    g = grad(q); m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; mh, vh = m / (1 - .9 ** t), v / (1 - .999 ** t); d = .5 * mh / (np.sqrt(vh) + 1e-8); q = q - d; hand.append([x.tolist() for x in (g, m, v, mh, vh, d, q)])
    log(f'step {t}: g ({g[0]:.3f}, {g[1]:.3f})  m ({m[0]:.4f}, {m[1]:.4f})  v ({v[0]:.5f}, {v[1]:.5f})'); log(f'        m^ ({mh[0]:.3f}, {mh[1]:.3f})  v^ ({vh[0]:.2f}, {vh[1]:.2f})  step ({d[0]:.3f}, {d[1]:.3f})  w ({q[0]:.3f}, {q[1]:.3f})')
log(f'largest difference to torch.optim.Adam in 50 random steps: {same_as_torch(adam(.01), lambda p: torch.optim.Adam(p, lr=.01)):.0e}')
P = run(adam(.5), 400); R['valley'] = dict(path=P[:81], steps=steps_to(P)); log(f'valley, rate 0.5: loss below 0.01 after {steps_to(P)} steps')
log('\n== 3. How sure is the slope? step / rate after 2,000 steps with mean slope 1 and noise of size s'); rng = np.random.default_rng(0); snr = []
for s in (0, 1, 3, 10):
    g = 1 + s * rng.normal(size=(2000, 4000)); m = v = 0
    for t in range(2000): m = .9 * m + .1 * g[t]; v = .999 * v + .001 * g[t] ** 2
    r = m / np.sqrt(v / (1 - .999 ** 2000)); snr.append([s, float(r.mean()), 1 / math.sqrt(1 + s * s)]); log(f'noise {s:>2}: measured mean {snr[-1][1]:.3f}   1 / sqrt(1 + s^2) = {snr[-1][2]:.3f}')
log('\n== 4. Multiply the loss by 1,000 (digits, one pass)'); data = mnist(); sc = {}
class Scaled(torch.optim.Adam):
    def step(self): [p.grad.mul_(1000) for g in self.param_groups for p in g['params']]; super().step()
class ScaledSGD(torch.optim.SGD):
    def step(self): [p.grad.mul_(1000) for g in self.param_groups for p in g['params']]; super().step()
for n, mk in (('Adam, rate 0.001', lambda p: torch.optim.Adam(p, .001)), ('Adam, slopes x 1,000', lambda p: Scaled(p, .001)), ('plain, rate 0.1', lambda p: torch.optim.SGD(p, .1)), ('plain, slopes x 1,000', lambda p: ScaledSGD(p, .1))):
    r = train(mk, data); sc[n] = r['err']; log(f'{n:<22} {r["err"]:.1f}% wrong')
log('\n== 5. A small language model (0.6M weights) guesses the next letter. Loss on new text, 3 seeds')
import pyarrow.parquet as pq
sys.path.insert(0, os.path.join(HERE, '..', 'optimizer-lab')); from model import GPT, GPTConfig
T = lambda n: torch.tensor(np.frombuffer('\n'.join(pq.read_table(glob.glob(os.path.expanduser(f'~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/{n}-00000-of-00001.parquet'))[0])['text'].to_pylist()).encode(), np.uint8).astype('int64'))
tr, va = T('train'), T('validation'); dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; N, C = 1000, 128; lm = {}
def lang(mk, seed):
    torch.manual_seed(seed); net = GPT(GPTConfig(vocab_size=256, block_size=C, n_layer=3, n_head=4, n_embd=128)).to(dev); o = mk(net.parameters()); G = torch.Generator().manual_seed(seed); cur = []
    cut = lambda d, i: torch.stack([d[k:k + C + 1] for k in i]).to(dev); ev = cut(va, torch.arange(0, 256 * 1000, 1000))
    def look():
        with torch.no_grad(): return float(net(ev[:, :-1], ev[:, 1:])[1])
    for t in range(N):
        if t % 100 == 0: cur.append([t, look()])
        for g in o.param_groups: g['lr'] = g['top'] * min(1, (t + 1) / 50)
        x = cut(tr, torch.randint(0, len(tr) - C - 1, (32,), generator=G)); L = net(x[:, :-1], x[:, 1:])[1]; o.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step()
    cur.append([N, look()]); return cur, net.num_params()
def tag(o):
    for g in o.param_groups: g['top'] = g['lr']
    return o
for name, mk, lrs in (('plain', lambda lr: lambda p: tag(torch.optim.SGD(p, lr)), (.1, .3, 1., 3.)), ('momentum 0.9', lambda lr: lambda p: tag(torch.optim.SGD(p, lr, momentum=.9)), (.03, .1, .3, 1.)), ('RMSProp', lambda lr: lambda p: tag(torch.optim.RMSprop(p, lr)), (.0003, .001, .003, .01)), ('Adam', lambda lr: lambda p: tag(torch.optim.Adam(p, lr)), (.001, .003, .01, .03))):
    rows = []
    for lr in lrs: c, n = lang(mk(lr), 0); rows.append([lr, c[-1][1] if np.isfinite(c[-1][1]) else 99., c])
    k = min(rows, key=lambda r: r[1]); more = [lang(mk(k[0]), s)[0][-1][1] for s in (1, 2)]; a = [k[1]] + more; lm[name] = dict(rows=rows, best=k[0], seeds=a, n=n)
    log(f'{name:<13} best rate {k[0]:<6} seeds: ' + ', '.join(f'{x:.3f}' for x in a) + f'  mean {np.mean(a):.3f}  (rates: ' + ', '.join(f'{r[1]:.2f}' for r in rows) + ')')
save('o2_adam', R | dict(bias=b[:200] + b[200::100], top=top, hand=hand, snr=snr, scale=sc, lm=lm))
