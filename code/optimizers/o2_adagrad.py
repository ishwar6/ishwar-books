"""Page 5. AdaGrad: a step size for each weight. Two words, the valley, real film reviews, and the fading step."""
import glob, math, os, re
from collections import Counter
import numpy as np, torch
from common import Log, save, f, grad, run, sgd, steps_to, START
from o1_common import mnist, train
from o2_common import adagrad, same_as_torch
log = Log('o2_adagrad'); R = {}
log('== 1. Two weights with the same job. One word is in every example, one in every tenth.')
def words(rule, n=100):
    w, s, p = np.zeros(2), {}, []
    for t in range(1, n + 1):
        on = np.array([1., float(t % 10 == 0)]); w = rule(w, 2 * (w - 1) * on, t, s); p.append(w.tolist())     # each weight should become 1
    return p
for name, r in (('plain, rate 0.05', sgd(.05)), ('AdaGrad, rate 0.5', adagrad(.5))):
    p = words(r); R[name] = p; log(f'{name:<18} after 10, 50, 100 examples: common ' + ', '.join(f'{p[i - 1][0]:.2f}' for i in (10, 50, 100)) + '   rare ' + ', '.join(f'{p[i - 1][1]:.2f}' for i in (10, 50, 100)))
log('\n== 2. Three steps in the valley, rate 1')
q, G, hand = np.array(START), np.zeros(2), []
for t in (1, 2, 3):
    g = grad(q); G = G + g * g; d = g / np.sqrt(G); q = q - d; hand.append([g.tolist(), G.tolist(), d.tolist(), q.tolist()])
    log(f'step {t}: g ({g[0]:.3f}, {g[1]:.3f})  G ({G[0]:.1f}, {G[1]:.1f})  step ({d[0]:.3f}, {d[1]:.3f})  w ({q[0]:.3f}, {q[1]:.3f})')
log(f'same rule as torch.optim.Adagrad: largest difference {same_as_torch(adagrad(.01), lambda p: torch.optim.Adagrad(p, lr=.01)):.0e}')
P = run(adagrad(1), 400); A = run(adagrad(5), 400); R |= dict(hand=hand, path1=P[:61], path5=A[:61], steps=[steps_to(P), steps_to(A)]); log(f'steps to loss 0.01: rate 1 {steps_to(P)}, rate 5 {steps_to(A)} (plain at its best: 44)')
log('\n== 3. Good or bad film? 25,000 real reviews (IMDB), one weight for each of 20,000 words, one pass')
import pyarrow.parquet as pq
D = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--stanfordnlp--imdb/snapshots/*/plain_text/'))[0]
def read(n): t = pq.read_table(D + n + '-00000-of-00001.parquet').to_pydict(); return [set(re.findall(r"[a-z']+", x.lower().replace('<br />', ' '))) for x in t['text']], torch.tensor(t['label'], dtype=torch.float32)
(xa, ya), (xt, yt) = read('train'), read('test')
count = Counter(w for r in xa for w in r); vocab = {w: i for i, (w, _) in enumerate(count.most_common(20000))}; freq = np.array([c for _, c in count.most_common(20000)])
def pack(rs): ids = [[vocab[w] for w in r if w in vocab] for r in rs]; return [torch.tensor(sorted(i)) for i in ids]
xa, xt = pack(xa), pack(xt); TI, TO = torch.cat(xt), torch.tensor([0] + [len(i) for i in xt[:-1]]).cumsum(0)
log(f'words that are in less than 1 review of 100: {(freq < 250).mean():.0%} of the 20,000')
BCE = torch.nn.functional.binary_cross_entropy_with_logits
def learn(make, seed):
    w = torch.zeros(20001, requires_grad=True); o = make([w]); G = torch.Generator().manual_seed(seed); order = torch.randperm(25000, generator=G); tot = 0
    for k in range(0, 25000, 32):
        b = [xa[i] for i in order[k:k + 32]]; ids, off = torch.cat(b), torch.tensor([0] + [len(i) for i in b[:-1]]).cumsum(0)
        z = torch.zeros(len(b)).index_add(0, torch.repeat_interleave(torch.arange(len(b)), torch.tensor([len(i) for i in b])), w[ids]) + w[20000]
        L = BCE(z, ya[order[k:k + 32]]); o.zero_grad(); L.backward(); o.step()
    with torch.no_grad(): z = torch.zeros(25000).index_add(0, torch.repeat_interleave(torch.arange(25000), torch.tensor([len(i) for i in xt])), w[TI]) + w[20000]
    return float(((z > 0).float() != yt).float().mean()) * 100, float(BCE(z, yt)), w.detach().numpy()
film = {}
for name, mk, lrs in (('plain', lambda lr: lambda p: torch.optim.SGD(p, lr), (.01, .03, .1, .3, 1.)), ('momentum 0.9', lambda lr: lambda p: torch.optim.SGD(p, lr, momentum=.9), (.001, .003, .01, .03, .1)), ('AdaGrad', lambda lr: lambda p: torch.optim.Adagrad(p, lr), (.003, .01, .03, .1, .3))):
    rows = [[lr] + [float(np.mean(v)) for v in zip(*[learn(mk(lr), s)[:2] for s in range(3)])] for lr in lrs]; film[name] = rows; k = min(rows, key=lambda r: r[2])
    log(f'{name:<13} best rate {k[0]:<5} loss {k[2]:.3f}, wrong {k[1]:.1f}%  all rates: ' + '  '.join(f'{r[1]:.1f}%' for r in rows))
    w = learn(mk(k[0]), 0)[2][:20000]; rare = freq < 250; film[name + ' size'] = [float(np.abs(w[~rare]).mean()), float(np.abs(w[rare]).mean())]
    log(f'{"":<13} mean size of a weight: common words {film[name + " size"][0]:.3f}, rare words {film[name + " size"][1]:.3f}')
inv = {i: w for w, i in vocab.items()}; idx = [vocab[w] for w in ('bad', 'waste', 'wonderful', 'unwatchable')]; log('reviews with "bad", "waste", "wonderful", "unwatchable": ' + ', '.join(str(freq[i]) for i in idx))
log('\n== 4. The step fades: slope 1 at every step, rate 1'); log('step 1, 4, 100, 10,000: ' + ', '.join(f'{1 / math.sqrt(t):.2f}' for t in (1, 4, 100, 10000)))
save('o2_adagrad', R | dict(film=film, rareshare=float((freq < 250).mean()), freq=[int(freq[i]) for i in idx]))
