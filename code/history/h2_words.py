"""word2vec at home: the skip-gram model with negative samples (Mikolov et al. 2013) on 17 million words of Wikipedia.
It never sees a dictionary. It only learns which words stand near each other. Then we do arithmetic with the words."""
import collections, re, time
import numpy as np, torch
from datasets import load_dataset
from h2_common import Log, save, heavy
log = Log('h2_words'); dev = 'mps'; DIM, WIN, NEG, B, EPOCHS = 128, 5, 8, 16384, 3; torch.manual_seed(0); rng = np.random.default_rng(0)
txt, n = [], 0
for t in load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='train')['text']:
    w = re.findall(r'[a-z]+', t.lower()); txt += w; n += len(w)
    if n >= 17_000_000: break
cnt = collections.Counter(txt); vocab = [w for w, c in cnt.most_common(20000)]; ix = {w: i for i, w in enumerate(vocab)}
ids = np.array([ix[w] for w in txt if w in ix]); f = np.bincount(ids) / len(ids)
kind = np.minimum(1, np.sqrt(1e-4 / f)); neg = torch.tensor(f ** 0.75 / (f ** 0.75).sum(), dtype=torch.float32)
V = len(vocab)
with heavy('h2_words'):
    t0 = time.time(); A = (torch.randn(V, DIM, device=dev) * 0.05).requires_grad_(); C = torch.zeros(V, DIM, device=dev, requires_grad=True); opt = torch.optim.Adam([A, C], lr=2e-3); pairs = 0
    table = torch.multinomial(neg, 4_000_000, replacement=True).to(dev)
    for ep in range(EPOCHS):
        s = ids[rng.random(len(ids)) < kind[ids]]; c, o = [], []          # very frequent words are often skipped
        for k in range(1, WIN + 1):
            keep = rng.random(len(s) - k) < (WIN + 1 - k) / WIN; a, b = s[:-k][keep], s[k:][keep]; c += [a, b]; o += [b, a]
        c, o = np.concatenate(c), np.concatenate(o); p = rng.permutation(len(c)); c, o = torch.tensor(c[p]).to(dev), torch.tensor(o[p]).to(dev); pairs += len(p)
        for i in range(0, len(p) - B, B):
            x = A[c[i:i + B]]; y = C[o[i:i + B]]; z = C[table[torch.randint(0, len(table), (B // 8, NEG * 8), device=dev)]].view(B // 8, NEG * 8, DIM)
            good = torch.nn.functional.logsigmoid((x * y).sum(1)).mean(); bad = torch.nn.functional.logsigmoid(-torch.bmm(z, x.view(B // 8, 8, DIM).transpose(1, 2))).mean() * NEG
            l = -(good + bad); opt.zero_grad(); l.backward(); opt.step()
        print(ep, l.item(), time.time() - t0, flush=True)
    E = torch.nn.functional.normalize(A.detach(), dim=1).cpu(); sec = time.time() - t0
near = lambda v, skip=(), k=5: [(vocab[i], round(float(s), 2)) for s, i in zip(*torch.topk(E @ torch.nn.functional.normalize(v, dim=0), k + len(skip))) if vocab[i] not in skip][:k]
e = lambda w: E[ix[w]]; out = {'tokens': len(ids), 'vocab': V, 'seconds': round(sec), 'near': {}, 'sums': {}}
log(f'{len(ids):,} words of Wikipedia, {V:,} different words, {DIM} numbers for each, {pairs / 1e6:.0f} million pairs'); log(''); log('closest words')
for w in ('france', 'violin', 'bank'): out['near'][w] = near(e(w), (w,)); log(f'  {w:8s}', '  '.join(f'{a} {s}' for a, s in out['near'][w]))
log(''); log('arithmetic: the closest words to the result')
for a, b, c in (('king', 'man', 'woman'), ('paris', 'france', 'italy'), ('walking', 'walked', 'played')):
    v = e(a) - e(b) + e(c); raw, cut = near(v, (), 4), near(v, (a, b, c), 4); out['sums'][f'{a}-{b}+{c}'] = dict(all=raw, without=cut)
    log(f'  {a} - {b} + {c}'); log('     all words allowed:       ', '  '.join(f'{x} {s}' for x, s in raw)); log('     question words removed:  ', '  '.join(f'{x} {s}' for x, s in cut))
save('h2_words', out)
