"""Part 6: three ways to keep the window on disk. First a check of the rule behind the third way: in a small random network with window
attention and no cards, how far back must we start again to get the last window right? Then 100,000 visitors come back to a saved text of V4-Pro."""
import numpy as np
from common import Log, save

log, rng = Log('v4_part6_disk'), np.random.default_rng(0)


def run(x, W, win):
    """Window attention with a shortcut. Returns the stored entries of every layer."""
    h, kept = x.copy(), []
    for Wk, Wq in W:
        k, q = h @ Wk, h @ Wq; kept.append(k); out = np.empty_like(h)
        for t in range(len(h)):
            a = max(0, t - win + 1); z = k[a:t + 1] @ q[t]; z = np.exp(z - z.max()); out[t] = z @ k[a:t + 1] / z.sum()
        h = np.tanh(h + out)
    return kept


res = {'need': {}}
for L, win in ((2, 8), (4, 8), (6, 8), (4, 16)):
    W = [(rng.normal(size=(16, 16)) / 9, rng.normal(size=(16, 16)) / 9) for _ in range(L)]; x = rng.normal(size=(L * win + 40, 16)); full = run(x, W, win)
    for n in range(win, L * win + 1):
        part = run(x[-n:], W, win)
        if all(np.allclose(p[-win:], f[-win:], rtol=0, atol=1e-13) for p, f in zip(part, full)): break
    res['need'][f'{L},{win}'] = n; log(f'{L} layers, window {win:>2}: start {n} tokens back. The rule of the paper: {L} x {win} = {L * win}')
LAYERS, WIN, CARD, HEADING, CSA, HCA, MEAN = 61, 128, 584, 68, 30, 31, 100_000
hits = rng.integers(1, 2 * MEAN, 100_000); block = LAYERS * WIN * CARD
log(f'a saved text of {2 * MEAN:,} tokens, visitors share a random first part of it')
log(f'{"window entries kept":28}{"more on disk":>14}{"read again, on average":>26}')
rows = {'full': (2 * MEAN * LAYERS * CARD, 0.0), **{f'every {p:,}': (2 * MEAN // p * block, float((hits % p).mean())) for p in (2048, 8192, 32768)}, 'nothing': (0, float(np.minimum(hits, WIN * LAYERS).mean()))}
for k, (b, c) in rows.items():
    log(f'{k:28}{b / 1e9:>11.2f} GB{c:>19,.0f} tokens')
edge = np.zeros(2 * MEAN + 1, int); np.add.at(edge, np.maximum(hits - WIN, 0), 1); np.add.at(edge, hits, -1); touched = int((edge.cumsum()[:-1] > 0).sum())
cards = CSA * (CARD + HEADING) * (2 * MEAN // 4) + HCA * CARD * (2 * MEAN // 128)
log(f'every way also keeps the cards and headings: {cards / 1e9:.2f} GB')
log(f'one visitor reads {WIN} places of a full store at most, {WIN / (2 * MEAN):.3%}. All visitors together touch {touched:,} of {2 * MEAN:,}')
res.update(rows=rows, touched=touched, cards=cards); save('v4_part6_disk', res)
