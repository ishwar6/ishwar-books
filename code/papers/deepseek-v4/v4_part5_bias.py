"""Part 5: does a card of 128 tokens prefer some places? The learned position biases of the 20 HCA layers of the real V4-Flash, turned into
weights as if the text said nothing (Z = 0). First the average over 512 numbers and all layers, then what this average hides."""
import numpy as np
from common import Log, save
from v4_part4_bias import fetch

log = Log('v4_part5_bias')
W, E, names = [], [], []
for name, B in fetch().items():
    if B.shape[0] != 128: continue
    e = np.exp(B - B.max(0)); w = e / e.sum(0) * 128; E.append(w); W.append(w.mean(1)); names.append(int(name.split('.')[1]))
m = np.mean(W, 0)
log(f'V4-Flash: {len(W)} HCA layers. Weight of each place in a block of 128 (1.00 = equal share)')
for a in (0, 1, 31, 63, 95, 126, 127):
    log(f'  token {a + 1:>3}: {m[a]:.2f}')
log(f'these averages: lowest {m.min():.2f}, highest {m.max():.2f}')
L, E = np.stack(W), np.stack(E); i, j = np.unravel_index(L.argmax(), L.shape); lo, hi = np.percentile(E, [5, 95])
log(f'average of one layer only: highest {L.max():.2f}, for token {j + 1} in layer {names[i]} (counted from 0)')
log(f'single shares, one layer and one number: 9 of 10 lie between {lo:.2f} and {hi:.2f}, the smallest is {E.min():.2f}, the largest {E.max():.2f}')
save('v4_part5_bias', {'layers': len(W), 'mean': m.tolist(), 'layer_high': [names[i], int(j) + 1, float(L.max())], 'p5': float(lo), 'p95': float(hi), 'low': float(E.min()), 'high': float(E.max())})
