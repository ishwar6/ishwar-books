"""What one perceptron cannot learn: XOR. Then a count of every table of n inputs that one neuron can compute (n = 1 to 4)."""
import itertools
import numpy as np
from scipy.optimize import linprog
from h1_common import Log, save
log = Log('h1_xor')


def train(T, limit):
    X = [(0, 0), (0, 1), (1, 0), (1, 1)]; w, b, best, hist = [0, 0], 0, 4, []
    for r in range(1, limit + 1):
        wrong = 0
        for x, t in zip(X, T):
            e = t - (w[0] * x[0] + w[1] * x[1] + b > 0); wrong += e != 0
            w = [w[0] + e * x[0], w[1] + e * x[1]]; b += e
        hist.append((r, int(wrong), int(w[0]), int(w[1]), int(b)))
        if not wrong: break
    return hist


log('== The same rule on two tables, all weights start at 0')
res = {}
for name, T, lim in (('OR', (0, 1, 1, 1), 1000), ('XOR', (0, 1, 1, 0), 1000)):
    h = train(T, lim); res[name] = h[:12]; res[name + '_rounds'] = len(h)
    log(f'{name}:')
    for r, wrong, w1, w2, b in h[:6]: log(f'  round {r}: {wrong} mistakes   w1 = {w1:>2}  w2 = {w2:>2}  b = {b:>2}')
    log(f'  stopped after round {len(h)} with {h[-1][1]} mistakes')
res['XOR_fewest'] = min(x[1] for x in train((0, 1, 1, 0), 1000))

log('\n== How many yes/no tables can one neuron compute?')
count = []
for n in range(1, 5):
    P = np.array(list(itertools.product((0, 1), repeat=n))); A = np.hstack([P, np.ones((len(P), 1))]); ok = 0
    for bits in range(2 ** len(P)):
        s = np.array([1 if bits >> i & 1 else -1 for i in range(len(P))])
        ok += linprog(np.zeros(n + 1), A_ub=-s[:, None] * A, b_ub=-np.ones(len(P)), bounds=(None, None), method='highs').status == 0
    count.append([n, ok, 2 ** 2 ** n]); log(f'{n} inputs: {ok:>5,} of {2**2**n:>6,} tables = {ok / 2**2**n:.1%}')
res['count'] = count
save('h1_xor', res)
