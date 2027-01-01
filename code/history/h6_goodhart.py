"""Two small checks for the page on Goodhart's law and DPO.
1. A learned reward pushed too far. 40,000 pretend answers have a quality and a length. True worth: quality, plus length up to a point.
   A reward model that is too simple (a straight line) learns from 2,000 comparisons of ordinary answers. We then tilt the model
   toward high learned reward: p(y) = p_ref(y) exp(r(y) / beta) / Z, the exact best policy of the RLHF objective.
2. DPO by gradient descent on six answers, against the same formula.
Run: ~/.venvs/attn/bin/python h6_goodhart.py"""
import numpy as np
from h6_common import Log, save, timer

if __name__ == '__main__':
    log, t, rng = Log('h6_goodhart'), timer(), np.random.default_rng(0)
    sig = lambda z: 1 / (1 + np.exp(-z))
    M = 40000
    q, L = rng.normal(size=M), rng.normal(size=M)                 # quality and length, in standard units; 0 = an ordinary answer
    gold = 0.5 * q + 1.0 * L - 0.5 * L ** 2                       # longer helps at first, then it hurts (the peak is at length +1)
    i, j = rng.integers(M, size=(2, 2000))
    win = rng.random(2000) < sig(gold[i] - gold[j])
    X = np.stack([q, L], 1); D = np.where(win[:, None], X[i] - X[j], X[j] - X[i])
    w = np.zeros(2)
    for _ in range(4000):
        w += 0.5 * D.T @ (1 - sig(D @ w)) / len(D)
    proxy = X @ w
    log('1. A straight-line reward model, trained on 2,000 comparisons of ordinary answers')
    log(f'   learned reward = {w[0]:+.2f} x quality {w[1]:+.2f} x length      true worth = 0.5 q + 1.0 L - 0.5 L^2')
    i, j = rng.integers(M, size=(2, 20000))
    log(f'   it picks the better answer of a fresh ordinary pair {np.mean((proxy[i] > proxy[j]) == (gold[i] > gold[j])) * 100:.0f}% of the time')
    log('   beta    KL (nats)   learned reward   true worth   mean length')
    rows = []
    for beta in (1e9, 8, 4, 2, 1.5, 1, 0.75, 0.5, 0.4, 0.3, 0.25):
        lw = proxy / beta; lw -= lw.max(); p = np.exp(lw); p /= p.sum()
        kl = float((p * np.log(np.maximum(p * M, 1e-300))).sum())
        rows.append(dict(beta=beta, kl=kl, proxy=float(p @ proxy), gold=float(p @ gold), length=float(p @ L)))
        r = rows[-1]
        log(f'   {"none" if beta > 1e6 else beta:>4}   {max(kl, 0):8.2f}   {r["proxy"]:+12.2f}   {r["gold"]:+11.2f}   {r["length"]:+9.2f}')
    top = max(rows, key=lambda r: r['gold'])
    log(f'   the true worth peaks at KL = {top["kl"]:.2f}; the learned reward never stops rising')
    log('2. DPO on six answers, compared with the formula for the best policy')
    r6, ref, beta = np.array([1.0, 0.6, 0.2, 0.0, -0.4, -1.0]), np.array([.05, .10, .15, .20, .20, .30]), 0.5
    star = ref * np.exp(r6 / beta); star /= star.sum()
    th = np.log(ref).copy(); P = sig(r6[:, None] - r6[None, :])    # P[a, b] = share of people who prefer a to b
    for _ in range(60000):
        h = beta * (th - np.log(ref)); m = h[:, None] - h[None, :]
        g = (P * sig(-m)).sum(1) - (P * sig(-m)).sum(0)            # push up the winner, push down the loser
        th += 0.05 * beta * g
    pi = np.exp(th - th.max()); pi /= pi.sum()
    log('   reference      ' + ' '.join(f'{v:.3f}' for v in ref))
    log('   formula        ' + ' '.join(f'{v:.3f}' for v in star))
    log('   trained by DPO ' + ' '.join(f'{v:.3f}' for v in pi))
    log(f'   largest difference {np.abs(pi - star).max():.1e}')
    save('h6_goodhart', dict(w=w.tolist(), rows=rows, ref=ref.tolist(), star=star.tolist(), dpo=pi.tolist(), r6=r6.tolist(), beta=beta))
    log(f'time {t():.0f} s, numpy on a CPU')
