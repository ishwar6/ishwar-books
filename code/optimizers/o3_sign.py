"""Lion and signSGD: only the direction of each weight counts.
1. the valley by hand   2. votes of several workers   3. a letter model at three batch sizes."""
from o3_common import *
log, R = Log('o3_sign'), {}

log('== the valley with Lion, lr 0.5, beta1 0.9, beta2 0.99')
def step(w, g, t, s, lr=0.5):
    m = s.get('m', np.zeros(2)); mix = 0.9 * m + 0.1 * g; s['m'] = 0.99 * m + 0.01 * g; s.setdefault('log', []).append((g.copy(), mix.copy(), s['m'].copy()))
    return w - lr * np.sign(mix)
keep = {}; P = run(lambda w, g, t, s: step(w, g, t, keep), 40); R['valley'] = P.tolist(); R['valley_log'] = [[a.tolist() for a in q] for q in keep['log'][:3]]
for t in range(3):
    g, mix, m = keep['log'][t]; log(f'step {t + 1}: gradient ({g[0]:.2f}, {g[1]:.2f})  mix ({mix[0]:.4f}, {mix[1]:.4f})  sign ({np.sign(mix[0]):+.0f}, {np.sign(mix[1]):+.0f})  new place ({P[t + 1][0]:.1f}, {P[t + 1][1]:.1f})  loss {f(P[t + 1]):.3f}')
log(f'after 20 steps: x = {P[20][0]:.1f}, y = {P[20][1]:.1f}, loss {f(P[20]):.2f}.   The step never gets shorter: last ten losses {min(f(p) for p in P[31:]):.2f} to {max(f(p) for p in P[31:]):.2f}')

log('\n== one noisy weight: true slope 1, noise 3 times as large. How often is the sign right?')
rng = np.random.default_rng(0); R['votes'] = []
for M in (1, 3, 9, 27, 81):
    g = 1 + 3 * rng.standard_normal((200000, M)); v = np.sign(np.sign(g).sum(1)) > 0; a = g.mean(1) > 0
    R['votes'].append((M, v.mean(), a.mean())); log(f'workers {M:>2}:  majority of signs {v.mean():.1%}   sign of the full average {a.mean():.1%}   bits for each weight {M:>2} or {32 * M:,}')

log('\n== letter model, the same 25,600 pieces of text in each row, 5 learning rates on 2 seeds, then 3 new seeds')
LR, LI = [5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2], [5e-5, 1e-4, 2e-4, 4e-4, 8e-4, 1.6e-3]
for B, steps in ((16, 1600), (64, 400), (256, 100)):
    for n, rule, lrs, k in (('AdamW', adam, LR, dict(wd=0.1)), ('Lion', lion, LI, dict(wd=1.0))):
        use = lrs[1:]
        if B == 64 and n == 'AdamW': R['AdamW 64'] = tune('AdamW', rule, [1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2], log, steps=steps, batch=B, **k); continue      # the same runs as in o3_memory.py
        R[f'{n} {B}'] = tune(f'{n} batch {B}', rule, use, log, steps=steps, batch=B, warm=steps // 16, **k)
for n, rule, lrs in (('signSGD batch 64', lambda *a, **k: signum(*a, beta=0.0, **k), LI[1:]), ('sign of momentum', signum, LI[1:])):
    R[n] = tune(n, rule, lrs, log, wd=1.0)
save('o3_sign', R)
