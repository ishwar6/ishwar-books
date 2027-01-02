"""Page 10: the scalar theory of Tian et al. (2021), and the slow copy alone in the toy world.

One mode: encoder w (s = w^2), predictor p, target tau * w. Inputs: E x1^2 = 1 + sigma^2, E x1 x2 = 1. Weight decay eta.
run: ~/.venvs/attn/bin/python code/jepa/g2_teacher.py      (CPU, about 2 minutes)"""
import math, statistics as st
from common import Log, save, timer
S2 = .25

def flow(p, s, tau, eta, sg=True, pred=True, s2=S2):
    """The speed of p and of s."""
    a = 1 + s2
    if sg: dp, dlog = s * (tau - a * p), p * (tau - a * p)
    else:  dp, dlog = s * (1 - a * p), -(a * p * p - 2 * p + a)
    return (dp - eta * p if pred else 0.), 2 * s * (dlog - eta)

def solve(p, s=None, tau=1., eta=0., sg=True, pred=True, beta=None, time=400., dt=.01, keep=None):
    """Small steps (Heun). beta: the target is a slow copy, and tau moves by Eq 13. keep: times to save."""
    if not pred: p = 1.
    s = p * p if s is None else s; out, n = [], round(time / dt)
    def d(p, s, tau):
        dp, ds = flow(p, s, tau, eta, sg, pred)
        return dp, ds, (beta * (1 - tau) - tau * ds / (2 * s) if beta is not None and s > 1e-300 else 0.)
    for k in range(n + 1):
        if keep and any(abs(k * dt - q) < dt / 2 for q in keep): out.append((round(k * dt, 3), p, s, tau))
        a = d(p, s, tau); b = d(p + dt * a[0], s + dt * a[1], tau + dt * a[2])
        p, s, tau = (v + dt / 2 * (x + y) for v, x, y in zip((p, s, tau), a, b))
    return (p, s, tau, out) if keep else (p, s, tau)

def fixed(eta, tau=1., s2=S2):
    r = tau * tau - 4 * eta * (1 + s2)
    return None if r < 0 else tuple((tau + k * math.sqrt(r)) / (2 * (1 + s2)) for k in (-1, 1))

if __name__ == '__main__':
    log, out, t = Log('g2_teacher'), {}, timer()
    log('sigma^2 = 0.25, tau = 1, start on the curve s = p^2')
    log(f'{"decay":>6s} {"p-":>7s} {"p+":>7s}   from p=0.5   from p=0.03')
    out['decay'] = []
    for eta in (0, .05, .1, .19, .21):
        f, e = fixed(eta), [solve(q, eta=eta, time=4000 if eta == 0 else 400)[0] for q in (.5, .03)]
        out['decay'].append(dict(eta=eta, fixed=f, end=e))
        log(f'{eta:6.2f} ' + (f'{f[0]:7.4f} {f[1]:7.4f}' if f else '   none    none') + f'   {e[0]:10.3f}   {e[1]:11.3f}')
    log('\nWhat is switched off, start p = 0.5 (or p = 1 without a predictor), no weight decay: s at times 0, 2, 5, 10, 20')
    T = [0, 2, 5, 10, 20]; out['off'] = {}
    for name, kw in (('both parts', {}), ('no predictor', dict(pred=False, s=.25)), ('no stop-gradient', dict(sg=False)),
                     ('slow copy, no predictor', dict(pred=False, s=.25, beta=.05)), ('slow copy and predictor', dict(beta=.05))):
        r = solve(.5, keep=T, time=20., **kw)[3]; out['off'][name] = [x[2] for x in r]
        log(f'{name:24s} ' + ' '.join(f'{x[2]:.6f}' for x in r))
    log('\nHalf-life of a moving average: ln(1/2) / ln(m)')
    out['half'] = {str(m): math.log(.5) / math.log(m) for m in (.9, .99, .996, .999, .9999)}
    log('  '.join(f'{m}: {h:.1f} steps' for m, h in out['half'].items()))
    from g2_toy import train
    marks = [0, 500, 1000, 2000, 5000, 10000]; out['slow'] = {}
    log(f'\nToy world, no predictor, 3 seeds. Spread (std) of the embedding at steps {marks}, and R^2 at the end')
    for m in (0., .9, .99, .999):
        runs = [train('ema_only', s, marks=marks, steps=marks[-1], ema=m)[0] for s in range(3)]
        out['slow'][str(m)] = runs
        log(f'EMA {m:<6} ' + ' '.join(f'{st.mean(r[k]["std"] for r in runs):.5f}' for k in range(len(marks))) + '   R^2 ' + ' '.join(f'{r[-1]["r2"]:.2f}' for r in runs))
    save('g2_teacher', out); log(f'{t():.0f} s')
