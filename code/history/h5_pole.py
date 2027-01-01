"""The pole on the cart, as in Barto, Sutton and Anderson (1983): 162 boxes of states, a push of 10 newtons left or right every 0.02 s.
The only signal is -1 when the pole falls past 12 degrees or the cart leaves the track of 2.4 m on each side.
The actor alone, against the actor with a critic. Constants of the paper; 20 runs each; a run ends after 100 falls or 500,000 steps."""
import numpy as np
from h4_common import Log, save
RUNS, FALLS, STEPS = 20, 100, 500_000
deg = np.pi / 180


def box(s):
    x, xd, th, thd = s
    return (np.digitize(x, [-.8, .8]) + 3 * np.digitize(xd, [-.5, .5]) + 9 * np.digitize(th, [-6 * deg, -1 * deg, 0, 1 * deg, 6 * deg]) + 54 * np.digitize(thd, [-50 * deg, 50 * deg]))


def physics(s, F):
    x, xd, th, thd = s; g, M, m, l, mc, mp, t = 9.8, 1.0, 0.1, 0.5, 5e-4, 2e-6, 0.02
    sn, cs = np.sin(th), np.cos(th); tot = M + m
    a = (g * sn + cs * (-F - m * l * thd ** 2 * sn + mc * np.sign(xd)) / tot - mp * thd / (m * l)) / (l * (4 / 3 - m * cs ** 2 / tot))
    acc = (F + m * l * (thd ** 2 * sn - a * cs) - mc * np.sign(xd)) / tot
    return np.array([x + t * xd, xd + t * acc, th + t * thd, thd + t * a])


def run(critic, seed=0):
    rng, R = np.random.default_rng(seed), np.arange(RUNS)
    w, v, e, xb = (np.zeros((RUNS, 162)) for _ in range(4)); s = np.zeros((4, RUNS)); p_old = np.zeros(RUNS)
    alive = np.zeros(RUNS, int); falls = np.zeros(RUNS, int); life = np.full((RUNS, FALLS), np.nan); on = np.ones(RUNS, bool)
    for step in range(STEPS):
        b = box(s); y = np.where(w[R, b] + rng.normal(0, .01, RUNS) >= 0, 1.0, -1.0)
        e *= .9; e[R, b] += .1 * y; xb *= .8; xb[R, b] += .2              # which boxes were used a moment ago
        s = physics(s, 10 * y); alive += on
        fell = (np.abs(s[0]) > 2.4) | (np.abs(s[2]) > 12 * deg)
        r = -1.0 * fell
        if critic:
            p_new = np.where(fell, 0, v[R, box(s)]); d = r + .95 * p_new - p_old   # the surprise (TD error)
            v += (.5 * d * on)[:, None] * xb
        else: d = r
        w += (1000 * d * on)[:, None] * e
        if fell.any():
            for k in np.where(fell & on)[0]:
                life[k, falls[k]] = alive[k]; falls[k] += 1; on[k] = falls[k] < FALLS
            alive[fell] = 0; s[:, fell] = 0; e[fell] = 0; xb[fell] = 0
            if not on.any(): break
        p_old = v[R, box(s)]
    for k in np.where(on)[0]: life[k, falls[k]:] = alive[k]                # still balancing when the time was over
    return life, falls


if __name__ == '__main__':
    log = Log('h5_pole'); O = {}
    if True:                                               # light: one core, little memory
        for name, c in (('actor alone', False), ('actor + critic', True)):
            life, falls = run(c); O[name] = dict(curve=np.median(life, 0).tolist(), falls=falls.tolist(), end=int(np.isnan(life).sum()))
            sec = lambda a: f'{np.median(life[:, a]) * .02:9.1f} s'
            log(f'== {name}'); log('number of the try           ' + ''.join(f'{k:>10d}  ' for k in (1, 10, 25, 50, 75, 100)))
            log('balanced for, median of 20  ' + ''.join(f'{np.median(life[:, k - 1]) * .02:10.1f} s' for k in (1, 10, 25, 50, 75, 100)))
            log(f'runs that were still balancing at the end of 500,000 steps (2.8 hours): {(falls < FALLS).sum()} of {RUNS}'); log('')
            O[name]['still'] = int((falls < FALLS).sum())
    log('the first try ends after', f'{np.median(life[:, 0]) * .02:.1f} s in both: nothing is known yet')
    save('h5_pole', O)
