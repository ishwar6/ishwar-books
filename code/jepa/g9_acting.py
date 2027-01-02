"""Page 38, the maths of acting: every worked number of the page, from one cart on a rail.
Run: ~/.venvs/attn/bin/python code/jepa/g9_acting.py   (a second, CPU, numpy only)"""
import itertools, math
import numpy as np
from common import Log, save
say, R = Log('g9_acting'), {}
W, GOAL = .8, 2.                                                  # the model moves the cart by W times the push; the world by 1 times

# ---- 1: three films of the same push, and the best single guess
films = np.array([1, 1, .4])
l1, l2 = lambda c: np.abs(films - c).mean(), lambda c: ((films - c) ** 2).mean()
grid = np.linspace(0, 1.5, 1501)
R['guess'] = dict(l1={str(c): l1(c) for c in (1., .8)}, l2={str(c): l2(c) for c in (1., .8)}, best_l1=grid[np.argmin([l1(c) for c in grid])], best_l2=grid[np.argmin([l2(c) for c in grid])])
say('one guess for 1, 1, 0.4:', R['guess'])

# ---- 2: with and without the action. Pushes +1 and -1, equally often
R['action'] = dict(without=[np.mean([abs(c - 1), abs(c + 1)]) for c in (-1, 0, 1)], with_=np.mean([abs(W - 1), abs(-W + 1)])); say('L1 error without the action, guesses -1, 0, 1:', R['action']['without'], ' with it', round(R['action']['with_'], 3))

# ---- 3 and 4: teacher forcing, rollout, and the growth of an error
truth = [0, 1, 2]
tf = np.mean([abs(truth[t] + W - truth[t + 1]) for t in range(2)]); roll = abs(2 * W - 2)
def grow(A, delta=.2, H=5):
    e = [0.]
    for _ in range(H): e.append(A * e[-1] + delta)
    return e
R['losses'] = dict(tf=tf, roll=roll, sum=tf + roll); R['grow'] = {str(A): grow(A, H=10) for A in (.9, 1, 1.1)}
R['grow_formula'] = {str(A): .2 * (A ** 5 - 1) / (A - 1) for A in (.9, 1.1)}; R['limit'] = .2 / (1 - .9)
say('teacher forcing', round(tf, 3), 'rollout', round(roll, 3)); say('error after 5 steps', {k: round(v[5], 3) for k, v in R['grow'].items()}, ' after 10', {k: round(v[10], 3) for k, v in R['grow'].items()}, 'limit for 0.9:', round(R['limit'], 2))

# ---- 5 to 7: five plans of two pushes, CEM, MPPI, a gradient step
plans = np.array([[1, 1], [2, 1], [.5, 1], [1, 0], [0, 0.]])
cost = lambda a: (W * np.sum(a, -1) - GOAL) ** 2
every = lambda a: (W * np.asarray(a)[..., 0] - GOAL) ** 2 + cost(a)
E = cost(plans); top = np.argsort(E, kind='stable')[:2]
mu, sd = plans[top].mean(0), plans[top].std(0)
R['plans'] = dict(E=E.tolist(), every=every(plans).tolist(), cem_mean=mu.tolist(), cem_sd=sd.tolist(), cem_model=float(W * mu.sum()), cem_E=float(cost(mu)), cem_world=float(mu.sum()))
say('energies', E.round(3), ' summed over both steps', every(plans).round(3)); say('CEM: mean', mu, 'spread', sd, 'model ends at', R['plans']['cem_model'], ' the world at', R['plans']['cem_world'])
R['mppi'] = {}
for tau in (.1, .5, 2, 1000):
    w = np.exp(-E / tau); free = -tau * math.log(w.sum()); w /= w.sum(); m = w @ plans
    R['mppi'][str(tau)] = dict(w=w.tolist(), mean=m.tolist(), E=float(cost(m)), free=free, price=float(w @ E + tau * (w * np.log(np.maximum(w, 1e-300))).sum()))
    say('MPPI, temperature', tau, ' weights', w.round(3), 'mean', m.round(3), 'energy', round(float(cost(m)), 4), ' price', round(R['mppi'][str(tau)]['price'], 4), '= free energy', round(free, 4))
a = np.zeros(2); R['grad'] = []
for _ in range(4):
    a = a - .2 * 2 * (W * a.sum() - GOAL) * W; R['grad'].append([a.tolist(), float(cost(a))])
say('gradient steps of 0.2 from standing still', [(np.round(x, 3).tolist(), round(e, 4)) for x, e in R['grad']])

# ---- 8: plan, do one step, look again. The push is the equal split a = (goal - s) / (w H)
def mpc(w, H, steps=6):
    s, out = 0., [GOAL]
    for _ in range(steps): s += (GOAL - s) / (w * H); out.append(GOAL - s)
    return out
R['mpc'] = {f'{w}, {H}': mpc(w, H) for w, H in ((.8, 2), (.8, 1), (.4, 1), (1., 2))}; R['open'] = GOAL - GOAL / W
say('way left with looks', {k: np.round(v, 3).tolist() for k, v in R['mpc'].items()}, ' without looks', R['open'])

# ---- 9: the loss of LeWorldModel on three frames, cart at -1, 0, 1; the encoder multiplies by c
trap = getattr(np, 'trapezoid', None) or np.trapz
T = np.linspace(0, 3, 17); bell = np.exp(-T * T / 2)
ep = lambda x: float(2 * len(x) * trap(((np.cos(np.outer(x, T)).mean(0) - bell) ** 2 + np.sin(np.outer(x, T)).mean(0) ** 2) * bell, T))
loss = lambda c, lam=.1: ((1 - W) * c) ** 2 + lam * ep(c * np.array([-1, 0, 1.]))
cs = np.linspace(0, 2, 20001); R['lewm'] = dict(pred1=(1 - W) ** 2, ep1=ep(np.array([-1, 0, 1.])), ep0=ep(np.zeros(3)), loss1=loss(1), loss0=loss(0), best=float(cs[np.argmin([loss(c) for c in cs])]), best_loss=min(loss(c) for c in cs))
say('LeWorldModel loss', {k: round(v, 4) for k, v in R['lewm'].items()})

# ---- 10: the rail bent to an arc of radius 1. A place x sits at (cos x, sin x)
at = lambda x: np.array([math.cos(x), math.sin(x)])
chord2 = lambda D: 2 - 2 * math.cos(D)
R['bend'] = dict(chord2={str(D): float(((at(0) - at(D)) ** 2).sum()) for D in range(7)}, along=5 * math.sqrt(chord2(1)), look=5 - math.acos(1 - chord2(5) / 2), cov=np.cov(np.array([at(x) for x in np.linspace(0, 2 * math.pi, 3600, endpoint=False)]).T, ddof=0).tolist())
say('squared straight distance for a way of 0 to 6', {k: round(v, 3) for k, v in R['bend']['chord2'].items()}, ' distance', round(math.sqrt(chord2(5)), 3), ' along the links', round(R['bend']['along'], 3), ' needs a look of', round(R['bend']['look'], 3), ' covariance', np.round(R['bend']['cov'], 3).tolist())
def walk(goal, H, subs=None):                                     # greedy, on a rail from -1 to 5: the best place within H steps, then one step towards it
    s, n = 0, 0
    for g in (subs or []) + [goal]:
        for _ in range(12):
            best = min(range(max(-1, s - H), min(5, s + H) + 1), key=lambda p: (round(chord2(p - g), 9), abs(p - s)))
            if best == s: break
            s += 1 if best > s else -1; n += 1
    return s, n
R['walk'] = {f'goal {g}, look {H}': walk(g, H) for g in (2, 5) for H in (1, 2, 3, 4, 5)}; R['walk']['goal 5, look 1, sub-goal 3'] = walk(5, 1, [3]); say('walks', R['walk'])

# ---- 11: two levels. Three moves, six steps; the upper level jumps three steps
flat = 3 ** 6; jumps = len({sum(p) for p in itertools.product((-1, 0, 1), repeat=3)}); two = jumps ** 2 + 2 * 3 ** 3
R['levels'] = dict(flat=flat, places=jumps, two=two, ratio=flat / two); say('plans: flat', flat, ' two levels', two, ' ratio', round(flat / two, 1))
save('g9_acting', R)
