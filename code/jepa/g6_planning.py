"""Planning as energy minimisation, in a world that we know exactly: an agent, two rooms, one door.

No network is trained here. The model IS the world, so every failure comes from the search or from the energy.
Output: results/g6_planning.json and results/g6_planning_stdout.txt
"""
import heapq, math
import numpy as np
from common import Log, save, timer

log, R = Log('g6_planning'), {}
took = timer()

# 1. The example by hand: s' = s + a, start (0, 0), goal (3, 1), three steps ------------------------------------------
goal = np.array([3., 1.])
PLANS = {'A': [(1, 0), (1, 0), (1, 0)], 'B': [(1, 1), (1, 0), (0, 0)], 'C': [(0, 1), (0, 1), (1, 0)],
         'D': [(1, 0), (1, 1), (1, 0)], 'E': [(1, -1), (1, 0), (1, 0)], 'F': [(-1, 0), (0, 0), (1, 1)]}
P = np.array(list(PLANS.values()), float)                       # 6 plans, 3 steps, 2 numbers
ends = P.sum(1)
energy = ((ends - goal) ** 2).sum(1)
for k, e, x in zip(PLANS, energy, ends):
    log(f'plan {k}: ends at ({x[0]:.0f}, {x[1]:.0f}), energy {e:.0f}')
best = np.argsort(energy, kind='stable')[:3]
mean, std = P[best].mean(0), P[best].std(0)
E = lambda plan: float(((plan.sum(0) - goal) ** 2).sum())
log('CEM keeps', [list(PLANS)[i] for i in best], 'new mean', mean.round(2).tolist(), 'new std', std.round(2).tolist())
log('the mean plan ends at', mean.sum(0).round(2).tolist(), 'energy', round(E(mean), 3))
hand = {'ends': ends.tolist(), 'energy': energy.tolist(), 'cem_mean': mean.tolist(), 'cem_std': std.tolist(),
        'cem_end': mean.sum(0).tolist(), 'cem_energy': E(mean), 'mppi': {}, 'gradient': []}
for lam in (1.0, 0.25, 100.0):
    w = np.exp(-energy / lam); w /= w.sum()
    plan = (w[:, None, None] * P).sum(0)
    hand['mppi'][str(lam)] = {'w': w.tolist(), 'end': plan.sum(0).tolist(), 'energy': E(plan)}
    log(f'MPPI lambda {lam}: weights', w.round(3).tolist(), 'ends at', plan.sum(0).round(2).tolist(), 'energy', round(E(plan), 4))
plan = np.zeros((3, 2))
for k in range(5):
    hand['gradient'].append(E(plan))
    plan = plan - 0.1 * 2 * (plan.sum(0) - goal)               # the gradient is the same for every step of the plan
log('gradient descent, step 0.1, energy:', [round(x, 4) for x in hand['gradient']])
R['hand'] = hand

# 2. Two rooms, one door -----------------------------------------------------------------------------------------------
SIZE, WALL, DOOR = 10.0, 5.0, (7.0, 8.5)
START, NEAR, FAR = np.array([2., 2.]), np.array([4., 6.]), np.array([8., 2.])


def step(s, a):
    """One step of the world. s, a: (..., 2). A step is at most 1 long; the wall stops the x part, the agent slides along it.
    A step is stopped if it touches or crosses the line x = 5 outside the door. A stopped agent never moves back."""
    a = a / np.maximum(1, np.linalg.norm(a, axis=-1, keepdims=True))
    t = np.clip(s + a, 0, SIZE)
    left = s[..., 0] < WALL
    cross = np.where(left, t[..., 0] >= WALL, t[..., 0] < WALL)
    dx = t[..., 0] - s[..., 0]
    f = np.where(cross, (WALL - s[..., 0]) / np.where(dx == 0, 1, dx), 0)
    y = s[..., 1] + f * (t[..., 1] - s[..., 1])
    stop = cross & ~((y > DOOR[0]) & (y < DOOR[1]))
    x = np.where(stop, np.where(left, np.maximum(s[..., 0], WALL - 0.05), np.minimum(s[..., 0], WALL + 0.05)), t[..., 0])
    return np.stack([x, t[..., 1]], -1)


def straight(s, g):
    return ((s - g) ** 2).sum(-1)


def walk(s, g):
    """The squared length of the way on foot: through the middle of the door if the wall is between the two points."""
    d = np.array([WALL, sum(DOOR) / 2])
    other = (s[..., 0] - WALL) * (g[0] - WALL) < 0
    return np.where(other, np.linalg.norm(s - d, axis=-1) + np.linalg.norm(g - d), np.linalg.norm(s - g, axis=-1)) ** 2


def roll(s, plans, g, cost, every):
    """Energy of each plan: of the last position only, or added up over all positions on the way."""
    s, e = np.broadcast_to(s, plans.shape[:-2] + (2,)), 0
    for h in range(plans.shape[-2]):
        s = step(s, plans[..., h, :])
        e = e + cost(s, g) if every else cost(s, g)
    return e


COUNT = None                                                    # a dict while we count the plans that go through the door


def count(s, p, g, top):
    """How many imagined plans go through the door, how many of these are elites, and how many end at the goal?"""
    s, over = np.broadcast_to(s, p.shape[:-2] + (2,)), np.zeros(len(p), bool)
    for h in range(p.shape[-2]):
        s = step(s, p[:, h]); over |= s[:, 0] > WALL
    COUNT['plans'] += len(p); COUNT['through'] += int(over.sum()); COUNT['elite'] += int(over[top].sum())
    COUNT['at_goal'] += int((np.linalg.norm(s - g, axis=-1) < 0.5).sum())


def cem(rng, s, g, H, cost, every=True, N=200, K=20, rounds=5):
    m, d = np.zeros((H, 2)), np.ones((H, 2))
    for _ in range(rounds):
        p = m + d * rng.standard_normal((N, H, 2))
        top = np.argsort(roll(s, p, g, cost, every))[:K]
        if COUNT is not None and s[0] < WALL:
            count(s, p, g, top)
        m, d = p[top].mean(0), p[top].std(0)
    return m


def mppi(rng, s, g, H, cost, every=True, N=200, lam=1.0, rounds=5):
    m = np.zeros((H, 2))
    for _ in range(rounds):
        p = m + 0.7 * rng.standard_normal((N, H, 2))
        e = roll(s, p, g, cost, every); w = np.exp(-(e - e.min()) / lam)
        m = (w[:, None, None] * p).sum(0) / w.sum()
    return m


def grad(rng, s, g, H, cost, every=True, rounds=100, lr=0.02):
    """Gradient descent on the plan; the gradient is measured with small differences through the same world."""
    m = 0.1 * rng.standard_normal((H, 2)); eye = np.eye(2 * H).reshape(2 * H, H, 2) * 1e-3
    for _ in range(rounds):
        m = m - lr * ((roll(s, m + eye, g, cost, every) - roll(s, m - eye, g, cost, every)) / 2e-3).reshape(H, 2)
    return m


def episode(rng, planner, g, most=30, **how):
    """Model predictive control: plan, do the first action, look, plan again. Success: closer than 0.5 to the goal."""
    s, path = START.copy(), [START.tolist()]
    for t in range(most):
        s = step(s, planner(rng, s, g, **how)[0]); path.append(s.tolist())
        if np.linalg.norm(s - g) < 0.5:
            return t + 1, path
    return 0, path


SEEDS, EACH, rows = (0, 1, 2), 20, []


def table(name, planner, where, cname, H=5, every=True, **how):
    g, cost = NEAR if where == 'same room' else FAR, straight if cname == 'straight line' else walk
    won, steps, last = [], [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        runs = [episode(rng, planner, g, H=H, cost=cost, every=every, **how) for _ in range(EACH)]
        won.append(100 * sum(r[0] > 0 for r in runs) / EACH)
        steps += [r[0] for r in runs if r[0]]; last += [r[1][-1] for r in runs if not r[0]]
    row = dict(planner=name, where=where, H=H, energy=cname, every=every, won=won, mean=float(np.mean(won)),
               steps=float(np.mean(steps)) if steps else None, least=min(steps, default=None), most=max(steps, default=None), stuck=np.mean(last, 0).round(2).tolist() if last else None)
    rows.append(row)
    log(f"{name:9s} {where:11s} H={H:2d} {cname:14s} {'all steps' if every else 'last step'}  success {won} mean {row['mean']:.0f}%"
        f"  steps {steps and round(row['steps'], 1)}  failures end near {row['stuck']}")


for name, planner in (('CEM', cem), ('MPPI', mppi), ('gradient', grad)):
    for where, cname in (('same room', 'straight line'), ('other room', 'straight line'), ('other room', 'way on foot')):
        table(name, planner, where, cname)
table('CEM', cem, 'same room', 'straight line', every=False)

# 3. A longer look or a bigger search does not repair the energy --------------------------------------------------------
door = np.array([5.0, 7.2])                                     # a plan by hand: straight to the door, then straight to the goal
hand_plan = np.concatenate([np.repeat([(door - START) / 6], 6, 0), np.repeat([(FAR - door) / 6], 6, 0)])
R['by_hand'] = dict(steps=12, energy=float(roll(START, hand_plan, FAR, straight, False)))
log('a plan by hand through the door: 12 steps, energy of the last position', round(R['by_hand']['energy'], 4))
table('CEM', cem, 'other room', 'straight line', H=10, every=False)
COUNT = dict(plans=0, through=0, elite=0, at_goal=0)
table('CEM', cem, 'other room', 'straight line', H=15, every=False)
R['through'], COUNT = COUNT, None
log('15 steps, 200 plans: of', R['through']['plans'], 'imagined plans', R['through']['through'], 'go through the door,', R['through']['elite'], 'of these are elites,', R['through']['at_goal'], 'plans end at the goal')
still, up = np.zeros((5, 2)), np.tile([0., 1.], (5, 1))         # at the wall: stand still, or five steps towards the door
at = np.array([4.95, 2.0])
R['at_wall'] = {n: [float(roll(at, p, FAR, c, True)) for p in (still, up)] for n, c in (('straight line', straight), ('way on foot', walk))}
log('at the wall, energy of standing still and of five steps up:', {k: [round(x, 1) for x in v] for k, v in R['at_wall'].items()})
EACH = 5
table('CEM big', cem, 'other room', 'straight line', H=5, N=2000, K=200, rounds=10)
table('CEM big', cem, 'other room', 'straight line', H=15, every=False, N=2000, K=200, rounds=10)
R['rooms'] = rows

# 4. What one decision costs in model calls ----------------------------------------------------------------------------
R['calls'] = {'PlaNet': 1000 * 10 * 12, 'V-JEPA 2-AC': 800 * 10 * 1, 'Cosmos in the V-JEPA 2 paper': 80 * 10 * 1, 'V-JEPA 2.1, long plan': 300 * 15 * 8, 'ours': 200 * 5 * 5, 'ours, gradient': 100 * (2 * 10) * 5}
log('model calls for one decision:', R['calls'])


# 5. How much ten trials can tell: the exact 95% interval (Clopper and Pearson) ----------------------------------------
def tail(n, k, p):                                              # the chance of k or more successes
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def interval(k, n):
    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0.025 else (lo, mid)
        return lo
    low = solve(lambda p: tail(n, k, p)) if k else 0.0
    high = 1 - solve(lambda q: 1 - tail(n, k + 1, 1 - q)) if k < n else 1.0
    return low, high


R['interval'] = {}
for k, n in [(k, 10) for k in range(11)] + [(13, 20), (16, 20), (0, 50), (35, 50)]:
    lo, hi = interval(k, n); R['interval'][f'{k}/{n}'] = [lo, hi]
    log(f'{k} of {n}: {100 * k / n:.0f}%, and the true rate can lie from {100 * lo:.0f}% to {100 * hi:.0f}%')

# 6. Five actions in one block, sampled one by one: the block hardly moves ----------------------------------------------
x = np.random.default_rng(0).standard_normal((200000, 5)).mean(1)
R['block'] = dict(std=float(x.std()), theory=1 / math.sqrt(5))
log(f'the mean of five independent random numbers has a standard deviation of {x.std():.3f} (theory {1 / math.sqrt(5):.3f}), not 1')
log(f'done in {took():.0f} s')
save('g6_planning', R)
