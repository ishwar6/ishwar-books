"""The smallest world model that shows everything: 64 squares, four moves, no labels, no reward, no map.

    python g7_grid.py            a minute or two on a laptop CPU -> results/g7_grid.json, results/g7_grid_stdout.txt

An agent lives on an 8 x 8 grid. The model never sees a coordinate. It only knows that the squares have 64 different names.
  encoder     a table: one learned point (2 numbers) for every square
  predictor   next point = point + one learned arrow for every move
  loss        squared error of the prediction  +  lam * SIGReg (keep the cloud of points round)
  planner     try the four moves in the head, take the one that lands nearest to the goal, look again, at most 14 times
"""
import torch
from common import Log, save, timer

torch.set_num_threads(3)
SIZE, MOVES, BUDGET = 8, [(1, 0), (-1, 0), (0, 1), (0, -1)], 14           # right, left, up, down; 14 = corner to corner

# ---------- the world ----------
xy = torch.tensor([(x, y) for y in range(SIZE) for x in range(SIZE)])     # only for the world and the pictures
step = torch.stack([((xy + torch.tensor(m)).clamp(0, SIZE - 1) @ torch.tensor([1, SIZE])) for m in MOVES], 1)   # step[square, move]
here, move = torch.arange(64).repeat_interleave(4), torch.arange(4).repeat(64)
there = step[here, move]                                                  # 256 experiences; at a wall you stay where you are

# ---------- the anti-collapse term ----------
t = torch.linspace(0, 3, 17)                                              # 17 points
bell = torch.exp(-t**2 / 2)
area = torch.full((17,), 3 / 16); area[[0, -1]] /= 2; area = 2 * area * bell


def sigreg(points, slices=16):
    """Look at the cloud from 16 random sides. Is every shadow a bell curve?"""
    side = torch.randn(points.shape[1], slices); side = side / side.norm(dim=0)
    shadow = (points @ side)[..., None] * t
    return (((shadow.cos().mean(0) - bell)**2 + shadow.sin().mean(0)**2) @ area).mean() * len(points)


# ---------- training ----------
def train(seed, lam, updates=800, lr=0.03, start=0.1, film=(), digits=torch.float32):
    torch.manual_seed(seed)
    point = (start * torch.randn(64, 2)).to(digits).requires_grad_()                 # the encoder
    arrow = (start * torch.randn(4, 2)).to(digits).requires_grad_()                  # the predictor
    adam, frames = torch.optim.Adam([point, arrow], lr), []
    for k in range(updates + 1):
        guess = point[here] + arrow[move]
        error = ((guess - point[there])**2).mean()
        if k in film:
            frames.append(dict(update=k, loss=error.item(), points=point.detach().clone(), arrows=arrow.detach().clone()))
        if k == updates:
            return point.detach(), arrow.detach(), error.item(), frames
        loss = error + lam * sigreg(point) if lam else error
        adam.zero_grad(); loss.backward(); adam.step()


# ---------- acting ----------
def act(point, arrow, seen=None, keep=False):
    """All 4,032 pairs of start and goal at once. The model picks the moves, the true world carries them out."""
    seen = point if seen is None else seen
    imagined = seen[:, None] + arrow                                      # [square, move]
    best = ((imagined[:, :, None] - seen)**2).sum(-1).argmin(1)           # [square, goal] -> the move to take
    return walk(lambda at, goal: best[at, goal], keep)


def walk(choose, keep=False):
    at, goal = torch.arange(64)[:, None].repeat(1, 64), torch.arange(64).repeat(64, 1)
    done, steps, path = at == goal, torch.zeros(64, 64), [at]
    for _ in range(BUDGET):
        steps += ~done
        at = torch.where(done, at, step[at, choose(at, goal)])
        done = done | (at == goal); path.append(at)
    pairs = ~torch.eye(64, dtype=bool)
    out = dict(success=100 * done[pairs].float().mean().item(), shortest=100 * (done & (steps == far))[pairs].float().mean().item())
    return (out, torch.stack(path), done) if keep else out


far = (xy[:, None] - xy[None]).abs().sum(-1)                              # the true number of steps


def shape(point):
    """Spread of the cloud along its longest and its shortest direction."""
    return (torch.linalg.svdvals(point - point.mean(0)) / 8).tolist()


def readable(point):
    """How much of the true position a straight-line fit can read from the points: 1 is everything, 0 is nothing."""
    X, Y = torch.cat([point / point.std(), torch.ones(64, 1)], 1).double(), xy.double()
    left = Y - X @ torch.linalg.lstsq(X, Y).solution
    return 1 - (left**2).sum().item() / ((Y - Y.mean(0))**2).sum().item()


def study(name, seeds=10, shuffle=False, **how):
    rows = []
    for seed in range(seeds):
        point, arrow, error, _ = train(seed, **how)
        seen = point[torch.randperm(64, generator=torch.Generator().manual_seed(100 + seed))] if shuffle else None
        if shuffle: error = ((seen[here] + arrow[move] - seen[there])**2).mean().item()          # the loss of the mixed-up map
        rows.append([error, *shape(point), *act(point, arrow, seen).values(), readable(point if seen is None else seen)])
    m, lo, hi = torch.tensor(rows).mean(0).tolist(), *(f([r[3] for r in rows]) for f in (min, max))
    say(f'{name:38s}{m[0]:10.1e}{m[1]:9.4f}{m[2]:9.4f}{m[5]:10.2f}{m[3]:9.1f}{lo:7.1f}{hi:7.1f}')
    return dict(name=name, loss=m[0], long=m[1], short=m[2], success=m[3], lowest=lo, highest=hi, shortest=m[4], readable=m[5], each=[r[3] for r in rows])


if __name__ == '__main__':
    say, clock = Log('g7_grid'), timer()
    out = dict(setting=dict(squares=64, moves=4, experiences=len(here), walls=int((here == there).sum()), pairs=64 * 63, budget=BUDGET,
                            updates=800, lr=0.03, start=0.1, lam=0.1, slices=16, points=17, seeds=10, torch=torch.__version__))
    say('64 squares, 4 moves, 256 experiences, 32 of them against a wall. Mean of 10 seeds. 4,032 trips, at most 14 steps.\n')
    say(f'{"":38s}{"loss":>10s}{"spread":>11s}{"":7s}{"position":>10s}{"trips that arrive, %":>23s}')
    say(f'{"":38s}{"":10s}{"long":>9s}{"short":>9s}{"readable":>10s}{"mean":>9s}{"low":>7s}{"high":>7s}')
    out['main'] = dict(
        alone=study('prediction alone', lam=0.0), sigreg=study('prediction + SIGReg', lam=0.1),
        shuffled=study('the same, names of squares shuffled', lam=0.1, shuffle=True))
    rnd = []
    for seed in range(10):
        torch.manual_seed(seed); rnd.append(walk(lambda at, goal: torch.randint(0, 4, at.shape)))
    out['random'] = {k: sum(r[k] for r in rnd) / 10 for k in rnd[0]}
    nearer = far[step].argmin(1)                               # a move that really brings the goal nearer
    out['true'] = walk(lambda at, goal: nearer[at, goal])
    say(f'{"a random walk":76s}{out["random"]["success"]:9.1f}')
    say(f'{"the true map":76s}{out["true"]["success"]:9.1f}')

    say('\nPrediction alone, stopped at different times (10 seeds)')
    out['time'] = [dict(updates=n, **study(f'  {n} updates', lam=0.0, updates=n)) for n in (0, 50, 100, 200, 400, 800, 1600)]
    say('\nThe same with SIGReg, lam = 0.1')
    out['time_sigreg'] = [dict(updates=n, **study(f'  {n} updates', lam=0.1, updates=n)) for n in (50, 100, 200, 400, 800, 1600)]
    say('')
    out['double'] = study('  prediction alone, 800, 64-bit numbers', lam=0.0, digits=torch.float64)
    say('\nPrediction alone, other starts and learning rates, 800 updates')
    out['start'] = [dict(start=s, lr=r, **study(f'  start {s}, learning rate {r}', lam=0.0, start=s, lr=r)) for s in (0.1, 1.0) for r in (0.03, 0.01)]
    say('\nThe same four with SIGReg, lam = 0.1')
    out['start_sigreg'] = [dict(start=s, lr=r, **study(f'  start {s}, learning rate {r}', lam=0.1, start=s, lr=r)) for s in (0.1, 1.0) for r in (0.03, 0.01)]
    say('\nThe weight lam (start 0.1, learning rate 0.03)')
    out['lam'] = [dict(lam=l, **study(f'  lam = {l}', lam=l)) for l in (0.001, 0.01, 0.05, 0.1, 0.2, 0.5)]

    # the film for the 3D scene and one trip for the page: seed 0
    film = (0, 10, 25, 50, 100, 200, 400, 800)
    out['film'] = {}
    for name, lam in (('alone', 0.0), ('sigreg', 0.1)):
        point, arrow, error, frames = train(0, lam, film=film)
        res, path, done = act(point, arrow, keep=True)
        out['film'][name] = dict(success=res['success'], trip=path[:, 0, 63].tolist(), arrived=bool(done[0, 63]), frames=[
            dict(update=f['update'], loss=f['loss'], spread=shape(f['points']), points=[[float(f'{v:.5g}') for v in p] for p in (f['points'] - f['points'].mean(0)).tolist()],      # around their middle
                 arrows=[[float(f'{v:.5g}') for v in p] for p in f['arrows'].tolist()]) for f in frames])
    say(f'\nall runs: {clock():.0f} s'); save('g7_grid', out)
