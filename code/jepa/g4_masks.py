"""Count what I-JEPA's mask sampler really does.   python code/jepa/g4_masks.py
Our own copy of the rules in facebookresearch/ijepa, src/masks/multiblock.py (read on 2 January 2027). It is a count, not their run."""
import math
import numpy as np
from common import Log, save

log = Log('g4_masks')


def size(grid, r, area, aspect):
    """One random number r sets the area and the aspect ratio of a block. A side is at most grid - 1."""
    n = int(grid * grid * (area[0] + r * (area[1] - area[0]))); a = aspect[0] + r * (aspect[1] - aspect[0])
    return min(grid - 1, round(math.sqrt(n * a))), min(grid - 1, round(math.sqrt(n / a))), n


def one_picture(grid, t, c, rng, least=10):
    """4 targets and a context for one picture, as yes/no grids. randint(0, grid - h) never returns grid - h, as in their code."""
    targets = []
    for _ in range(4):
        top, left = rng.integers(0, grid - t[0]), rng.integers(0, grid - t[1]); m = np.zeros((grid, grid), bool)
        m[top:top + t[0], left:left + t[1]] = True; targets.append(m)
    while True:
        top, left = rng.integers(0, grid - c[0]), rng.integers(0, grid - c[1]); m = np.zeros((grid, grid), bool)
        m[top:top + c[0], left:left + c[1]] = True
        free = m & ~np.any(targets, 0)
        if free.sum() > least or grid < 14: return targets, free


def count(grid, batch, pictures, seed=0):
    rng = np.random.default_rng(seed); one, union, before, after, rows = [], [], [], [], np.zeros(grid)
    for _ in range(pictures // batch):
        t, c = size(grid, rng.random(), (.15, .2), (.75, 1.5)), size(grid, rng.random(), (.85, 1.), (1., 1.)); free = []
        for _ in range(batch):
            targets, f = one_picture(grid, t, c, rng); free.append(f); one.append(t[0] * t[1]); union.append(np.any(targets, 0).sum())
        keep = min(f.sum() for f in free)                     # every list is cut to the shortest one of the batch
        for f in free:
            kept = np.flatnonzero(f)[:keep]; before.append(f.sum()); after.append(keep); np.add.at(rows, kept // grid, 1)
    n = len(after); return dict(grid=grid, batch=batch, pictures=n, one=float(np.mean(one)), union=float(np.mean(union)), before=float(np.mean(before)),
                                after=float(np.mean(after)), rows=(rows / n / grid).round(3).tolist())


log('Block sizes on a 14 x 14 grid, from the random number r')
table = []
for r in (0., .25, .5, .75, .999):
    h, w, n = size(14, r, (.15, .2), (.75, 1.5)); table.append(dict(r=r, n=n, h=h, w=w)); log(f'  r = {r:.3f}: {n} patches wanted, block {h} x {w} = {h * w}')
c = {size(14, r, (.85, 1.), (1., 1.))[:2] for r in np.linspace(0, .9999, 1000)}; log('  context block, all r:', c)
out = dict(sizes=table, context_sizes=[list(x) for x in c], runs=[])
for grid, batch in ((14, 128), (16, 128)):
    r = count(grid, batch, 12800); out['runs'].append(r); cells = grid * grid
    log(f"{grid} x {grid}, batch {batch}, {r['pictures']} pictures: one target {r['one']:.1f} ({r['one'] / cells:.0%}), four together {r['union']:.1f} ({r['union'] / cells:.0%}), "
        f"context {r['before']:.1f} ({r['before'] / cells:.0%}), after the cut {r['after']:.1f} ({r['after'] / cells:.0%})")
    log('  share of each row that the context encoder sees, top to bottom:', ' '.join(f'{x:.2f}' for x in r['rows']))

# The example of the page: 5 x 6 blocks at fixed places on the 14 x 14 grid (sketch, scene and text use it)
blocks = [(1, 1), (2, 7), (7, 0), (6, 6)]; hide = np.zeros((14, 14), bool); total = 0
for top, left in blocks: hide[top:top + 5, left:left + 6] = True; total += 30
ctx = np.zeros((14, 14), bool); ctx[:13, :13] = True; ctx &= ~hide
out['example'] = dict(blocks=blocks, h=5, w=6, hidden=int(hide.sum()), counted=total, context=int(ctx.sum()), context_list=np.flatnonzero(ctx).tolist())
log(f"example: 4 blocks of 5 x 6 at {blocks}: {hide.sum()} different patches hidden, {total} counted with overlap, context {ctx.sum()} of 196 ({ctx.sum() / 196:.0%})")
save('g4_masks', out)
