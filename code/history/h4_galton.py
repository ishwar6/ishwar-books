"""Galton's own table of 1886: 928 grown children and the average height of their parents. We fit the line with least squares.
Data: Table I of Galton (1886), as typed in for the R package HistData."""
import csv, os
import numpy as np
from h4_common import DL, Log, save
log = Log('h4_galton')
rows = list(csv.DictReader(open(os.path.join(DL, 'galton.csv'))))
x = np.array([float(r['parent']) for r in rows]); y = np.array([float(r['child']) for r in rows])
log(f"Galton's table of 1886: {len(x)} children, heights in inches")
mx, my = x.mean(), y.mean()
sxy, sxx, syy = ((x - mx) * (y - my)).sum(), ((x - mx) ** 2).sum(), ((y - my) ** 2).sum()
w = sxy / sxx; b = my - w * mx
log(f'mean of the parents {mx:.2f}, mean of the children {my:.2f}')
log(f'sum of (x - mean)(y - mean) = {sxy:.1f}')
log(f'sum of (x - mean)^2         = {sxx:.1f}')
log(f'slope w = {sxy:.1f} / {sxx:.1f} = {w:.3f}      Galton drew 2/3 = 0.667')
log(f'constant b = {my:.3f} - {w:.4f} * {mx:.3f} = {b:.2f}')
log('')
log('parents   children in the table   their real average   the line says')
groups = {}
for v in sorted(set(x)):
    k = x == v; groups[v] = (int(k.sum()), float(y[k].mean()), float(w * v + b))
    log(f'{v:7.1f}   {k.sum():21d}   {y[k].mean():18.2f}   {w * v + b:13.2f}')
log('')
wr = sxy / syy
log(f'the other way round, from child to parents: slope {wr:.3f}')
log(f'so tall children also have parents who are less extreme: the pull works in both directions')
best = ((y - w * x - b) ** 2).sum()
for dw in (-0.05, 0.05):
    w2 = w + dw; b2 = my - w2 * mx
    log(f'slope {w2:.3f} in place of {w:.3f}: squared error {((y - w2 * x - b2) ** 2).sum():.0f} instead of {best:.0f}')
save('h4_galton', dict(n=len(x), mx=mx, my=my, sxy=sxy, sxx=sxx, w=w, b=b, wr=wr, sse=best, groups={str(k): v for k, v in groups.items()}))
