"""Read the plots of the paper with numbers, for Part 4 (R1-Zero).
The long version (arXiv v2) draws its plots as vectors: the PDF holds the coordinates of every point, so nothing is read by eye.
The plots of v1 are pictures, so there we find the centre of each coloured marker in the pixels.
Prints: AIME pass@1 and cons@16 against steps, the length curve, the reflection words, and "wait"."""
import os
import numpy as np
import pymupdf
import common

log = common.Log('r1_part4_plots')
CACHE = os.path.expanduser('~/.cache/papers/')
V2, V1 = pymupdf.open(CACHE + '2501.12948.pdf'), pymupdf.open(CACHE + '2501.12948v1.pdf')


def axis(p0, v0, p1, v1):
    return lambda p: v0 + (p - p0) / (p1 - p0) * (v1 - v0)


def curves(page, n):
    """Every open line with n pieces on a page: (colour, points in page units)."""
    out = []
    for x in V2[page].get_drawings():
        if x['fill'] is None and len(x['items']) == n:
            it = x['items']
            out.append((tuple(round(c) for c in x['color']), [(q.x, q.y) for q in [it[0][1]] + [i[2] for i in it]]))
    return out


# --- Figure 1a of the long version (page 4): the grid lines give the scale
X, Y = axis(99.6819, 0, 279.7223, 10000), axis(219.21725, 20, 98.30563, 90)
got = {c: [(round(X(x)), round(Y(y), 1)) for x, y in pts] for c, pts in curves(3, 42)}
p1, vote = got[(0, 0, 1)], got[(1, 0, 0)]
human = Y(188.47116)
log('long version, Figure 1a: step, pass@1, cons@16 (percent)')
for (s, a), (_, b) in zip(p1, vote):
    log(f'  {s:6d}  {a:5.1f}  {b:5.1f}')
log(f'human participants line: {human:.1f}')
log(f'pass@1 is above that line at every point from step {next(s for i, (s, a) in enumerate(p1) if all(v > human for _, v in p1[i:]))}')

# --- Figure 2 of v1 (page 7): a picture of 5075 x 3271 pixels
pix = pymupdf.Pixmap(V1, 330)
im = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n).astype(int)
blue = (im[..., 0] < 40) & (im[..., 1] < 40) & (im[..., 2] > 215)
from scipy import ndimage
solid = ndimage.binary_opening(blue, np.ones((31, 31)))           # only the round markers survive, the thin line does not
lab, n = ndimage.label(solid)
centres = sorted((c[1], c[0]) for c in ndimage.center_of_mass(solid, lab, range(1, n + 1)))
centres = [c for c in centres if not (c[0] > 3900 and c[1] > 2350)]   # drop the marker of the legend
# scale from two known markers of the same run: the first (15.6) and the grid is checked below
grid = (abs(im - 176).max(axis=2) < 12)
cols = [int(np.mean(g)) for g in np.split(np.where(grid[200:2900].sum(0) > 1200)[0], np.where(np.diff(np.where(grid[200:2900].sum(0) > 1200)[0]) > 5)[0] + 1)]
rows = [int(np.mean(g)) for g in np.split(np.where(grid[:, 400:4900].sum(1) > 1800)[0], np.where(np.diff(np.where(grid[:, 400:4900].sum(1) > 1800)[0]) > 5)[0] + 1)]
log(f'v1, Figure 2: grid columns at pixels {cols}, grid rows at {rows}')
X1 = axis(cols[0], 0, cols[-1], 2000 * (len(cols) - 1))
Y1 = axis(rows[-1], 20, rows[0], 20 + 10 * (len(rows) - 1))
v1 = [(X1(x), Y1(y)) for x, y in centres]
log(f'v1, Figure 2: {len(v1)} blue markers; first at step {v1[0][0]:.0f}, {v1[0][1]:.1f}%; last at step {v1[-1][0]:.0f}, {v1[-1][1]:.1f}%')
near = [(abs(s - t), abs(a - b)) for (s, a) in v1 for (t, b) in [min(p1, key=lambda q: abs(q[0] - s))]]
log(f'v1 markers against the long version: largest difference {max(d for d, _ in near):.0f} steps, {max(e for _, e in near):.1f} points')

# --- Figure 1b: length
X, Y = axis(330.0822, 0, 502.6395, 10000), axis(228.8673, 0, 104.2976, 20000)
a = np.array([(X(x), Y(y)) for x, y in curves(3, 4213)[0][1]])
log('long version, Figure 1b: the smoothed length curve, mean of the points within 60 steps')
length = []
for s in range(0, 10001, 500):
    length.append((s, float(a[abs(a[:, 0] - s) <= 60, 1].mean())))
log('  ' + ', '.join(f'{s}: {v:.0f}' for s, v in length))
jump = [(s, float(a[abs(a[:, 0] - s) <= 50, 1].mean())) for s in range(8000, 8901, 100)]
log('  around the change of the limit: ' + ', '.join(f'{s}: {v:.0f}' for s, v in jump))
log(f'  last point: step {a[-1, 0]:.0f}, {a[-1, 1]:.0f} tokens')
flat = a[(a[:, 0] >= 4500) & (a[:, 0] <= 6500)]
log(f'  steps 4,500 to 6,500, the drawn curve itself: lowest {flat[:, 1].min():.0f} near step {flat[flat[:, 1].argmin(), 0]:.0f}, highest {flat[:, 1].max():.0f} near step {flat[flat[:, 1].argmax(), 0]:.0f}')
k = a[:, 0] <= 8200
slope, cut = np.polyfit(a[k, 0], a[k, 1], 1)
log(f'  straight-line fit up to step 8,200: {cut:.0f} + {slope:.2f} tokens per step')

# --- Figure 9 (page 39)
XL, YL = axis(106.0, 0, 275.0, 10000), axis(246.17, 0, 103.13, 14000)
XR, YR = axis(325.5, 0, 496.2, 10000), axis(239.67, 0, 109.5, 1400)
ref = [(XL(x), YL(y)) for c, pts in curves(38, 47) if c == (1, 0, 0) for x, y in pts]
wait = [(XR(x), YR(y)) for c, pts in curves(38, 47) if c == (0, 0, 1) for x, y in pts]
log('Figure 9a, reflection words: ' + ', '.join(f'{s:.0f}: {v:.0f}' for s, v in ref))
log('Figure 9b, "wait": ' + ', '.join(f'{s:.0f}: {v:.0f}' for s, v in wait))
common.save('r1_part4_plots', dict(pass1=p1, cons16=vote, human=human, v1=v1, length=length, jump=jump, reflect=ref, wait=wait))
