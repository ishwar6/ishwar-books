"""Part 5: read the corner points of Figure 3 (page 6 of the paper) from the PDF's own drawing commands.
The axis scale comes from the grid lines. Nothing is rounded before the end. Writes results/v32_part5_fig3.json."""
import os
import pymupdf
from common import Log, save

BLUE, ORANGE, GREY = (0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.69, 0.69, 0.69)
PANELS = {'prefill': (90, 290, 0.7), 'decode': (320, 520, 2.4)}        # the panel from left to right, and its top label in dollars
L = 131072


def near(c, ref):
    return c is not None and all(abs(a - b) < 0.03 for a, b in zip(c, ref))


def read():
    draws = pymupdf.open(os.path.expanduser('~/.cache/papers/2512.02556v1.pdf'))[5].get_drawings()
    out = {}
    for panel, (left, right, top) in PANELS.items():
        mine = [d for d in draws if left < d['rect'].x0 < right]
        grid = [d for d in mine if near(d.get('color'), GREY)]
        gy = sorted(d['items'][0][1].y for d in grid if d['rect'].height < 0.1)
        gx = sorted(d['items'][0][1].x for d in grid if d['rect'].width < 0.1)
        out[panel] = {}
        for name, colour in (('V3.1-Terminus', BLUE), ('V3.2', ORANGE)):
            path = max((d for d in mine if near(d.get('color'), colour)), key=lambda d: d['rect'].width)     # the curve, not the legend
            pts = [path['items'][0][1]] + [i[2] for i in path['items']]
            out[panel][name] = [((p.x - gx[0]) / (gx[-1] - gx[0]) * L, (gy[-1] - p.y) / (gy[-1] - gy[0]) * top) for p in pts]
        (x0, y0), (x1, y1) = out[panel]['V3.1-Terminus'][0], out[panel]['V3.1-Terminus'][-1]
        (u0, v0), (u1, v1) = out[panel]['V3.2'][1], out[panel]['V3.2'][-1]
        a, b = (y1 - y0) / (x1 - x0), (v1 - v0) / (u1 - u0)
        out[panel]['cross'] = (v0 - b * u0 - y0 + a * x0) / (a - b)           # where the two straight pieces meet
    return out


if __name__ == '__main__':
    log, F = Log('v32_part5_fig3'), read()
    for panel, d in F.items():
        for name in ('V3.1-Terminus', 'V3.2'):
            log(f'{panel:<8}{name:<14}', '  '.join(f'{x:,.0f}: ${y:.4f}' for x, y in d[name]))
        log(f'{panel:<8}the lines cross near {d["cross"]:,.0f}')
    save('v32_part5_fig3', F)
