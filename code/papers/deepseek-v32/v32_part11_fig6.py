"""Part 11: read the points of Figure 6 from the vector drawing of the PDF (page 17).
The scale comes from the grid lines of the drawing and the numbers printed beside them."""
import os
import pymupdf
from common import Log, save

NAMES = {(0.12, 0.47, 0.71): 'Summary', (1.0, 0.65, 0.0): 'Discard-75%', (0.0, 0.5, 0.0): 'Discard-all', (0.5, 0.5, 0.5): 'Parallel-fewest-step'}


def fit(pairs):
    """Least squares line value = a * position + b through the (position, printed label) pairs of one axis."""
    n = len(pairs)
    mx, my = sum(p for p, _ in pairs) / n, sum(v for _, v in pairs) / n
    a = sum((p - mx) * (v - my) for p, v in pairs) / sum((p - mx) ** 2 for p, _ in pairs)
    return a, my - a * mx


def read():
    page = pymupdf.open(os.path.expanduser('~/.cache/papers/2512.02556v1.pdf'))[16]
    words = [w for w in page.get_text('words') if w[3] < 300]
    grid = [d['rect'] for d in page.get_drawings() if d['rect'].y1 < 300 and d.get('color') and abs(d['color'][0] - 0.69) < 0.01]
    gx = sorted(r.x0 for r in grid if r.width < 0.1)                           # upright grid lines, left to right
    gy = sorted(r.y0 for r in grid if r.height < 0.1)                          # flat grid lines, top to bottom
    lx = sorted(float(w[4]) for w in words if w[4].isdigit())                  # 100 ... 900
    ly = sorted((float(w[4]) for w in words if w[4].replace('.', '').isdigit() and '.' in w[4]), reverse=True)   # 70.0 ... 52.5
    assert len(gx) == len(lx) and len(gy) == len(ly)
    xt, yt = list(zip(gx, lx)), list(zip(gy, ly))
    (ax, bx), (ay, by) = fit(xt), fit(yt)
    pts = {}
    for d in page.get_drawings():
        r, c = d['rect'], d.get('fill')
        if r.y1 < 300 and c and len(d['items']) == 8 and r.width < 5:          # a round marker: 8 curves
            name = NAMES.get(tuple(round(v, 2) for v in c))
            x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            if name:
                pts.setdefault(name, []).append((ax * x + bx, ay * y + by))
    return pts, (xt, yt)


if __name__ == '__main__':
    log = Log('v32_part11_fig6')
    pts, ticks = read()
    log(f'grid lines used: {len(ticks[0])} on the x axis, {len(ticks[1])} on the y axis')
    for n in NAMES.values():
        log(f'{n:21s}', '  '.join(f'{x:.0f}:{y:.1f}' for x, y in sorted(pts[n])))
    log('(each pair is real steps : BrowseComp score)')
    save('v32_part11_fig6', {n: sorted(p) for n, p in pts.items()})
