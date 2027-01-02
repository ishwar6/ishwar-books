"""Shared by every script of the Optimizers section: the valley, its start, the colours, the log, and small drawing helpers.

    from common import f, grad, START, run, sgd, Log, save, load, COLOURS, valley_svg

The valley (the same on every page):   f(x, y) = (x^2 + 20 y^2) / 2,   start (10, 1),   lowest point (0, 0).
  loss at the start 60, gradient at the start (10, 20).  x is the FLAT direction (curvature 1), y the STEEP one (curvature 20).
  Plain gradient descent multiplies x by (1 - lr) and y by (1 - 20 lr) at each step, so it blows up when lr > 2/20 = 0.1.

Terminal pictures:  python common.py o1_step        results/o1_step_stdout.txt -> public/img/writings/optimizers/o1_step-run.png
Heavy work is not locked here: start it with  lockf -k $S/heavy.lock <command>.
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
IMG = os.path.join(HERE, '..', '..', 'public', 'img', 'writings', 'optimizers')
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(IMG, exist_ok=True)

# ---- the valley ------------------------------------------------------------------------------------------------
CURVE = np.array([1.0, 20.0])        # curvature of each weight: flat, steep
START = (10.0, 1.0)


def f(w):
    """Loss of the valley at w = (x, y)."""
    w = np.asarray(w, float)
    return float(0.5 * (CURVE * w * w).sum(-1)) if w.ndim == 1 else 0.5 * (CURVE * w * w).sum(-1)


def grad(w):
    """Slope for each weight: (x, 20 y)."""
    return CURVE * np.asarray(w, float)


def run(step, steps, start=START, grad=grad):
    """Path of an optimizer. `step(w, g, t, state)` returns the new w; t counts from 1, state is an empty dict that it may fill.
    Returns an array of steps + 1 points, the start first."""
    w, state, path = np.array(start, float), {}, [np.array(start, float)]
    for t in range(1, steps + 1):
        w = np.array(step(w, grad(w), t, state), float)
        path.append(w.copy())
    return np.array(path)


def sgd(lr):
    """Plain gradient descent, the runner that every other one is compared with."""
    return lambda w, g, t, s: w - lr * g


def steps_to(path, loss=0.01):
    """First step at which the loss is at or below `loss` and stays there; None if it never does."""
    L = f(path) <= loss
    for t in range(len(L)):
        if L[t:].all(): return t
    return None


# ---- colours: the same optimizer has the same colour on every page (class numbers of the site's CSS) ---------------
#      figures use l1..l4 (lines) and s1..s4 (fills); sketches use 1 blue, 2 orange, 3 green, 4 violet, 'bad' red, 0 plain
COLOURS = dict(sgd=2, momentum=1, nesterov=4, adagrad=4, rmsprop=3, adam=1, adamw=3, muon=4)   # adam follows momentum's blue


# ---- log and results -------------------------------------------------------------------------------------------------
class Log:
    """print() that also writes every line to results/<name>_stdout.txt, the text behind the terminal picture."""
    def __init__(self, name):
        self.path, self.lines = os.path.join(RESULTS, f'{name}_stdout.txt'), []

    def __call__(self, *args):
        line = ' '.join(str(a) for a in args)
        print(line, flush=True)
        self.lines.append(line)
        open(self.path, 'w').write('\n'.join(self.lines) + '\n')


def _plain(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    raise TypeError(type(v))


def save(name, data):
    json.dump(data, open(os.path.join(RESULTS, f'{name}.json'), 'w'), indent=1, default=_plain)


def load(name):
    return json.load(open(os.path.join(RESULTS, f'{name}.json')))


# ---- drawing (SVG with the classes of the site, so dark and light both work) --------------------------------------------
sys.path.append(os.path.join(HERE, '..', 'papers', 'deepseek-v32'))


def valley_svg(paths, label, w=720, h=300, xr=(-11, 11), yr=(-1.35, 1.35), levels=(1, 5, 15, 30, 60), note=None, marks=()):
    """Map of the valley from above with one or more paths. paths: [(name, points, colour number)]; marks: [(x, y, text, anchor, dx, dy)]. Returns an <svg> string."""
    from figlib import svg, text, esc
    L, T, R, B = 52, 44, 16, 44
    X = lambda x: L + (x - xr[0]) / (xr[1] - xr[0]) * (w - L - R)
    Y = lambda y: T + (yr[1] - y) / (yr[1] - yr[0]) * (h - T - B)
    b = [f'<clipPath id="vm{__import__("zlib").crc32(label.encode()) % 99999}"><rect x="{L}" y="{T}" width="{w - L - R}" height="{h - T - B}"/></clipPath>']
    clip = f' clip-path="url(#vm{__import__("zlib").crc32(label.encode()) % 99999})"'
    for v in levels:
        rx, ry = math.sqrt(2 * v), math.sqrt(2 * v / 20)
        b.append(f'<ellipse class="edge-dim" cx="{X(0):.1f}" cy="{Y(0):.1f}" rx="{X(rx) - X(0):.1f}" ry="{Y(0) - Y(ry):.1f}"{clip}/>')
    b += [f'<line class="axis" x1="{L}" y1="{h - B}" x2="{w - R}" y2="{h - B}"/>', f'<line class="axis" x1="{L}" y1="{T}" x2="{L}" y2="{h - B}"/>']
    for x in range(math.ceil(xr[0] / 5) * 5, int(xr[1]) + 1, 5): b.append(text(X(x), h - B + 17, x, 't-tick', 'middle'))
    for y in (-1, 0, 1): b.append(text(L - 8, Y(y) + 4, y, 't-tick', 'end'))
    b += [text((L + w - R) / 2, h - 8, 'x, the flat direction', 't-tick', 'middle'), text(8, T - 10, 'y, steep', 't-tick')]
    lx = L + 90
    for name, P, c in paths:
        b.append(f'<polyline class="l{c}"{clip} points="' + ' '.join(f'{X(p[0]):.1f},{Y(p[1]):.1f}' for p in P) + '"/>')
        for i, p in enumerate(P):
            if xr[0] <= p[0] <= xr[1] and yr[0] <= p[1] <= yr[1]:
                b.append(f'<g class="mark"><title>{esc(name)}, step {i}: ({p[0]:.3g}, {p[1]:.3g}), loss {f(p):.3g}</title><circle class="s{c}" cx="{X(p[0]):.1f}" cy="{Y(p[1]):.1f}" r="3.4"/></g>')
        b += [f'<rect class="s{c}" x="{lx}" y="{12}" width="12" height="12" rx="2"/>', text(lx + 18, 23, name, 't-note')]
        lx += 18 + 7.6 * len(name) + 26
    b.append(f'<circle class="s3 ring" cx="{X(0):.1f}" cy="{Y(0):.1f}" r="6"/>')
    for x, y, s, a, dx, dy in marks: b.append(text(X(x) + dx, Y(y) + dy, s, 't-note', a))
    if note: b.append(text(w - R, T - 10, note, 't-tick', 'end'))
    return svg(w, h, label, b)


if __name__ == '__main__':
    import termshot
    termshot.HERE, termshot.OUT = HERE, IMG
    for n in sys.argv[1:]:
        termshot.render(n)
