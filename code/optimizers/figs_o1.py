"""Figures of part1.md. Writes results/figs_part1.json. Numbers: results/o1_*.json, and the valley of common.py."""
import json, math, os
from common import COLOURS, RESULTS, load, run, sgd, valley_svg
from figlib import svg, text, esc, lines_chart
F = {}

F['o1_valley'] = valley_svg([('rate 0.09', run(sgd(.09), 20), 2), ('rate 0.03', run(sgd(.03), 20), 1)],
    'The narrow valley seen from above. With a learning rate of 0.09 the path jumps across the valley at each step. With 0.03 it goes straight to the floor and then creeps.', xr=(-4, 11), marks=[(10, 1, 'start', 'middle', 0, -12), (9.1, -.8, 'after step 1 with 0.09', 'end', -12, 14), (0, 0, 'lowest loss', 'middle', 0, 26)])

D = load('o1_step')['digits']; xs = [r[0] for r in D]; v = [r[2] for r in D]
def rates(xs, series, label, ymax, ticks, ylab, h=320):
    """Line chart with a learning-rate axis that grows by factors. series: (name, values, colour number)."""
    w, L, T, B, R = 720, 64, 34, 50, 150; lo, hi = math.log10(xs[0]), math.log10(xs[-1])
    X = lambda x: L + (math.log10(x) - lo) / (hi - lo) * (w - L - R); Y = lambda y: T + (h - T - B) * (1 - min(y, ymax) / ymax)
    b = []
    for t in ticks: b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{w - R}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, f'{t}', 't-tick', 'end')]
    for x in xs: b.append(text(X(x), h - B + 20, f'{x:g}', 't-tick', 'middle'))
    b.append(f'<line class="axis" x1="{L}" y1="{h - B}" x2="{w - R}" y2="{h - B}"/>')
    for k, (n, vals, c) in enumerate(series):
        b.append(f'<polyline class="l{c}" points="' + ' '.join(f'{X(x):.1f},{Y(y):.1f}' for x, y in zip(xs, vals)) + '"/>')
        for x, y in zip(xs, vals): b.append(f'<g class="mark"><title>{esc(n)}, learning rate {x:g}: {y:.3g}</title><circle class="s{c} ring" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="5"/></g>')
        b += [f'<rect class="s{c}" x="{w - R + 18}" y="{T + 4 + 22 * k}" width="10" height="10" rx="2"/>', text(w - R + 34, T + 13 + 22 * k, n, 't-note')]
    j = min(range(len(xs)), key=lambda i: series[0][1][i])
    b += [text(X(xs[j]), Y(series[0][1][j]) - 14, f'{series[0][1][j]:.3g}', 't-note', 'middle'), text((L + w - R) / 2, h - 10, 'learning rate (equal distances are equal factors)', 't-tick', 'middle'), text(14, T - 14, ylab, 't-tick')]
    return svg(w, h, label, b)
F['o1_digits'] = rates(xs, [('SGD', v, COLOURS['sgd'])], f'Share of new digits that are wrong after one pass, for eight learning rates: {", ".join(f"{a:g}: {b:.1f}%" for a, b in zip(xs, v))}.', 100, (0, 25, 50, 75, 100), '% of new digits wrong')

N = load('o1_sgd')['noise']; bs = [r[0] for r in N]; lg = [math.log2(r[1]) for r in N]; ideal = [math.log2(N[0][1] / math.sqrt(b)) for b in bs]
F['o1_noise'] = lines_chart(720, 330, 'Error of a batch slope in units of the true slope: ' + ', '.join(f'{b} examples {e:.2f}' for b, e in N) + '. The line falls by half each time the batch grows four times.',
    bs, [('measured', lg, 'l1', 's1'), ('formula', ideal, 'l2', 's2')], 'batch size', 'error / true slope', -2, 5, (-2, -1, 0, 1, 2, 3, 4, 5), xlog=True, fmt=lambda v: f'{2 ** v:.3g}', right=150)

T = load('o1_sgd')['traj']; w, h, L, Tp, B, R = 720, 310, 50, 30, 46, 20; n = len(T) - 1; top = 5
X = lambda t: L + t / n * (w - L - R); Y = lambda y: Tp + (h - Tp - B) * (1 - y / top); s = math.sqrt(.1 * 2.5 / .9)
b = [f'<rect class="s3" opacity=".22" x="{L}" y="{Y(3 + s):.1f}" width="{w - L - R}" height="{Y(3 - s) - Y(3 + s):.1f}"/>']
for t in range(top + 1): b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{w - R}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, t, 't-tick', 'end')]
b += [f'<line class="l3" x1="{L}" y1="{Y(3):.1f}" x2="{w - R}" y2="{Y(3):.1f}"/>', f'<polyline class="l2" points="' + ' '.join(f'{X(i):.1f},{Y(y):.1f}' for i, y in enumerate(T)) + '"/>']
for i, y in enumerate(T):
    if i % 5 == 0: b.append(f'<g class="mark"><title>after {i} steps: w = {y:.2f}</title><circle class="s2" cx="{X(i):.1f}" cy="{Y(y):.1f}" r="3.5"/></g>')
b += [text(X(t), h - B + 18, t, 't-tick', 'middle') for t in range(0, n + 1, 20)]
b += [text((L + w - R) / 2, h - 8, 'steps, one shop for each', 't-tick', 'middle'), text(14, 16, 'weight w', 't-tick'), text(w - R, 16, f'band: 3 plus or minus {s:.2f}', 't-note', 'end')]
assert max(T) < top
F['o1_hover'] = svg(w, h, 'The weight during 120 steps with single examples. It rises from 0 to about 3 and then wanders around 3 without coming to rest.', b)

def heavy(lr, beta, nag=False):
    def step(w, g, t, s):
        m = s.get('m', 0)
        if nag: g = g - lr * beta * m * __import__('numpy').array([1., 20.])
        s['m'] = beta * m + g; return w - lr * s['m']
    return step
F['o1_mom'] = valley_svg([('plain, rate 0.0952', run(sgd(2 / 21), 16), 2), ('momentum 0.5, rate 0.09', run(heavy(.09, .5), 17), 1)],
    'Sixteen steps of plain gradient descent and seventeen of momentum in the narrow valley. Momentum has come very close to the lowest point, and the plain path is still on its way.', xr=(-4, 11), marks=[(10, 1, 'start', 'middle', 0, -12), (0, 0, 'lowest loss', 'middle', 0, 26)])

P, Q = run(heavy(.04, .9), 30), run(heavy(.04, .9, True), 30); xs = list(range(31))
F['o1_nag'] = lines_chart(720, 320, 'The steep weight y over 30 steps. With ordinary momentum it swings between about plus and minus 0.9. With Nesterov it is almost 0 after a few steps.',
    xs, [('momentum', P[:, 1].tolist(), 'l1', 's1'), ('Nesterov', Q[:, 1].tolist(), 'l4', 's4')], 'step', 'steep weight y', -1, 1, (-1, -.5, 0, .5, 1), xticks=range(0, 31, 5), fmt=lambda v: f'{v + 0:.2g}' if abs(v) >= .005 else '0', right=150)
assert abs(P[:, 1]).max() <= 1
json.dump(F, open(os.path.join(RESULTS, 'figs_part1.json'), 'w'), indent=1); print({k: len(v) for k, v in F.items()}, P[:,1].min())
