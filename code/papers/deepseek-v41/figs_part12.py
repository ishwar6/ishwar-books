"""Figures for Part 12. Writes results/figs_part12.json. Numbers: results/v41_part12_dial.json and results/v41_read_curves.json."""
import json, math, os
from figlib import svg, text
from testlib import load
from v41_part12_dial import LN, P, S, best, k, solve

HERE = os.path.dirname(os.path.abspath(__file__))


def line(pts, cls): return f'<polyline class="{cls}" points="' + ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts) + '"/>'


def hill():
    X, Y = lambda l: 60 + l / 40000 * 480, lambda v: 206 - v * 164; b = [text(20, 22, 'Chance to solve, minus the price of the thinking (our example problem)', 't-title')]
    b += [f'<line class="grid" x1="60" x2="540" y1="{Y(v):.0f}" y2="{Y(v):.0f}"/>' + text(54, Y(v) + 4, f'{v:g}', 't-tick', 'end') for v in (-.25, 0, .25, .5, .75, 1)] + [text(X(l), 264, f'{l:,}', 't-tick', 'middle') for l in (0, 10000, 20000, 30000, 40000)] + [text(300, 282, 'tokens of thinking', 't-note', 'middle')]
    for i, e in enumerate((25, 50, 100)):
        f = lambda l: float(solve(l) - k(e) * l / LN); b += [line([(X(l), Y(f(l))) for l in range(0, 40001, 500)], f'l{i + 1}'), f'<circle class="s{i + 1} ring" cx="{X(best(e)):.1f}" cy="{Y(f(best(e))):.1f}" r="6"><title>effort {e}: best at {best(e):,.0f} tokens</title></circle>', text(548, Y(f(40000)) + 4 + (-8 if e == 100 else 6 if e == 50 else -14), f'effort {e}', 't-strong')]
    return svg(660, 292, 'Three curves. Each rises, has a top and falls. With more effort the top lies further to the right: 9,657, 14,657 and 24,657 tokens.', b)


def measured():
    d = load('v41_read_curves'); b = [text(20, 22, 'Each dot is one setting of the dial (read from Figure 9 of the paper)', 't-title')]
    for j, (n, t, x1, y0, y1, xt, yt) in enumerate((('9: reasoning', 'eight reasoning tests', 35, 64, 78, (10, 20, 30), (65, 70, 75)), ('9: DeepSWE', 'DeepSWE', 225, 64, 78, (100, 200), (65, 70, 75)), ('9: Terminal-Bench', 'Terminal-Bench', 100, 80, 94, (25, 50, 75), (80, 85, 90)))):
        x0 = 46 + j * 232; X, Y = lambda v: x0 + v / x1 * 176, lambda v: 232 - (v - y0) / (y1 - y0) * 160; v = d[n]; p = [(X(a), Y(c)) for a, c in zip(v['tokens'], v['score'])]
        b += [text(x0 + 88, 52, t, 't-strong', 'middle')] + [f'<line class="grid" x1="{x0}" x2="{x0 + 180}" y1="{Y(q):.1f}" y2="{Y(q):.1f}"/>' + text(x0 - 6, Y(q) + 4, str(q), 't-tick', 'end') for q in yt] + [text(X(q), 250, f'{q}k', 't-tick', 'middle') for q in xt]
        b += [line(p, 'l1')] + [f'<circle class="s1 ring" cx="{x:.1f}" cy="{y:.1f}" r="4"><title>effort {e}: {s:.1f}% with {t_:.1f}k tokens</title></circle>' for (x, y), e, s, t_ in zip(p, v['effort'], v['score'], v['tokens'])] + [text(p[0][0] + 7, p[0][1] + 12, '25', 't-tick'), text(p[-1][0] - 2, p[-1][1] - 9, '100', 't-tick', 'middle')]
    b.append(text(360, 272, 'tokens written for one answer. Upwards: solved, in percent', 't-note', 'middle'))
    return svg(720, 282, 'Three curves from effort 25 to effort 100. All end higher than they start. The first rises fast and then slowly. The other two go up and down on the way, and the last step costs many tokens.', b)


json.dump({'hill': hill(), 'measured': measured()}, open(os.path.join(HERE, 'results', 'figs_part12.json'), 'w'), indent=1)
print('2 figures')
