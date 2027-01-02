"""Figures for Part 8. Writes results/figs_part8.json. CSS classes only. Numbers: results/v4_part8_waves.json."""
import json, os
from figlib import svg, text, box, lines_chart, bar_path

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v4_part8_{n}.json')))


def plan():
    w = load('waves')['pct']; X = 6.7; part = [text(20, 28, 'The same work in two plans', 't-title')]
    def bar(x, y, v, t, cls): part.extend([box(20 + X * x, y, X * v - 3, 32, cls, 4), text(20 + X * (x + v / 2), y + 16, t, 't-node', 'middle')])
    part.append(text(20, 62, '(a) One after the other: 100', 't-strong')); x = 0
    for v, t, c in ((w['D'], 'orders in', 'box-2'), (w['L1'], 'step 1', 'box-1'), (w['ACT'], '', 'box-1'), (w['L2'], 'step 2', 'box-1'), (w['C'], 'plates out', 'box-3')): bar(x, 72, v, t, c); x += v
    part.append(text(20, 140, f"(b) Two overlaps: {w['COMET']:.1f}", 't-strong')); g, a, m = w['GAP'], w['L1'], w['ACT']
    bar(0, 150, w['D'], 'orders in', 'box-2'); bar(g, 186, a, 'step 1', 'box-1'); bar(g + a, 186, m, '', 'box-1'); bar(g + a + m, 186, w['L2'], 'step 2', 'box-1'); bar(g + a + m + w['GAP2'], 150, w['C'], 'plates out', 'box-3')
    return svg(720, 236, f"Without overlap the layer takes 100. With two overlaps it takes {w['COMET']:.1f}.", part)


def speed():
    d = load('waves'); w = d['waves']; ks = [1, 2, 4, 8, 16, 32, 64, 256]
    return lines_chart(720, 310, 'Speedup against the number of waves. It rises from 1 and comes close to the limit of 1.93.', ks,
                       [('our simulation', [w[str(k)] for k in ks], 'l1', 's1'), ('the limit', [d['limit']] * len(ks), 'l2', 's2')], 'number of waves (each step doubles)', 'speedup', 1, 2, [1, 1.25, 1.5, 1.75, 2],
                       xlog=True, xticks=ks, fmt=lambda v: f'{v:.2f}' if v % 1 else f'{v:.0f}', right=170)


json.dump({'plan': plan(), 'speed': speed()}, open(os.path.join(HERE, 'results', 'figs_part8.json'), 'w'), indent=1)
print('2 figures')
