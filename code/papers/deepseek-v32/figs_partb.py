"""Figures for the background page. Writes results/figs_partb.json. Numbers: results/v32_partb_prices.json."""
import json, os
from figlib import svg, text, bar_path, box

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = json.load(open(os.path.join(HERE, 'results', 'v32_partb_prices.json')))['rows']


def prices():
    b = [text(20, 24, 'One day of our example agent, in dollars', 't-title')]
    for i, (c, n) in enumerate((('s4', 'cached input, 18M tokens'), ('s2', 'new input, 2M'), ('s1', 'output, 1M'))):
        x = (20, 236, 356)[i]; b += [box(x, 40, 12, 12, c, 2), text(x + 18, 51, n)]
    for k, (date, name, hit, miss, out, total) in enumerate(ROWS):
        y, x = 72 + k * 50, 176
        b += [text(166, y + 12, name, 't-note', 'end'), text(166, y + 30, date, 't-tick', 'end')]
        for v, c, t in ((18 * hit, 's4', 'cached input'), (2 * miss, 's2', 'new input'), (out, 's1', 'output')):
            w = v * 105
            b.append(f'<g class="mark"><title>{name}, {t}: ${v:.2f}</title><rect class="{c}" x="{x:.1f}" y="{y}" width="{max(w - 2, 1):.1f}" height="28" rx="2"/></g>'); x += w
        b.append(text(x + 8, y + 19, f'${total:.2f}', 't-note'))
    return svg(680, 326, 'Stacked bars. V3 2.90 dollars, V3.1 4.06, V3.2-Exp 1.48, V4-Flash 1.06, V4.1-Flash at peak 1.91.', b)


json.dump({'prices': prices()}, open(os.path.join(HERE, 'results', 'figs_partb.json'), 'w'), indent=1)
print('1 figure')
