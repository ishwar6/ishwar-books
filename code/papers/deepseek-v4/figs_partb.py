"""Figures for the background page. Numbers: results/v4_partb_prices.json."""
import json, os
from figlib import svg, text, bar_path

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, 'results', 'v4_partb_prices.json')))['rows']


def prices():
    b = [text(20, 28, 'One day of our example agent, in dollars, at list prices', 't-title')]
    for i, (date, name, *_, bill) in enumerate(R):
        y = 50 + i * 44
        b += [text(206, y + 13, name, 't-note', 'end'), text(206, y + 30, date, 't-muted', 'end'),
              f'<path class="{"s2" if i == 0 else "s1"}" d="{bar_path(220, y, max(4, 42 * bill), 28, True)}"/>', text(228 + 42 * bill, y + 19, f'${bill:.2f}', 't-strong')]
    return svg(720, 280, 'Bars, at list prices. V3.2 1.48 dollars, V4-Flash 1.06, V4-Flash after the cache cut 0.61, V4-Pro 9.57, V4-Pro after the cut 7.22.', b)


json.dump({'prices': prices()}, open(os.path.join(HERE, 'results', 'figs_partb.json'), 'w'), indent=1)
print('1 figure')
