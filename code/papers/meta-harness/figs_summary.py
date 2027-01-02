"""The result chart of the summary page, from numbers printed in Tables 2, 6 and 7. Writes results/figs_s.json."""
import json, os
from figlib import bar_path, svg, text
ROWS = [('Text classification', 'ACE', 40.9, 48.6), ('Olympiad math', 'no look-up', 34.1, 38.8), ('Terminal, Opus 4.6', 'Terminus-KIRA', 74.7, 76.4), ('Terminal, Haiku 4.5', 'Goose', 35.5, 37.6)]
b, W = [], 300
for i, (name, rival, a, c) in enumerate(ROWS):
    y = 20 + i * 84
    b.append(text(16, y + 12, name, 't-title'))
    for j, (lab, v, cls) in enumerate(((rival, a, 's1'), ('found', c, 's3'))):
        yy = y + 22 + j * 24
        b += [text(122, yy + 14, lab, 't-note', 'end'), f'<path class="{cls}" d="{bar_path(130, yy, v / 100 * W, 18, True)}"/>', text(136 + v / 100 * W, yy + 14, f'{v:.1f}%' + (f'  (+{c - a:.1f})' if j else ''), 't-note')]
json.dump({'s_results': svg(520, 20 + 84 * len(ROWS), 'Pairs of bars. ' + ' '.join(f'{n}: {r} {a}, found {c} percent.' for n, r, a, c in ROWS), b)},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'figs_s.json'), 'w'))
