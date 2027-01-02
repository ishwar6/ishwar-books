"""Figures for Part 6. Writes results/figs_part6.json. Numbers: the format itself and results/v41_part6_fp4.json."""
import json, os
from figlib import svg, text
from testlib import load

HERE = os.path.dirname(os.path.abspath(__file__))


def ruler():
    v = [0, .5, 1, 1.5, 2, 3, 4, 6]; b = [text(20, 28, 'All sizes that a number of 4 bits can have. The sign comes on top', 't-title')]; X = lambda a: 50 + a * 103
    b.append(f'<line class="axis" x1="50" y1="100" x2="{X(6) + 10}" y2="100"/>')
    for a in v: b += [f'<circle class="s1" cx="{X(a):.0f}" cy="100" r="8"/>', text(X(a), 80, f'{a:g}', 't-strong', 'middle')]
    b += [f'<circle class="s2" cx="{X(5.1):.0f}" cy="100" r="5"/>', text(X(5.1), 128, '5.1 becomes 6', 't-note', 'middle'), f'<circle class="s2" cx="{X(2.4):.0f}" cy="100" r="5"/>', text(X(2.4), 128, '2.4 becomes 2', 't-note', 'middle'), text(50, 156, 'close together near zero, far apart near 6', 't-note')]
    return svg(720, 170, 'A line with the sizes 0, 0.5, 1, 1.5, 2, 3, 4 and 6. The value 5.1 becomes 6, and 2.4 becomes 2.', b)


def loss():
    d = load('v41_part6_fp4'); base = d['full']['loss']; rows = [(n, v['loss'] - base, v['bits']) for n, v in d.items() if n != 'full']
    b = [text(20, 28, 'Extra loss of a model that was not trained for a squeezed memory', 't-title')]; k = 300 / max(r[1] for r in rows)
    for i, (n, v, bits) in enumerate(rows):
        y = 48 + i * 46; w = max(1.5, v * k); b += [text(290, y + 18, n, 't-note', 'end'), f'<g class="mark"><title>{v:.4f}</title><rect class="{"s1" if "paper" in n else "s2"}" x="300" y="{y}" width="{w:.1f}" height="26" rx="3"/></g>', text(308 + w, y + 18, f'{v:+.4f}', 't-strong')]
    return svg(720, 240, '; '.join(f'{n}: {v:+.4f}' for n, v, _ in rows), b)


json.dump({'ruler': ruler(), 'loss': loss()}, open(os.path.join(HERE, 'results', 'figs_part6.json'), 'w'), indent=1)
print('2 figures')
