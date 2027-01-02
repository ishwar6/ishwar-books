"""The chart of the one-page summary. Writes results/figs_parts.json. Numbers: results/v41_part1_room.json and Table 3 in v41_part14_tables.py."""
import json, os
from figlib import svg, text
from testlib import load
from v41_part14_tables import T3

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = (('DeepSWE v1.1', 'DeepSWE'), ('Terminal-Bench 2.1', 'Terminal-Bench 2.1'), ('Terminal-Bench 4.0', 'Terminal-Bench 4.0'), ('GPQA Diamond', 'GPQA Diamond'))


def chart():
    m = load('v41_part1_room')['bytes']; b = [text(20, 26, 'Bytes of memory for each token: less is better', 't-title')]; y = 42
    def pair(name, old, new, top, unit):
        nonlocal y
        b.append(text(20, y + 12, name, 't-note')); y += 20
        for v, c, who in ((old, 's2', 'V4-Flash'), (new, 's1', 'V4.1-Flash')):
            w = v / top * 320; b.extend([f'<g class="mark"><title>{who}, {name}: {v:,.10g}{unit}</title><rect class="{c}" x="20" y="{y}" width="{w:.1f}" height="16" rx="3"/></g>', text(28 + w, y + 13, f'{v:,.10g}{unit}' if unit == '' else f'{v:.1f}%', 't-strong')]); y += 19
        y += 14
    pair('memory', int(m['V4-Flash']), int(m['V4.1-Flash']), 3514, '')
    y += 28; b.append(text(20, y - 16, 'Tests in percent: more is better', 't-title'))
    for key, name in TESTS: pair(name, T3[key][5], T3[key][6], 100, '%')
    b += [f'<rect class="s2" x="20" y="{y + 2}" width="12" height="12" rx="2"/>', text(38, y + 13, 'V4-Flash', 't-note'), f'<rect class="s1" x="130" y="{y + 2}" width="12" height="12" rx="2"/>', text(148, y + 13, 'V4.1-Flash', 't-note')]
    return svg(440, y + 26, 'Memory for each token: 3,514 bytes for V4-Flash, 890 for V4.1-Flash. ' + ' '.join(f'{n}: {T3[k][5]} and {T3[k][6]} percent.' for k, n in TESTS), b).replace('<svg ', '<svg class="fits" ', 1)


json.dump({'chart': chart()}, open(os.path.join(HERE, 'results', 'figs_parts.json'), 'w'), indent=1)
print('1 figure')
