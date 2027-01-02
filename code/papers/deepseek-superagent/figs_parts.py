"""The chart of the one-page summary. Writes results/figs_parts.json. Numbers: the results table of the essay (§7.1)."""
import json, os
from figlib import svg, text

HERE = os.path.dirname(os.path.abspath(__file__))
# design, p50 and p95 in minutes, cache-read tokens for each run in millions
TABLE = (('Super-agent', 12.4, 15.7, 23.2), ('without pass-through', 12.6, 15.5, 31.8), ('one session, neutral', 20.4, 29.5, 6.1), ('one session, told to delegate', 13.8, 29.0, 10.8))


def chart():
    b, y = [text(20, 26, 'Minutes from a request to its result: less is better', 't-title')], 44
    for name, mid, tail, _ in TABLE:
        b.append(text(20, y + 12, name, 't-note')); y += 20
        for v, c, what in ((mid, 's1', 'middle task'), (tail, 's2', 'p95')):
            w = v / 30 * 350; b.extend([f'<g class="mark"><title>{name}, {what}: {v:.1f} minutes</title><rect class="{c}" x="20" y="{y}" width="{w:.1f}" height="16" rx="3"/></g>', text(28 + w, y + 13, f'{v:.1f}', 't-strong')]); y += 19
        y += 14
    b += [f'<rect class="s1" x="20" y="{y + 2}" width="12" height="12" rx="2"/>', text(38, y + 13, 'middle task', 't-note'), f'<rect class="s2" x="150" y="{y + 2}" width="12" height="12" rx="2"/>', text(168, y + 13, 'p95', 't-note')]
    return svg(440, y + 26, 'Middle task and p95 in minutes. ' + ' '.join(f'{n}: {m} and {t}.' for n, m, t, _ in TABLE), b).replace('<svg ', '<svg class="fits" ', 1)


if __name__ == '__main__':
    json.dump({'chart': chart()}, open(os.path.join(HERE, 'results', 'figs_parts.json'), 'w'), indent=1); print('1 figure')
