"""Figures for Part 7. Writes results/figs_part7.json. Numbers: results/v41_part7_passes.json."""
import json, os
from figlib import svg, text, bar_path
from testlib import load

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = {'many': 'four walks (V4)', 'two': 'two walks', 'single': 'one walk (V4.1)'}


def traffic():
    d = load('v41_part7_passes'); b = [text(20, 28, 'Numbers moved for one token and one block, in units of d, for 4 streams', 't-title')]
    for i, k in enumerate(('many', 'two', 'single')):
        y, r, w = 50 + i * 58, d[k]['read'], d[k]['write']
        b += [text(170, y + 22, NAME[k], 't-strong', 'end'), f'<g class="mark"><title>{r}d read, {w}d written</title><rect class="s1" x="182" y="{y}" width="{r * 23}" height="32" rx="3"/><rect class="s2" x="{184 + r * 23}" y="{y}" width="{w * 23 - 2}" height="32" rx="3"/></g>', text(194 + (r + w) * 23, y + 22, f'{r + w}d', 't-strong')]
    b += ['<rect class="s1" x="182" y="226" width="12" height="12" rx="2"/>', text(200, 237, 'read', 't-note'), '<rect class="s2" x="270" y="226" width="12" height="12" rx="2"/>', text(288, 237, 'written', 't-note')]
    return svg(720, 250, '; '.join(f"{NAME[k]}: {d[k]['read']}d read and {d[k]['write']}d written" for k in d if k in NAME), b)


def clock():
    d = load('v41_part7_passes'); b = [text(20, 28, 'Time with 12 threads on a laptop, for 1,024 tokens', 't-title')]; k = 400 / d['many']['ms12']
    for i, n in enumerate(('many', 'two', 'single')):
        y = 46 + i * 44; w = d[n]['ms12'] * k; b += [text(170, y + 19, NAME[n], 't-strong', 'end'), f'<g class="mark"><title>{d[n]["ms12"]:.2f} ms</title><path class="{"s1" if n == "single" else "s2"}" d="{bar_path(182, y, w, 26, True)}"/></g>', text(192 + w, y + 19, f"{d[n]['ms12']:.2f} ms", 't-strong')]
    return svg(720, 184, '; '.join(f"{NAME[n]}: {d[n]['ms12']:.2f} ms" for n in ('many', 'two', 'single')), b)


json.dump({'traffic': traffic(), 'clock': clock()}, open(os.path.join(HERE, 'results', 'figs_part7.json'), 'w'), indent=1)
print('2 figures')
