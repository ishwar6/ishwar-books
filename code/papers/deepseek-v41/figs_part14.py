"""Figures for Part 14. Writes results/figs_part14.json. Numbers: the tables in v41_part14_tables.py."""
import json, os
from figlib import svg, text
from v41_part14_tables import T1, T3, T4

HERE = os.path.dirname(os.path.abspath(__file__))


def base():
    r = sorted(((c - b, n) for n, (_, b, c) in T1.items()), reverse=True); b_ = [text(20, 24, 'V4.1-Flash against V4-Pro before post-training, in points', 't-title')]; X = lambda v: 480 + v * 24
    b_.append(f'<line class="axis" x1="480" x2="480" y1="36" y2="{44 + 21 * len(r)}"/>')
    for i, (d, n) in enumerate(r):
        y = 44 + i * 21; b_ += [text(20, y + 12, n, 't-tick'), f'<g class="mark"><title>{n}: {d:+.1f}</title><rect class="{"s1" if d > 0 else "s2"}" x="{min(X(d), 480):.1f}" y="{y}" width="{abs(d) * 24:.1f}" height="15" rx="2"/></g>', text(X(d) + (5 if d > 0 else -5), y + 12, f'{d:+.1f}', 't-tick', 'start' if d > 0 else 'end')]
    return svg(640, 54 + 21 * len(r), 'Four tests are higher for V4.1-Flash, by 0.4 to 2.6 points. Twelve are lower, from 0.8 to 12.9 points. The largest gap is SimpleQA.', b_)


def coats():
    b = [text(20, 24, 'DeepSWE: one model in eight frameworks, and seven models in one table', 't-title')]; X = lambda v: 60 + (v - 50) / 30 * 600
    b += [f'<line class="grid" x1="{X(v):.0f}" x2="{X(v):.0f}" y1="48" y2="190"/>' + text(X(v), 208, f'{v}%', 't-tick', 'middle') for v in (50, 55, 60, 65, 70, 75, 80)] + [text(60, 66, 'V4.1-Flash with eight frameworks (Table 4)', 't-note'), text(60, 138, 'seven models, each with the framework of Table 3', 't-note')]
    b += [f'<circle class="s1 ring" cx="{X(v):.1f}" cy="90" r="7"><title>{v}%</title></circle>' for v in T4['DeepSWE v1.1']] + [f'<circle class="{"s1" if i == 6 else "s2"} ring" cx="{X(v):.1f}" cy="162" r="7"><title>{v}%</title></circle>' for i, v in enumerate(T3['DeepSWE v1.1'])]
    return svg(700, 220, 'The eight frameworks spread from 65.5 to 74.2 percent. The seven models spread from 54.4 to 74.2, and five of them lie between 66.9 and 74.2.', b)


json.dump({'base': base(), 'coats': coats()}, open(os.path.join(HERE, 'results', 'figs_part14.json'), 'w'), indent=1)
print('2 figures')
