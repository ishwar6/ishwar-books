"""Figures for Part 13. Writes results/figs_part13.json. Numbers: results/v41_part13_wait.json."""
import json, os
from figlib import svg, text
from testlib import load
from v41_part13_wait import SLOTS

HERE = os.path.dirname(os.path.abspath(__file__)); D = load('v41_part13_wait')


def busy():
    b = [text(20, 24, 'Places in use, of 256, while time goes on (one run of our simulation)', 't-title')]; X, Y = lambda i: 56 + i / 240 * 470, lambda v: 236 - v / SLOTS * 180
    b += [f'<line class="grid" x1="56" x2="526" y1="{Y(v):.0f}" y2="{Y(v):.0f}"/>' + text(50, Y(v) + 4, str(v), 't-tick', 'end') for v in (0, 64, 128, 192, 256)] + [text(X(i * 4), 254, f'{i},000' if i else '0', 't-tick', 'middle') for i in (0, 20, 40, 60)] + [text(290, 274, 'ticks (one tick is one token for each place in use)', 't-note', 'middle')]
    for n, c, t, y in (('wait for all', 'l4', 'wait for all', 232), ('full batch', 'l3', 'a full batch', 212), ('whole group', 'l2', 'a whole group', 178), ('any 8 answers', 'l1', 'any 8 answers', 60)):
        v = D['rules'][n]['line']; b += [f'<polyline class="{c}" points="' + ' '.join(f'{X(i):.1f},{Y(q):.1f}' for i, q in enumerate(v)) + '"/>', f'<rect class="s{c[1]}" x="540" y="{y - 9}" width="12" height="12" rx="2"/>', text(558, y + 2, t, 't-strong')]
    return svg(700, 284, 'Waiting for all: the number falls from 128 to almost zero again and again. Full batch and whole group: it falls from 256 and stays far below. Any 8 answers: it stays near 256.', b)


def bias():
    b = [text(20, 24, 'Average length of the answers in each training step (10 runs)', 't-title')]; X, Y = lambda i: 62 + i / 29 * 470, lambda v: 232 - v / 4500 * 180
    b += [f'<line class="grid" x1="56" x2="536" y1="{Y(v):.0f}" y2="{Y(v):.0f}"/>' + text(50, Y(v) + 4, f'{v:,}', 't-tick', 'end') for v in (0, 1500, 3000, 4500)] + [text(X(i - 1), 250, str(i), 't-tick', 'middle') for i in (1, 10, 20, 30)] + [text(297, 270, 'training step', 't-note', 'middle'), f'<line class="base-line" x1="56" x2="536" y1="{Y(D["true"]):.1f}" y2="{Y(D["true"]):.1f}"/>', text(544, Y(D['true']) + 4, 'true average', 't-note')]
    v = D['rules']['any 8 answers']['curve']; b.append('<polyline class="l1" points="' + ' '.join(f'{X(i):.1f},{Y(q):.1f}' for i, q in enumerate(v)) + '"/>'); b += [f'<circle class="s1" cx="{X(i):.1f}" cy="{Y(q):.1f}" r="3"><title>step {i + 1}: {q:,.0f} tokens</title></circle>' for i, q in enumerate(v)]
    return svg(700, 280, f'The first step has answers of only {v[0]:,.0f} tokens on average. After some steps the line comes near the true average of {D["true"]:,.0f}.', b)


json.dump({'busy': busy(), 'bias': bias()}, open(os.path.join(HERE, 'results', 'figs_part13.json'), 'w'), indent=1)
print('2 figures')
