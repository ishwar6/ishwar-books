"""Figures for Part 1. Writes results/figs_part1.json. Numbers: results/v41_part1_{room,flops}.json."""
import json, math, os
from figlib import svg, text, box, arrow, lines_chart
from testlib import load

HERE = os.path.dirname(os.path.abspath(__file__))


def flops():
    d = load('v41_part1_flops')
    return lines_chart(720, 320, 'Work for one written token, in billions of small calculations, against the length of the text. V4-Flash rises from 16 to 60. V4.1-Flash rises from 20 to 25.6. The lines cross near 100 thousand tokens.', d['K'],
                       [('V4-Flash', d['V4-Flash'], 'l2', 's2'), ('V4.1-Flash', d['V4.1-Flash'], 'l1', 's1')], 'tokens in the context, in thousands', 'GFLOPs for one token', 0, 60, [0, 20, 40, 60], xlog=True, fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}', right=160)


def parts():
    rows = [('Who stores?', '4 layers store, 34 borrow, 2 need no list', 'Part 4'), ('How precisely?', '4 bits for each number', 'Part 6'), ('What goes to disk?', 'no windows, they are computed again', 'Part 5'), ('Who reads?', 'mostly the lower half of the model', 'Part 3')]
    b = [text(20, 28, 'Four questions, four answers', 't-title')]
    for i, (q, a, p) in enumerate(rows):
        y = 46 + i * 54
        b += [box(20, y, 210, 42, 'box-2'), text(125, y + 26, q, 't-strong', 'middle'), arrow(234, y + 21, 258, y + 21), box(262, y, 384, 42, 'box-1'), text(454, y + 26, a, 't-strong', 'middle'), text(660, y + 26, p, 't-note')]
    return svg(720, 270, 'Who stores? 4 layers store, 34 borrow, 2 need no list: Part 4. How precisely? 4 bits for each number: Part 6. What goes to disk? No windows, they are computed again: Part 5. Who reads? Mostly the lower half of the model: Part 3.', b)


json.dump({'flops': flops(), 'parts': parts()}, open(os.path.join(HERE, 'results', 'figs_part1.json'), 'w'), indent=1)
print('2 figures')
