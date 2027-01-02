"""Figures for Part 4. Writes results/figs_part4.json. CSS classes only. Numbers: results/v4_part4_{bias,cards}.json and the settings of V4-Pro."""
import json, os
from figlib import svg, text, box, arrow, bar_path

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v4_part4_{n}.json')))


def funnel():
    rows = [('tokens in the text', 1048576, '1,048,576', 'box'), ('cards, one for every 4 tokens', 262144, '262,144', 'box-1'), ('entries read, at most: 1,024 cards and 128 recent tokens', 1152, '1,152', 'box-on')]
    b = [text(20, 28, 'V4-Pro at 1,048,576 tokens, in one CSA layer', 't-title')]
    for i, (t, n, s, cls) in enumerate(rows):
        y, w = 48 + i * 86, max(3, 520 * n / 1048576)
        b += [box(20, y, w, 34, cls, 4), text(30 + w, y + 22, s, 't-strong'), text(20, y + 54, t, 't-note')]
    return svg(720, 300, 'Three bars. 1,048,576 tokens become 262,144 cards. At most 1,152 entries are read.', b)


def bias():
    m = load('bias')['mean']; b = [text(20, 28, 'Average weight of each token on a card, from the position biases alone', 't-title')]
    for i, x in enumerate(m):
        X, h = 70 + i * 76 + (24 if i > 3 else 0), x * 1000
        b += [f'<rect class="{"s2" if i < 4 else "s1"}" x="{X}" y="{200 - h:.1f}" width="52" height="{h:.1f}" rx="3"/>', text(X + 26, 190 - h, f'{x:.1%}', 't-note', 'middle'), text(X + 26, 218, str(i + 1), 't-muted', 'middle')]
    b += [f'<line class="axis" x1="60" y1="200" x2="700" y2="200"/>', text(210, 244, 'the 4 tokens of the block before', 't-note', 'middle'), text(538, 244, 'the 4 tokens of its own block', 't-note', 'middle')]
    return svg(720, 258, 'Eight bars, all between 10.9 and 13.8 percent: average weights from the position biases of V4-Flash. Single numbers on a card differ more.', b)


def cards():
    d = load('cards'); b = [text(20, 28, 'Share of questions with the right answer', 't-title')]
    rows = [('1 plain', 'no cards', 's3'), ('4 plain', '4 facts, plain average', 's2'), ('4 learned', '4 facts, learned weights', 's1'), ('16 plain', '16 facts, plain average', 's2'), ('16 learned', '16 facts, learned weights', 's1')]
    for i, (k, t, c) in enumerate(rows):
        v, y = sum(d[k]) / len(d[k]), 48 + i * 42
        b += [text(208, y + 19, t, 't-note', 'end'), f'<path class="{c}" d="{bar_path(220, y, max(3, 390 * v), 28, True)}"/>', text(230 + 390 * v, y + 19, f'{v:.1%}', 't-strong')]
    b.append(text(220, 272, 'pure luck: 3.1%', 't-muted'))
    return svg(720, 284, 'Right answers: 100% with no cards. With 4 facts on a card, 28.5% for a plain average and 52.2% for learned weights. With 16 facts, 11.6% and 10.7%.', b)


json.dump({'funnel': funnel(), 'bias': bias(), 'cards': cards()}, open(os.path.join(HERE, 'results', 'figs_part4.json'), 'w'), indent=1)
print('3 figures')
