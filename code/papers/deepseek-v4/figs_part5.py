"""Figures for Part 5. Writes results/figs_part5.json. CSS classes only. Numbers: results/v4_part5_{pool,bias}.json and the settings of V4-Pro."""
import json, math, os
from figlib import svg, text, box, bar_path, arrow

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v4_part5_{n}.json')))


def compare():
    b = [text(20, 28, 'The two kinds of attention at a million tokens (V4-Pro)', 't-title')]
    for x, t, cls, rows in ((20, 'CSA, 30 layers', 'box-1', ('262,144 cards, one per 4 tokens', 'a scorer rates all of them', 'reads at most 1,024 cards', 'and the newest 128 tokens')),
                            (375, 'HCA, 31 layers', 'box-2', ('8,192 cards, one per 128 tokens', 'no scorer', 'the last token reads all 8,192', 'and the newest 128 tokens'))):
        b.append(text(x, 62, t, 't-strong'))
        for i, r in enumerate(rows):
            b += [box(x, 76 + i * 56, 325, 42, cls if i != 3 else 'box', 6), text(x + 162, 97 + i * 56, r, 't-node', 'middle')]
    return svg(720, 312, 'CSA has 262,144 cards, one per 4 tokens, a scorer, and reads at most 1,024 cards. HCA has 8,192 cards, one per 128 tokens, and no scorer. Its last token reads all of them. Both read the newest 128 tokens.', b)


def pool():
    d = load('pool'); b = [text(20, 28, 'Loss on 64 tokens (lower is better)', 't-title')]
    for i, (k, t, c) in enumerate((('all', 'everything', 's3'), ('4', 'first + newest 128 + averages of 4', 's1'), ('128', 'first + newest 128 + averages of 128', 's2'), ('0', 'only the first + newest 128', 's4'))):
        v, y = d[k][1], 48 + i * 44
        b += [text(278, y + 19, t, 't-note', 'end'), f'<path class="{c}" d="{bar_path(290, y, 130 * v, 30, True)}"/>', text(300 + 130 * v, y + 20, f'{v:.3f}', 't-strong')]
    return svg(720, 234, 'Loss 2.430 with everything. The other three always keep the first entry and the newest 128: 2.785 with averages of 4, 2.802 with averages of 128, and 2.802 with nothing more.', b)


def rope():
    b = [text(20, 28, 'Turning with the position, and turning back', 't-title')]
    for cx, t, deg, cls in ((120, 'entry at position 3', 90, 'l2'), (360, 'question at position 5', 150, 'l1'), (600, 'after turning back', -60, 'l3')):
        b += [f'<circle class="axis" fill="none" cx="{cx}" cy="140" r="78"/>', f'<line class="{cls}" x1="{cx}" y1="140" x2="{cx + 78 * math.cos(math.radians(deg)):.1f}" y2="{140 - 78 * math.sin(math.radians(deg)):.1f}"/>',
              text(cx, 244, t, 't-note', 'middle'), text(cx, 268, f'{deg}°'.replace('-', '−'), 't-strong', 'middle')]
    b += [text(240, 146, '−', 't-strong', 'middle'), text(480, 146, '→', 't-strong', 'middle')]
    return svg(720, 284, 'Three dials. The entry at position 3 is turned by 90 degrees. The question stands at 150 degrees. After turning back, 60 degrees are left in the negative direction: only the distance of 2.', b)


json.dump({'compare': compare(), 'pool': pool(), 'rope': rope()}, open(os.path.join(HERE, 'results', 'figs_part5.json'), 'w'), indent=1)
print('3 figures')
