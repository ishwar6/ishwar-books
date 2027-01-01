"""Figures for Part 1. Writes results/figs_part1.json (key -> svg string). CSS classes only, no colours.
Numbers: results/v32_part1_{pairs,cut,pick}.json, and the paper's introduction."""
import json, os
from figlib import svg, text, box, arrow, esc, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part1_{n}.json')))
F = {}


def paper_map():
    b = [text(20, 28, 'The whole paper in one picture', 't-title')]
    for x, t in ((20, 'The problem'), (262, 'The answer'), (504, 'Where we read it')):
        b.append(text(x, 62, t, 't-strong'))
    rows = [(['Long texts cost', 'too much to read'], ['Sparse attention', 'read 2,048 tokens'], ['Parts 2 to 5', '§2']),
            (['Too little practice', 'after pre-training'], ['More RL, kept stable', 'over 10% of the cost'], ['Parts 6 and 7', '§3.1']),
            (['Weak at using tools', 'in new situations'], ['Practice worlds', '1,827 of them'], ['Parts 8 and 9', '§3.2'])]
    for i, row in enumerate(rows):
        y = 78 + i * 92
        for j, (lines, cls) in enumerate(zip(row, ('box', 'box-on', 'box-2'))):
            x = 20 + j * 242
            b.append(box(x, y, 196, 66, cls, 8))
            b.append(text(x + 98, y + 28, lines[0], 't-node', 'middle'))
            b.append(text(x + 98, y + 48, lines[1], 't-muted', 'middle'))
            if j:
                b.append(arrow(x - 44, y + 33, x - 3, y + 33, on=True))
    b.append(text(20, 372, 'Results: Part 10. Speciale, long searches and the limits: Part 11.', 't-muted'))
    return svg(720, 388, 'Three rows. Long texts cost too much: sparse attention, Parts 2 to 5. Too little practice after pre-training: '
               'more reinforcement learning, Parts 6 and 7. Weak at using tools: 1,827 practice worlds, Parts 8 and 9.', b)


def pairs():
    d = [r for r in load('pairs')['pairs']]
    return lines_chart(720, 330, 'Pairs compared against text length. Full attention rises to 8.59 billion pairs at 131,072 tokens. Reading at most 2,048 tokens each rises to 0.27 billion.',
                       [r[0] for r in d], [('full', [r[1] / 1e9 for r in d], 'l2', 's2'), ('2,048 each', [r[2] / 1e9 for r in d], 'l1', 's1')],
                       'tokens in the text', 'billions of pairs', 0, 9, [0, 3, 6, 9], xticks=[16384, 65536, 131072], fmt=lambda v: f'{v:.2f}' if v % 1 else f'{v:.0f}')


def cut():
    d = load('cut'); ks = [int(k) for k in d['cut']]
    col = lambda i: [d['cut'][str(k)][i] for k in ks]
    return lines_chart(720, 380, 'Prediction loss against the number of tokens read, for four ways to choose them. The best tokens stay near 2.35 from 64 tokens on. Recent tokens with the first one fall from 3.66 to 2.51, recent tokens alone from 6.30 to 3.85, random tokens from 8.69 to 5.89.',
                       ks, [('random', col(3), 'l4', 's4'), ('recent', col(1), 'l2', 's2'), ('recent + first', col(2), 'l3', 's3'), ('best', col(0), 'l1', 's1')],
                       'k, the number of earlier tokens each token may read', 'loss (lower is better)', 2, 9, [2, 4, 6, 8], xlog=True, fmt=lambda v: f'{v:.2f}' if v % 1 else f'{v:.0f}', right=200)


def pick():
    d = load('pick'); top = max(d['share']); x, y, b = 20, 62, [text(20, 28, 'What the model reads to write the next word', 't-title')]
    for i, (w, s) in enumerate(zip(d['words'], d['share'])):
        t = w.strip() or w; wd = 10 + 8.6 * len(t)
        if x + wd > 700:
            x, y = 20, y + 42
        edge = i in (0, len(d['words']) - 1)
        b.append(f'<g class="mark"><title>{esc(t)}: ' + ('left out of this picture' if edge else f'{s:.1%}') + '</title>'
                 + (f'<rect class="cell-masked" x="{x:.1f}" y="{y - 20}" width="{wd:.1f}" height="30" rx="4"/>' if edge else
                    f'<rect class="cell" x="{x:.1f}" y="{y - 20}" width="{wd:.1f}" height="30" rx="4" style="fill-opacity:{max(0.04, s / top * 0.55):.3f}"/>') + '</g>')
        b.append(text(x + wd / 2, y, t, 't-node', 'middle')); x += wd + 4
    b.append(box(x, y - 20, 62, 30, 'box-on', 4)); b.append(text(x + 31, y, 'te ?', 't-node', 'middle'))
    b.append(text(20, y + 44, 'Stronger colour: more attention. The first and the last token are left out.', 't-muted'))
    return svg(720, y + 60, 'The sentence about the silver key, each word shaded by how much attention it gets. The strongest are teapot near the start, and the words inside the at the end.', b)


F = {'map': paper_map(), 'pairs': pairs(), 'cut': cut(), 'pick': pick()}
json.dump(F, open(os.path.join(HERE, 'results', 'figs_part1.json'), 'w'), indent=1)
print(len(F), 'figures')
