"""Figures for Part 1. Writes results/figs_part1.json. CSS classes only, no colours. Numbers: results/v4_part1_memory.json and the paper."""
import json, os
from figlib import svg, text, box, arrow, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, 'results', 'v4_part1_memory.json')))['rows']


def paper_map():
    b = [text(20, 28, 'The whole paper in one picture', 't-title')]
    for x, t in ((20, 'The question'), (262, 'The answer'), (504, 'Where we read it')):
        b.append(text(x, 62, t, 't-strong'))
    rows = [(['How to remember', 'a million tokens?'], ['Cards for a long text', 'CSA and HCA'], ['Parts 4, 5 and 6', '§2.3, §3.5']),
            (['How to keep many', 'layers steady?'], ['Safer shortcuts', 'mHC'], ['Part 3', '§2.2']),
            (['How to learn', 'faster?'], ['Another optimizer', 'Muon'], ['Part 7', '§2.4, §3.4.1']),
            (['How to be good', 'at many things?'], ['Many teachers', 'one student'], ['Parts 10 to 12', '§5.1, §5.2'])]
    for i, row in enumerate(rows):
        y = 78 + i * 84
        for j, (l, cls) in enumerate(zip(row, ('box', 'box-on', 'box-2'))):
            x = 20 + j * 242
            b += [box(x, y, 196, 62, cls, 8), text(x + 98, y + 21, l[0], 't-node', 'middle'), text(x + 98, y + (48 if j else 41), l[1], 't-muted' if j else 't-node', 'middle')]
            if j:
                b.append(arrow(x - 44, y + 31, x - 3, y + 31, on=True))
    b.append(text(20, 436, 'The whole machine: Part 2. Speed on the chips: Part 8. Scores: Parts 13 and 14.', 't-muted'))
    return svg(720, 452, 'Four rows. How to remember a million tokens: compressed attention, Parts 4 to 6. How to keep many layers steady: mHC, Part 3. '
               'How to learn faster: Muon, Part 7. How to be good at many things: many teachers and one student, Parts 10 to 12.', b)


def memory():
    return lines_chart(720, 310, 'KV cache of Qwen2.5-0.5B against the tokens it has read. It rises in a straight line from 12.6 to 201.3 megabytes.',
                       [r[0] for r in R], [('KV cache', [r[1] / 1e6 for r in R], 'l1', 's1')], 'tokens read so far', 'megabytes', 0, 210, [0, 50, 100, 150, 200],
                       xticks=[1024, 4096, 8192, 16384], fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}')


json.dump({'map': paper_map(), 'memory': memory()}, open(os.path.join(HERE, 'results', 'figs_part1.json'), 'w'), indent=1)
print('2 figures')
