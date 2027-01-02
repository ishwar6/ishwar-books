"""Figures for Part 7. Writes results/figs_part7.json. CSS classes only. Numbers: equation 28, results/v4_part7_{schulz,train}.json."""
import json, os
from figlib import svg, text, box, arrow, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v4_part7_{n}.json')))
FAST, CALM = (3.4445, -4.7750, 2.0315), (2, -1.5, .5)
step = lambda s, a, b, c: a * s + b * s ** 3 + c * s ** 5


def steps():
    out = []
    for s in (.5, .05, .001):
        v = [s]
        for k in range(10): v.append(step(v[-1], *(FAST if k < 8 else CALM)))
        out.append((f'start {s:g}', v, f'l{len(out) + 1}', f's{len(out) + 1}'))
    return lines_chart(720, 320, 'Three singular values, 0.5, 0.05 and 0.001, over ten steps. The fast steps bring them up, and after the two calm steps all are very close to 1.', list(range(11)), out,
                       'step (the last two are the calm ones)', 'singular value', 0, 1.3, [0, .5, 1], fmt=lambda v: f'{v:.2f}' if v % 1 else f'{v:.0f}', right=150)


def flow():
    b = [text(20, 28, 'One step of Muon, for one matrix', 't-title')]
    cells = [('gradient', 'line 3', 'box'), ('momentum', 'line 4', 'box'), ('all directions', '~ equal, line 5', 'box-on'), ('size 0.18', 'line 6', 'box-2'), ('take the step', 'line 7', 'box-3')]
    for i, (a, c, cls) in enumerate(cells):
        x = 20 + i * 140
        b += [box(x, 48, 118, 62, cls, 8), text(x + 59, 70, a, 't-node', 'middle'), text(x + 59, 96, c, 't-muted', 'middle')]
        if i: b.append(arrow(x - 20, 79, x - 3, 79, on=True))
    return svg(720, 128, 'Five boxes in a row: gradient, momentum, all directions about equal, size 0.18, take the step.', b)


def train():
    d = load('train')['best']; mean = lambda k: [sum(c) / len(c) for c in zip(*d[k]['runs'])]
    a, m = mean('AdamW'), mean('Muon')
    return lines_chart(720, 320, f'Loss of a small model on held-out text over 600 steps. AdamW alone ends at {a[-1]:.3f}, Muon with AdamW for the rest at {m[-1]:.3f}.', [100, 200, 300, 400, 500, 600],
                       [('AdamW', a, 'l2', 's2'), ('Muon', m, 'l1', 's1')], 'training steps', 'loss', 1.4, 2.6, [1.4, 1.8, 2.2, 2.6], fmt=lambda v: f'{v:.2f}' if v % 1 else f'{v:.0f}', right=150)


json.dump({'steps': steps(), 'flow': flow(), 'train': train()}, open(os.path.join(HERE, 'results', 'figs_part7.json'), 'w'), indent=1)
print('3 figures')
