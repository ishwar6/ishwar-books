"""Figures for Part 3. Writes results/figs_part3.json. CSS classes only. Numbers: results/v4_part3_{stack,real}.json."""
import json, math, os
from figlib import svg, text, box, arrow, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v4_part3_{n}.json')))


def step():
    """Every arrow of the calculation: both copies go into each output of B and into A, and F goes back to both copies."""
    L, M, R, Y = 30, 270, 600, (76, 166)
    b = [text(20, 28, 'One step of the residual stream, with two copies', 't-title')]
    for x, w, t, v, cls in ((L, 100, 'Before', ('10', '2'), 'box'), (M, 100, 'B: mix the copies', ('8.4', '3.6'), 'box-1'), (R, 110, 'After', ('11.4', '5.1'), 'box-on')):
        b.append(text(x, 62, t, 't-strong'))
        for y, n in zip(Y, v):
            b += [box(x, y, w, 48, cls, 8), text(x + w / 2, y + 25, n, 't-node', 'middle')]
    top, low = Y[0] + 24, Y[1] + 24
    b += [arrow(132, top - 6, 267, top - 6, on=True), arrow(132, low + 6, 267, low + 6, on=True), arrow(132, top + 4, 267, low - 6), arrow(132, low - 4, 267, top + 6),
          text(200, top - 13, '× 0.8', 't-note', 'middle'), text(200, low + 24, '× 0.8', 't-note', 'middle'), text(146, top + 32, '× 0.2', 't-note', 'middle'), text(146, low - 24, '× 0.2', 't-note', 'middle'),
          arrow(372, top, 597, top, on=True), arrow(372, low, 597, low, on=True)]
    b += [box(M, 262, 130, 56, 'box-2', 8), text(M + 65, 284, 'A: blend', 't-node', 'middle'), text(M + 65, 305, '6', 't-node', 'middle'),
          box(440, 262, 130, 56, 'box-3', 8), text(505, 284, 'the layer F', 't-node', 'middle'), text(505, 305, '3', 't-node', 'middle'),
          f'<path class="path" fill="none" d="M30 {top} H12 V302 H262"/>', arrow(258, 302, 267, 302, on=True), f'<path class="path" fill="none" d="M80 214 V278 H262"/>', arrow(258, 278, 267, 278, on=True),
          text(172, 271, '× 0.5', 't-note', 'middle'), text(172, 320, '× 0.5', 't-note', 'middle'), arrow(402, 290, 437, 290, on=True),
          f'<path class="path" fill="none" d="M570 278 H655 V222"/>', arrow(655, 226, 655, 217, on=True), text(648, 252, 'C: +1.5', 't-note', 'end'),
          f'<path class="path" fill="none" d="M570 302 H728 V{top} H718"/>', arrow(722, top, 713, top, on=True), text(720, 322, 'C: +3', 't-note', 'end')]
    return svg(744, 334, 'The copies 10 and 2 both go into each output of B, which gives 8.4 and 3.6. Both also go into A, which blends them to 6. The layer turns 6 into 3. C adds 3 to the first copy and 1.5 to the second. The new copies are 11.4 and 5.1.', b)


def growth():
    d = load('stack'); xs = [1, 10, 20, 30, 45, 61, 76, 91, 106, 122]
    return lines_chart(720, 320, 'Spectral norm of the product against the number of steps, for 200 random stacks. Free matrices: the median reaches 8.5. Constrained matrices: the largest value stays at 1.', xs,
                       [('free, median', [d['median'][x - 1] for x in xs], 'l2', 's2'), ('constrained, largest', [d['tied'][x - 1] for x in xs], 'l1', 's1')],
                       'mixing steps (two in each block)', 'spectral norm', 0, 9, [0, 1, 3, 6, 9], xticks=[1, 30, 61, 91, 122], fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}', right=210)


def spread():
    r = load('real')['rows']; xs = [1, 4, 8, 16, 24, 32, 43, 56, 70, 86]
    return lines_chart(720, 320, 'Largest and smallest entry of the product of the mixing matrices of V4-Flash, from the fixed part only. They start near 1 and 0. After 86 matrices they are 0.41 and 0.18.', xs,
                       [('largest', [r[x - 1][2] for x in xs], 'l1', 's1'), ('smallest', [r[x - 1][3] for x in xs], 'l2', 's2')],
                       'matrices multiplied', 'entry of the product', 0, 1, [0, .25, .5, .75, 1], xticks=[1, 16, 43, 70, 86], fmt=lambda v: f'{v:.2f}', right=150)


json.dump({'step': step(), 'growth': growth(), 'spread': spread()}, open(os.path.join(HERE, 'results', 'figs_part3.json'), 'w'), indent=1)
print('3 figures')
