"""Figures for Part 7. Writes results/figs_part7.json. CSS classes only, no colours. Numbers: results/v32_part7_*.json."""
import json, math, os
from figlib import svg, text, box, arrow, bar_path, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part7_{n}.json')))


def node(x, y, w, h, a, c='', cls='box'):
    return [box(x, y, w, h, cls, 8), text(x + w / 2, y + h / 2 + (-3 if c else 5), a, 't-node', 'middle')] + ([text(x + w / 2, y + h / 2 + 15, c, 't-muted', 'middle')] if c else [])


def decide():
    b = [text(20, 28, 'Which answers stay in the lesson?', 't-title')]
    b += node(20, 60, 150, 60, 'one answer', 'all its tokens') + [arrow(170, 90, 206, 90, True)]
    b += node(210, 60, 190, 60, 'was it a bad answer?', 'advantage below 0', 'box-1') + [arrow(400, 90, 446, 90, True), text(423, 80, 'yes', 't-note', 'middle')]
    b += node(450, 60, 220, 60, 'has the model moved away?', 'drift above the limit', 'box-2') + [arrow(560, 120, 560, 176, True), text(572, 152, 'yes', 't-note')]
    b += node(450, 180, 220, 60, 'mask 0', 'reward part off, KL stays', 'box-on') + node(210, 180, 190, 60, 'mask 1', 'it teaches as before', 'box-3')
    b += [arrow(305, 120, 305, 176, True), text(317, 152, 'no', 't-note'), arrow(480, 120, 392, 176, True), text(450, 152, 'no', 't-note')]
    return svg(690, 262, 'A flow chart. An answer is masked only if its advantage is below zero and its drift is above the limit. Every other answer keeps mask 1.', b)


def push():
    d = load('mask')['rows']
    assert [[round(v, 6) for v in r[1:]] for r in d if r[0] == 5.0] == [[0.0, -5.0]]
    T, W, H = 62, 250, 210
    Y = lambda v: T + H - v / 3 * H
    b = [text(20, 24, 'Size of the push on one token, for an advantage of size 1', 't-title')]
    for L, name, c, lines, ends, note in ((54, 'good answer', 'l1', [[(0, 0), (1.2, 1.2)], [(1.2, 0), (3, 0)]], ((1.2, 1.2), (1.2, 0)), ('no push after 1.2', 2.1, 0.22)),
                                          (390, 'bad answer', 'l2', [[(0, 0), (0.8, 0)], [(0.8, 0.8), (3, 3)]], ((0.8, 0), (0.8, 0.8)), ('no limit', 2.2, 2.75))):
        X = lambda r: L + r / 3 * W
        b.append(text(L + W / 2, 48, name, 't-strong', 'middle'))
        for v in range(4):
            b += [f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{L + W}" y2="{Y(v):.1f}"/>', text(L - 8, Y(v) + 4, v, 't-tick', 'end')]
        b.append(f'<line class="axis" x1="{L}" y1="{T + H}" x2="{L + W}" y2="{T + H}"/>')
        for v in (0, ends[0][0], 2, 3):
            b.append(text(X(v), T + H + 20, v, 't-tick', 'middle'))
        for p in lines:
            b.append(f'<polyline class="{c}" points="' + ' '.join(f'{X(x):.1f},{Y(y):.1f}' for x, y in p) + '"/>')
        b += [text(X(note[1]), Y(note[2]), note[0], 't-note', 'middle' if L < 100 else 'end'), text(L + W / 2, T + H + 42, 'ratio: new chance / old chance', 't-tick', 'middle')]
        if L > 100:
            for r, v, n, dx, dy in ((0.2, 0, '"a"', 0, -12), (2, 2, '"drawer"', 12, 14)):
                b += [f'<circle class="s2 ring" cx="{X(r):.1f}" cy="{Y(v):.1f}" r="6"/>', text(X(r) + dx, Y(v) + dy, n, 't-strong', 'middle' if not dx else 'start')]
    return svg(680, 322, 'Two small graphs. For a good answer the push grows with the ratio up to 1.2 and is then zero. For a bad answer it is zero below ratio 0.8 and then grows without a limit. The curves are for an advantage of size 1. Two dots show the ratios of answer C: a at ratio 0.2 with no push, and drawer at ratio 2 with a push of 2. With the real advantage of C, -0.25, the sizes are 0 and 0.5.', b)


def drift():
    d = load('drift'); a = d['no mask']
    top = max(max(r[1], r[2]) for r in a)
    step = 0.02 if top < 0.12 else 0.05 if top < 0.3 else 0.1 if top < 0.6 else 0.2
    ticks = [round(step * k, 2) for k in range(int(top / step) + 2)]
    lo = min(0, min(min(r[1], r[2]) for r in a)); lo = -step * math.ceil(-lo / step) if lo else 0
    return lines_chart(720, 330, 'Drift of Equation 9 while one batch of answers is used again and again. ' + 'Averages: ' + '; '.join(f'step {r[0]}: good answers {r[1]:.3f}, bad answers {r[2]:.3f}' for r in a) + '.',
                       [r[0] for r in a], [('bad answers', [r[2] for r in a], 'l2', 's2'), ('good answers', [r[1] for r in a], 'l1', 's1')],
                       'update steps on the same answers', 'drift', lo, ticks[-1], [round(lo + step * k, 2) for k in range(round(-lo / step))] + ticks, fmt=lambda v: f'{v:.2f}', right=190)


def route():
    d = load('routing')
    b = [text(20, 28, 'The same text, read in 16 bits and in 32 bits', 't-title')]
    for g, (t, v, f, top) in enumerate((('average KL over the tokens', d['kl'], lambda x: f'{x:.5f}', 0.0025), ('tokens with a ratio off by more than 1.2 times', d['far'], lambda x: f'{x:.2%}', 0.022))):
        y = 56 + g * 104
        b.append(text(20, y + 4, t, 't-note'))
        for k, (n, c) in enumerate((('routes free', 's2'), ('routes kept', 's1'))):
            yy = y + 16 + k * 30
            b += [text(124, yy + 17, n, 't-note', 'end'), f'<path class="{c}" d="{bar_path(136, yy, 440 * v[k] / top, 24, True)}"/>', text(144 + 440 * v[k] / top, yy + 17, f(v[k]), 't-strong')]
    return svg(680, 260, f'With free routes the average KL is {d["kl"][0]:.5f} and {d["far"][0]:.2%} of the tokens have a ratio off by more than 1.2 times. With kept routes: {d["kl"][1]:.5f} and {d["far"][1]:.2%}.', b)


F = {'decide': decide(), 'push': push(), 'drift': drift(), 'route': route()}
json.dump(F, open(os.path.join(HERE, 'results', 'figs_part7.json'), 'w'), indent=1)
print(len(F), 'figures')
