"""Figures for Part 2. Writes results/figs_part2.json. CSS classes only, no colours.
Numbers: results/v32_part2_speed.json and results/v32_part2_real.json; sizes from DeepSeek's config_671B_v3.2.json."""
import json, os
from figlib import svg, text, box, arrow, bar_path, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part2_{n}.json')))


def node(x, y, w, h, a, c, cls='box'):
    return [box(x, y, w, h, cls, 8), text(x + w / 2, y + h / 2 - 3, a, 't-node', 'middle'), text(x + w / 2, y + h / 2 + 15, c, 't-muted', 'middle')]


def flow():
    b = [text(20, 28, 'How one score is made', 't-title')]
    b += node(20, 60, 150, 56, 'this token', 'it asks') + node(20, 226, 150, 56, 'an earlier token', 'it is judged')
    b += node(226, 44, 160, 50, '64 questions', '128 numbers each', 'box-1') + node(226, 112, 160, 50, '64 weights', 'trust in each head', 'box-2')
    b += node(226, 229, 160, 50, '1 key', '128 numbers', 'box-3')
    b += [arrow(170, 80, 223, 70, True), arrow(170, 98, 223, 134, True), arrow(170, 254, 223, 254, True)]
    b += node(440, 160, 120, 56, 'compare', 'dot product') + [arrow(386, 72, 470, 157, True), arrow(386, 250, 470, 219, True)]
    b += node(590, 160, 110, 56, 'ReLU', 'below 0 is 0') + [arrow(560, 188, 587, 188, True)]
    b += node(590, 254, 110, 56, 'one score', 'weights, added', 'box-on') + [arrow(645, 216, 645, 251, True)]
    b += ['<path class="path" d="M386,137 C600,90 760,110 730,210 C726,240 716,262 703,276" fill="none" style="fill:none" marker-end="url(#ah-on)"/>']
    return svg(740, 330, 'The token that asks makes 64 questions and 64 weights. An earlier token makes one key. Each question is compared with the key, '
               'ReLU turns negative results into zero, and the weights add the results up into one score.', b)


def speed():
    d = load('speed')['rows']
    return lines_chart(720, 330, 'Time for one new token in one layer. Reading everything takes 1.23, 1.88 and 10.80 milliseconds at 8,192, 32,768 and 131,072 tokens. Scoring, picking and reading 2,048 takes 0.67, 1.04 and 2.03.',
                       [r[0] for r in d], [('read all', [r[1] for r in d], 'l2', 's2'), ('score, then read', [r[3] for r in d], 'l1', 's1')],
                       'tokens to look back at', 'milliseconds', 0, 12, [0, 4, 8, 12], fmt=lambda v: f'{v:.2f}' if v % 1 else f'{v:.0f}', right=200)


def picks():
    d = load('real'); i = d['layers'].index(12); r = d['rows']
    rows = [('best possible', 's3'), ('indexer with ReLU', 's1'), ('indexer without ReLU', 's1'), ('recent + first', 's2'), ('random', 's4')]
    b = [text(20, 28, 'Share of the attention that the 64 picked tokens hold', 't-title')]
    for n, (k, c) in enumerate(rows):
        y, v = 52 + n * 42, r[k][i]
        b += [text(184, y + 18, k, 't-note', 'end'), f'<path class="{c}" d="{bar_path(196, y, 430 * v, 26, True)}"/>', text(204 + 430 * v, y + 18, f'{v:.1%}', 't-strong')]
    b.append(text(20, 282, 'Layer 12 of Qwen2.5-0.5B, on 6 texts that the indexer never saw in training.', 't-muted'))
    return svg(720, 298, 'Bars. Best possible 85.6%, indexer with ReLU 84.9%, indexer without ReLU 84.5%, recent plus first 80.1%, random 8.6%.', b)


F = {'flow': flow(), 'speed': speed(), 'picks': picks()}
json.dump(F, open(os.path.join(HERE, 'results', 'figs_part2.json'), 'w'), indent=1)
print(len(F), 'figures')
