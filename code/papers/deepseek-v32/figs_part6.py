"""Figures for Part 6. Writes results/figs_part6.json. CSS classes only, no colours.
Numbers: results/v32_part6_group.json and v32_part6_kl.json; the curves are the two gradient weights of the page."""
import json, math, os
from figlib import svg, text, box, arrow, bar_path

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part6_{n}.json')))


def node(x, y, w, h, a, c='', cls='box'):
    return [box(x, y, w, h, cls, 8), text(x + w / 2, y + h / 2 + (-3 if c else 5), a, 't-node', 'middle')] + ([text(x + w / 2, y + h / 2 + 15, c, 't-muted', 'middle')] if c else [])


def pipeline():
    b = [text(20, 28, 'From one base model to V3.2', 't-title')]
    b += node(16, 150, 112, 60, 'base model', 'with sparse attention')
    b[-1] = text(72, 195, 'sparse attention', 't-muted', 'middle')
    for i, t in enumerate(['mathematics', 'programming', 'logical reasoning', 'general agent tasks', 'agentic coding', 'agentic search', 'writing and questions']):
        y = 48 + i * 40
        b += node(186, y, 158, 30, t, cls='box-2' if i == 6 else 'box-1') + [arrow(128, 180, 183, y + 15), arrow(344, y + 15, 404, 180)]
    b += node(408, 150, 120, 60, 'one student', 'learns from their data', 'box-3') + [arrow(528, 180, 564, 180, True)]
    b += node(568, 150, 156, 60, 'one mixed RL stage', 'GRPO, all tasks at once', 'box-on')
    b += [text(265, 350, 'specialists, each trained with RL', 't-muted', 'middle'), text(646, 234, 'result: DeepSeek-V3.2', 't-note', 'middle')]
    return svg(740, 366, 'The base model with sparse attention becomes specialists: mathematics, programming, logical reasoning, general agent tasks, agentic coding and agentic search, '
               'plus writing and general questions. Their data teaches one student, and one mixed reinforcement learning stage finishes DeepSeek-V3.2.', b)


def std():
    d = load('group')['rows']
    b = [text(20, 28, 'Advantage of a right answer in a group of 16', 't-title')]
    for i, (n, a, s) in enumerate(d):
        y = 52 + i * 62
        b += [text(118, y + 27, f'{n} of 16 right', 't-note', 'end')]
        for k, (v, c) in enumerate(((a, 's1'), (s, 's2'))):
            b += [f'<path class="{c}" d="{bar_path(130, y + k * 22, 118 * v, 18, True)}"/>', text(138 + 118 * v, y + k * 22 + 14, f'{v:.2f}', 't-strong')]
    b += ['<rect class="s1" x="130" y="308" width="11" height="11" rx="2"/>', text(147, 318, 'mean only (V3.2)', 't-note'),
          '<rect class="s2" x="290" y="308" width="11" height="11" rx="2"/>', text(307, 318, 'also divided by the standard deviation (DeepSeekMath, R1)', 't-note')]
    return svg(700, 332, 'Bars. With 1 right answer of 16, the advantage is 0.94 with the mean only and 3.87 after the division. With 4: 0.75 and 1.73. With 8: 0.50 and 1.00. With 15: 0.06 and 0.26.', b)


def weight():
    O, R = 0.10, 0.25
    L, T, W, H = 74, 60, 440, 250
    X = lambda p: L + (math.log10(p) + 5) / (math.log10(R) + 5) * W
    Y = lambda v: T + H - (math.log10(v) + 3) / 8 * H          # 0.001 .. 100,000
    b = [text(20, 24, 'How strongly one "box" in the text affects training', 't-title')]
    for e in (-3, -1, 1, 3, 5):
        b += [f'<line class="grid" x1="{L}" y1="{Y(10 ** e):.1f}" x2="{L + W}" y2="{Y(10 ** e):.1f}"/>', text(L - 8, Y(10 ** e) + 4, f'{10 ** e:,}' if e > 0 else f'{10.0 ** e:g}', 't-tick', 'end')]
    for p, s in ((1e-5, '0.00001'), (1e-4, '0.0001'), (1e-3, '0.001'), (1e-2, '0.01'), (1e-1, '0.1')):
        b.append(text(X(p), T + H + 20, s, 't-tick', 'middle'))
    b.append(f'<line class="axis" x1="{L}" y1="{T + H}" x2="{L + W}" y2="{T + H}"/>')
    ps = [10 ** (-5 + k * (math.log10(0.22) + 5) / 80) for k in range(81)]
    for f, c in ((lambda p: R / p - 1, 'l2'), (lambda p: p / O * math.log(R / p), 'l1')):
        b.append(f'<polyline class="{c}" points="' + ' '.join(f'{X(p):.1f},{Y(f(p)):.1f}' for p in ps) + '"/>')
    for p, a, z in load('kl')['rows'][1:]:
        for v, c, n in ((abs(a), 's2', 'k3'), (abs(z), 's1', 'Equation 7')):
            b.append(f'<g class="mark"><title>{n}, new chance {p:g}: {v:.4g}</title><circle class="{c} ring" cx="{X(p):.1f}" cy="{Y(v):.1f}" r="5"/></g>')
    b += [text(X(1e-4), Y(9000) + 2, 'k3: no upper limit', 't-strong'), text(X(1.5e-4), Y(0.004) + 4, 'Equation 7: here never above 0.92', 't-strong'), text(L + W, T + 14, '← "box" becomes rarer', 't-note', 'end'), text(20, 40, 'size of the weight, ignoring its sign', 't-tick'),
          text(L + W / 2, T + H + 42, 'chance that the new policy gives to "box" (old 0.10, reference 0.25)', 't-tick', 'middle')]
    return svg(560, 362, 'Two curves on logarithmic axes, sizes without signs. As the new chance of the word box falls from 0.1 to 0.00005, the k3 weight grows from 1.5 to 4,999. The weight of Equation 7 falls from 0.92 to 0.004.', b)


def slopes():
    g = load('kl')['grads']
    rows = [('true KL', 'true KL(new || ref)', 's3'), ('Equation 7', 'Equation 7', 's1'), ('k3, old samples', 'k3, samples from old', 's2')]
    b = [text(20, 28, 'Average slope for the score of each word', 't-title')]
    x0, sc = 440, 400
    for w, word in enumerate(['teapot', 'cup', 'box']):
        y = 52 + w * 92
        b.append(text(20, y + 42, word, 't-strong'))
        for k, (n, key, c) in enumerate(rows):
            v, yy = g[key][w], y + k * 24
            b += [text(216, yy + 15, n, 't-note', 'end'), f'<rect class="{c}" x="{min(x0, x0 + sc * v):.1f}" y="{yy}" width="{max(1.5, abs(sc * v)):.1f}" height="19" rx="3"/>',
                  text(x0 + sc * v + (7 if v > 0 else -7), yy + 14, f'{v:+.3f}', 't-val', 'start' if v > 0 else 'end')]
    b += [f'<line class="axis" x1="{x0}" y1="44" x2="{x0}" y2="312"/>', text(x0 - 8, 332, 'training raises the score', 't-tick', 'end'), text(x0 + 8, 332, 'training lowers the score', 't-tick')]
    return svg(670, 344, 'For teapot, cup and box the slopes of the true KL are 0.127, -0.039 and -0.088. Equation 7 gives the same. k3 with old samples gives 0.331, 0.057 and -0.389.', b)


F = {'pipeline': pipeline(), 'std': std(), 'weight': weight(), 'slopes': slopes()}
json.dump(F, open(os.path.join(HERE, 'results', 'figs_part6.json'), 'w'), indent=1)
print(len(F), 'figures')
