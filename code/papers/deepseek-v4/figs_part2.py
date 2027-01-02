"""Figures for Part 2. Writes results/figs_part2.json. CSS classes only. Numbers: config.json files, results/v4_part2_{count,hash}.json."""
import json, math, os
from figlib import svg, text, box, arrow, bar_path, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v4_part2_{n}.json')))
cfg = lambda n: json.load(open(os.path.join(HERE, '..', '..', 'deepseek', 'results', 'part6_configs', f'DeepSeek-{n}.json')))
KIND = {4: ('s1', 'CSA: 1 card every 4'), 128: ('s2', 'HCA: 1 card every 128'), 0: ('s3', 'window only')}


def layers():
    b = [text(20, 28, 'Which kind of attention sits in which layer', 't-title')]
    for r, n in enumerate(('V4-Flash', 'V4-Pro')):
        c = cfg(n); plan = c['compress_ratios'][:c['num_hidden_layers']]; y = 66 + r * 84
        b.append(text(20, y - 8, f'{n}: {len(plan)} layers', 't-strong'))
        for i, m in enumerate(plan):
            b.append(f'<g class="mark"><title>layer {i}: {KIND[m][1]}</title><rect class="{KIND[m][0]}" x="{20 + i * 11.1:.1f}" y="{y}" width="9" height="34" rx="2"/></g>')
    for i, m in enumerate((4, 128, 0)):
        b += [f'<rect class="{KIND[m][0]}" x="{20 + i * 200}" y="222" width="12" height="12" rx="2"/>', text(40 + i * 200, 233, KIND[m][1], 't-note')]
    return svg(720, 250, 'Two strips. V4-Flash has 43 layers: two with the window only, then CSA and HCA in turn. V4-Pro has 61 layers: two HCA layers, then CSA and HCA in turn.', b)


def scores():
    xs = list(range(-4, 13, 2))
    return lines_chart(720, 320, 'Two score curves against the match. The sigmoid is almost flat after 4, just below 1. The square root of softplus goes on rising, to 3.46 at 12.', xs,
                       [('Sigmoid (V3)', [1 / (1 + math.exp(-x)) for x in xs], 'l2', 's2'), ('Sqrt(Softplus) (V4)', [math.sqrt(math.log1p(math.exp(x))) for x in xs], 'l1', 's1')],
                       'how well the token matches the expert', 'score', 0, 3.6, [0, 1, 2, 3], fmt=lambda v: f'{v:.2f}' if v % 1 else f'{v:.0f}', right=210)


def hashload():
    v = sorted(load('hash')['load'], reverse=True); b = [text(20, 28, 'V4-Flash, layer 0: share of the visits for each of the 256 experts', 't-title')]
    for i, x in enumerate(v):
        b.append(f'<rect class="s1" x="{60 + i * 2.5:.1f}" y="{230 - x * 12000:.1f}" width="2" height="{x * 12000:.1f}"/>')
    y = 230 - 12000 / 256
    b += [f'<line class="l2" x1="60" y1="{y:.1f}" x2="700" y2="{y:.1f}"/>', text(700, y - 8, 'equal shares: 0.39%', 't-note', 'end'), text(70, 52, f'busiest: {v[0]:.2%}', 't-strong'),
          text(700, 250, f'idlest: {v[-1]:.2%}', 't-note', 'end'), text(60, 250, 'experts, sorted by load', 't-muted')]
    return svg(720, 266, f'Bars of 256 experts sorted by load on a Wikipedia text. The busiest has {v[0]:.2%}, the idlest {v[-1]:.2%}. Equal shares would be 0.39%.', b)


json.dump({'layers': layers(), 'scores': scores(), 'hashload': hashload()}, open(os.path.join(HERE, 'results', 'figs_part2.json'), 'w'), indent=1)
print('3 figures')
