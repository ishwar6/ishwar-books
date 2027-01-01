"""Charts of source part 5, from the saved results of h5_menace, h5_pole, h5_dqn and h5_selfplay. Writes results/figs_part5.json."""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '../papers/deepseek-v32'))
from figlib import lines_chart, svg, text
res = lambda n: json.load(open(os.path.join(HERE, 'results', n + '.json')))
F = {}; pc = lambda v: f'{v:g}%'

m = res('h5_menace'); R, P = m['random_curve'], m['perfect_curve']; g = lambda c: [[sum(v[j] for v in c[i:i + 5]) / 5 for j in range(3)] for i in range(0, len(c), 5)]; R, P = g(R), g(P); k = 300 // len(R); xs = [k * (i + 1) for i in range(len(R))]
F['h5_menace'] = lines_chart(720, 340, f'Games lost by 200 matchbox machines, in groups of {k} games. Against a random player it falls from {100*R[0][2]:.0f} to {100*R[-1][2]:.0f} percent, against a perfect player from {100*P[0][2]:.0f} to {100*P[-1][2]:.0f} percent.', xs,
    [('perfect player', [round(100 * v[2], 1) for v in P], 'l2', 's2'), ('random player', [round(100 * v[2], 1) for v in R], 'l1', 's1')], 'games played', 'games lost, %', 0, 80, [0, 20, 40, 60, 80], xticks=[x for x in xs if x % 50 == 0], fmt=lambda v: f'{v:g}', right=190)

p = res('h5_pole'); L, T, pw, ph = 74, 34, 440, 270; A, C = p['actor alone']['curve'], [v['curve'] for n, v in p.items() if 'critic' in n][0]
X = lambda i: L + (i - 1) / 99 * pw; Y = lambda s: T + ph - (math.log10(s) + 1) / 5 * ph; b = []
for v, n in ((.1, '0.1 s'), (1, '1 s'), (10, '10 s'), (100, '1.7 min'), (1000, '17 min'), (10000, '2.8 h')):
    b += [f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{L + pw}" y2="{Y(v):.1f}"/>', text(L - 8, Y(v) + 4, n, 't-tick', 'end')]
b += [text(X(i), T + ph + 20, i, 't-tick', 'middle') for i in (1, 25, 50, 75, 100)]
for cv, c in ((A, 1), (C, 2)):
    b.append(f'<polyline class="l{c}" points="' + ' '.join(f'{X(i + 1):.1f},{Y(v * .02):.1f}' for i, v in enumerate(cv)) + '"/>')
    b.append(f'<circle class="s{c} ring" cx="{X(100):.1f}" cy="{Y(cv[-1] * .02):.1f}" r="5"/>')
b += [text(X(100) + 14, Y(C[-1] * .02) - 4, 'actor and critic:'), text(X(100) + 14, Y(C[-1] * .02) + 14, f'{C[-1] * .02 / 60:.0f} minutes'), text(X(100) + 14, Y(A[-1] * .02) - 4, 'actor alone:'), text(X(100) + 14, Y(A[-1] * .02) + 14, f'{A[-1] * .02:.1f} seconds')]
b += [text(L + pw / 2, T + ph + 42, 'number of the try', 't-tick', 'middle'), text(L - 60, T - 14, 'the pole stands for (log scale)', 't-tick')]
F['h5_pole'] = svg(720, 358, 'Time the pole stands against the number of the try. Without a critic it stays near half a second. With a critic it grows from 0.4 seconds to about half an hour.', b)

import numpy as np
d = res('h5_dqn'); av = lambda k: [round(v, 1) for v in (100 * np.array(d[k]).mean(0)).tolist()]; xs = [2000 * (i + 1) for i in range(12)]
F['h5_dqn'] = lines_chart(720, 350, 'Balls caught by four versions of a small deep Q-network against the number of game steps. With replay they end above 99 percent, without replay at 92 to 94 percent.', xs,
    [('both repairs', av('replay + frozen target'), 'l2', 's2'), ('replay only', av('replay only'), 'l3', 's3'), ('neither', av('neither'), 'l1', 's1'), ('frozen copy only', av('frozen target only'), 'l4', 's4')], 'game steps', 'balls caught, %', 0, 100, [0, 25, 50, 75, 100], xticks=[4000, 8000, 16000, 24000], fmt=lambda v: f'{v:g}', right=190)
d = res('h5_selfplay'); av = lambda k: [round(v, 1) for v in (100 * np.array(d[k]).mean(0)).tolist()]; xs = [d['games'] * i for i in range(d['rounds'] + 1)]
F['h5_selfplay'] = lines_chart(720, 350, 'Games lost against a perfect player. The network alone falls from 86 to 12 percent in 600 games against itself. With the search it goes from 28 percent up to 50, then down to 11.', xs,
    [('network alone', av('net'), 'l1', 's1'), ('with the search', av('full'), 'l2', 's2')], 'games against itself', 'games lost, %', 0, 100, [0, 25, 50, 75, 100], xticks=xs[::2], fmt=lambda v: f'{v:g}', right=190)
json.dump(F, open(os.path.join(HERE, 'results/figs_part5.json'), 'w'), indent=1); print(list(F))
