"""Charts of page group 6 (SVG, CSS classes only) -> results/figs_g6.json.
Our own numbers come from results/g6_planning.json. Numbers of papers are typed from the tables named beside them."""
import json, os
from common import RESULTS
from figlib import bar_path, esc, lines_chart, svg, text

P = json.load(open(os.path.join(RESULTS, 'g6_planning.json')))
F = {}

# 1. MPPI: the weights of the six plans for three temperatures ------------------------------------------------------------
w, h, L, T, ph = 680, 300, 52, 44, 186
b = [text(L - 36, 22, 'weight of the plan', 't-tick')]
Y = lambda v: T + ph * (1 - v)
for v in (0, .25, .5, .75, 1):
    b += [f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{w - 16}" y2="{Y(v):.1f}"/>', text(L - 8, Y(v) + 4, f'{v:g}', 't-tick', 'end')]
sets = [('0.25', 's3'), ('1.0', 's2'), ('100.0', 's1')]
for i, (k, e) in enumerate(zip('ABCDEF', P['hand']['energy'])):
    x0 = L + 14 + i * 100
    for j, (lam, cls) in enumerate(sets):
        v = P['hand']['mppi'][lam]['w'][i]
        b.append(f'<g class="mark"><title>plan {k}, lambda {float(lam):g}: {v:.3f}</title><path class="{cls}" d="{bar_path(x0 + j * 25, Y(v), 22, max(1.5, ph * v))}"/></g>')
        if k == 'D':
            b.append(text(x0 + j * 25 + 11, Y(v) - 6, f'{v:.2f}', 't-val', 'middle'))
    b += [text(x0 + 36, T + ph + 20, f'plan {k}', 't-note', 'middle'), text(x0 + 36, T + ph + 37, f'energy {e:.0f}', 't-tick', 'middle')]
b.append(f'<line class="axis" x1="{L}" y1="{T + ph}" x2="{w - 16}" y2="{T + ph}"/>')
for j, (lam, cls) in enumerate(sets):
    b += [f'<rect class="{cls}" x="{300 + j * 125}" y="12" width="11" height="11" rx="2"/>', text(316 + j * 125, 22, f'λ = {float(lam):g}', 't-note')]
F['pl_lambda'] = svg(w, h, 'Weights of the six plans A to F in MPPI for three temperatures. With lambda 0.25 plan D has 0.96 of the weight, with lambda 1 it has 0.57, with lambda 100 all plans have about one sixth.', b)

# 2. DINO-WM, Push-T: how much data (Table 5 of arXiv 2411.04983v2) --------------------------------------------------------
F['dw_data'] = lines_chart(680, 300, 'Push-T success of DINO-WM against the number of training films: 200 gives 0.08, 1,000 gives 0.48, 5,000 gives 0.72, 10,000 gives 0.88 and 18,500 gives 0.92.',
                           [200, 1000, 5000, 10000, 18500], [('DINO-WM', [.08, .48, .72, .88, .92], 'l1', 's1')], 'training films (logarithmic scale)', 'success rate', 0, 1,
                           [0, .25, .5, .75, 1], xlog=True, fmt=lambda v: f'{v:g}', right=140)

# 3. PLDM without one term (arXiv 2502.14819v4, appendix D.1.2, page 20; Two-Rooms and Diverse Maze) ----------------------
rows = [('all five terms', 98.0, 98.7), ('without inverse dynamics', 98.0, 75.5), ('without smoothness', 71.0, 95.6), ('without covariance', 29.2, 7.8), ('without variance', 13.4, 11.4)]
w, left, pw, b = 680, 190, 420, []
for i, (n, two, maze) in enumerate(rows):
    y = 44 + i * 50
    b.append(text(left - 12, y + 24, n, 't-note', 'end'))
    for j, (v, cls, where) in enumerate(((two, 's1', 'Two-Rooms'), (maze, 's2', 'Diverse Maze'))):
        b.append(f'<g class="mark"><title>{esc(n)}, {where}: {v}%</title><path class="{cls}" d="{bar_path(left, y + j * 19, pw * v / 100, 17, True)}"/></g>')
        b.append(text(left + pw * v / 100 + 8, y + j * 19 + 13, f'{v}%', 't-val'))
b.append(f'<line class="axis" x1="{left}" y1="38" x2="{left}" y2="{44 + 5 * 50 - 8}"/>')
for j, (n, cls) in enumerate((('Two-Rooms', 's1'), ('Diverse Maze', 's2'))):
    b += [f'<rect class="{cls}" x="{left + j * 120}" y="12" width="11" height="11" rx="2"/>', text(left + 17 + j * 120, 22, n, 't-note')]
F['dw_ablation'] = svg(w, 300, 'Success of PLDM when one loss term is switched off. Two-Rooms and Diverse Maze: all terms 98.0 and 98.7 percent, without inverse dynamics 98.0 and 75.5, without smoothness 71.0 and 95.6, without covariance 29.2 and 7.8, without variance 13.4 and 11.4.', b)

# 4. Robots: what 10 trials can tell (Tables 2 and 3 of arXiv 2506.09985v1, Lab 2; the lines are our exact 95% intervals) --
rows = [('Pick and place, cup', [('V-JEPA 2-AC', 8, 's3'), ('Octo', 1, 's1'), ('Cosmos', 0, 's2')]), ('Pick and place, box', [('V-JEPA 2-AC', 5, 's3'), ('Octo', 1, 's1'), ('Cosmos', 0, 's2')]),
        ('Grasp, cup', [('V-JEPA 2-AC', 6, 's3'), ('Octo', 1, 's1'), ('Cosmos', 0, 's2')]), ('Grasp, box', [('V-JEPA 2-AC', 2, 's3'), ('Octo', 0, 's1'), ('Cosmos', 2, 's2')])]
w, left, pw, b = 680, 170, 480, []
bottom = 40 + 4 * 72
for v in (0, 25, 50, 75, 100):
    x = left + pw * v / 100
    b += [f'<line class="grid" x1="{x}" y1="36" x2="{x}" y2="{bottom}"/>', text(x, bottom + 18, f'{v}%', 't-tick', 'middle')]
for i, (task, got) in enumerate(rows):
    y = 54 + i * 72
    b.append(text(left - 14, y + 22, task, 't-note', 'end'))
    for j, (n, k, cls) in enumerate(got):
        lo, hi = P['interval'][f'{k}/10']
        yy = y + j * 18
        b.append(f'<g class="mark"><title>{task}, {n}: {k} of 10, the true rate can lie from {100 * lo:.0f}% to {100 * hi:.0f}%</title>'
                 f'<rect class="{cls}" x="{left + pw * lo:.1f}" y="{yy - 2}" width="{pw * (hi - lo):.1f}" height="4" rx="2" style="fill-opacity:0.55"/>'
                 f'<circle class="{cls} ring" cx="{left + pw * k / 10:.1f}" cy="{yy}" r="7"/></g>')
for j, (n, cls) in enumerate((('V-JEPA 2-AC', 's3'), ('Octo', 's1'), ('Cosmos', 's2'))):
    b += [f'<rect class="{cls}" x="{left + j * 130}" y="10" width="11" height="11" rx="2"/>', text(left + 17 + j * 130, 20, n, 't-note')]
F['rb_trials'] = svg(w, bottom + 28, 'Success in Lab 2 with 10 trials each, as points, and the range in which the true rate can lie, as lines. Pick and place cup: V-JEPA 2-AC 80 percent, from 44 to 97. Octo 10 percent, Cosmos 0 percent. The ranges are wide.', b)

json.dump(F, open(os.path.join(RESULTS, 'figs_g6.json'), 'w'), indent=1)
print(len(F), 'charts')
