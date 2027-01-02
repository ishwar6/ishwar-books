"""Charts of JEPA page group 8, drawn from results/g8_*.json. Writes results/figs_g8.json."""
import json, os
from figlib import bar_path, lines_chart, svg, text
HERE = os.path.dirname(os.path.abspath(__file__))
res = lambda n: json.load(open(os.path.join(HERE, f'results/g8_{n}.json')))
F, pct = {}, lambda v: f'{v:g}%'

# 29: when to spend a decode
d = [r for r in res('decode')['decode'] if r['k'] <= 126]
F['vl_clock'] = lines_chart(720, 330, 'Share of 40 scenes in which at least one chosen moment falls, against the number of moments. Picking by meaning finds all scenes with 40. A fixed clock has 90 percent at 90 and all at 126.',
    [r['k'] for r in d], [('by meaning', [round(100 * r['meaning']) for r in d], 'l2', 's2'), ('fixed clock', [round(100 * r['clock']) for r in d], 'l1', 's1')],
    'moments chosen in a video of 360 seconds', 'scenes that were hit, %', 0, 100, [0, 25, 50, 75, 100], fmt=lambda v: f'{v:g}', right=170)

# 30: a useless loss that looks like a gain
s = res('seeds')['rows']
F['tx_seeds'] = lines_chart(720, 330, 'Chance that a useless loss shows a gain of 2.5 points or more. The best of 22 useless losses does so in 64 percent of papers with one seed, 27 percent with three, 10 percent with five, and 1 percent with ten.',
    [r['n'] for r in s], [('best of 22', [round(100 * r['best']) for r in s], 'l2', 's2'), ('one loss', [round(100 * r['one']) for r in s], 'l1', 's1')],
    'seeds for each loss', 'chance of a false "+2.5 points", %', 0, 80, [0, 20, 40, 60, 80], fmt=lambda v: f'{v:g}%', right=160)

# 31: 49 cells of one forecasting study
M = res('papers')['forecast']; L, T, pw, rh = 118, 46, 560, 30
X = lambda v: L + (v + 16) / 30 * pw
b = [f'<line class="grid" x1="{X(v):.1f}" y1="{T - 8}" x2="{X(v):.1f}" y2="{T + rh * 9}"/>' + text(X(v), T + rh * 9 + 20, f'{v:+d}%' if v else '0', 't-tick', 'middle') for v in (-15, -10, -5, 0, 5, 10)]
b.append(f'<line class="axis" x1="{X(0):.1f}" y1="{T - 8}" x2="{X(0):.1f}" y2="{T + rh * 9}"/>')
for i, (n, r) in enumerate(M.items()):
    y = T + rh * i + rh / 2
    b.append(text(L - 10, y + 4, n, 't-note', 'end'))
    b += [f'<g class="mark"><title>{n}: {v:+.2f}%</title><circle class="{"s3" if v > 0 else "s2"} ring" cx="{X(v):.1f}" cy="{y:.1f}" r="6"/></g>' for v in r]
flat = [v for r in M.values() for v in r]
b += [text(X(-8), T - 20, f'worse with JEPA: {sum(v < 0 for v in flat)}', 't-note', 'middle'), text(X(7), T - 20, f'better with JEPA: {sum(v > 0 for v in flat)}', 't-note', 'middle')]
F['od_forecast'] = svg(720, T + rh * 9 + 34, 'Change of the mean absolute forecasting error for nine networks on their data sets. 24 dots are better and 25 worse, from 15.5 percent worse to 12.3 percent better.', b)

# 32: our noise experiment
q = res('noise')['fresh']
F['good_noise'] = lines_chart(720, 330, 'How well the signal can be read against the size of the clutter. Predicting stays at 0.92. Rebuilding falls from 0.92 to 0 when the clutter is as strong as the signal.',
    [r['clutter'] for r in q], [('predict', [round(r['predict'], 2) for r in q], 'l2', 's2'), ('rebuild', [round(r['rebuild'], 2) for r in q], 'l1', 's1')],
    'size of the clutter (the signal has size 1)', 'how well the signal can be read (R²)', 0, 1, [0, .25, .5, .75, 1], xticks=[.25, .5, 1, 1.5, 2, 3], fmt=lambda v: f'{v:g}', right=150)


def bars(groups, names, label, unit, digits, w=720, labelw=130):
    """One block of horizontal bars for each group, one bar for each name."""
    b, y = [], 30
    for g, rows in groups:
        b.append(text(labelw, y, g, 't-title')); y += 12
        for (n, cls), v in zip(names, rows):
            ww = v * (w - labelw - 90)
            b += [text(labelw - 10, y + 16, n, 't-note', 'end'), f'<g class="mark"><title>{n}: {v}</title><path class="{cls}" d="{bar_path(labelw, y, ww, 22, True)}"/></g>',
                  text(labelw + ww + 8, y + 16, f'{100 * v:.0f}{unit}' if digits == 0 else f'{100 * v:.1f}{unit}', 't-note')]
            y += 29
        y += 24
    return svg(w, y - 12, label, b)


R = res('papers')['robust']
F['good_robust'] = bars([('pixels damaged', [v[0] for v in R.values()]), ('parts of the video hidden', [v[1] for v in R.values()])],
    [(n, 's2' if 'JEPA' in n else 's1') for n in R], 'Share of the clean accuracy that is left. Damaged pixels: V-JEPA 2.1 97.2, V-JEPA 2 93.9, VideoMAEv2 90.2, VideoPrism 70.4 percent. Hidden parts: 90.5, 84.3, 75.9 and 64.9 percent.', '%', 1)
P = res('papers')['plan']
F['bad_plan'] = bars([('target 5 steps ahead', [P['model'][0], P['simulator'][0]]), ('target 20 steps ahead', [P['model'][1], P['simulator'][1]])],
    [('world model', 's2'), ('true simulator', 's3')], 'Planning success. The planner always imagines five steps. Target five steps ahead: world model 76, true simulator 92 percent. Target twenty steps ahead: 40 and 41 percent.', '%', 0)
json.dump(F, open(os.path.join(HERE, 'results/figs_g8.json'), 'w'), indent=1); print(list(F))
