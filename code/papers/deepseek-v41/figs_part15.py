"""Figures for Part 15. Writes results/figs_part15.json. Numbers: results/v41_part15_teams.json and results/v41_read_curves.json."""
import json, os
from figlib import svg, text
from testlib import load
from v41_part15_teams import JOB, cost

HERE = os.path.dirname(os.path.abspath(__file__)); D = load('v41_part15_teams')


def plan():
    X = lambda m: 110 + m * 20.5; end, b = {}, [text(20, 24, 'Our example job for a team. The marked boxes are the longest way', 't-title')]
    for n, e in JOB.items(): s = max((end[d] for d in e[3]), default=0); end[n] = s + cost(e) / 60
    for i, (n, e) in enumerate(JOB.items()):
        y = 44 + i * 36; m = cost(e) / 60; on = n in D['way']; b += [text(20, y + 18, n, 't-tick'), f'<g class="mark"><title>{n}: {m:.1f} minutes</title><rect class="{"s2" if on else "s1"}" x="{X(end[n] - m):.1f}" y="{y}" width="{m * 20.5 - 2:.1f}" height="26" rx="3"/></g>', text(X(end[n]) + 5, y + 18, f'{m:.1f}' if m % 1 > .05 else f'{m:.0f}', 't-tick')]
    b += [text(X(m), 246, str(m), 't-tick', 'middle') for m in (0, 5, 10, 15, 20, 25)] + [text(X(13), 266, 'minutes', 't-note', 'middle')]
    return svg(700, 276, 'The plan takes 1.7 minutes. Then parser 10, reports 18 and tests 5 minutes run side by side. The review of 6 minutes starts when the reports are ready. The longest way is plan, reports, review: 25.7 minutes.', b)


def curve():
    d = load('v41_read_curves')['10: ProgramBench']; n = {'ks': D['ks'], 'm': D['minutes']}; b = [text(20, 24, 'Minutes for the job, with more and more helpers (our example)', 't-title')]; X, Y = lambda k: 60 + k / 24 * 560, lambda v: 220 - v / 150 * 170
    b += [f'<line class="grid" x1="60" x2="620" y1="{Y(v):.0f}" y2="{Y(v):.0f}"/>' + text(54, Y(v) + 4, str(v), 't-tick', 'end') for v in (0, 50, 100, 150)] + [text(X(k), 238, str(k), 't-tick', 'middle') for k in (0, 4, 8, 12, 16, 24)] + [text(340, 258, 'helpers', 't-note', 'middle'), '<polyline class="l1" points="' + ' '.join(f'{X(k):.1f},{Y(v):.1f}' for k, v in zip(n['ks'], n['m'])) + '"/>']
    b += [f'<circle class="s1 ring" cx="{X(k):.1f}" cy="{Y(v):.1f}" r="5"><title>{k}: {v:.0f} minutes</title></circle>' for k, v in zip(n['ks'], n['m'])] + [text(X(5.5), Y(64) + 24, 'best: 5 or 6', 't-strong', 'middle')]
    return svg(660, 268, 'From 140 minutes with one agent down to 64 with five or six helpers, and up again to 121 with 24.', b)


json.dump({'plan': plan(), 'curve': curve()}, open(os.path.join(HERE, 'results', 'figs_part15.json'), 'w'), indent=1)
print('2 figures')
