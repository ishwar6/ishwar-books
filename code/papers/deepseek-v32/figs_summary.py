"""The chart of the one-page summary: seven rows of Table 2. Writes results/figs_summary.json. CSS classes only, no colours."""
import json, os
from figlib import svg, text

HERE = os.path.dirname(os.path.abspath(__file__))
# test: V3.2 with thinking, GPT-5 High, Gemini 3.0 Pro
ROWS = {'AIME 2025': (93.1, 94.6, 95.0), 'HMMT Feb 2025': (92.5, 88.3, 97.5), 'GPQA Diamond': (82.4, 85.7, 91.9), 'HLE': (25.1, 26.3, 37.7),
        'SWE Verified': (73.1, 74.9, 76.2), 'Terminal Bench 2.0': (46.4, 35.2, 54.2), 'Tool-Decathlon': (35.2, 29.0, 36.4)}
NAMES = (('V3.2', 's1'), ('GPT-5 High', 's2'), ('Gemini 3.0 Pro', 's4'))


def scores():
    L, pw, T0, step = 158, 470, 82, 46
    X = lambda v: L + (v - 20) / 80 * pw
    bottom = T0 + step * (len(ROWS) - 1) + 24
    b = [text(20, 24, 'Score on seven tests, in percent', 't-title')]
    for i, (n, c) in enumerate(NAMES):
        x = (158, 232, 346)[i]; b += [f'<circle class="{c}" cx="{x}" cy="46" r="6"/>', text(x + 12, 51, n)]
    for t in (20, 40, 60, 80, 100):
        b += [f'<line class="grid" x1="{X(t):.1f}" y1="{T0 - 14}" x2="{X(t):.1f}" y2="{bottom}"/>', text(X(t), bottom + 18, t, 't-tick', 'middle')]
    for k, (t, vals) in enumerate(ROWS.items()):
        y = T0 + k * step
        b += [text(L - 14, y + 5, t, 't-note', 'end')]
        for v, (n, c), dy in zip(vals, NAMES, (-10, 0, 10)):       # one lane for each model, so no dot hides another
            b.append(f'<g class="mark"><title>{t}, {n}: {v}</title><circle class="{c} ring" cx="{X(v):.1f}" cy="{y + dy}" r="6"/></g>')
    return svg(660, bottom + 30, 'Dots for seven tests. ' + ' '.join(f'{t}: V3.2 {v[0]}, GPT-5 High {v[1]}, Gemini 3.0 Pro {v[2]}.' for t, v in ROWS.items()), b)


if __name__ == '__main__':
    json.dump({'scores': scores()}, open(os.path.join(HERE, 'results', 'figs_summary.json'), 'w'), indent=1)
    print('1 figure')
