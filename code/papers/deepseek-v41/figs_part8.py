"""Figures for Part 8. Writes results/figs_part8.json. Numbers: results/v41_part8_{table,draft}.json."""
import json, os
import numpy as np
from figlib import svg, text, bar_path
from testlib import load
from v41_part8_draft import CHANCE

HERE = os.path.dirname(os.path.abspath(__file__))


def alive():
    b = [text(20, 26, 'Chance that a guess is still alive', 't-title')]; base, k, X = 230, 180, lambda i: 80 + i * 110
    for t in (0, .5, 1): b += [f'<line class="grid" x1="60" y1="{base - t * k}" x2="560" y2="{base - t * k}"/>', text(52, base - t * k + 4, f'{t:.1f}', 't-tick', 'end')]
    for (n, c), (l, s) in zip(CHANCE.items(), (('l1', 's1'), ('l2', 's2'), ('l3', 's3'))):
        v = np.cumprod(c); b.append(f'<path class="{l}" d="M' + ' L'.join(f'{X(i)} {base - q * k:.1f}' for i, q in enumerate(v)) + '"/>')
        b += [f'<g class="mark"><title>{n}, guess {i + 1}: {q:.3f}</title><circle class="{s}" cx="{X(i)}" cy="{base - q * k:.1f}" r="5"/></g>' for i, q in enumerate(v)] + [text(X(4) + 14, base - v[-1] * k + 4, f'{n}: {v[-1]:.2f}', 't-strong')]
    b += [text(X(i), base + 20, str(i + 1), 't-tick', 'middle') for i in range(5)] + [text(X(2), base + 40, 'number of the guess', 't-tick', 'middle')]
    return svg(720, 280, 'Three falling lines over five guesses. Code ends at 0.75, chat at 0.23, a poem at 0.02.', b)


def load_():
    d = load('v41_part8_draft'); b = [text(20, 28, 'Tokens for each millisecond, compared with no guesses (our example server)', 't-title')]
    for i, (n, r) in enumerate(d.items()):
        y = 48 + i * 70; b.append(text(20, y + 12, n, 't-note'))
        for j, (k, c, t) in enumerate((('plan', 's1', 'with the plan'), ('all', 's2', 'all 5 always'))):
            f = r[k] / r['none']; w = f * 110; b += [f'<g class="mark"><title>{f:.2f} times</title><path class="{c}" d="{bar_path(20, y + 20 + j * 20, w, 16, True)}"/></g>', text(28 + w, y + 33 + j * 20, f'{f:.2f} times, {t}', 't-tick')]
    b.append(f'<line class="base-line" x1="130" y1="44" x2="130" y2="254"/>')
    return svg(720, 264, '; '.join(f"{n}: {r['plan'] / r['none']:.2f} times with the plan, {r['all'] / r['none']:.2f} times with all five" for n, r in d.items()), b)


json.dump({'alive': alive(), 'load': load_()}, open(os.path.join(HERE, 'results', 'figs_part8.json'), 'w'), indent=1)
print('2 figures')
