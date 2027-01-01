"""Figures of part1.md. Writes results/figs_part1.json. Numbers: results/h1_*.json, and the sources named in each caption."""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'papers', 'deepseek-v32'))
from figlib import svg, text, bar_path, esc, lines_chart
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'h1_{n}.json')))
F = {}


def bars(title, label, rows, top, left=200, unit=lambda v: f'{v}', foot=None):
    """rows: (name, value, class, note)"""
    b = [text(16, 26, title, 't-title')]; W = 720 - left - 150
    for i, (n, v, c, note) in enumerate(rows):
        y = 48 + i * 34; w = max(2, v / top * W)
        b += [text(left - 12, y + 16, n, 't-note', 'end'), f'<g class="mark"><title>{esc(n)}: {unit(v)}</title><path class="{c}" d="{bar_path(left, y, w, 22, True)}"/></g>', text(left + w + 10, y + 16, unit(v) + note, 't-note')]
    h = 48 + len(rows) * 34 + (34 if foot else 10)
    if foot: b.append(text(16, h - 14, foot, 't-muted'))
    return svg(720, h, label, b)


d = load('perceptron'); xs = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]; v = [d['acc'][i] * 100 for i in xs]
F['h1_cards'] = lines_chart(720, 330, f'Share of new cards that a perceptron sorts correctly, against the number of cards it has seen: {v[0]:.0f}% at the start, {v[6]:.0f}% after 50 cards, {v[-1]:.0f}% after 100.',
                            xs, [('right', v, 'l1', 's1')], 'cards seen', '% of new cards right', 40, 100, [40, 60, 80, 100], xticks=[0, 20, 40, 60, 80, 100], fmt=lambda q: f'{q:.0f}%', right=130)
c = load('xor')['count'] + [[5, 94572, 2 ** 32]]
F['h1_tables'] = bars('Yes/no tables that one neuron can compute', 'With 1 input one neuron computes all tables, with 2 inputs 87.5%, with 3 40.6%, with 4 2.9%, with 5 0.002%.',
                      [(f'{n} input' + 's' * (n > 1), ok / al * 100, 'bar-2' if 0 else 's1' if n < 2 else 's2', f'   {ok:,} of {al:,}') for n, ok, al in c], 100, 110, lambda q: f'{q:.1f}%' if q > 1 else f'{q:.3f}%')
m = [('MYCIN', 52), ('Specialist 1', 50), ('Specialist 2', 48), ('Fellow', 48), ('Specialist 3', 46), ('Treatment given', 46), ('Specialist 4', 44), ('Resident', 36), ('Specialist 5', 34), ('Medical student', 24)]
F['h1_mycin'] = bars('Advice that the judges accepted, out of 80 ratings', 'Accepted ratings out of 80: ' + ', '.join(f'{a} {b}' for a, b in m) + '.', [(a, b, 's1' if a == 'MYCIN' else 's2', '') for a, b in m], 80, 170)
F['h1_symbolics'] = bars('Symbolics: income from products, millions of dollars', 'Product income of Symbolics: 101.6 million dollars in fiscal 1986, 82.1 in 1987, 55.6 in 1988.', [(str(y), v, 's2', '') for y, v in ((1986, 101.6), (1987, 82.1), (1988, 55.6))], 110, 80, lambda q: f'${q}M')
h = load('hopfield')['cap']
F['h1_capacity'] = lines_chart(720, 340, 'Share of stored patterns that come back with fewer than 5 wrong dots, in a network of 100 neurons: ' + ', '.join(f'{r[0]} patterns {r[2]:.0%}' for r in h),
                               [r[0] for r in h], [('fewer than 5 wrong', [r[2] * 100 for r in h], 'l1', 's1'), ('perfect', [r[1] * 100 for r in h], 'l2', 's2')], 'patterns stored in 100 neurons', '% of patterns that come back', 0, 100, [0, 25, 50, 75, 100], fmt=lambda q: f'{q:.0f}%', right=200)
s = load('vanish')['signal']; ks = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]; lg = lambda k: [math.log10(s[k][i - 1]) for i in ks]; lo = math.floor(min(lg('RNN') + lg('LSTM')))
F['h1_signal'] = lines_chart(720, 350, f'Error signal against steps back in time. In the plain network it falls to {s["RNN"][49]:.0e} of its size after 50 steps, in the LSTM to {s["LSTM"][49]:.0e}.',
                             ks, [('LSTM', lg('LSTM'), 'l1', 's1'), ('plain', lg('RNN'), 'l2', 's2')], 'steps back from the end', 'signal left (10^-5 is one part in 100,000)', lo, 0.5, list(range(0, lo - 1, -5)), xticks=[1, 10, 20, 30, 40, 50], fmt=lambda q: '1' if q == 0 else (f'10^{q:.0f}' if q in (-5, -10) else f'{10 ** q:.2g}'), right=170)
t3 = [(50, 30000), (100, 31000), (200, 33000), (500, 38000), (1000, 49000)]
F['h1_lag'] = bars('Training sequences until success, LSTM paper, Table 3', 'Sequences needed: ' + ', '.join(f'lag {a}: {b:,}' for a, b in t3), [(f'{a:,} between', b, 's1', '') for a, b in t3], 55000, 130, lambda q: f'{q:,}')
b = load('backprop')['hist'][:21]
F['h1_loss'] = lines_chart(720, 330, f'Loss of the XOR network against training steps: {b[0]:.3f} at the start, {b[2]:.3f} after 100 steps, {b[4]:.3f} after 200, {b[10]:.3f} after 500.',
                           [i * 50 for i in range(21)], [('loss', b, 'l1', 's1')], 'training steps', 'loss', 0, 0.3, [0, 0.1, 0.2, 0.3], xticks=[0, 200, 400, 600, 800, 1000], fmt=lambda q: f'{q:.3f}' if 0 < q < .1 or q > .1 and round(q, 1) != q else f'{q:g}', right=130)
json.dump(F, open(os.path.join(HERE, 'results/figs_part1.json'), 'w'), indent=1); print(len(F), 'figures')
