"""Figures of source part 3 -> results/figs_part3.json. Every number comes from the results of our scripts."""
import json, os
from common import RESULTS, load, valley_svg
from figlib import svg, text, lines_chart
F = {}


def dots(label, groups, unit, lo, hi, ticks, fmt, w=720):
    """One row for each rule: a line from the worst to the best seed and a dot for the average. groups: [(title, [(name, values, colour)])]"""
    L, R, y, b = 190, 90, 34, []
    X = lambda v: L + (min(max(v, lo), hi) - lo) / (hi - lo) * (w - L - R)
    h = 50 + sum(34 + 27 * len(g[1]) for g in groups)
    for t in ticks: b += [f'<line class="grid" x1="{X(t):.1f}" y1="20" x2="{X(t):.1f}" y2="{h - 34}"/>', text(X(t), h - 18, fmt(t), 't-tick', 'middle')]
    for title, rows in groups:
        b.append(text(12, y, title, 't-title')); y += 24
        for name, v, c in rows:
            m = sum(v) / len(v)
            b += [text(L - 12, y + 4, name, 't-note', 'end'), f'<line class="l{c}" x1="{X(min(v)):.1f}" y1="{y}" x2="{X(max(v)):.1f}" y2="{y}"/>',
                  f'<g class="mark"><title>{name}: {fmt(m)}, from {fmt(min(v))} to {fmt(max(v))}</title><circle class="s{c} ring" cx="{X(m):.1f}" cy="{y}" r="6"/></g>', text(w - R + 14, y + 4, fmt(m), 't-note')]
            y += 27
        y += 10
    b.append(text((L + w - R) / 2, h - 2, unit, 't-tick', 'middle'))
    return svg(w, h, label, b)


L = load('o3_layers'); CO = dict(momentum=1, LARS=2, AdamW=3, LAMB=4)
g = [(t, [(n, L['runs'][f'{n} {k}']['test'], CO[n]) for n in CO]) for t, k in (('batch 128, 1,950 steps', '128 1950'), ('batch 8,192, 120 steps', '8192 120'), ('batch 8,192, 30 steps', '8192 30'))]
low = min(min(r[1]) for q in g for r in q[1]); lo = int(low // 5) * 5
F['o3_layers_runs'] = dots('Test accuracy of four optimizers on digits. ' + ' '.join(f'{t}: ' + ', '.join(f'{n} {sum(v) / len(v):.1f}%' for n, v, _ in r) + '.' for t, r in g), g, 'test accuracy in %, five seeds', lo, 100, range(lo, 101, 5), lambda v: f'{v:.1f}' if v != int(v) else f'{int(v)}')

M = load('o3_memory'); names = [('AdamW', 3), ('Adafactor', 2), ('8-bit Adam', 1), ('8-bit, naive', 4)]
g = [('held-out loss, lower is better', [(n, M[n]['losses'], c) for n, c in names])]
F['o3_memory_runs'] = dots('Held-out loss of a letter model. ' + ', '.join(f'{n} {M[n]["mean"]:.3f}' for n, _ in names) + '.', g, 'held-out loss, three seeds', 1.8, 3.0, [1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0], lambda v: f'{v:.3f}' if round(v, 1) != v else f'{v:.1f}')

S = load('o3_sign')
xs = [v[0] for v in S['votes']]
F['o3_votes'] = lines_chart(720, 300, 'How often the direction is right, against the number of workers that vote. ' + '. '.join(f'{m} workers: {100 * a:.0f}% with one bit each, {100 * b:.0f}% with full numbers' for m, a, b in S['votes']), xs,
    [('full numbers', [100 * v[2] for v in S['votes']], 'l2', 's2'), ('one bit each', [100 * v[1] for v in S['votes']], 'l1', 's1')], 'number of workers', 'right direction, %', 50, 100, [50, 60, 70, 80, 90, 100], xlog=True, fmt=lambda v: f'{v:.0f}' if v == int(v) else f'{v:.1f}')
g = [(f'batch {b}, {s:,} steps', [(n, S[f'{n} {b}']['losses'], c) for n, c in (('AdamW', 3), ('Lion', 1))]) for b, s in ((16, 1600), (64, 400), (256, 100))]
a = [v for q in g for r in q[1] for v in r[1]]; 
F['o3_lion_runs'] = dots('Held-out loss of a letter model at three batch sizes. ' + ' '.join(f'{t}: ' + ', '.join(f'{n} {sum(v) / 3:.3f}' for n, v, _ in r) + '.' for t, r in g), g, 'held-out loss, three seeds, lower is better', 1.6, 2.6, [1.6, 1.8, 2.0, 2.2, 2.4, 2.6], lambda v: f'{v:.3f}' if round(v, 1) != v else f'{v:.1f}')

C = load('o3_curve')
F['o3_valley'] = valley_svg([('gradient descent', C['valley']['GD 0.09'], 2), ('Newton', C['valley']['Newton'], 1), ('Sophia', C['valley']['Sophia'], 3)], 'The valley from above. Gradient descent takes three small steps and zigzags. The step of Newton lands on the lowest point at once. Sophia walks with a limited step length and then closes in on the lowest point.')
xs = [p[0] for p in C['AdamW']['curve']]; rows = [('AdamW', 'AdamW', 3)] + [(k.replace('Sophia-G, gamma', 'Sophia, γ ='), k, c) for k, c in (('Sophia-G, gamma 0.01', 1), ('Sophia-G, gamma 0.05', 2))]
F['o3_sophia_runs'] = lines_chart(720, 320, 'Held-out loss of a letter model during training. At the end: ' + ', '.join(f'{n} {C[k]["curve"][-1][1]:.3f}' for n, k, _ in rows), xs[1:], [(n, [p[1] for p in C[k]['curve']][1:], f'l{c}', f's{c}') for n, k, c in rows], 'training step, first new seed', 'held-out loss', 1.8, 2.9, [1.8, 2.0, 2.2, 2.4, 2.6, 2.8], fmt=lambda v: f'{v:.2f}')

P = load('o3_sharp'); g = []
for t, k in (('correct labels', 'correct labels'), ('40% of the labels are wrong', '40% wrong labels')):
    q = P[k]; g.append((t, [(n, q[a]['test'], c) for n, a, c in (('plain, full length', 'plain', 2), ('SAM, full length', 'SAM', 3), ('plain, best length', 'plain best', 1), ('SAM, best length', 'SAM best', 4))]))
low = min(min(r[1]) for q in g for r in q[1]); lo = int(low // 5) * 5
F['o3_sam_runs'] = dots('Test accuracy on digits. ' + ' '.join(f'{t}: ' + ', '.join(f'{n} {sum(v) / len(v):.1f}%' for n, v, _ in r) + '.' for t, r in g), g, 'test accuracy in %, five seeds', lo, 100, range(lo, 101, 5), lambda v: f'{v:.1f}' if v != int(v) else f'{int(v)}')
json.dump(F, open(os.path.join(RESULTS, 'figs_part3.json'), 'w')); print(list(F))
