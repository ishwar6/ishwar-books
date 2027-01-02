"""Charts of group 4. Run: python code/jepa/figs_g4.py   ->  results/figs_g4.json
The first chart holds numbers of two papers, with table and page. The others read the results of g4_train.py."""
import glob, json, os
from figlib import svg, text, bar_path

HERE = os.path.dirname(os.path.abspath(__file__)); F = {}

# I-JEPA against MAE: (exam, I-JEPA, MAE, source)
GAP = [('species, iNat18', 47.6, 32.9), ('CIFAR-100', 87.5, 77.3), ('places, Places205', 58.4, 55.0), ('ImageNet, linear', 79.3, 77.2),
       ('ImageNet, attentive*', 79.5, 79.4), ('distance, Clevr', 72.4, 72.4), ('ImageNet, fine-tuned', 87.1, 87.8),
       ('segments, ADE20K*', 25.7, 27.4), ('counting, Clevr', 86.7, 90.5)]
Z, K, b = 262, 8.6, []
for i, (name, a, m) in enumerate(GAP):
    y, d = 44 + i * 34, round(a - m, 1); w = abs(d) * K
    b.append(text(14, y + 15, name))
    if d > 0: b.append(f'<path class="s3" d="{bar_path(Z, y, w, 20, True)}"/>')
    elif d < 0: b.append(f'<path class="s1" transform="translate({2 * Z},0) scale(-1,1)" d="{bar_path(Z, y, w, 20, True)}"/>')
    b.append(text(Z + w + 8 if d >= 0 else Z + 10, y + 15, f'{d:+.1f}'.replace('-', '\u2212').replace('+0.0', '0.0') + f' ({a}, {m})', 't-note'))
b += [f'<line class="axis" x1="{Z}" y1="36" x2="{Z}" y2="{44 + 34 * len(GAP)}"/>', text(Z + 8, 24, 'I-JEPA better', 't-title'), text(Z - 8, 24, 'MAE better', 't-title', 'end')]
F['g4_gap'] = svg(580, 60 + 34 * len(GAP), 'I-JEPA minus MAE in points on nine exams. I-JEPA leads by 14.7 on fine species and 10.2 on CIFAR-100, they tie on distance and with an attentive probe, and MAE leads by 3.8 on counting.', b)

# The linear probe during our runs: one line per run, the same axis for all
runs = lambda name: json.load(open(f'{HERE}/results/g4_{name}.json'))['log']
PIX, L0, T0, PW, PH = runs('pixels_e0_s0')[0]['linear'], 44, 40, 440, 250
X, Y = (lambda e: L0 + PW * e / 20), (lambda v: T0 + PH * (1 - (v - 30) / 50))
b = [text(0, 20, 'linear probe, % right', 't-tick')]
for v in (30, 40, 50, 60, 70, 80):
    b += [f'<line class="grid" x1="{L0}" y1="{Y(v):.1f}" x2="{L0 + PW}" y2="{Y(v):.1f}"/>', text(L0 - 8, Y(v) + 4, v, 't-tick', 'end')]
b += [text(X(e), T0 + PH + 20, e, 't-tick', 'middle') for e in (0, 5, 10, 15, 20)] + [text(L0 + PW / 2, T0 + PH + 42, 'epochs', 't-tick', 'middle')]
b += [f'<line class="axis" stroke-dasharray="5 5" x1="{L0}" y1="{Y(PIX):.1f}" x2="{L0 + PW}" y2="{Y(PIX):.1f}"/>', text(L0 + PW + 8, Y(PIX) + 4, f'raw pixels {PIX:.1f}')]
NAMES = [('labels_e10_s0', 'l1', 's1', 'with labels', 0), ('ijepa_e20_s0', 'l3', 's3', 'I-JEPA, 20 epochs', 0), ('ijepa_e10_s0', 'l3', 's3', '', 0),
         ('sigreg_e10_s0', 'l4', 's4', 'SIGReg', 0), ('collapse_e4_s0', 'l2', 's2', 'no protection', 18)]
for name, line, dot, label, dy in NAMES:
    r = runs(name); pts = [(X(q['epoch']), Y(q['linear']), q) for q in r]
    b.append(f'<polyline class="{line}" points="' + ' '.join(f'{x:.1f},{y:.1f}' for x, y, _ in pts) + '"/>')
    for x, y, q in pts: b.append(f'<g class="mark"><title>{name.split("_e")[0]}, epoch {q["epoch"]:.1f}: {q["linear"]:.1f}%</title><circle class="{dot} ring" cx="{x:.1f}" cy="{y:.1f}" r="4"/></g>')
    if label: b.append(text(pts[-1][0] + 9, pts[-1][1] + 4 + dy, f'{label} {r[-1]["linear"]:.1f}'))
F['g4_curves'] = svg(640, T0 + PH + 54, 'Linear probe accuracy against epochs for our runs, with raw pixels as a dashed line. ' + '; '.join(f'{n[3] or "I-JEPA, 10 epochs"}: {runs(n[0])[-1]["linear"]:.1f} percent' for n in NAMES) + f'; raw pixels {PIX:.1f} percent.', b)

json.dump(F, open(f'{HERE}/results/figs_g4.json', 'w'), indent=1); print(list(F))
