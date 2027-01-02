"""Charts of page group 1 (SVG, CSS classes only) -> results/figs_g1.json. Our counts come from results/g1_errors.json."""
import json, math, os
from common import RESULTS
from figlib import esc, svg, text
from g1_errors import formula

E = json.load(open(os.path.join(RESULTS, 'g1_errors.json')))
F = {}
small = lambda s: s.replace('<svg ', '<svg class="fits" ', 1)   # fits a phone without a sideways scroll

# 1. the road to JEPA, top to bottom (equal steps, not to scale) -----------------------------------------------------------
rows = [('1992', 's1', 'Becker and Hinton', 'two halves agree, but stay different'),
        ('1992', 's2', 'Schmidhuber and Prelinger, PMAX', 'predict an output, not an input'),
        ('1993', 's1', 'Siamese network', 'two equal networks compare signatures'),
        ('2006', 's1', 'DrLIM', 'pull pairs together, push others apart'),
        ('2018', 's2', 'CPC', 'predict the future between embeddings'),
        ('2020', 's2', 'SPR and BYOL', 'a predictor and a slow copy'),
        ('2021', 's1', 'VICReg', 'three terms, no slow copy'),
        ('2022', 's3', 'JEPA gets its name', 'LeCun\'s position paper'),
        ('2023', 's3', 'I-JEPA', 'photos with holes'),
        ('2024', 's3', 'V-JEPA', '2 million videos'),
        ('2025', 's3', 'V-JEPA 2 and LeJEPA', 'a robot arm, and no slow copy'),
        ('2026', 'bad', 'AMI Labs', '1.03 billion dollars, March'),
        ('2026', 's3', 'LeWorldModel, V-JEPA 2.1, H-JEPA', 'small world models, and a stack of them')]
w, x, step, b = 360, 56, 46, []
h = 30 + step * len(rows)
b.append(f'<line class="axis" x1="{x}" y1="20" x2="{x}" y2="{h - 28}"/>')
for i, (year, cls, name, what) in enumerate(rows):
    y = 32 + i * step
    dot = f'<circle class="t-bad" cx="{x}" cy="{y}" r="8"/>' if cls == 'bad' else f'<circle class="{cls} ring" cx="{x}" cy="{y}" r="8"/>'
    b += [dot, text(x - 20, y + 5, year, 't-note', 'end'), text(x + 24, y - 1, name, 't-title'), text(x + 24, y + 17, what, 't-note')]
F['timeline'] = small(svg(w, h, 'Timeline: ' + '. '.join(f'{y}: {esc(n)}, {esc(t)}' for y, _, n, t in rows), b))

# 2. errors with and without repair ---------------------------------------------------------------------------------------
w, h, L, T, pw, ph = 380, 330, 44, 34, 320, 236
X, Y = lambda n: L + pw * n / 1000, lambda v: T + ph * (1 - v)
b = [text(0, 18, 'chance to be right', 't-tick')]
for v in (0, .25, .5, .75, 1):
    b += [f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{L + pw}" y2="{Y(v):.1f}"/>', text(L - 8, Y(v) + 4, f'{v:g}', 't-tick', 'end')]
for n in (0, 250, 500, 750, 1000):
    b.append(text(X(n), T + ph + 20, f'{n:,}', 't-tick', 'middle'))
b += [f'<line class="axis" x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}"/>', text(L + pw / 2, h - 12, 'tokens written', 't-tick', 'middle')]
for key, r, l, s, name in (('0.01_0.2', .2, 'l3', 's3', 'repair 20%: 0.95'), ('0.01_0.01', .01, 'l1', 's1', 'repair 1%: 0.50'), ('0.01_0', 0, 'l2', 's2', 'no way back: 0')):
    pts = ' '.join(f'{X(n):.1f},{Y(formula(.01, r, n)):.1f}' for n in range(0, 1001, 8))
    b.append(f'<polyline class="{l}" points="{pts}"/>')
    for n, c in zip(E[key]['n'], E[key]['counted']):
        b.append(f'<g class="mark"><title>{esc(name)}, {n} tokens, counted {c:.4f}</title><circle class="{s} ring" cx="{X(n):.1f}" cy="{Y(c):.1f}" r="5"/></g>')
    y = Y(E[key]['counted'][-1])
    y += 22 if r == .2 else -14
    b.append(text(L + pw, y, name, 't-note', 'end'))
F['errors'] = small(svg(w, h, 'Chance to be right against the number of tokens, with an error rate of 1 percent. Without repair it falls from 1 to 0.37 at 100 tokens and to almost 0 at 1,000. With repair of 1 percent it settles at 0.5, with 20 percent at 0.95.', b))

json.dump(F, open(os.path.join(RESULTS, 'figs_g1.json'), 'w'), indent=1)
print(len(F), 'charts')
