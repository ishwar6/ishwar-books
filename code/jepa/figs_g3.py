"""Charts of JEPA page group 3, drawn from results/g3_*.json. Writes results/figs_g3.json."""
import json, math, os
from figlib import lines_chart, svg, text
HERE = os.path.dirname(os.path.abspath(__file__))
res = lambda n: json.load(open(os.path.join(HERE, f'results/{n}.json')))
F = {}

# 11: the squared bias of a neighbour probe
k = res('g3_gaussian')['knn']
F['g3_knn'] = lines_chart(720, 350, 'Squared bias divided by its small-radius scale, for radius 0.1, 0.2, 0.4 and 0.8. Gaussian 0.99 to 0.70. Logistic 1.09 to 0.79. Laplace 1.85 to 0.94. Flat box 4.33 to 0.54: worst at a small radius and best at a large one.',
    k['radii'], [(n, [round(v, 2) for v in k['laws'][m]['ratio']], l, d) for n, m, l, d in (('Gaussian', 'Gaussian', 'l3', 's3'), ('logistic', 'logistic', 'l1', 's1'), ('Laplace', 'Laplace', 'l4', 's4'), ('flat box', 'flat box', 'l2', 's2'))],
    'radius of the neighbourhood (the cloud has standard deviation 1)', 'squared bias / (r⁴/9)', 0, 4.5, [0, 1, 2, 3, 4], xlog=True, fmt=lambda v: f'{v:g}', right=140)

# 12: the average arrow against t
T = [i / 4 for i in range(17)]
F['g3_curve'] = lines_chart(720, 340, 'Horizontal part of the average arrow against t. For one point at 0 it stays at 1. For the bell it falls smoothly to 0. For the three points it follows the bell until t is about 2, and then goes below zero.',
    T, [('one point at 0', [1.0] * 17, 'l2', 's2'), ('bell', [round(math.exp(-t * t / 2), 3) for t in T], 'l3', 's3'), ('−1, 0, 1', [round((1 + 2 * math.cos(t)) / 3, 3) for t in T], 'l1', 's1')],
    't: how strongly a point turns its arrow', 'average arrow, horizontal part', -0.4, 1, [0, .5, 1], xticks=[0, 1, 2, 3, 4], fmt=lambda v: f'{v:g}', right=150)

# 12: free points before and after
P = res('g3_sigreg_points')
runs = res('g3_sigreg')['runs']
S, gap, L, top = 150, 14, 82, 44
b = [text(L + i * (S + gap) + S / 2, 24, n, 't-title', 'middle') for i, n in enumerate(('start', 'after SIGReg', 'after VICReg terms'))]
for r, name in enumerate(('X', 'ring', 'clump')):
    y0 = top + r * (S + gap)
    b.append(text(L - 12, y0 + S / 2 + 4, name, 't-title', 'end'))
    for c, (key, cls) in enumerate((('start', 's1'), ('SIGReg', 's3'), ('VICReg', 's2'))):
        x0 = L + c * (S + gap)
        b.append(f'<rect class="grid" x="{x0}" y="{y0}" width="{S}" height="{S}" rx="8" fill="none"/>')
        b += [f'<circle class="{cls}" cx="{x0 + S / 2 + px * 24:.1f}" cy="{y0 + S / 2 - py * 24:.1f}" r="2"/>' for px, py in P[name][key] if abs(px) < 3 and abs(py) < 3]
F['g3_free'] = svg(L + 3 * (S + gap) + 10, top + 3 * (S + gap), 'Nine small pictures. Three start clouds: an X, a ring and a clump. After training with SIGReg all three are round clouds that are dense in the middle. After training with the variance and covariance terms, the X is still an X, the ring is still a ring, and the clump became four lumps in the corners.', b)

# 13: which lost directions does a batch show
rows = [r for r in res('g3_limits')['lost'] if r['slices'] == 256]
F['g3_lost'] = lines_chart(720, 340, 'Share of batches that the test finds suspicious, against the batch size. With 32 of 64 directions: 99 to 100 percent. With 48: 38, 89, then 100 percent. With 60: 9, 11, 32, 72, 99 percent.',
    [r['n'] for r in rows], [(f'{q} of 64 used', [round(100 * r['seen'][q]) for r in rows], l, d) for q, l, d in (('32', 'l3', 's3'), ('48', 'l1', 's1'), ('60', 'l2', 's2'))],
    'points in the batch', 'batches found suspicious, %', 0, 100, [0, 25, 50, 75, 100], xlog=True, fmt=lambda v: f'{v:g}%', right=180)

# 13: our training runs, one dot for each seed
runs = res('g3_train')['runs']
arms = [('lambda 0', 'λ = 0', 's2'), ('lambda 0.002', '0.002', 's3'), ('lambda 0.02', '0.02', 's3'), ('lambda 0.2', '0.2', 's3'), ('lambda 0.8', '0.8', 's3'), ('late', '0, then 0.02', 's1')]
W, H, L, T, B = 720, 330, 64, 30, 44
Y = lambda v: T + (60 - v) / 45 * (H - T - B)
b = [f'<line class="grid" x1="{L}" y1="{Y(v):.1f}" x2="{W - 20}" y2="{Y(v):.1f}"/>' + text(L - 8, Y(v) + 4, f'{v}%', 't-tick', 'end') for v in (20, 30, 40, 50, 60)]
start = sum(r[0]['knn'] for v in runs.values() for r in v) / sum(len(v) for v in runs.values())
b += [f'<line class="axis" x1="{L}" y1="{Y(start):.1f}" x2="{W - 20}" y2="{Y(start):.1f}" stroke-dasharray="6 5"/>', text(W - 22, Y(start) + 18, f'before training: {start:.0f}%', 't-note', 'end')]
says = []
for i, (k, name, cls) in enumerate(arms):
    x = L + 54 + i * 104
    v = [r[-1]['knn'] for r in runs.get(k, [])]
    b.append(text(x, H - 18, name, 't-note', 'middle'))
    if not v: continue
    m = sum(v) / len(v); says.append(f'{name}: {m:.1f} percent')
    b.append(f'<rect class="{cls}" x="{x - 26}" y="{Y(m) - 1.5:.1f}" width="52" height="3" rx="1.5"/>' + text(x, Y(max(v)) - 14, f'{m:.1f}', 't-note', 'middle'))
    b += [f'<g class="mark"><title>{name}, seed {j}: {q:.1f}%</title><circle class="{cls} ring" cx="{x + (j - 1) * 14}" cy="{Y(q):.1f}" r="5"/></g>' for j, q in enumerate(v)]
b.append(text(L - 50, T - 12, 'k-NN accuracy on CIFAR-10', 't-tick'))
F['g3_train'] = svg(W, H, 'Accuracy for each weight of SIGReg, mean of three seeds. ' + '. '.join(says) + f'. Before training: {start:.0f} percent.', b)
json.dump(F, open(os.path.join(HERE, 'results/figs_g3.json'), 'w'), indent=1); print(list(F))
