"""Charts of source part 4, from the saved results of h4_galton, h4_spam, h4_trees and h4_kernel, and from Galton's table of 1907.
Writes results/figs_part4.json."""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '../papers/deepseek-v32'))
from figlib import bar_path, lines_chart, svg, text
res = lambda n: json.load(open(os.path.join(HERE, 'results', n + '.json')))
F = {}

# 1. Galton's averages, the line of equality and the fitted line
g = res('h4_galton'); L, T, pw, ph = 62, 36, 440, 330; lo, hi = 63.5, 73.5
X = lambda v: L + (v - lo) / (hi - lo) * pw
Y = lambda v: T + ph - (v - lo) / (hi - lo) * ph
b = []
for t in range(64, 74, 2):
    b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{L + pw}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, t, 't-tick', 'end'), text(X(t), T + ph + 20, t, 't-tick', 'middle')]
b.append(f'<line class="axis" x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}"/>')
b.append(f'<line class="l4" stroke-dasharray="6 5" x1="{X(64):.1f}" y1="{Y(64):.1f}" x2="{X(73):.1f}" y2="{Y(73):.1f}"/>')
b.append(f'<line class="l1" x1="{X(64):.1f}" y1="{Y(g["w"] * 64 + g["b"]):.1f}" x2="{X(73):.1f}" y2="{Y(g["w"] * 73 + g["b"]):.1f}"/>')
for k, (n, avg, _) in g['groups'].items():
    b.append(f'<g class="mark"><title>parents {k} in: {n} children, average {avg:.2f} in</title><circle class="s2 ring" cx="{X(float(k)):.1f}" cy="{Y(avg):.1f}" r="{3 + math.sqrt(n) * 0.62:.1f}"/></g>')
b += [text(X(73) + 12, Y(73) + 2, 'if children were'), text(X(73) + 12, Y(73) + 20, 'just like their parents'), text(X(73) + 12, Y(71.1) + 2, 'least squares:'), text(X(73) + 12, Y(71.1) + 20, f'slope {g["w"]:.3f}')]
b += [text(L + pw / 2, T + ph + 42, 'average height of the parents, inches', 't-tick', 'middle'), text(L - 50, T - 14, 'average height of their grown children, inches', 't-tick')]
F['h4_galton'] = svg(720, 424, 'Average height of the children for each height of the parents. The points follow a line that is flatter than the line of equality.', b)

# 2. Three old methods on one pile of e-mails
s = res('h4_spam'); rows = [('always "not spam"', s['base'], 's3'), ('naive Bayes (48 words, yes or no)', s['bayes'], 's1'), ('nearest neighbours, k = 5', s['knn']['5'], 's1'), ('logistic regression', s['logistic'], 's2')]
b = []
for i, (n, v, c) in enumerate(rows):
    y = 20 + i * 46
    b += [text(250, y + 19, n, 't-note', 'end'), f'<path class="{c}" d="{bar_path(262, y, 380 * v, 28, True)}"/>', text(270 + 380 * v, y + 19, f'{100 * v:.1f}%', 't-note')]
F['h4_spam'] = svg(720, 206, 'Share of 920 test e-mails sorted correctly: always not spam 59.3%, naive Bayes 86.1%, nearest neighbours 93.2%, logistic regression 94.3%.', b)

# 3. The ox: nineteen percentiles of 787 guesses, as Galton printed them
q = [1074, 1109, 1126, 1148, 1162, 1174, 1181, 1188, 1197, 1207, 1214, 1219, 1225, 1230, 1236, 1243, 1254, 1267, 1293]
xs = list(range(5, 100, 5)); L, T, pw, ph = 70, 34, 560, 250
X = lambda v: L + v / 100 * pw
Y = lambda v: T + ph - (v - 1050) / 260 * ph
b = []
for t in (1050, 1100, 1150, 1200, 1250, 1300):
    b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{L + pw}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, f'{t:,}', 't-tick', 'end')]
b += [text(X(t), T + ph + 20, f'{t}%', 't-tick', 'middle') for t in (5, 25, 50, 75, 95)]
b.append(f'<line class="l2" stroke-dasharray="6 5" x1="{L}" y1="{Y(1198):.1f}" x2="{L + pw}" y2="{Y(1198):.1f}"/>')
b.append('<polyline class="l1" points="' + ' '.join(f'{X(x):.1f},{Y(v):.1f}' for x, v in zip(xs, q)) + '"/>')
b += [f'<g class="mark"><title>{x}% of the guesses were below {v:,} lb</title><circle class="s1 ring" cx="{X(x):.1f}" cy="{Y(v):.1f}" r="5"/></g>' for x, v in zip(xs, q)]
b += [text(L + 8, Y(1198) - 8, 'the ox: 1,198 lb'), text(X(50) + 4, Y(1207) + 40, 'middle guess: 1,207 lb'), text(L + pw / 2, T + ph + 42, 'share of the 787 guesses that were lower', 't-tick', 'middle'), text(L - 54, T - 12, 'guess, pounds', 't-tick')]
F['h4_ox'] = svg(720, 334, 'Galton table of guesses. The lowest 5 percent are below 1,074 pounds, the middle guess is 1,207, the top 5 percent are above 1,293. The ox weighed 1,198.', b)

# 4. One tree: errors on its own examples and on new ones
t = res('h4_trees'); D = t['depth']
F['h4_depth'] = lines_chart(720, 320, 'Errors of one tree by number of leaves. On its own examples the error falls to 0.1 percent. On new ones it falls to 7.8 percent and rises again to 9.0.', [d[1] for d in D],
    [('new e-mails', [round(100 * d[3], 1) for d in D], 'l2', 's2'), ('its own examples', [round(100 * d[2], 1) for d in D], 'l1', 's1')], 'leaves of the tree (log scale)', 'errors, %', 0, 25, [0, 5, 10, 15, 20, 25], xlog=True, xticks=[d[1] for d in D], fmt=lambda v: f'{v:g}', right=190)

# 5. Many trees
ks = [1, 2, 5, 10, 20, 50, 100, 200, 300]; pick = lambda k: [round(100 * t[k][i - 1], 1) for i in ks]
F['h4_many'] = lines_chart(720, 360, 'Errors on new e-mails against the number of trees, for a random forest, AdaBoost and gradient boosting. All three end near 5 percent.', ks,
    [('random forest', pick('forest'), 'l1', 's1'), ('AdaBoost', pick('ada'), 'l3', 's3'), ('gradient boosting', pick('gb'), 'l2', 's2')], 'number of trees (log scale)', 'errors on new e-mails, %', 0, 45, [0, 10, 20, 30, 40], xlog=True, fmt=lambda v: f'{v:g}', right=190)

# 6. The ring and the border that the kernel found
k = res('h4_kernel'); S = 62; cx, cy = 190, 176; w, bb = k['w'], k['b']
pt = lambda x, y: (cx + S * x, cy - S * y)
ring = []
for i in range(121):
    a = 2 * math.pi * i / 120; c, d = math.cos(a), math.sin(a)
    r = math.sqrt(-bb / (w[0] * c * c + w[1] * math.sqrt(2) * c * d + w[2] * d * d)); ring.append('%.1f,%.1f' % pt(r * c, r * d))
b = ['<polyline class="l3" points="' + ' '.join(ring) + '"/>']
for i, ((x, y), lab) in enumerate(zip(k['X'], k['s'])):
    px, py = pt(x, y); b.append(f'<circle class="{"s2" if lab > 0 else "s1"}" cx="{px:.1f}" cy="{py:.1f}" r="4.5"/>')
    if i in k['sv']: b.append(f'<circle class="l3" style="fill:none" cx="{px:.1f}" cy="{py:.1f}" r="9"/>')
b.append(text(cx, 346, 'the plane: the border is a closed curve', 't-tick', 'middle'))
ox, oy = 420, 310; U = lambda v: ox + v * 42; V = lambda v: oy - v * 42      # the lifted view: x1^2 and x2^2
b += [f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox + 262}" y2="{oy}"/>', f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - 262}"/>']
b.append(f'<line class="l3" x1="{U(0)}" y1="{V(-bb / w[2]):.1f}" x2="{U(-bb / w[0]):.1f}" y2="{V(0)}"/>')
for (x, y), lab in zip(k['X'], k['s']): b.append(f'<circle class="{"s2" if lab > 0 else "s1"}" cx="{U(x * x):.1f}" cy="{V(y * y):.1f}" r="4.5"/>')
b += [text(ox + 131, 346, 'lifted: first number squared, second squared', 't-tick', 'middle'), text(ox + 120, 60, 'here one straight cut is enough')]
F['h4_ring'] = svg(720, 364, 'Left: a cluster inside a ring of points, separated by a closed curve. Right: the same points drawn by the squares of their two numbers, separated by a straight line.', b)
json.dump(F, open(os.path.join(HERE, 'results/figs_part4.json'), 'w'), indent=1); print(list(F))
