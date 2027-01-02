"""Figures for Part 5, drawn from results/part5_*.json. Writes results/figs_part5.json (key -> svg string).
CSS classes only, so every theme works."""
import json, math, os
from figlib import svg, text, esc
from vitfig import line

HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda n: json.load(open(f'{HERE}/results/{n}.json'))
F = {}


def frame(x0, y0, w, h, lo, hi, ticks, fmt, label):
    """Axis, grid lines and a title for the vertical axis. Returns the parts and the function value -> y"""
    Y = lambda v: y0 + h - (v - lo) / (hi - lo) * h
    b = [text(x0 - 44, y0 - 16, label, 't-tick')]
    for v in ticks:
        b += [f'<line class="grid" x1="{x0}" y1="{Y(v):.1f}" x2="{x0 + w}" y2="{Y(v):.1f}"/>', text(x0 - 8, Y(v) + 4, fmt(v), 't-tick', 'end')]
    return b + [f'<line class="axis" x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0 + h}"/>'], Y


def dot(x, y, cls, title, r=6, square=False):
    el = f'<rect class="{cls} ring" x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" rx="1.5"/>' if square else f'<circle class="{cls} ring" cx="{x:.1f}" cy="{y:.1f}" r="{r}"/>'
    return f'<g class="mark"><title>{esc(title)}</title>{el}</g>'


def path(points, cls):
    return f'<path class="{cls}" fill="none" d="M{"L".join(f"{x:.1f} {y:.1f}" for x, y in points)}"/>'


def legend(x, y, items, dx):
    return [p for i, (s, cls, sq) in enumerate(items) for p in (dot(x + i * dx + 6, y - 4, cls, s, 5, sq), text(x + i * dx + 17, y, s, 't-tick'))]


def scatter():
    S = J('part5_scaling')
    x0, y0, w, h = 64, 62, 620, 290
    b, Y = frame(x0, y0, w, h, 89, 96.3, range(89, 97), lambda v: f'{v}', 'mean accuracy on five tasks, %')
    X = lambda e: x0 + (math.log10(e) - math.log10(40)) / (math.log10(6000) - math.log10(40)) * w
    for e in (50, 100, 200, 500, 1000, 2000, 5000):
        b += [f'<line class="grid" x1="{X(e):.1f}" y1="{y0}" x2="{X(e):.1f}" y2="{y0 + h}"/>', text(X(e), y0 + h + 20, f'{e:,}', 't-tick', 'middle')]
    b.append(text(x0 + w / 2, y0 + h + 42, 'exaFLOPs of pre-training; each step to the right multiplies', 't-tick', 'middle'))
    res, best, top = sorted((r for r in S['rows'] if r['family'] == 'ResNet'), key=lambda r: r['exa']), [], 0
    for r in res:
        if r['avg5'] > top: best.append(r); top = r['avg5']
    b.append(path([(X(r['exa']), Y(r['avg5'])) for r in best], 'l2'))
    for (name, ep, price, ratio) in S['ratio']:
        if price:
            r = next(q for q in S['rows'] if q['name'] == name and q['epochs'] == ep)
            b += [line(X(r['exa']) + 8, Y(r['avg5']), X(price) - 3, Y(r['avg5']), 'edge', 'ah'), text((X(r['exa']) + X(price)) / 2 + (-24 if name == 'ViT-B/16' else 6), Y(r['avg5']) + (17 if name == 'ViT-B/16' else -7), f'× {ratio:.1f}', 't-note t-strong', 'middle')]
    for r in S['rows']:
        cls, sq = {'ViT': ('s1', False), 'ResNet': ('s2', True), 'Hybrid': ('s3', False)}.get(r['family'], ('s3', False))
        b.append(dot(X(r['exa']), Y(r['avg5']), cls, f"{r['name']}, {r['epochs']} epochs: {r['avg5']:.2f}% for {r['exa']:,} exaFLOPs", 6, sq))
    for name, ep, dx, dy, an in [('ViT-B/32', 7, -10, 4, 'end'), ('ViT-B/16', 7, 2, 20, 'middle'), ('ViT-L/32', 7, -4, 20, 'end'), ('ViT-L/16', 7, 4, -12, 'end'), ('ViT-H/14', 14, -11, -6, 'end')]:
        r = next(q for q in S['rows'] if q['name'] == name and q['epochs'] == ep)
        if name != 'ViT-B/16': b.append(text(max(X(r['exa']) + dx, x0 + 52) if an == 'end' else X(r['exa']) + dx, Y(r['avg5']) + (dy if name != 'ViT-B/32' else -12), name, 't-tick', an))
    b += legend(x0 + 150, 22, [('ViT', 's1', False), ('Hybrid', 's3', False), ('ResNet', 's2', True)], 110)
    return svg(720, 412, 'Scatter of pre-training compute against the mean accuracy on five tasks for the eighteen models of Table 6. ViTs and hybrids lie above the line of the best ResNets. Arrows from ViT-B/32, ViT-B/16 and ViT-L/32 to the ResNet line show 2.8, 3.0 and 6.0 times more compute for the same accuracy.', b)


def grow():
    names = {'depth 8 -> 16': 'twice as many layers', 'width 1024 -> 2048': 'tokens twice as long', 'MLP 2048 -> 4096': 'MLP twice as wide', 'patch 32 -> 16': 'patch side halved'}
    rows = [(names[n], p, m) for n, p, m in J('part5_shape')['grow'] if n in names]
    b = legend(190, 22, [('parameters', 's2', False), ('compute', 's1', False)], 130)
    for i, (n, p, m) in enumerate(rows):
        y = 44 + i * 62
        b.append(text(178, y + 27, n, 't-note', 'end'))
        for k, (v, cls, lab) in enumerate([(p, 's2', 'parameters'), (m, 's1', 'compute')]):
            b.append(f'<g class="mark"><title>{n}: {lab} × {v:.2f}</title><rect class="{cls}" x="190" y="{y + k * 22}" width="{v * 105:.1f}" height="18" rx="3"/></g>')
            b.append(text(198 + v * 105, y + k * 22 + 14, f'× {v:.2f}', 't-val'))
    b.append(f'<line class="axis" stroke-dasharray="4 4" x1="295" y1="36" x2="295" y2="290"/>')
    b.append(text(295, 308, '× 1: no change', 't-tick', 'middle'))
    return svg(700, 318, 'Bars: how much parameters and compute grow when one dimension of the base model of Figure 8 grows. ' + '; '.join(f'{n}: parameters times {p:.2f}, compute times {m:.2f}' for n, p, m in rows) + '.', b)


def speed():
    S = J('part5_shape')
    x0, y0, w, h = 60, 56, 560, 270
    b, Y = frame(x0, y0, w, h, 0, 70, range(0, 71, 10), lambda v: f'{v}', 'milliseconds for one picture')
    X = lambda s: x0 + 16 + (s - 64) / (512 - 64) * (w - 40)
    for s in S['sizes']: b.append(text(X(s), y0 + h + 20, str(s), 't-tick', 'middle'))
    b.append(text(x0 + w / 2, y0 + h + 42, 'side of the picture in pixels', 't-tick', 'middle'))
    lab = {'ViT-B/16': (0, 's1', 'l1'), 'ResNet-50': (-9, 's2', 'l2'), 'ViT-B/32': (12, 's3', 'l3')}
    for n, (dy, s, l) in lab.items():
        v = S['ms'][n]
        b.append(path([(X(a), Y(c)) for a, c in zip(S['sizes'], v)], l))
        b += [dot(X(a), Y(c), s, f'{n} at {a} pixels: {c:.2f} ms', 5) for a, c in zip(S['sizes'], v)]
        b.append(text(X(512) + 14, Y(v[-1]) + dy + 4, f'{n}: {v[-1]:.1f}', 't-note'))
    return svg(760, 378, 'Line chart of milliseconds for one picture at 64, 128, 224, 384 and 512 pixels on our machine. ViT-B/16 rises from 0.8 to 62.9, ResNet-50 from 0.6 to 14.7, ViT-B/32 from 0.5 to 12.2.', b)


def bars_poslike():
    P = J('part5_positions')['pos']
    kinds = [('near', 'touching'), ('row', 'same row'), ('col', 'same column'), ('other', 'neither')]
    x0, y0, w, h = 60, 56, 600, 240
    b, Y = frame(x0, y0, w, h, -0.2, 0.8, [-0.2, 0, 0.2, 0.4, 0.6, 0.8], lambda v: f'{v:g}'.replace('-', '−'), 'mean cosine')
    b.append(f'<line class="axis" x1="{x0}" y1="{Y(0):.1f}" x2="{x0 + w}" y2="{Y(0):.1f}"/>')
    for i, (k, lab) in enumerate(kinds):
        for j, (m, d) in enumerate(P.items()):
            v, x = d[k], x0 + 20 + i * 148 + j * 40
            b.append(f'<g class="mark"><title>{m}, {lab}: {v:.2f}</title><rect class="s{j + 1}" x="{x}" y="{min(Y(v), Y(0)):.1f}" width="34" height="{abs(Y(v) - Y(0)):.1f}" rx="3"/></g>')
            b.append(text(x + 17, Y(v) - 6 if v > 0 else Y(v) + 15, f'{v:.2f}'.replace('-', '−'), 't-val', 'middle'))
        b.append(text(x0 + 77 + i * 148, y0 + h + 22, lab, 't-note', 'middle'))
    b += legend(x0 + 190, 22, [(m, f's{j + 1}', False) for j, m in enumerate(P)], 110)
    return svg(690, 330, 'Bars of the mean cosine between position embeddings in ViT-L/32, ViT-L/16 and ViT-B/16. Touching places are most alike, about 0.6 to 0.8. Places in the same row or column are near 0.45. Places that share neither are just below zero.', b)


def distance():
    A = J('part5_attention')
    x0, y0, w, h = 56, 44, 640, 290
    b, Y = frame(x0, y0, w, h, 0, 140, range(0, 141, 20), lambda v: f'{v}', 'mean distance in pixels')
    X = lambda l: x0 + 20 + l * (w - 40) / 23
    b += [f'<line class="edge-1" stroke-dasharray="5 5" x1="{x0}" y1="{Y(A["even"]):.1f}" x2="{x0 + w}" y2="{Y(A["even"]):.1f}"/>']
    b.append(text(x0 + w - 4, Y(128), 'dashed: an even look, 116 pixels', 't-tick', 'end'))
    for l, heads in enumerate(A['distance']):
        b += [dot(X(l), Y(v), 's2' if v < 40 else 's1', f'layer {l + 1}, head {i + 1}: {v:.1f} pixels', 4) for i, v in enumerate(heads)]
        if l % 3 == 0 or l == 23: b.append(text(X(l), y0 + h + 20, str(l + 1), 't-tick', 'middle'))
    b.append(text(x0 + w / 2, y0 + h + 42, 'layer', 't-tick', 'middle'))
    b.append(text(X(6) + 2, Y(26), 'orange: heads that look nearer than 40 pixels', 't-note'))
    return svg(720, 388, 'One dot for the mean attention distance of each of the 384 heads of ViT-L/16. In layers 1 to 6 the dots spread from 21 to 121 pixels, in layers 13 to 24 they all lie near 110 pixels.', b)


def hide():
    H = J('part5_attention')['hide']
    x0, y0, w, h = 60, 56, 560, 250
    b, Y = frame(x0, y0, w, h, 0, 100, range(0, 101, 20), lambda v: f'{v}%', 'right answers')
    g = lambda s: 100 * H[s]
    items = [('nothing', [('nothing', 's4')]), ('20% hidden', [(f'{k} 20%', c) for k, c in KIND]), ('50% hidden', [(f'{k} 50%', c) for k, c in KIND])]
    x = x0 + 24
    for lab, bars in items:
        st = x
        for k, cls in bars:
            v = g(k)
            b.append(f'<g class="mark"><title>{k}: {v:.1f}%</title><rect class="{cls}" x="{x}" y="{Y(v):.1f}" width="50" height="{Y(0) - Y(v):.1f}" rx="3"/></g>')
            b.append(text(x + 25, Y(v) - 6, f'{v:.1f}', 't-val', 'middle'))
            x += 56
        b.append(text((st + x - 6) / 2, y0 + h + 22, 'nothing hidden' if lab == 'nothing' else lab, 't-note', 'middle'))
        x += 46
    b += legend(x0 + 130, 22, [('most rollout', 's2', False), ('random', 's3', False), ('least rollout', 's1', False)], 125)
    return svg(650, 342, 'Bars: accuracy of ViT-L/16 when patches are painted grey. ' + '; '.join(f'{k}: {100 * v:.1f}%' for k, v in H.items()) + '.', b)


def masked():
    M = J('part5_masked')
    R = M['runs']
    x0, y0, w, h = 60, 56, 560, 240
    b, Y = frame(x0, y0, w, h, 0, 80, range(0, 81, 20), lambda v: f'{v}%', 'right answers, ten classes')
    for i, (k, lab, cls) in enumerate([('scratch', 'labels only', 's2'), ('long', 'labels only, longer', 's3'), ('pre', 'masked first', 's1')]):
        v = [100 * r[k] for r in R]; m = sum(v) / len(v); x = x0 + 40 + i * 175
        b.append(f'<g class="mark"><title>{lab}: mean {m:.1f}%</title><rect class="{cls}" x="{x}" y="{Y(m):.1f}" width="110" height="{Y(0) - Y(m):.1f}" rx="4"/></g>')
        b += [dot(x + 30 + 25 * j, Y(q), 's4', f'{lab}, run {j + 1}: {q:.1f}%', 4) for j, q in enumerate(v)]
        b += [text(x + 55, Y(max(v)) - 12, f'{m:.1f}%', 't-val', 'middle'), text(x + 55, y0 + h + 22, lab, 't-note', 'middle')]
    return svg(650, 332, 'Bars with one dot for each of the three runs of our small experiment, accuracy on ten classes: learning from labels only, the same for longer, and filling in hidden patches first.', b)


KIND = [('most rollout', 's2'), ('random', 's3'), ('least rollout', 's1')]
F.update(p5_scatter=scatter(), p5_grow=grow(), p5_speed=speed(), p5_poslike=bars_poslike(), p5_distance=distance(), p5_hide=hide(), p5_masked=masked())
json.dump(F, open(f'{HERE}/results/figs_part5.json', 'w'))
print(', '.join(F))
