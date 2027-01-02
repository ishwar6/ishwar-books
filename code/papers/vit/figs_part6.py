"""Figures for Part 6, drawn from results/part6_*.json and from numbers that the papers print (named beside each).
Writes results/figs_part6.json (key -> svg string). CSS classes only, so every theme works."""
import json, math, os
from figlib import svg, text
from figs_part5 import frame, dot, path, legend, J

HERE = os.path.dirname(os.path.abspath(__file__))
F = {}


def windows():
    S = J('part6_after')['swin']
    x0, y0, w, h = 76, 56, 540, 260
    b, Y = frame(x0, y0, w, h, 0, 5, range(6), lambda v: ['1', '10', '100', '1,000', '10,000', '100,000'][v], 'million multiply-adds')
    for i, (s, full, win, ratio) in enumerate(S):
        x = x0 + 30 + i * 128
        for j, (v, cls, lab) in enumerate([(full, 's2', 'all patches'), (win, 's1', 'windows of 7 × 7')]):
            y = Y(math.log10(v))
            b.append(f'<g class="mark"><title>{s} × {s} patches, {lab}: {v:,.0f} million</title><rect class="{cls}" x="{x + j * 44}" y="{y:.1f}" width="40" height="{Y(0) - y:.1f}" rx="3"/></g>')
            b.append(text(x + j * 44 + 20, y - 6, f'{v:,.0f}', 't-val', 'middle'))
        b += [text(x + 42, y0 + h + 20, f'{s} × {s}', 't-note', 'middle'), text(x + 42, y0 + h + 40, f'{ratio:.1f} × less', 't-tick', 'middle')]
    b += legend(x0 + 170, 22, [('all patches', 's2', False), ('windows of 7 × 7', 's1', False)], 120)
    return svg(650, 368, 'Bars on a scale where each step is ten times more: cost of one attention step for four grid sizes. ' + '; '.join(f'{s} by {s} patches: {a:,.0f} against {c:,.0f} million' for s, a, c, _ in S) + '.', b)


def size():
    rows = [('ViT-B', 86), ('ViT-L', 307), ('ViT-H', 632), ('ViT-G', 1843), ('ViT-22B', 21743)]     # Table 1 of ViT, Table 1 of ViT-22B
    b = [text(20, 24, 'million parameters; each thin line is ten times more', 't-tick')]
    X = lambda v: 90 + (math.log10(v) - 1) * 150
    for v in (10, 100, 1000, 10000):
        b += [f'<line class="grid" x1="{X(v):.1f}" y1="38" x2="{X(v):.1f}" y2="222"/>', text(X(v), 240, f'{v:,}', 't-tick', 'middle')]
    for i, (n, v) in enumerate(rows):
        y = 46 + i * 35
        b.append(f'<g class="mark"><title>{n}: {v:,} million</title><rect class="{"s1" if v > 1000 else "s3"}" x="90" y="{y}" width="{X(v) - 90:.1f}" height="22" rx="3"/></g>')
        b += [text(80, y + 16, n, 't-note', 'end'), text(X(v) + 8, y + 16, f'{v:,}', 't-val')]
    return svg(680, 252, 'Bars of the number of parameters: ' + ', '.join(f'{n} {v:,} million' for n, v in rows) + '.', b)


def ratio():
    x = [10, 20, 30, 40, 50, 60, 70, 75, 80, 90]                                                       # Figure 5 of MAE
    fine = [83.2, 83.4, 83.4, 84.7, 84.9, 85.0, 84.9, 84.9, 84.5, 83.0]
    probe = [54.6, 58.9, 61.7, 67.0, 69.9, 71.8, 73.2, 73.5, 71.8, 66.1]
    x0, y0, w, h = 60, 44, 540, 250
    b, Y = frame(x0, y0, w, h, 50, 90, range(50, 91, 10), lambda v: f'{v}%', 'accuracy on ImageNet')
    X = lambda v: x0 + 20 + (v - 10) / 80 * (w - 40)
    b += [text(X(v), y0 + h + 20, f'{v}%', 't-tick', 'middle') for v in range(10, 91, 20)]
    b.append(text(x0 + w / 2, y0 + h + 42, 'share of hidden patches', 't-tick', 'middle'))
    for vals, l, s, lab in [(fine, 'l1', 's1', 'adapt the whole model'), (probe, 'l2', 's2', 'train one new layer')]:
        b += [path([(X(a), Y(v)) for a, v in zip(x, vals)], l)] + [dot(X(a), Y(v), s, f'{lab}, {a}% hidden: {v}%', 5) for a, v in zip(x, vals)]
        b.append(text(X(25 if s == 's1' else 55), Y(vals[2]) - 16 if s == 's1' else Y(vals[5]) + 48, lab, 't-note', 'middle'))
        b.append(text(X(75), Y(vals[7]) - 11, f'{vals[7]}', 't-val', 'middle'))
    return svg(620, 350, 'Two lines from Figure 5 of the MAE paper. Adapting the whole model: 83.2% at 10% hidden, 85.0% at 60%, 84.9% at 75%, 83.0% at 90%. Training one new layer: 54.6% at 10%, 73.5% at 75%, 66.1% at 90%.', b)


def small():
    S = J('part6_limits')
    x0, y0, w, h = 60, 44, 540, 270
    b, Y = frame(x0, y0, w, h, 0, 100, range(0, 101, 20), lambda v: f'{v}%', 'right answers')
    sizes = S['sizes']; X = lambda i: x0 + 30 + i * (w - 60) / (len(sizes) - 1)
    b += [text(X(i), y0 + h + 20, str(s), 't-tick', 'middle') for i, s in enumerate(sizes)]
    b.append(text(x0 + w / 2, y0 + h + 42, 'width of the picture in pixels, inside a frame of 224', 't-tick', 'middle'))
    pct = lambda v: [100 * a if max(v) <= 1 else a for a in v]
    for n, l, s in [('ViT-B/16', 'l1', 's1'), ('ResNet-50', 'l2', 's2')]:
        v = S['small'][n]; v = pct(list(v.values()) if isinstance(v, dict) else v)
        b += [path([(X(i), Y(a)) for i, a in enumerate(v)], l)] + [dot(X(i), Y(a), s, f'{n} at {sizes[i]} pixels: {a:.1f}%', 5, s == 's2') for i, a in enumerate(v)]
    b += legend(x0 + 300, 26, [('ViT-B/16', 's1', False), ('ResNet-50', 's2', True)], 110)
    return svg(620, 372, 'Two lines: accuracy of ViT-B/16 and ResNet-50 for pictures of 224, 160, 112, 80, 56, 40 and 28 pixels inside a grey frame. ViT leads down to 80 pixels, the ResNet leads from 56 pixels down.', b)


if __name__ == '__main__':
    F.update(p6_windows=windows(), p6_size=size(), p6_ratio=ratio(), p6_small=small())
    json.dump(F, open(f'{HERE}/results/figs_part6.json', 'w'))
    print(', '.join(F))
