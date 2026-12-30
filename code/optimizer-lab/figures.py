"""Theme-aware SVG figures for the optimizer research log, drawn from results/curves.json and results/summary.json.
Classes (s1, l1, t-note, ...) are styled by the site's CSS, so every figure follows the dark and light themes.
Run: python code/optimizer-lab/figures.py  -> results/figures.json (assemble.py inlines them)."""
import json
from pathlib import Path
from html import escape

R = Path(__file__).resolve().parent / 'results'
J = lambda n: json.loads((R / f'{n}.json').read_text())

def text(x, y, s, cls='t-note', anchor='middle'):
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{escape(str(s))}</text>'
def rect(x, y, w, h, cls='s1', rx=3):
    return f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" rx="{rx}"/>'
def line(x, y, a, b, cls='edge'):
    return f'<line class="{cls}" x1="{x:.1f}" y1="{y:.1f}" x2="{a:.1f}" y2="{b:.1f}"/>'
def poly(pts, cls='l1'):
    return f'<polyline class="{cls}" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>'
def svg(h, body, label, w=760):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">{body}</svg>'
def legend(items, x, y, gap=22):
    out = ''
    for lab, cls, kind in items:
        if kind == 'line':
            out += line(x, y - 4, x + 22, y - 4, cls); x0 = x + 28
        else:
            out += rect(x, y - 11, 12, 12, cls, 2); x0 = x + 18
        out += text(x0, y, lab, 't-tick', 'start')
        x = x0 + 7.0 * len(lab) + gap
    return out

S, C = J('summary'), J('curves')
f = {}

# 1. loss curves
x0, y0, w, h = 70, 50, 640, 260
lo, hi, xm = 1.7, 2.7, 30
X = lambda t: x0 + w * t / xm
Y = lambda v: y0 + h - h * (min(max(v, lo), hi) - lo) / (hi - lo)
b = ''
for v in (1.8, 2.0, 2.2, 2.4, 2.6):
    b += line(x0, Y(v), x0 + w, Y(v), 'grid') + text(x0 - 8, Y(v) + 4, f'{v:.1f}', 't-tick', 'end')
for t in (0, 5, 10, 15, 20, 25, 30):
    b += text(X(t), y0 + h + 18, f'{t}M', 't-tick')
b += line(x0, y0 + h, x0 + w, y0 + h, 'axis') + text(x0 + w / 2, y0 + h + 40, 'training tokens', 't-tick')
b += text(x0 - 8, y0 - 12, 'validation loss of the averaged weights', 't-tick', 'start')
b += line(x0, Y(2.09), x0 + w, Y(2.09), 'base-line') + text(x0 + w - 4, Y(2.09) - 6, 'target 2.09', 't-val', 'end')
for key, cls in (('adamw', 'l2'), ('combined_30m', 'l3'), ('combined_12m', 'l1')):
    b += poly([(X(p['tokens'] / 1e6), Y(p['val'])) for p in C[key] if p['val'] <= hi and p['tokens'] > 0], cls)
b += legend([('AdamW, 30M schedule', 'l2', 'line'), ('combined method, 12M schedule', 'l1', 'line'),
             ('combined method, 30M schedule', 'l3', 'line')], x0, 16)
a, c12, c30 = C['adamw'][-1], C['combined_12m'][-1], C['combined_30m'][-1]
f['curves'] = svg(360, b, f'Validation loss against training tokens on the 17.4M model, seed 33. The combined method crosses 2.09 near 8.5 million tokens and AdamW near 17 million. After 30 million tokens AdamW ends at {a["val"]:.3f} and the combined method at {c30["val"]:.3f}.')

# 2. what orthogonalization does (hand example)
b = ''
for gx, title, vals in ((60, 'momentum matrix: stretch along its 3 directions', (3.0, 1.0, 0.2)), (420, 'Muon step: every direction stretched by 1', (1.0, 1.0, 1.0))):
    b += text(gx, 30, title, 't-title', 'start')
    b += line(gx, 210, gx + 280, 210, 'axis')
    for i, v in enumerate(vals):
        bh = 50 * v
        b += rect(gx + 20 + i * 90, 210 - bh, 60, bh, 's1' if gx < 400 else 's2')
        b += text(gx + 50 + i * 90, 204 - bh, f'{v:g}', 't-val') + text(gx + 50 + i * 90, 228, f'direction {i + 1}', 't-tick')
b += text(380, 130, '\u2192', 't-title')
f['ortho'] = svg(245, b, 'A hand example. The momentum matrix stretches its three directions by 3, 1 and 0.2. Muon keeps the directions and sets every stretch to 1.')

# 3. the ladder: what each change was worth
rows = S['ladder']
rh, top, zx, sc = 26, 44, 370, 6.5
b = text(zx, 24, 'tokens saved to reach the target (percent)', 't-tick')
b += line(zx, top - 6, zx, top + rh * len(rows), 'axis')
for i, r in enumerate(rows):
    y = top + i * rh
    g = r['gain']; cls = 's1' if r['kind'] == 'pairs' else 's3'
    bw = abs(g) * sc
    b += rect(zx if g >= 0 else zx - bw, y + 4, bw, rh - 10, cls)
    b += text(zx + bw + 6 if g >= 0 else zx + 6, y + rh / 2 + 4, f'{g:+.1f}%  ({r["where"]})', 't-tick', 'start')
    b += text((zx - 8) if g >= 0 else (zx - bw - 8), y + rh / 2 + 4, r['name'], 't-note', 'end')
b += legend([('confirmed on fresh seeds', 's1', 'box'), ('one-seed screen', 's3', 'box')], 20, top + rh * len(rows) + 22)
f['ladder'] = svg(top + rh * len(rows) + 36, b, 'Tokens saved by each change, largest first. Muon in place of AdamW saves 32 percent, a shorter schedule 13 percent, a higher embedding learning rate 11 percent, and most later ideas save less than 1 percent or cost tokens.')

# 4. combined method against tuned AdamW at three sizes
b = ''
x0, y0, h = 80, 50, 190
Y = lambda v: y0 + h - h * v
for v in (0, 0.25, 0.5, 0.75, 1.0):
    b += line(x0, Y(v), 700, Y(v), 'grid') + text(x0 - 8, Y(v) + 4, f'{v:.2f}', 't-tick', 'end')
b += text(x0 - 8, y0 - 14, 'cost relative to tuned AdamW (1.00 = the same)', 't-tick', 'start')
for i, r in enumerate(S['vs_adamw']):
    gx = x0 + 50 + i * 200
    for j, (k, cls) in enumerate((('seconds', 's1'), ('tokens', 's2'))):
        b += rect(gx + j * 62, Y(r[k]), 54, h * r[k], cls) + text(gx + j * 62 + 27, Y(r[k]) - 6, f'{r[k]:.3f}', 't-val')
    b += text(gx + 58, y0 + h + 18, f'{r["size"]} parameters', 't-tick') + text(gx + 58, y0 + h + 34, f'{r["pairs"]} pairs faster', 't-tick')
b += line(x0, y0 + h, 700, y0 + h, 'axis')
b += legend([('seconds to 2.09', 's1', 'box'), ('tokens to 2.09', 's2', 'box')], x0, 16)
f['sizes'] = svg(300, b, 'The combined method needs about half the seconds and half the tokens of tuned AdamW at 6.9, 17.4 and 64.4 million parameters.')

# 5. data-aware step across sizes
b = ''
Y = lambda v: y0 + h - h * v / 10
for v in (0, 2, 4, 6, 8, 10):
    b += line(x0, Y(v), 700, Y(v), 'grid') + text(x0 - 8, Y(v) + 4, f'{v}%', 't-tick', 'end')
b += text(x0 - 8, y0 - 14, 'saved against the combined method', 't-tick', 'start')
for i, r in enumerate(S['data_aware']):
    gx = x0 + 50 + i * 200
    for j, (k, cls) in enumerate((('tokens', 's2'), ('seconds', 's1'))):
        b += rect(gx + j * 62, Y(r[k]), 54, h * r[k] / 10, cls) + text(gx + j * 62 + 27, Y(r[k]) - 6, f'{r[k]:.1f}%', 't-val')
    b += text(gx + 58, y0 + h + 18, f'{r["size"]} parameters', 't-tick') + text(gx + 58, y0 + h + 34, f'{r["pairs"]} fresh seeds', 't-tick')
b += line(x0, y0 + h, 700, y0 + h, 'axis')
b += legend([('tokens to 2.09', 's2', 'box'), ('seconds to 2.09', 's1', 'box')], x0, 16)
f['dataaware'] = svg(300, b, 'The data-aware step saves 2.3, 7.1 and 6.8 percent of tokens at the three sizes, and 0, 4.0 and 2.2 percent of seconds.')

# 6. where one training step spends its time
m = S['step_ms']; tot = sum(m.values()); x, sc = 40, 680 / tot
b = text(40, 26, f'one training step of the 64.4M model with the data-aware step: {tot:,} ms', 't-title', 'start')
for k, lab, cls in (('forward_backward', 'forward and backward pass', 's1'), ('optimizer_base', 'Muon step', 's2'),
                    ('extra_products', 'extra products', 's3'), ('refresh', 'refresh', 's4')):
    bw = m[k] * sc
    b += rect(x, 44, bw - 2, 46, cls)
    if bw > 90: b += text(x + bw / 2, 110, f'{lab}: {m[k]:,} ms', 't-tick')
    x += bw
b += text(720, 132, f'extra products {m["extra_products"]} ms, statistics refresh {m["refresh"]} ms (averaged per step)', 't-tick', 'end')
f['steptime'] = svg(146, b, f'Of {tot:,} ms per step, the forward and backward pass takes {m["forward_backward"]:,} ms, the Muon step {m["optimizer_base"]} ms, and the data-aware extras {m["extra_products"] + m["refresh"]} ms.')

(R / 'figures.json').write_text(json.dumps(f) + '\n')
print('figures:', len(f), ', '.join(f))
