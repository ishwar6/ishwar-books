"""Theme-aware SVG figures for Part 5, drawn from saved results. Classes (box-1, s1, l1, t-note, ...) are
styled by the site's CSS, so every figure follows the dark and light themes.
Run: python code/sglang/figures.py  -> results/figures.json (assemble.py inlines them)."""
import json, math
from pathlib import Path
from html import escape
R = Path(__file__).resolve().parent
D = json.loads((R / 'results/experiments.json').read_text())
M = json.loads((R / 'results/measure_prefix.json').read_text())
S = json.loads((R / 'results/simulate.json').read_text())

DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs>')
def text(x, y, s, cls='t-note', anchor='middle', extra=''):
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{extra}>{escape(str(s))}</text>'
def rect(x, y, w, h, cls='box-1', rx=8):
    return f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"/>'
def line(x, y, a, b, cls='edge', arrow=False):
    tip = ' marker-end="url(#ah)"' if arrow else ''
    return f'<line class="{cls}" x1="{x:.1f}" y1="{y:.1f}" x2="{a:.1f}" y2="{b:.1f}"{tip}/>'
def mark(title, body):
    return f'<g class="mark"><title>{escape(title)}</title>{body}</g>'
def svg(h, body, label):
    return f'<svg viewBox="0 0 760 {h}" role="img" aria-label="{escape(label)}">{DEFS}{body}</svg>'
f = {}

# 1. Measured cold vs warm prefill on a real model.
rows = M['prefix_sweep']; mx = max(r['cold_ms'] for r in rows)
b = rect(170, 12, 12, 12, 's2', 3) + text(188, 23, 'cold: prefill handbook + question', 't-tick', 'start')
b += rect(430, 12, 12, 12, 's1', 3) + text(448, 23, 'warm: handbook cached, prefill the question', 't-tick', 'start')
for i, r in enumerate(rows):
    y = 44 + i * 52
    b += text(150, y + 22, f"P = {r['P']:,}", 't-note', 'end')
    wc, ww = 440 * r['cold_ms'] / mx, 440 * r['warm_ms'] / mx
    b += mark(f"P={r['P']}, S=64: cold {r['cold_ms']} ms", rect(162, y, wc, 17, 's2', 4))
    b += text(168 + wc, y + 13, f"{r['cold_ms']:.0f} ms", 't-tick', 'start')
    b += mark(f"P={r['P']}, S=64: warm {r['warm_ms']} ms", rect(162, y + 20, ww, 17, 's1', 4))
    b += text(168 + ww, y + 33, f"{r['warm_ms']:.0f} ms", 't-tick', 'start')
    b += text(745, y + 24, f"{r['speedup']:.1f}x", 't-val', 'end')
b += line(162, 40, 162, 44 + 5 * 52 - 10, 'axis')
b += text(380, 44 + 5 * 52 + 14, 'Qwen2.5-0.5B, BF16, Apple M5 Pro, PyTorch. S = 64 new tokens. Median of 9 runs.', 't-tick')
f['measured'] = svg(44 + 5 * 52 + 26, b, 'Measured prefill time, cold versus warm, for shared prefixes of 512 to 8,192 tokens. The speedup grows from 2.1x to 20.7x.')

# 2. Token granularity: page 1 radix vs 4-token blocks on request 2.
toks = [10, 11, 12, 13, 14, 15, 30, 31]
b = ''
for row, (lab, kinds, res) in enumerate([
        ('radix, page 1', ['r'] * 6 + ['c'] * 2, 'reuse 6, compute 2'),
        ('blocks of 4', ['r'] * 4 + ['l', 'l'] + ['c'] * 2, 'reuse 4, compute 4')]):
    y = 28 + row * 92
    b += text(20, y + 26, lab, 't-note', 'start')
    for i, (t, k) in enumerate(zip(toks, kinds)):
        x = 170 + i * 58
        cls = {'r': 'box-1', 'c': 'box-2', 'l': 'waste'}[k]
        b += rect(x, y, 52, 40, cls, 6) + text(x + 26, y + 26, t, 't-note')
    b += text(170, y + 62, res, 't-tick', 'start')
    if row == 1:
        b += line(170, y - 8, 398, y - 8, 'axis') + line(402, y - 8, 630, y - 8, 'axis')
        b += text(284, y - 13, 'block 1: same', 't-tick') + text(516, y - 13, 'block 2: differs at 30', 't-tick')
b += rect(170, 214, 14, 12, 'box-1', 3) + text(190, 225, 'reused', 't-tick', 'start')
b += rect(270, 214, 14, 12, 'box-2', 3) + text(290, 225, 'computed', 't-tick', 'start')
b += rect(380, 214, 14, 12, 'waste', 3) + text(400, 225, 'matches, but the rest of its block differs', 't-tick', 'start')
f['blocks'] = svg(240, b, 'With page size 1 the second request reuses six tokens. With four-token blocks it reuses four: tokens 14 and 15 match, but their block also holds 30 and 31, so the block hash differs.')

# 3. Capacity sweep: hit rate vs cache size.
cs = S['capacity_sweep']
X0, X1, Y0, Y1 = 90, 690, 272, 72
xs = lambda i: X0 + (X1 - X0) * i / (len(cs) - 1)
ys = lambda h: Y0 - (Y0 - Y1) * (h - 0.5) / 0.5
b = ''
for h in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    b += line(X0, ys(h), X1 + 20, ys(h), 'grid') + text(X0 - 10, ys(h) + 4, f'{h:.0%}', 't-tick', 'end')
for i, r in enumerate(cs):
    b += text(xs(i), Y0 + 22, f"{r['capacity_tokens']:,}", 't-tick')
b += text((X0 + X1) / 2, Y0 + 44, 'cache capacity, tokens (log scale)', 't-tick')
series = [('radix_page1', 'l1', 's1', 'tree, drops a whole leaf'), ('radix_trim', 'l3', 's3', 'tree, shortens a leaf (experimental policy)'),
          ('block16', 'l2', 's2', 'blocks of 16, LRU'), ('block64', 'l4', 's4', 'blocks of 64, LRU')]
for k, (key, lc, sc, lab) in enumerate(series):
    pts = ' '.join(f'{xs(i):.1f},{ys(r[key]):.1f}' for i, r in enumerate(cs))
    b += f'<polyline class="{lc}" points="{pts}"/>'
    for i, r in enumerate(cs):
        b += mark(f"{lab}, {r['capacity_tokens']:,} tokens: {r[key]:.1%}", f'<circle class="{sc} ring" cx="{xs(i):.1f}" cy="{ys(r[key]):.1f}" r="5"/>')
    lx = 20 + (k % 2) * 370; ly = 14 + (k // 2) * 20
    b += f'<rect class="{sc}" x="{lx}" y="{ly}" width="12" height="12" rx="3"/>' + text(lx + 18, ly + 11, lab, 't-tick', 'start')
b += line(X0, Y0, X1 + 20, Y0, 'axis')
f['capacity'] = svg(332, b, 'Hit rate against cache capacity for four caches on the same 600-request trace. Blocks beat the whole-leaf radix cache at small capacity; trimming leaf tails closes the gap.')

# 4. Scheduling timelines: FCFS vs LPM, colour = handbook.
off = S['offline_scheduling']
tmax = off['fcfs']['total_ms']
X0, W = 70, 650
xt = lambda t: X0 + W * t / tmax
b = ''
for row, (pol, lab) in enumerate([('fcfs', 'FCFS'), ('lpm', 'LPM')]):
    y = 40 + row * 78
    r = off[pol]
    b += text(20, y + 22, lab, 't-note', 'start')
    for e in r['timeline']:
        x0, x1 = xt(e['start']), xt(e['end'])
        b += mark(f"{lab}: handbook {'ABCD'[e['book']]}, {e['end'] - e['start']:.0f} ms, {e['computed']:,} tokens computed",
                  f'<rect class="s{e["book"] + 1}" x="{x0:.2f}" y="{y}" width="{max(0.8, x1 - x0 - 0.8):.2f}" height="32" rx="2"/>')
    b += text(min(xt(r['total_ms']) + 8, 745), y + 52, f"all 32 done at {r['total_ms']:,.0f} ms · {r['computed_tokens']:,} tokens computed · hit rate {r['hit_rate']:.0%}",
              't-tick', 'end' if xt(r['total_ms']) > 500 else 'start')
for k, nm in enumerate('ABCD'):
    b += f'<rect class="s{k + 1}" x="{70 + k * 120}" y="14" width="12" height="12" rx="3"/>' + text(88 + k * 120, 25, f'handbook {nm}', 't-tick', 'start')
b += line(X0, 196, X0 + W, 196, 'axis') + text(X0, 214, '0 ms', 't-tick', 'start') + text(X0 + W, 214, f'{tmax:,.0f} ms', 't-tick', 'end')
f['schedule'] = svg(226, b, 'Thirty-two waiting requests served in arrival order switch handbooks every request and take 2,630 ms. Longest-prefix-match order groups them and finishes in 740 ms.')

# 5. Jump-forward: the same JSON, token by token vs with forced runs merged.
jf = S['jump_forward']
toks, kinds = jf['tokens_text'], jf['kinds']
show = lambda t: t.replace(' ', '·')
def width(t): return max(24, 8.2 * len(t) + 12)
b = text(20, 22, f"one token at a time: {jf['passes_normal']} steps", 't-note', 'start')
x, y = 20, 34
for t, k in zip(toks, kinds):
    w = width(show(t))
    if x + w > 744: x, y = 20, y + 40
    b += rect(x, y, w, 30, 'box-2' if k == 'forced' else 'box-1', 5) + text(x + w / 2, y + 20, show(t), 't-tick')
    x += w + 4
y2 = y + 66
b += text(20, y2 - 12, f"jump-forward: {jf['passes_jump']} groups (each forced run is one group)", 't-note', 'start')
groups, cur = [], None
for t, k in zip(toks, kinds):
    if k == 'forced' and cur and cur[1] == 'forced':
        cur[0] += t
    else:
        cur = [t, k]; groups.append(cur)
x, y = 20, y2
for t, k in groups:
    w = width(show(t))
    if x + w > 744: x, y = 20, y + 40
    b += rect(x, y, w, 30, 'box-2' if k == 'forced' else 'box-1', 5) + text(x + w / 2, y + 20, show(t), 't-tick')
    x += w + 4
y += 50
b += rect(20, y, 14, 12, 'box-2', 3) + text(40, y + 11, 'forced by the schema', 't-tick', 'start')
b += rect(210, y, 14, 12, 'box-1', 3) + text(230, y + 11, 'chosen by the model', 't-tick', 'start')
b += text(400, y + 11, 'Qwen2.5 tokenizer; · marks a space', 't-tick', 'start')
f['jump'] = svg(y + 24, b, 'The JSON answer is 22 tokens. One token at a time that is 22 steps. With the four forced runs merged it is 11 groups.')

# 6. CPU scheduling overlapped with GPU work (kept).
b = ''
for row, base in enumerate([25, 130]):
    b += text(15, base - 7, 'Serial' if row == 0 else 'Overlap', anchor='start') + text(15, base + 18, 'CPU', cls='t-tick', anchor='start')
    for i in range(5):
        start = 110 + i * (100 if row == 0 else 80)
        b += rect(start, base, 20, 25, 'box-2') + rect(start + 20, base + 32, 80, 25, 'box-1')
    b += text(15, base + 48, 'GPU', cls='t-tick', anchor='start')
b += text(380, 240, 'Illustrative: CPU preparation 2 ms, GPU work 8 ms; each unit is 1 ms.', 't-tick')
b += text(380, 263, 'After startup, the CPU prepares the next batch while the GPU runs.', 't-tick')
f['overlap'] = svg(285, b, 'CPU scheduling overlaps GPU execution. Ideal steady state changes from 10 milliseconds to 8 milliseconds per batch.')

(R / 'results/figures.json').write_text(json.dumps(f, indent=2) + '\n')
print('Wrote', len(f), 'figures')
