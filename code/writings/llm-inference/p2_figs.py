"""SVG figures for Part 2 of "LLM Inference from the Ground Up" (the KV cache).
Every figure uses the site's CSS classes only (no colours), so it follows the dark and light themes.
The numbers drawn here come from results/p2_kv_numbers.json, p2_timing.json and p2_gpu_capacity.json,
and the vLLM paper's run in code/papers/vllm/results/part2_stdout.txt.
Run: python p2_figs.py  ->  results/p2_figs.json"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, 'results', 'p2_kv_numbers.json')))

DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker>'
        '<marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
        'orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs>')


def svg(w, h, label, body):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}">{DEFS}{"".join(body)}</svg>'


def T(x, y, s, cls='t-tick', anchor='start'):
    return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}">{s}</text>'


def B(x, y, w, h, cls='box', rx=4):
    return f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}"/>'


def L(x1, y1, x2, y2, cls='edge', arrow=True, on=False):
    m = f' marker-end="url(#{"ah-on" if on else "ah"})"' if arrow else ''
    return f'<line class="{cls}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"{m}/>'


# slot kinds used by the memory rows
KIND = {'P': 'box-1', 'W': 'box-3', 'R': 'box-4', 'I': 'waste', '_': 'box-ghost', 'N': 'box-2', 'X': 'waste'}


def row(x, y, cells, w=26, h=30, gap=3, labels=None):
    out = []
    for i, c in enumerate(cells):
        out.append(B(x + i * (w + gap), y, w, h, KIND.get(c, c), 3))
        if labels and i < len(labels) and labels[i]:
            out.append(T(x + i * (w + gap) + w / 2, y + h / 2 + 4, labels[i], 't-tick', 'middle'))
    return out


def legend(x, y, items, step=None):
    out, cx = [], x
    for cls, text in items:
        out.append(B(cx, y - 11, 14, 14, cls, 3))
        out.append(T(cx + 20, y, text))
        cx += step or (34 + 7 * len(text))
    return out


def brace(x1, x2, y, text, cls='t-tick', up=False):
    d = -6 if up else 6
    return [f'<path class="edge" d="M{x1},{y} v{d} H{x2} v{-d}" style="stroke-width:1.3"/>',
            T((x1 + x2) / 2, y + (d * 3 if up else 20), text, cls, 'middle')]


F = {}

# ------------------------------------------------------------------ the attention lookup with tiny numbers, 3 panels
toy = R['toy']
K = [[0, 1], [3, 0], [1, 1]]
V = [[1, 0], [0, 4], [2, 2]]
names = ['The', 'cat', 'sat']
b = [T(20, 24, 'the new token "it" asks with its query q = [1, 0]', 't-title')]
b += [T(20, 54, 'step 1: compare q with every key', 't-note'), T(270, 54, 'step 2: turn scores into weights', 't-note'),
      T(520, 54, 'step 3: mix the values', 't-note')]
for i, (n, k, s, sc, wt, v) in enumerate(zip(names, K, toy['scores'], toy['scaled'], toy['weights'], V)):
    y = 78 + i * 62
    b += [B(20, y, 52, 30, 'box', 6), T(46, y + 20, n, 't-title', 'middle'),
          B(80, y, 76, 30, 'box-1', 6), T(118, y + 20, f'k = [{k[0]}, {k[1]}]', 't-tick', 'middle'),
          T(166, y + 20, f'q·k = {s:.0f}', 't-val')]
    b += [T(270, y + 20, f'{s:.0f} / √2 = {sc:.2f}', 't-tick')]
    wbar = 150 * wt
    b += [B(370, y + 4, 120, 22, 'box-ghost', 4), B(370, y + 4, max(wbar * 0.8, 2), 22, 'box-on', 4),
          T(370 + max(wbar * 0.8, 2) + 6, y + 20, f'{wt:.3f}', 't-val')]
    b += [B(520, y, 76, 30, 'box-3', 6), T(558, y + 20, f'v = [{v[0]}, {v[1]}]', 't-tick', 'middle'),
          T(606, y + 20, f'× {wt:.3f}', 't-tick')]
b += [T(270, 278, 'softmax: the weights sum to 1', 't-tick'),
      B(520, 268, 220, 36, 'box-2', 8), T(630, 291, f'answer = [{toy["out"][0]:.2f}, {toy["out"][1]:.2f}]', 't-title', 'middle'),
      T(20, 326, 'The answer is mostly the value of "cat", because its key matched the query best.', 't-tick')]
F['lookup'] = svg(760, 340, 'A tiny attention lookup: the query is compared with three keys, the scores become weights 0.088, 0.734 and 0.178, and the answer is the weighted mix of the values.', b)

# ------------------------------------------------------------------ what is stored for one token
b = [T(20, 24, 'what the cache keeps for ONE token of Llama 3.1 8B', 't-title')]
b += [B(20, 60, 90, 40, 'box', 8), T(65, 85, '"cat"', 't-title', 'middle')]
for i, lab in enumerate(['layer 1', 'layer 2', 'layer 3', '...', 'layer 32']):
    y = 44 + i * 40
    if lab == '...':
        b += [T(200, y + 22, '⋮', 't-title', 'middle')]
        continue
    b += [L(112, 80, 146, y + 16, arrow=False), B(150, y, 100, 32, 'box-ghost', 6), T(200, y + 21, lab, 't-tick', 'middle')]
b += [L(252, 60, 300, 60)]
b += [T(310, 50, 'inside one layer: 8 KV heads', 't-note')]
for h in range(8):
    x = 310 + h * 54
    b += [B(x, 62, 24, 24, 'box-1', 4), T(x + 12, 79, 'K', 't-tick', 'middle'),
          B(x + 26, 62, 24, 24, 'box-3', 4), T(x + 38, 79, 'V', 't-tick', 'middle')]
b += [T(310, 112, 'each K and each V is a list of 128 numbers (head_dim)', 't-tick'),
      T(310, 132, 'each number takes 2 bytes (bfloat16)', 't-tick')]
b += [B(310, 156, 430, 70, 'box-2', 10),
      T(525, 180, '2 (K and V) × 32 layers × 8 heads × 128 numbers × 2 bytes', 't-note', 'middle'),
      T(525, 206, '= 131,072 bytes = 128 KiB per token', 't-title', 'middle')]
b += [T(20, 262, 'One token leaves 512 small vectors behind: a key and a value for every head of every layer.', 't-tick')]
F['stored'] = svg(760, 278, 'For one token, Llama 3.1 8B stores a key and a value for each of 8 heads in each of 32 layers, each 128 numbers of 2 bytes: 128 KiB.', b)

# ------------------------------------------------------------------ answer lengths for one question
lens = [2, 3, 3, 4, 5, 6, 15, 19, 23, 27, 28, 29, 35, 48, 73, 88, 151, 200, 200, 200]
b = [T(20, 24, '20 answers to "What is the capital of France?" (OPT-125M, random sampling, limit 200 tokens)', 't-title')]
for i, n in enumerate(lens):
    y = 40 + i * 15
    b += [B(60, y, n * 3.0, 11, 'box-3' if n < 200 else 'box-2', 2), T(60 + n * 3.0 + 6, y + 10, str(n), 't-tick')]
b += [T(60 + 200 * 3.0 + 36, 40 + 18 * 15 + 10, 'hit the limit', 't-tick'),
      T(60, 352, 'answer length in tokens (one bar per answer, sorted from short to long)', 't-tick')]
F['lengths'] = svg(760, 366, 'Twenty sampled answers to one question range from 2 to 200 tokens; three hit the 200-token limit.', b)

# ------------------------------------------------------------------ contiguous: address arithmetic and no room to grow
b = [T(20, 24, 'a contiguous cache: token i sits at start + i × step', 't-title')]
b += row(40, 44, 'PPPPPWW', labels=['0', '1', '2', '3', '4', '5', '6'])
b += [T(40, 96, 'request A: the keys of one head, start address 1000', 't-tick'),
      T(40, 114, 'token 5 is at 1000 + 5 × 128 bytes = 1640: one multiply, one add, no lookup', 't-tick')]
b += [T(20, 156, 'the catch: A cannot grow in place if someone sits right behind it', 't-title')]
b += row(40, 172, 'PPPPPWW', labels=['A'] * 7)
b += row(40 + 7 * 29, 172, 'NNNNNN', labels=['B'] * 6)
b += [B(40 + 13 * 29, 172, 26, 30, 'box-ghost', 3), L(40 + 7 * 29 - 4, 228, 40 + 7 * 29 - 4, 206, 'path bad', False),
      T(40, 244, 'A\'s next token must go in slot 7, but B already owns it.', 't-tick'),
      T(40, 262, 'So a contiguous system books all the room A might ever need on day one.', 't-tick')]
F['contig'] = svg(760, 276, 'A contiguous cache finds token i by simple arithmetic, but cannot grow when another request sits right behind it, so systems book the maximum room up front.', b)

LEG = [('box-1', 'prompt'), ('box-3', 'written'), ('box-4', 'reserved'), ('waste', 'never used'), ('box-ghost', 'free')]

# ------------------------------------------------------------------ reserved or never used? only the end shows it
b = [T(20, 24, 'two requests book 8 slots each', 't-title')]
for r, (name, note, end, rows) in enumerate((('A', 'its answer will have 5 tokens', 'all 8 were used', ('PPPRRRRR', 'PPPWWRRR', 'PPPWWWWW')),
                                             ('B', 'its answer will have 2 tokens', '4 were never used', ('PPRRRRRR', 'PPWWRRRR', 'PPWWIIII')))):
    y = 56 + r * 160
    b += [T(130, y, f'request {name}', 't-note'), T(206, y, note, 't-tick')]
    for i, (cells, lab) in enumerate(zip(rows, ('after the prompt', 'after 2 tokens', 'at the end'))):
        b += row(130, y + 12 + i * 38, cells) + [T(118, y + 32 + i * 38, lab, 't-tick', 'end')]
    b += [T(130 + 8 * 29 + 10, y + 32 + 2 * 38, end, 't-note')]
b += legend(130, 384, [('box-1', 'prompt'), ('box-3', 'written'), ('box-4', 'empty, booked'), ('waste', 'never used')], step=118)
F['booked'] = svg(620, 400, 'Two requests book 8 slots each. After 2 tokens both have empty slots. At the end A has filled all 8, and B has 4 slots that were never used.', b)

# ------------------------------------------------------------------ all three at once
t = R['toy_all']
cells = 'PPPWWRRI___PPWRIIII_____'
b = [T(20, 24, 'one moment in a 24-slot memory: request A, a gap, request B, free slots', 't-title')]
b += row(40, 74, cells, w=24, gap=4, labels=['A'] * 8 + [''] * 3 + ['B'] * 8 + [''] * 5)
b += brace(40, 40 + 8 * 28 - 4, 112, 'A books 8') + brace(40 + 11 * 28, 40 + 19 * 28 - 4, 112, 'B books 8')
b += brace(40 + 8 * 28, 40 + 11 * 28 - 4, 68, 'gap 3', up=True) + brace(40 + 19 * 28, 40 + 24 * 28 - 4, 68, 'free 5', up=True)
b += legend(40, 170, LEG, step=130)
b += [T(40, 206, f'holding tokens: {t["tokens"]} slots;  reserved for later tokens: {t["reserved"]};  never used (internal fragmentation): {t["internal"]}'),
      T(40, 226, f'free: {t["free"]}, but in gaps of 3 and 5, and the next request needs 6 in one piece (external fragmentation)'),
      T(40, 262, f'Only {t["tokens"]} of 24 slots ({t["share"]:.0%}) hold real keys and values.', 't-title')]
F['all3'] = svg(760, 278, 'All three wastes in one 24-slot memory: 8 slots hold tokens, 3 are reserved, 5 are never used and 8 are free but in gaps too small for the next request.', b)

# ------------------------------------------------------------------ how many conversations fit on real GPUs
TIME = {(r['batch'], r['n']): r for r in json.load(open(os.path.join(HERE, 'results', 'p2_timing.json')))['rows']}


def axis(x0, x1, y0, y1, top, step):
    out = []
    for v in range(0, top + 1, step):
        y = y0 - (y0 - y1) * v / top
        out += [f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}"/>', T(x0 - 8, round(y + 4, 1), str(v), 't-tick', 'end')]
    return out


def mark(title, shape):
    return f'<g class="mark"><title>{title}</title>{shape}</g>'


# ------------------------------------------------------------------ one more token, with and without the cache
sizes = (128, 512, 2048, 4096, 8192)
top = 100 * -(-int(max(TIME[1, n]['none'][0] for n in sizes) + 30) // 100)
b = axis(64, 740, 244, 40, top, 100)
for i, n in enumerate(sizes):
    cx = 64 + 676 * (i + 0.5) / len(sizes)
    for k, (key, cls, name) in enumerate((('none', 's2', 'no cache'), ('kv', 's3', 'KV cache'))):
        v = TIME[1, n][key][0]
        h, x = 204 * v / top, cx - 26 + k * 28
        b += [mark(f'{n:,} tokens, {name}: {v:.1f} ms', f'<rect class="{cls} bar-mark" x="{x:.1f}" y="{244 - h:.1f}" width="24" height="{h:.1f}" rx="2"/>'),
              T(round(x + 12, 1), round(236 - h, 1), f'{v:.0f}' if v >= 100 else f'{v:.1f}', 't-val', 'middle')]
    b += [T(round(cx, 1), 264, f'{n:,} tokens so far', 't-tick', 'middle')]
b += ['<line class="axis" x1="64" y1="244" x2="740" y2="244"/>', B(64, 10, 12, 12, 's2', 3), T(82, 21, 'no cache', 't-note'), B(174, 10, 12, 12, 's3', 3),
      T(192, 21, 'KV cache', 't-note'), T(402, 290, 'time to produce the next token, milliseconds', 't-tick', 'middle')]
F['timing'] = svg(760, 300, 'Time for the next token with and without a KV cache.', b)

# ------------------------------------------------------------------ 125 columns against 17, one row for every step
W = R['work_8_10']
b, seen = [], [0, 0]
for g, (gx, name) in enumerate(((66, 'without notes'), (366, 'with notes'))):
    b += [T(gx, 24, name, 't-title')]
    for r in range(10):
        n = 8 + r                                   # tokens in the text at this step
        for t in range(n):
            new = g == 0 or r == 0 or t == n - 1
            seen[g] += new
            b.append(B(gx + t * 14, 38 + r * 20, 12, 16, ('box-2' if g == 0 else 'box-3') if new else 'box-4', 2))
        if g == 0:
            b.append(T(56, 50 + r * 20, f'step {r + 1}', 't-tick', 'end'))
    b.append(T(gx, 262, f'{seen[g]} columns computed', 't-note'))
assert seen == [W['none'], W['kept']]
b += legend(66, 292, [('box-2', 'computed again'), ('box-3', 'computed once'), ('box-4', 'only read')], step=140)
F['count'] = svg(620, 304, 'Ten steps, one row each. Without notes, step 1 computes 8 columns and step 10 computes 17, together 125. With notes, step 1 computes 8 and every later step computes one, together 17.', b)

# ------------------------------------------------------------------ one step for 1 and for 16 sequences
lens16 = (128, 1024, 4096, 8192)
top = 10 * -(-int(TIME[16, 8192]['kv'][0] + 3) // 10)
b = axis(64, 610, 264, 30, top, 10)
b += [T(64 + 546 * v / 8192, 284, f'{v:,}', 't-tick', 'middle') for v in (0, 2048, 4096, 6144, 8192)] + ['<line class="axis" x1="64" y1="264" x2="610" y2="264"/>']
for batch, c in ((1, 1), (16, 2)):
    pts = [(64 + 546 * n / 8192, 264 - 234 * TIME[batch, n]['kv'][0] / top, n) for n in lens16]
    b += [f'<polyline class="l{c}" points="' + ' '.join(f'{x:.1f},{y:.1f}' for x, y, _ in pts) + '"/>']
    b += [mark(f"batch {batch}, {n:,} tokens of context: {TIME[batch, n]['kv'][0]:.1f} ms per step", f'<circle class="s{c} ring" cx="{x:.1f}" cy="{y:.1f}" r="5"/>') for x, y, n in pts]
    b += [T(622, round(pts[-1][1] + 4, 1), f"batch {batch}: {TIME[batch, 8192]['kv'][0]:.1f} ms", 't-note')]
b += [T(337, 310, 'tokens in the context of each sequence', 't-tick', 'middle'), T(14, 18, 'ms per decode step', 't-tick')]
F['decode'] = svg(760, 320, 'Decode step time as the context grows, for 1 and 16 sequences.', b)

# ------------------------------------------------------------------ real GPUs, all bars on one scale
CAP = json.load(open(os.path.join(HERE, 'results', 'p2_gpu_capacity.json')))
rows = [('8B', '1 x H100', 'Llama 3.1 8B', 'H100 80GB', 1, 80), ('8B', '1 x H200', 'Llama 3.1 8B', 'H200 141GB', 1, 141), ('8B', '1 x B200', 'Llama 3.1 8B', 'B200 180GB', 1, 180),
        ('70B', '4 x H100', 'Llama 3.1 70B', 'H100 80GB', 4, 80), ('70B', '2 x H200', 'Llama 3.1 70B', 'H200 141GB', 2, 141),
        ('70B', '1 x B200', 'Llama 3.1 70B', 'B200 180GB', 1, 180), ('70B', '2 x B200', 'Llama 3.1 70B', 'B200 180GB', 2, 180)]
Lx, sc = 96, lambda gb: gb * 600 / 360
b, y = [], 24
for i, (group, lab, m, g, n, gb) in enumerate(rows):
    if i in (0, 3):
        y += 22 if i else 0
        b += [T(20, y, 'Llama 3.1 8B on one GPU' if i == 0 else 'Llama 3.1 70B, on the same scale', 't-title')]
        y += 16
    r, w = next(q for q in CAP[m][g] if q['gpus'] == n), CAP[m]['weights_gb']
    x1, x2 = Lx + sc(w), Lx + sc(w + r['kv_gb'])
    b += [T(Lx - 10, y + 19, lab, 't-note', 'end'), B(Lx, y, round(sc(w), 1), 28, 'box-2', 3), B(round(x1, 1), y, round(sc(r['kv_gb']), 1), 28, 'box-3', 3),
          B(round(x2, 1), y, round(sc(n * gb * 0.1), 1), 28, 'box-ghost', 3)]
    if w > 100:
        b += [T(Lx + sc(w) / 2, y + 19, f'weights {w:.0f} GB', 't-tick', 'middle')]
    if r['kv_gb'] > 50:
        b += [T(round((x1 + x2) / 2, 1), y + 19, f"{r['kv_gb']:.1f} GB", 't-note', 'middle')]
    end = f"{r['bf16_4096']} conversations" + ('' if r['kv_gb'] > 50 else f", {r['kv_gb']:.1f} GB")
    far = Lx + sc(n * gb) + 8
    b += [T(round(far, 1), y + 19, end, 't-note')]
    y += 38
b += legend(20, y + 16, [('box-2', 'weights'), ('box-3', 'room for notes'), ('box-ghost', '10% kept for working memory')], step=150)
F['gpu_capacity'] = svg(840, y + 30, 'Room for notes on real GPUs, all on one scale, and how many conversations of 4,096 tokens fit in it. 8B: 104, 206 and 271. 70B: 109 on four H100, 83 on two H200, 15 on one B200, 136 on two B200.', b)

json.dump(F, open(os.path.join(HERE, 'results', 'p2_figs.json'), 'w'), indent=0)
print('figures:', ', '.join(F))
