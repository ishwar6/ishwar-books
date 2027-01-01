"""Figures for Part 2, drawn from results/part2.json."""
import json, os
from figlib import svg, text, box, arrow, bar_path, lines_chart

R = json.load(open('results/part2.json'))
F = {}


def kv_bars():
    s = R['kv_per_token_bytes']
    rows = [('Llama 2 7B', 'MHA, 32 KV heads', s['Llama 2 7B (MHA)'], 's2'),
            ('Llama 3.1 8B', 'GQA, 8 KV heads', s['Llama 3.1 8B (GQA, 8 KV heads)'], 's1'),
            ('DeepSeek-V3 (671B)', 'MLA, latent 512 + RoPE 64', s['DeepSeek-V3 (MLA)'], 's3'),
            ('Falcon 7B', 'MQA, 1 KV head', s['Falcon 7B (MQA)'], 's4')]
    W, L, Rm, T = 780, 220, 150, 16
    band = 50
    vmax = max(r[2] for r in rows) / 1024
    b = []
    for i, (name, sub, v, cls) in enumerate(rows):
        y = T + i * band + 12
        bw = max(3, v / 1024 / vmax * (W - L - Rm))
        b.append(f'<g class="mark"><title>{name} ({sub}): {v / 1024:.1f} KiB per token</title><path class="{cls} bar-mark" d="{bar_path(L, y, bw, 22, horizontal=True)}"/></g>')
        b += [text(L - 12, y + 10, name, 't-note', 'end'), text(L - 12, y + 26, sub, 't-tick', 'end'),
              text(L + bw + 8, y + 16, f'{v / 1024:,.1f} KiB', 't-val')]
    b.append(f'<line class="axis" x1="{L}" y1="{T}" x2="{L}" y2="{T + len(rows) * band + 6}"/>')
    return svg(W, T + len(rows) * band + 16, 'KV cache per token, in BF16, for four real models using MHA, GQA, MLA and MQA.', b)
F['p2_kv'] = kv_bars()


def speed():
    d = R['decode_speed']['results']
    keys = ['32', '8', '1']
    labels = {'32': '32 KV heads (MHA)', '8': '8 KV heads (GQA)', '1': '1 KV head (MQA)'}
    W, H, L, T, B = 780, 300, 64, 30, 60
    pw, ph = W - L - 30, H - T - B
    ymax = 3.5
    b = []
    for t in (0, 1, 2, 3):
        y = T + ph - t / ymax * ph
        b += [f'<line class="grid" x1="{L}" y1="{y:.1f}" x2="{L + pw}" y2="{y:.1f}"/>', text(L - 8, y + 4, f'{t} ms', 't-tick', 'end')]
    band = pw / 3
    for i, k in enumerate(keys):
        v = d[k]['ms']; mb = d[k]['kv_mb']
        bh = v / ymax * ph; x = L + band * i + band / 2 - 12
        b.append(f'<g class="mark"><title>{labels[k]}: {v:.2f} ms, {mb:.0f} MB of keys and values</title><path class="s1 bar-mark" d="{bar_path(x, T + ph - bh, 24, bh)}"/></g>')
        b += [text(x + 12, T + ph - bh - 8, f'{v:.2f} ms', 't-val', 'middle'),
              text(x + 12, T + ph + 20, labels[k], 't-tick', 'middle'), text(x + 12, T + ph + 38, f'holds {mb:,.0f} MB', 't-tick', 'middle')]
    b.append(f'<line class="axis" x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}"/>')
    return svg(W, H, 'Time for one decode-step attention over a 4,096-token cache, with 32, 8 and 1 key/value heads.', b)
F['p2_speed'] = speed()


def mla_diagram():
    b = [box(20, 120, 70, 44, 'box'), text(55, 147, 'x', 't-math', 'middle'), text(55, 182, 'token', 't-tick', 'middle'),
         arrow(92, 132, 160, 74), box(160, 52, 120, 44, 'box-1'), text(220, 72, 'latent c', 't-note', 'middle'),
         text(220, 89, 'via W_dkv', 't-tick', 'middle'),
         arrow(92, 152, 160, 204), box(160, 182, 120, 44, 'box-1'), text(220, 202, 'RoPE key', 't-note', 'middle'),
         text(220, 219, 'via W_kr + RoPE', 't-tick', 'middle'),
         f'<rect x="150" y="36" width="140" height="206" rx="12" fill="none" class="drop"/>',
         text(220, 266, 'the whole KV cache', 't-note', 'middle')]
    for i, (lab, cls) in enumerate((('keys, head 1..h', 'box-2'), ('values, head 1..h', 'box-3'))):
        y = 40 + i * 64
        b += [arrow(282, 74, 360, y + 20), box(360, y, 150, 40, cls, 8), text(435, y + 25, lab, 't-tick', 'middle')]
    b += [text(436, 158, 'opened by W_uk and W_uv', 't-tick', 'middle'),
          text(560, 60, 'Expanded: build every', 't-tick'), text(560, 78, "head's K and V from c.", 't-tick'),
          text(560, 120, 'Absorbed: build none.', 't-note'), text(560, 140, 'Fold W_uk into the query and', 't-tick'),
          text(560, 158, 'W_uv into the output, and', 't-tick'), text(560, 176, 'attend directly over c.', 't-tick'),
          text(560, 222, 'Same answer, measured:', 't-tick'), text(560, 240, 'max |diff| = 3.9e-16', 't-val')]
    return svg(780, 290, 'Multi-head latent attention: each token is compressed to a small latent vector plus a shared RoPE key, and only those are cached. The keys and values of each head can be opened from the latent, or the matrices can be moved to the query and the output.', b)
F['p2_mla'] = mla_diagram()


# ---------------------------------------------------------------- the new measurements
RD = json.load(open('results/part2_round.json'))['runs']
FG = json.load(open('results/part2_forget.json'))
CN = json.load(open('results/part2_counts.json'))['multiply']


def rounding():
    """Grouped bars: two ways to group the keys, three numbers of bits. Values always per token."""
    ways = [('keys per channel', 'keys per channel, values per token', 's3'), ('keys per token', 'keys per token, values per token', 's2')]
    W, H, L, T, B = 780, 330, 64, 44, 46
    pw, ph, ymax = W - L - 30, H - T - B, 120
    Y = lambda v: T + ph - v / ymax * ph
    b = []
    for t in (0, 25, 50, 75, 100):
        b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{L + pw}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, t, 't-tick', 'end')]
    for i, bits in enumerate((8, 4, 2)):
        cx = L + pw * (i + .5) / 3
        for k, (name, key, cls) in enumerate(ways):
            v = RD[f'{bits} bits, {key}']['perplexity']; x = cx + (-50 if k == 0 else 10)
            b.append(f'<g class="mark"><title>{bits} bits, {name}: perplexity {v:.2f}</title><path class="{cls} bar-mark" d="{bar_path(x, Y(v), 40, T + ph - Y(v))}"/></g>')
            b.append(text(x + 20, Y(v) - 7, f'{v:.2f}', 't-val', 'middle'))
        b.append(text(cx, T + ph + 22, f'{bits} bits', 't-note', 'middle'))
    e = RD['only the first token stored']['perplexity']
    b += [f'<line class="drop" x1="{L}" y1="{Y(e):.1f}" x2="{L + pw}" y2="{Y(e):.1f}" stroke-dasharray="6 5"/>', text(L + 6, Y(e) - 7, f'only the first token: {e:.2f}', 't-tick')]
    for k, (name, _, cls) in enumerate(ways):
        b += [f'<rect class="{cls}" x="{L + k * 170}" y="10" width="11" height="11" rx="2"/>', text(L + k * 170 + 18, 20, name, 't-note')]
    b.append(f'<line class="axis" x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}"/>')
    return svg(W, H, 'Perplexity after rounding the store to 8, 4 and 2 bits. Keys grouped per channel: 11.29, 11.33, 13.24. Keys grouped per token: 11.30, 17.29, 105.91. With only the first token stored: 27.53.', b)
F['p2_round'] = rounding()


def forgetting():
    t, f = FG['text'], FG['fact']
    rows = [('everything', t['full'], f['full, question after the cut'], None), ('H2O', t['h2o'], f['h2o, question after the cut'], f['h2o, question before the cut']),
            ('SnapKV', t['snapkv'], f['snapkv, question after the cut'], f['snapkv, question before the cut']), ('window', t['window'], f['window, question after the cut'], None)]
    W, L, T, band = 780, 100, 62, 58
    b = [text(L, 22, 'perplexity of the next text', 't-note'), text(430, 22, 'facts found, of 200', 't-note'),
         f'<rect class="s2" x="430" y="34" width="11" height="11" rx="2"/>', text(447, 44, 'question after the cut', 't-tick'),
         f'<rect class="s3" x="600" y="34" width="11" height="11" rx="2"/>', text(617, 44, 'question before the cut', 't-tick')]
    for i, (name, p, after, before) in enumerate(rows):
        y = T + i * band; v = p['perplexity']
        b += [text(L - 10, y + 24, name, 't-note', 'end'),
              f'<g class="mark"><title>{name}: perplexity {v:.2f}</title><path class="s1 bar-mark" d="{bar_path(L, y + 8, v * 15, 24, horizontal=True)}"/></g>', text(L + v * 15 + 8, y + 25, f'{v:.2f}', 't-val')]
        bars = [(after, 's2'), (before, 's3')] if before else [(after, 's2')]
        for k, (r, cls) in enumerate(bars):
            yy = y + (0 if before else 11) + k * 21
            b += [f'<g class="mark"><title>{name}: {r["right"]} of {r["of"]} facts found</title><path class="{cls} bar-mark" d="{bar_path(430, yy, max(3, r["right"] * 1.3), 17, horizontal=True)}"/></g>', text(430 + max(3, r['right'] * 1.3) + 8, yy + 13, r['right'], 't-val')]
    b += [f'<line class="axis" x1="{x}" y1="{T - 6}" x2="{x}" y2="{T + 4 * band - 8}"/>' for x in (L, 430)]
    return svg(W, T + 4 * band + 4, 'With a quarter of the store, perplexity rises from 11.29 to 12.61 with H2O, 13.47 with SnapKV and 14.25 with a window. Facts found of 200: 195 with everything, 14 or 26 with H2O, 1 or 178 with SnapKV, 0 with a window.', b)
F['p2_forget'] = forgetting()


def product():
    names = ['32 pairs (MHA)', '8 pairs (GQA)', '+ 4 bits with steps', '+ two layers share', '+ a quarter of the tokens']
    W, L, band = 780, 220, 42
    b = []
    for i, (n, r) in enumerate(zip(names, CN)):
        g = r['gib']; y = 10 + i * band; bw = max(3, g * 6.6)
        b += [text(L - 12, y + 21, n, 't-note', 'end'), f'<g class="mark"><title>{n}: {g:g} GiB</title><path class="{"s2" if i == 0 else "s1"} bar-mark" d="{bar_path(L, y + 5, bw, 24, horizontal=True)}"/></g>',
              text(L + bw + 8, y + 22, f'{g:g} GiB', 't-val')]
    b.append(f'<line class="axis" x1="{L}" y1="6" x2="{L}" y2="{12 + 5 * band}"/>')
    return svg(W, 20 + 5 * band, 'One chat of 131,072 tokens with the sizes of Llama 3.1 8B: 64 GiB with 32 pairs, 16 with 8 pairs, 5 with 4 bits, 2.5 when two layers share, 0.625 with a quarter of the tokens.', b)
F['p2_product'] = product()


if os.path.exists('results/part2_uptrain.json'):
    U = json.load(open('results/part2_uptrain.json'))['runs']
    xs = [s for s, _ in U['none']]
    shown = [s for s in xs if s >= 50]
    line = lambda k: [dict(map(tuple, U[k]))[s] for s in shown]
    hi = max(max(line(k)) for k in U)
    top = int(hi // 50 + 1) * 50
    F['p2_uptrain'] = lines_chart(780, 340, 'Perplexity of GPT-2 with three key/value pairs during 300 steps of extra training, from three different starts, and of GPT-2 with its twelve pairs.', shown,
        [('random', line('random'), 'l2', 's2'), ('first head', line('first'), 'l4', 's4'), ('average', line('mean'), 'l3', 's3'), ('12 pairs', line('none'), 'l1', 's1')],
        'extra training steps', 'perplexity', 0, top, list(range(0, top + 1, 50)), fmt=lambda v: f'{v:.1f}' if isinstance(v, float) else str(v))


json.dump(F, open('results/figs_part2.json', 'w'))
print(len(F), 'figures:', list(F))
