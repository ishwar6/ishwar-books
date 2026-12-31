"""Figures for Part 2, drawn from results/part2.json."""
import json
from figlib import svg, text, box, arrow, bar_path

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


json.dump(F, open('results/figs_part2.json', 'w'))
print(len(F), 'figures:', list(F))
