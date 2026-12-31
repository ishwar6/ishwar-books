"""Figures for Part 3, drawn from results/part3.json and results/part3_qwen.json."""
import json, math, os
from figlib import svg, text, box, arrow, bar_path, lines_chart

R = json.load(open('results/part3.json'))
Q = json.load(open('results/part3_qwen.json')) if os.path.exists('results/part3_qwen.json') else None
F = {}


def gemma_layers():
    b = [text(20, 24, 'Gemma 3 27B: 62 layers, 5 local (sliding window 1,024) then 1 global, repeated', 't-title')]
    for i in range(62):
        glob = (i + 1) % 6 == 0
        x = 20 + i * 11.6
        b.append(f'<g class="mark"><title>layer {i + 1}: {"global (sees every token)" if glob else "local (last 1,024 tokens)"}</title>'
                 f'<rect class="{"s2" if glob else "s1"}" x="{x:.1f}" y="{40 if glob else 52}" width="9" height="{48 if glob else 24}" rx="2"/></g>')
    b += [f'<rect class="s1" x="20" y="112" width="12" height="12" rx="2"/>', text(38, 122, '52 local layers: keep only the last 1,024 tokens', 't-tick'),
          f'<rect class="s2" x="380" y="112" width="12" height="12" rx="2"/>', text(398, 122, '10 global layers: keep every token', 't-tick'),
          text(20, 150, 'layer 1', 't-tick'), text(740, 150, 'layer 62', 't-tick', 'end')]
    return svg(760, 162, 'The layer pattern of Gemma 3 27B: five sliding-window layers, then one global layer, repeated through 62 layers.', b)
F['p3_gemma'] = gemma_layers()

t = R['decode_timing']['results']
ns = [int(n) for n in t]
F['p3_decode'] = lines_chart(760, 300, 'Time for one decode step of attention as the conversation grows: full attention versus a 1,024-token sliding window.',
                             ns, [('full attention', [t[str(n)]['full_ms'] for n in ns], 'l2', 's2'),
                                  ('window 1,024', [t[str(n)]['window_ms'] for n in ns], 'l1', 's1')],
                             'tokens so far (log scale)', 'milliseconds per step', 0, 4, [0, 1, 2, 3, 4], xlog=True,
                             xticks=[1024, 4096, 16384, 65536, 131072], fmt=lambda v: f'{v:.2f}', right=190)


if Q:
    # perplexity bars: budget 64 and 256, four ways of choosing the tokens
    rows = []
    for k in ('64', '256'):
        rows += [(f'{k}: last {k} tokens', Q['window'][k]['window_only'], 's4'),
                 (f'{k}: 4 sinks + last {int(k) - 4}', Q['window'][k]['window_plus_4_sinks'], 's1'),
                 (f'{k}: indexer top-{k}', Q['dsa_ppl'][k], 's3')]
    rows.append(('full attention', Q['full_ppl'], 's2'))
    W, L, Rm, T0, band = 780, 230, 200, 14, 34
    cap = 40.0
    b = []
    for i, (name, v, cls) in enumerate(rows):
        y = T0 + i * band
        bw = max(3, min(v, cap) / cap * (W - L - Rm))
        b.append(f'<g class="mark"><title>{name}: perplexity {v:.2f}</title><path class="{cls} bar-mark" d="{bar_path(L, y, bw, 20, horizontal=True)}"/></g>')
        b += [text(L - 10, y + 15, name, 't-tick', 'end'), text(L + bw + 8, y + 15, f'{v:,.1f}' + (', bar cut off' if v > cap else ''), 't-val')]
    b.append(f'<line class="axis" x1="{L}" y1="{T0 - 4}" x2="{L}" y2="{T0 + len(rows) * band}"/>')
    b.append(text(L, T0 + len(rows) * band + 22, 'perplexity on Pride and Prejudice, tokens 1,024 to 2,047 (lower is better)', 't-tick'))
    F['p3_ppl'] = svg(W, T0 + len(rows) * band + 34, 'Perplexity of Qwen2.5-0.5B when each token may look at only 64 or 256 earlier tokens, chosen in three different ways, against full attention.', b)

    c = Q['coverage_by_layer_64']
    F['p3_cov'] = lines_chart(760, 300, 'Share of the model\'s real attention that lands on the 64 chosen tokens, layer by layer, for the trained indexer and for 4 sinks plus a window.',
                              list(range(1, len(c['indexer']) + 1)),
                              [('indexer top-64', c['indexer'], 'l1', 's1'), ('4 sinks + window 60', c['sinks_window'], 'l2', 's2')],
                              'layer', 'share of attention captured', 0, 1, [0, 0.25, 0.5, 0.75, 1.0], xticks=[1, 6, 12, 18, 24],
                              fmt=lambda v: f'{v:.2f}', right=200)

    # which tokens one real query looks at: the whole text, and the last 148 places enlarged
    ex = Q['example']
    sel, top = set(ex['indexer_selected']), set(ex['attention_last_row_top'])
    both, Wd, x0, x1 = sel & top, 760, 30, 730
    b = [text(x0, 24, f'Layer {ex["layer"] + 1}, the last token (position 2,047): which earlier tokens matter?', 't-title')]
    for lo, y0, ticks, name, wide in ((0, 62, (0, 512, 1024, 1536, 2047), 'the whole text', 3), (1900, 232, (1900, 1950, 2000, 2047), 'enlarged: tokens 1,900 to 2,047', 3.8)):
        X = lambda p: x0 + (p - lo) / (2047 - lo) * (x1 - x0)
        b.append(text(x0, y0 - 10, name, 't-note'))
        for row, (label, s, own) in enumerate((('the model looks at', top, 's2'), ('the indexer picks', sel, 's3'))):
            y = y0 + 16 + row * 56
            b.append(text(x0, y - 5, label, 't-tick'))
            b.append(f'<line class="axis" x1="{x0}" y1="{y + 14}" x2="{x1}" y2="{y + 14}"/>')
            for p in sorted(s):
                if p >= lo:
                    b.append(f'<rect class="{"s1" if p in both else own}" x="{X(p) - wide / 2:.1f}" y="{y}" width="{wide}" height="28" rx="1"/>')
        for p in ticks:
            b.append(text(X(p), y0 + 118, f'{p:,}', 't-tick', 'middle'))
    for x, cls, lab in ((30, 's1', f'both ({len(both)})'), (140, 's2', f'only the model ({len(top - sel)})'), (310, 's3', f'only the indexer ({len(sel - top)})')):
        b += [f'<rect class="{cls}" x="{x}" y="376" width="12" height="12" rx="2"/>', text(x + 18, 386, lab, 't-tick')]
    F['p3_pick'] = svg(Wd, 398, 'For one real query, the 64 tokens the model attends to most and the 64 tokens the trained indexer selected, over the whole text and enlarged for the last 148 positions.', b)

json.dump(F, open('results/figs_part3.json', 'w'))
print(len(F), 'figures:', list(F))
