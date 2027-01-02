"""Figures for Part 2. Writes results/figs_part2.json. Numbers: the published settings and results/v41_part2_balance.json."""
import json, os
from figlib import svg, text, bar_path
from testlib import config, load

HERE = os.path.dirname(os.path.abspath(__file__))


def house():
    c = config('V4.1-Flash')['text_config']; src, idx, r = c['kv_source_layer_ids'], c['index_source_layer_ids'], c['compress_ratios']
    kind = lambda l: 'window' if not r[l] else 'store' if l in src else 'again' if l in idx else 'use'
    fill = {'window': 's4', 'store': 's2', 'again': 's3', 'use': 's1'}; x0, w = 30, 16.4
    b = [text(20, 28, 'The 40 layers, first layer on the left', 't-title')]
    for l in range(40):
        k = kind(l); h = {'window': 50, 'store': 110, 'again': 80, 'use': 50}[k]
        b.append(f'<g class="mark"><title>layer {l}</title><rect class="{fill[k]}" x="{x0 + l * w + (10 if l > 19 else 0):.1f}" y="{170 - h}" width="{w - 3:.1f}" height="{h}" rx="2"/></g>')
        if l in (0, 2, 8, 14, 20, 24, 28, 32, 36, 39): b.append(text(x0 + l * w + 6.7 + (10 if l > 19 else 0), 188, str(l), 't-tick', 'middle'))
    b += [text(x0 + 10 * w, 212, 'lower half: the encoder', 't-strong', 'middle'), text(x0 + 30 * w + 10, 212, 'upper half: the decoder', 't-strong', 'middle')]
    for i, (k, t) in enumerate([('window', 'sees only the newest 128 tokens'), ('store', 'stores a memory of the whole text, and uses it'), ('again', 'uses a stored memory, makes its own choice in it'), ('use', 'uses a stored memory and an earlier choice')]):
        x, y = (30, 372)[i % 2], 236 + 22 * (i // 2); b += [f'<rect class="{fill[k]}" x="{x}" y="{y}" width="12" height="12" rx="2"/>', text(x + 18, y + 11, t, 't-note')]
    return svg(720, 280, 'Forty bars. Layers 0 and 1 see only the newest tokens. Layers 2, 8, 14 and 20 store a memory. Layers 24, 28, 32 and 36 use a stored memory and choose again. The other layers use a stored memory and an earlier choice.', b)


def crowd():
    d = load('v41_part2_balance'); b = [text(20, 28, 'Work of 16 experts on picture tokens. The line is a fair share', 't-title')]
    for j, (n, c) in enumerate((('one set for everything', 's2'), ('one set for each kind', 's1'))):
        x0, v = 40 + j * 345, sorted(d[n]['image'], reverse=True); b.append(text(x0 + 150, 54, n, 't-strong', 'middle'))
        for i, q in enumerate(v): h = max(1, q * 48); b.append(f'<g class="mark"><title>{q:.2f}</title><path class="{c}" d="{bar_path(x0 + i * 19, 240 - h, 14, h)}"/></g>')
        b += [f'<line class="base-line" x1="{x0 - 6}" y1="192" x2="{x0 + 306}" y2="192"/>', text(x0 + 6, 240 - v[0] * 48 - 6, f'{v[0]:.2f}', 't-tick', 'middle')]
    return svg(720, 262, 'With one set of corrections, the busiest expert has 3.45 times its fair share of picture tokens and the idlest almost none. With one set for each kind, all are near 1.', b)


json.dump({'house': house(), 'crowd': crowd()}, open(os.path.join(HERE, 'results', 'figs_part2.json'), 'w'), indent=1)
print('2 figures')
