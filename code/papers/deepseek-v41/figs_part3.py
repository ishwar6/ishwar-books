"""Figures for Part 3. Writes results/figs_part3.json. Numbers: results/v41_part3_cost.json."""
import json, os
from figlib import svg, text, bar_path
from testlib import load

HERE = os.path.dirname(os.path.abspath(__file__))

def share():
    rows = [r for r in load('v41_part3_cost') if r[0] in (200, 1000, 2000, 5000, 20000, 100000)]
    b = [text(20, 28, 'Reading work of V4.1, compared with all 40 layers for all new tokens (100%)', 't-title')]; base, k, x0 = 268, 1.0, 60
    for t in (0, 50, 100, 150, 200): b += [f'<line class="{"base-line" if t == 100 else "grid"}" x1="{x0}" y1="{base - t * k}" x2="700" y2="{base - t * k}"/>', text(x0 - 8, base - t * k + 4, f'{t}%', 't-tick', 'end')]
    for i, (n, u, e, q) in enumerate(rows):
        x = x0 + 14 + i * 106
        for j, (v, c) in enumerate(((e, 's2'), (q, 's1'))):
            s = 100 * v / u; h = min(s, 205) * k; b.append(f'<g class="mark"><title>{s:.0f}%</title><path class="{c}" d="{bar_path(x + j * 40, base - h, 34, h)}"/></g>'); b.append(text(x + j * 40 + 17, base - h - 5, f'{s:.0f}%' + (' ↑' if s > 205 else ''), 't-tick', 'middle'))
        b.append(text(x + 37, base + 18, f'{n:,}', 't-tick', 'middle'))
    b += [text(380, base + 38, 'new tokens in this step', 't-tick', 'middle'), '<rect class="s2" x="330" y="44" width="12" height="12" rx="2"/>', text(348, 55, 'upper windows rebuilt exactly', 't-note'), '<rect class="s1" x="540" y="44" width="12" height="12" rx="2"/>', text(558, 55, 'last 128 tokens only', 't-note')]
    return svg(720, 316, 'Six pairs of bars. With an exact rebuild the work is 690% for 200 new tokens, 178% for 1,000, 114% for 2,000, and falls to 51%. With the last 128 tokens only it is 82%, 56%, 53% and then about half.', b)

def paths():
    b = [text(20, 28, 'Which token passes which layer', 't-title')]
    for j, (t, rule) in enumerate((('a usual model', lambda c, r: True), ('V4.1', lambda c, r: r < 4 or c >= 9))):
        x0 = 30 + j * 345; b.append(text(x0 + 150, 54, t, 't-strong', 'middle'))
        for c in range(12):
            for r in range(8):
                on = rule(c, r); b.append(f'<rect class="{("s2" if r > 3 else "s3") if on else "box"}" x="{x0 + c * 26}" y="{230 - r * 23}" width="22" height="19" rx="3"/>')
        b += [text(x0 - 4, 273, 'old tokens', 't-tick'), text(x0 + 310, 273, 'newest tokens', 't-tick', 'end')]

    b += ['<rect class="s3" x="120" y="286" width="12" height="12" rx="2"/>', text(138, 297, 'work in the lower half', 't-note'), '<rect class="s2" x="390" y="286" width="12" height="12" rx="2"/>', text(408, 297, 'work in the upper half', 't-note')]
    return svg(720, 306, 'Two grids of 12 tokens and 8 layers. In a usual model every token passes every layer. In V4.1 every token passes the lower half, and only the newest ones pass the upper half.', b)

json.dump({'share': share(), 'paths': paths()}, open(os.path.join(HERE, 'results', 'figs_part3.json'), 'w'), indent=1)
print('2 figures')
