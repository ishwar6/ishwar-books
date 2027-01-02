"""Figures for the Background page. Writes results/figs_partb.json. Numbers: results/v41_partb_session.json."""
import json, os
from figlib import svg, text, bar_path

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, 'results', 'v41_partb_session.json')))


def steps():
    b = [text(20, 28, 'Tokens in front of the model at each step of the session', 't-title')]
    k = 250 / 42500; x0, base = 70, 310
    for t in (0, 10000, 20000, 30000, 40000):
        b += [f'<line class="grid" x1="{x0}" y1="{base - t * k:.1f}" x2="700" y2="{base - t * k:.1f}"/>', text(x0 - 8, base - t * k + 4, f'{t:,}', 't-tick', 'end')]
    for i, r in enumerate(d['rows']):
        x, h, o = x0 + 12 + i * 48, r['new'] * k, r['old'] * k
        b.append(f'<g class="mark"><title>step {i + 1}: {r["old"]:,} old, {r["new"]:,} new</title>' + (f'<rect class="s2" x="{x}" y="{base - o:.1f}" width="32" height="{o:.1f}"/>' if o else '') + f'<path class="s1" d="{bar_path(x, base - o - h, 32, max(1, h))}"/></g>')
        b.append(text(x + 16, base + 18, str(i + 1), 't-tick', 'middle'))
    b += [text(385, base + 40, 'step', 't-tick', 'middle'), '<rect class="s2" x="90" y="48" width="12" height="12" rx="2"/>', text(108, 59, 'old: read before, its memory can be loaded', 't-note'), '<rect class="s1" x="90" y="70" width="12" height="12" rx="2"/>', text(108, 81, 'new: must be read now', 't-note')]
    return svg(720, 360, 'Thirteen bars, one for each step. The old part grows from 0 to 40,541 tokens. The new part is between 25 and 11,600 tokens.', b)


json.dump({'steps': steps()}, open(os.path.join(HERE, 'results', 'figs_partb.json'), 'w'), indent=1)
print('1 figure')
