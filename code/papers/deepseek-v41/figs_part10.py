"""Figures for Part 10. Writes results/figs_part10.json. Numbers: results/v41_part10_load.json and the example times in the script."""
import json, os
from figlib import svg, text
from testlib import load
from v41_part10_load import SEND, T

HERE = os.path.dirname(os.path.abspath(__file__))


def lanes():
    v, t, tb, vb = T.values(); k = 4.6; x0 = 100; b = [text(20, 28, 'One training step on pictures and texts, with our example times', 't-title')]
    bar = lambda s, d, y, c, n: f'<g class="mark"><title>{n}: {d}</title><rect class="{c}" x="{x0 + s * k:.1f}" y="{y}" width="{d * k - 2:.1f}" height="30" rx="3"/></g>' + text(x0 + (s + d / 2) * k, y + 20, n, 't-tick', 'middle', ' style="fill:#fff;font-weight:600"')
    def row(y, title, seq, end):
        b.append(text(20, y - 10, title, 't-strong')); b.extend([text(20, y + 20, 'chips', 't-note'), text(20, y + 56, 'network', 't-note')]); b.extend(bar(s, d, y + (36 if n.startswith('send') else 0), 's2' if n.startswith('send') else 's1', n) for s, d, n in seq); b.append(text(x0 + end * k + 6, y + 20, str(end), 't-strong'))
    row(70, 'one after the other', [(0, v, 'pictures'), (v, t, 'texts'), (v + t, SEND, 'send'), (v + t + SEND, SEND, 'send'), (v + t + 2 * SEND, tb, 'texts back'), (v + t + tb + 2 * SEND, vb, 'pictures back')], v + t + tb + vb + 2 * SEND)
    row(196, 'with overlap', [(0, v, 'pictures'), (v, t, 'texts'), (v, SEND, 'send'), (v + t, tb, 'texts back'), (v + t, SEND, 'send'), (v + t + tb, vb, 'pictures back')], v + t + tb + vb)
    return svg(720, 276, 'Without overlap the step takes 129 units, because the chips wait for the network twice. With overlap it takes 105, and both sends happen during work on the texts.', b)


def machines():
    d = load('v41_part10_load'); b = [text(20, 28, 'Bytes of pictures for each of 8 machines. The line is a fair share', 't-title')]
    for j, (k, n, c) in enumerate((('order', 'shared out in order', 's2'), ('plan', 'shared out with a plan', 's1'))):
        x0 = 30 + j * 345; b.append(text(x0 + 155, 54, n, 't-strong', 'middle'))
        for i, v in enumerate(d[k]): h = v * 120; b.append(f'<g class="mark"><title>{v:.2f}</title><rect class="{c}" x="{x0 + i * 39}" y="{226 - h:.1f}" width="30" height="{h:.1f}" rx="3"/></g>')
        b += [f'<line class="base-line" x1="{x0 - 6}" y1="106" x2="{x0 + 312}" y2="106"/>', text(x0 + 155, 248, f'largest: {max(d[k]):.2f} times the average', 't-note', 'middle')]
    return svg(720, 260, f'In order: the largest load is {max(d["order"]):.2f} times the average. With a plan: {max(d["plan"]):.2f}.', b)


json.dump({'lanes': lanes(), 'machines': machines()}, open(os.path.join(HERE, 'results', 'figs_part10.json'), 'w'), indent=1)
print('2 figures')
