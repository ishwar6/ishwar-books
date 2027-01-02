"""Figures for Part 12. Writes results/figs_part12.json. CSS classes only. Numbers: results/v4_part12_plug.json and §5.2.5."""
import json, os
from figlib import svg, text, box, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__)); h = json.load(open(os.path.join(HERE, 'results', 'v4_part12_plug.json')))['hist']
xs = [250 + 500 * i for i in range(16)]

pct = lambda v: f'{v:.0f}' if v % 1 == 0 else f'{v:.1f}' if v >= .05 else f'{v:.3f}'      # a small share is not zero


def lengths():
    return lines_chart(720, 320, 'Share of answers in each range of 500 tokens, up to 8,000. With a fresh answer after each stop, short answers are more common and long ones are rarer.', xs,
                       [('no stops, or a log', [100 * v for v in h['true']], 'l1', 's1'), ('fresh answer', [100 * v for v in h['new']], 'l2', 's2')], 'length of the answer, in tokens', '% of answers in each 500 tokens', 0, 40, [0, 10, 20, 30, 40],
                       xticks=[250, 1750, 3250, 4750, 6250, 7750], fmt=pct, right=190)


def rooms():
    b = [text(20, 28, 'One door, four kinds of room', 't-title'), box(20, 46, 680, 42, 'box-on', 8), text(360, 67, 'one Python library for all', 't-node', 'middle')]
    for i, (n, d, c) in enumerate((('Function Call', 'already warm', 'box-1'), ('Container', 'like Docker', 'box-1'), ('microVM', 'a virtual machine', 'box-2'), ('fullVM', 'any operating system', 'box-3'))):
        x = 20 + i * 173; b += [box(x, 104, 161, 64, c, 8), text(x + 80, 126, n, 't-node', 'middle'), text(x + 80, 151, d, 't-muted', 'middle')]
    return svg(720, 184, 'One library on top. Below it four rooms: Function Call, Container, microVM and fullVM.', b)


json.dump({'lengths': lengths(), 'rooms': rooms()}, open(os.path.join(HERE, 'results', 'figs_part12.json'), 'w'), indent=1)
print('2 figures')
