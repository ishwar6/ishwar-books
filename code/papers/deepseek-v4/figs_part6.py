"""Figures for Part 6. Writes results/figs_part6.json. CSS classes only. Numbers: results/v4_part6_{bytes,disk}.json."""
import json, os
from figlib import svg, text, box, arrow, bar_path, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v4_part6_{n}.json')))


def chart():
    d, xs = load('bytes'), [0, 256, 512, 768, 1024]
    gb = lambda per, win=0: [(per * x * 1024 + (win if x else 0)) / 1e9 for x in xs]
    return lines_chart(720, 340, 'Estimated memory in gigabytes against the length of the text, window included. At 1,048,576 tokens V3.2 would reach 50.4, but it supports only 128K tokens (131,072). V4-Pro reaches 5.3 and V4-Flash 3.7.', xs,
                       [('V3.2', gb(d['v32']), 'l2', 's2'), ('V4-Pro', gb(d['V4-Pro']['per'], d['V4-Pro']['window']), 'l1', 's1'), ('V4-Flash', gb(d['V4-Flash']['per'], d['V4-Flash']['window']), 'l3', 's3')],
                       'tokens in the text, in thousands (1,024 each)', 'gigabytes', 0, 52, [0, 10, 20, 30, 40, 50], fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}', right=150)


def where():
    rows = [('30 CSA layers, cards', 30 * 584 / 4, 's1'), ('30 CSA layers, headings', 30 * 68 / 4, 's3'), ('31 HCA layers, cards', 31 * 584 / 128, 's2')]
    b = [text(20, 28, 'Where the 5,031 bytes for each token of V4-Pro come from', 't-title')]
    for i, (t, v, c) in enumerate(rows):
        y = 48 + i * 46
        b += [text(208, y + 20, t, 't-note', 'end'), f'<path class="{c}" d="{bar_path(220, y, max(3, .09 * v), 30, True)}"/>', text(230 + .09 * v, y + 21, f'{v:,.0f}', 't-strong')]
    return svg(720, 196, 'Cards of the CSA layers 4,380 bytes, headings for the scorer 510, cards of the HCA layers 141.', b)


def tradeoff():
    r = load('disk')['rows']; b = [text(20, 28, 'Three ways to store the window: V4-Pro, a saved text of 200,000 tokens', 't-title'), text(220, 58, 'more disk, for the window', 't-strong'), text(470, 58, 'tokens to read again (average)', 't-strong')]
    for i, (k, (by, c)) in enumerate(r.items()):
        y = 74 + i * 42; name = {'full': 'keep every window entry', 'nothing': 'keep no window entry'}.get(k, k.replace('every', 'a copy every'))
        g = by / 1e9
        b += [text(200, y + 18, name, 't-note', 'end'), f'<path class="s1" d="{bar_path(220, y, max(2, 22 * g), 26, True)}"/>', text(230 + 22 * g, y + 18, f'{g:.2f} GB', 't-note'),
              f'<path class="s2" d="{bar_path(470, y, max(2, c * .0105), 26, True)}"/>', text(480 + c * .0105, y + 18, f'{c:,.0f}', 't-note')]
    return svg(720, 296, 'The cost of the window only, without the cards. Every entry: 7.12 gigabytes and no reading again. A copy every 2,048 tokens: 0.44 and 1,022 tokens on average. Every 8,192: 0.11 and 4,060. Every 32,768: 0.03 and 16,173. No window entry: 0 and 7,656.', b)


json.dump({'chart': chart(), 'where': where(), 'tradeoff': tradeoff()}, open(os.path.join(HERE, 'results', 'figs_part6.json'), 'w'), indent=1)
print('3 figures')
