"""Figures for Part 10. Writes results/figs_part10.json. CSS classes only. Numbers: results/v4_part10_{talk,quick}.json."""
import json, os
from figlib import svg, text, bar_path, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v4_part10_{n}.json')))


def grow():
    d = load('talk'); return lines_chart(720, 310, 'Length of the prompt for five questions. Without tools it stays below 100 tokens. With tools it grows to 1,754.', [1, 2, 3, 4, 5],
        [('with tools', d['with']['sizes'], 'l1', 's1'), ('without', d['without']['sizes'], 'l2', 's2')], 'question', 'tokens in the prompt', 0, 2000, [0, 500, 1000, 1500, 2000], fmt=lambda v: f'{v:,.0f}', right=160)


def wait():
    d = load('quick'); b = [text(20, 28, 'Time for one step of Qwen2.5-0.5B, in milliseconds', 't-title')]
    for i, (n, v, c) in enumerate((('4,000 tokens, no cache', d['read'], 's2'), ('1 token, with a cache', d['quick'], 's1'))):
        y = 48 + i * 42; b += [text(20, y + 20, n, 't-strong'), f'<path class="{c}" d="{bar_path(214, y, max(4, v * 1.8), 28, True)}"/>', text(226 + v * 1.8, y + 20, f'{v:.0f}', 't-strong')]
    return svg(720, 144, f'Two bars. Reading 4,000 tokens without a cache takes {d["read"]:.0f} milliseconds. Reading 1 token with those 4,000 in the cache takes {d["quick"]:.0f}.', b)


json.dump({'grow': grow(), 'wait': wait()}, open(os.path.join(HERE, 'results', 'figs_part10.json'), 'w'), indent=1)
print('2 figures')
