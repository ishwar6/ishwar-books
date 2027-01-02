"""Checks each equation and number of Part 8. Usage: python test_part8.py"""
import numpy as np
from testlib import Page, config, load
from v41_part8_draft import CHANCE, plan, survive
p = Page('8'); says = p.says; c = config('V4.1-Flash')['text_config']; t = load('v41_part8_table')
n = 2 * 3 * 8 * 16_000_000 * 256; assert f'{n / 1e9:.1f}' == '196.6' == f"{sum(c['engram_num_embeddings']) * 256 / 1e9:.1f}" and c['engram_layer_ids'] == [1, 14]; says(r'\approx 196.6 \text{ billion}', 'at layers 1 and 14'); assert round(t['rows'] / 1e6) == 768; says('768 million rows')
assert 2 * 3 * 8 == 48 and 48 * 256 == 12288 and 12288 / n < 1e-7 and .34 < 196 / 552 < .36; says(r'= 48 \text{ rows}', '12{,}288')
says(f"{t['phrases']:,} different phrases", f"{100 * t['share']['1']:.1f}% of the phrases", f"only {100 * t['share']['2']:.3f}% share", f"{100 * t['once']:.0f}% of these phrases"); assert t['share']['3'] == 0
s = survive([.85, .80, .75]); assert np.allclose(s, [.85, .68, .51]) and f'{1 + s.sum():.2f}' == '3.04'; says('= 3.04$$')
k = survive([.9] * 5); assert np.allclose(k, [.9, .81, .729, .6561, .59049]) and f'{k.sum():.3f}' == '3.686' and f'{1 + k.sum():.2f}' == '4.69' and round(1 + k[:2].sum(), 2) == 2.71; says('3.686 \\approx 4.69', '= 2.71')
# survival of a guess by drawing many chains
g = np.random.default_rng(0); hit = g.random((200000, 5)) < np.array(CHANCE['chat']); assert np.abs(np.cumprod(hit, 1).mean(0) - survive(CHANCE['chat'])).max() < .005
d = load('v41_part8_draft'); q, b, v = d.values(); assert q['take'] == [5, 5, 5] and b['take'] == [5, 2, 0] and v['take'] == [3, 0, 0] and v['all'] < v['none'] and b['plan'] > b['all'] > b['none']; says('code gets 5, chat 2 and the poem none', 'only code gets any, and only 3')
assert round(.85 * .8, 2) == .68; says('about 100,000 rows', r'0.85,\ 0.68,\ 0.51', '1 + 0.85 + 0.68 + 0.51', '552-billion', '22.31 \\times 0.03 \\approx 0.67'); assert round(b['plan'] * .03, 2) == .67 and 2048 / 8 == 256; says('only 0.60')
says('so one row has 256', '196.6 billion weights to', r'16{,}000{,}000 \times 256', r'48 \times 256', 'With 300 requests', 'With 1,500')
from testlib import config as _c, H as _h; _r = _c('V4.1-Flash')['text_config']['engram_num_embeddings']; assert f'{sum(_r) / 48:,.0f}' == '16,000,476' and '16,000,476' in open(_h + '/results/v41_part8_table_stdout.txt').read() and round(sum(_r) * 256 / 1e9) == 197; says('about 197 GB')
p.done()
