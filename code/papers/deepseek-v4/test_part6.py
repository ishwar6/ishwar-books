"""Checks each equation and number of Part 6 from scratch. Usage: python test_part6.py"""
import json, math, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part6.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
load = lambda n: json.load(open(os.path.join(H, 'results', f'v4_part6_{n}.json')))
card, head = 448 + 64 * 2 + 448 // 64 + 1, 128 // 2 + 128 // 32; assert (card, head) == (584, 68) and round(card / 1024 * 100) == 57; says('= 584', '57% of that', '68 bytes')
P, F = (json.load(open(os.path.join(H, '../../deepseek/results/part6_configs', f'DeepSeek-V4-{n}.json'))) for n in ('Pro', 'Flash'))
per = {}
for n, c in (('Pro', P), ('Flash', F)):
    r = c['compress_ratios'][:c['num_hidden_layers']]; a, b = r.count(4), r.count(128); per[n] = a * (card + head) / 4 + b * card / 128
    says({'Pro': '| 30 | 21 |', 'Flash': '| 31 | 20 |'}[n])
assert (30, 31) == (P['compress_ratios'][:61].count(4), P['compress_ratios'][:61].count(128)) and (21, 20) == (F['compress_ratios'][:43].count(4), F['compress_ratios'][:43].count(128))
assert (f"{per['Pro']:.1f}", int(per['Flash'])) == ('5031.4', 3514) and 30 * 163 == 4890 and 31 * 4.5625 == 141.4375 and per['Pro'] == 5031.4375; says('5{,}031.4375', '| 5,031 | 3,514 |', '4{,}890 + 141.4375')
assert F['num_hidden_layers'] - 21 - 20 == 2 == F['compress_ratios'][:43].count(0); says('only 41 are in the table')
assert 512 + 4 * 4 + 64 * 2 == 656 and 656 + 128 + 4 == 788; v32 = 61 * 788; assert v32 == 48068; says('= 656$$', '132 bytes', '788 bytes', '48,068')
M = 2 ** 20; total = {n: per[n] * M + L * 128 * card for n, L in (('Pro', 61), ('Flash', 43))}   # Figure 1 counts the window too
x = [v32 * M / total[n] for n in ('Pro', 'Flash')]; assert [f'{v:.3f}' for v in x] == ['9.545', '13.666'] and [f'{v:.1f}' for v in x] == ['9.5', '13.7'] and f"{v32 / per['Pro']:.1f}" == '9.6'
assert (f"{total['Pro'] / 1e9:.2f}", f"{total['Flash'] / 1e9:.2f}", f'{v32 * M / 1e9:.2f}') == ('5.28', '3.69', '50.40'); says('9.545 and 13.666', '5.28 GB', '3.69 GB', '50.40 GB', 'supports 128K tokens, which means 131,072', '163,840'); assert 128 * 1024 == 131072
g = 8 * 2 * 128 * 2; assert g == 4096 and g * 61 == 249856 and round(g * 61 * M / 1e9) == 262 and f"{total['Pro'] / (g * 61 * M):.1%}" == '2.0%' and round((per['Pro'] * 128 + 61 * 128 * card) / (g * 61 * 128) * 100) == 16; says('about 16%', '262 GB', '= 4{,}096$$', '249,856', '2.0%')
assert 61 * 163 == 9943 and 1.9 < 9943 / per['Pro'] < 2; says('= 9{,}943$$')
assert math.lcm(4, 128) == 128 and 128 // 4 == 32 and math.lcm(4, 6) == 12; assert 30 * 32 == 960 and 100000 == 781 * 128 + 32; says(r'= 960$$', r'781 \times 128 + 32', r'= 32', 'need 12 tokens, for 3 and 2 cards')
assert f'{61 * 128 * 584 / 1e6:.1f}' == '4.6'; says('about 4.6 MB')
cards = 30 * card / 4 + 31 * card / 128; assert 61 * 584 == 35624 and int(cards) == 4521 and f'{35624 / cards:.1f}' == '7.9'; says('35{,}624', '4,521', '7.9 times')
assert 128 * 61 == 7808 and 7808 / 2 ** 20 < .01 and 43 * 128 == 5504; says('= 7{,}808', '= 5{,}504$$')
# the runs
d = load('disk'); assert d['need'] == {k: L * w - (L - 1) for k, L, w in (('2,8', 2, 8), ('4,8', 4, 8), ('6,8', 6, 8), ('4,16', 4, 16))} == {k: w + (L - 1) * (w - 1) for k, L, w in (('2,8', 2, 8), ('4,8', 4, 8), ('6,8', 6, 8), ('4,16', 4, 16))}; says('reaches back only $$W - 1$$', '7 or 15 tokens in our networks, and 127 in V4')
r = d['rows']; assert f"{r['full'][0] / 1e9:.2f}" == '7.12' and f"{r['every 8,192'][0] / 1e9:.2f}" == '0.11' and round(r['every 8,192'][1], -1) == 4060; says('7.12 GB', '0.11 GB', 'about 4,060 tokens')
assert 200000 // 8192 == 24 and f'{61 * 128 * card / 1e6:.2f}' == '4.56' and 24 * 61 * 128 * card == r['every 8,192'][0] and r['every 32,768'][1] > r['nothing'][1]; says('24 copies of 4.56 MB')
assert f'{128 / 200000:.3%}' == '0.064%' and d['touched'] > 199900 and d['cards'] == 30 * 652 * 50000 + 31 * 584 * 1562 and f"{d['cards'] / 1e9:.2f}" == '1.01'; says('0.064%', 'touch almost every place', 'about 1.01 GB')
# the state that the next CSA card needs: with cards over 8 tokens, 4 new and 4 old, a card uses nothing older than the 4 tokens before its block
for n in range(4, 40): done = n // 4 * 4; need = set(range(done + 1, n + 1)) | set(range(done - 3, done + 1)); assert len(need) <= 7 and set(range(done - 3, done + 5)) == need | set(range(n + 1, done + 5))
says('up to 3 unfinished tokens and the 4 tokens before them', 'up to 127 tokens'); assert max(n % 128 for n in range(1000)) == 127
# the visitors: some have no copy yet, and some stop exactly at a copy
import numpy as np; g6 = np.random.default_rng(0)
for L, w in ((2, 8), (4, 8), (6, 8), (4, 16)): [g6.normal(size=(16, 16)) for _ in range(2 * L)]; g6.normal(size=(L * w + 40, 16))
hits = g6.integers(1, 200_000, 100_000); copy = hits // 8192 * 8192; assert (hits - copy).mean() == r['every 8,192'][1] and (copy == 0).sum() == 4056 and (hits == copy).sum() == 10
says('last copy at or before that place', 'If there is no copy yet, it starts at the beginning')
assert '163,840' not in open(os.path.join(H, 'results', 'v4_part6_bytes_stdout.txt')).read() + open(os.path.join(H, 'results', 'figs_part6.json')).read()
b = load('bytes'); assert abs(b['V4-Pro']['per'] - per['Pro']) < 1e-6 and abs(b['V4-Flash']['per'] - per['Flash']) < 1e-6 and b['v32'] == v32
assert all(abs(b[f'V4-{n}']['ratio'] - v) < 1e-9 for n, v in zip(('Pro', 'Flash'), x))   # the old script left the window out
print('part 6: all equations and numbers hold')
