"""Checks each equation and number of Part 1 from scratch. Usage: python test_part1.py"""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part1.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
assert round(49 / 1600 * 100) == 3 and round(13 / 284 * 100, 1) == 4.6; says('about 3%', 'about 4.6%')
b = 24 * (2 + 2) * 64 * 2; assert b == 12288; says('12{,}288')
d = json.load(open(os.path.join(H, 'results', 'v4_part1_memory.json'))); R = d['rows']
assert all(r[2] == b and r[1] == b * r[0] for r in R)
gb = b * 2 ** 20 / 1e9; assert f'{gb:.1f}' == '12.9' and f"{d['weights'] / 1e9:.1f}" == '1.0' and round(gb / (d['weights'] / 1e9)) == 13; says('12.9 GB', '1.0 GB', '13 times larger')
assert round(R[0][3]) == 12 and round(R[-1][3]) == 17; says('12.2, 12.8, 15.9, 15.0 and 16.9'); assert [f'{r[3]:.1f}' for r in R] == ['12.2', '12.8', '15.9', '15.0', '16.9']
assert 896 / 14 == 64 and 1024 * 1024 == 2 ** 20 == 1048576; says('896 / 14 = 64', '1{,}048{,}576')
assert 14 // 2 == 7 and 2 * 64 * 7 == 896; says('Seven heads share one pair', 'From all 896 numbers')
assert 50 * (1000 // 4) == 12500 and 50 * (1003 // 4) == 12500   # only complete groups give a card
assert 32 * 10 == 320 and 50 * 1000 == 50000 and 50 * 1000 / 4 == 12500; says('12{,}500')
assert round(1 / .27, 1) == 3.7
C = {n: json.load(open(os.path.join(H, '../../deepseek/results/part6_configs', f'DeepSeek-V4-{n}.json'))) for n in ('Flash', 'Pro')}
cards = {n: (sum(m > 0 for m in c['compress_ratios'][:c['num_hidden_layers']]), c['num_hidden_layers']) for n, c in C.items()}
assert cards == {'Flash': (41, 43), 'Pro': (61, 61)}; says('All 61 layers of Pro and 41 of the 43 layers of Flash')
assert json.load(open(os.path.join(H, 'results', 'v4_part6_bytes.json')))['card'] == 448 + 64 * 2 + 8 and 448 + 64 == 512; says('Both hold 512 numbers')
assert round(57.9 - 34.1, 1) == 23.8; says('23.1%', '34.1%', 'trails by 23.8 points')
start = {'V4-Pro': .10, 'V3.2': .08, 'V4-Flash': .03}   # the first points of Figure 1, upper right, in trillion FLOPs, read by eye
assert sorted(start, key=start.get) == ['V4-Flash', 'V3.2', 'V4-Pro']; says('Pro needs slightly more than V3.2', 'Flash starts below both')
fig = {'SimpleQA': (57.9, 46.2, 45.3, 75.6), 'HLE': (37.7, 40.0, 39.8, 44.4), 'Apex S': (90.2, 85.9, 78.1, 89.1), 'Codeforces': (3206, 3168, 3052),
       'SWE': (80.6, 80.8, 80.6), 'Terminal': (67.9, 65.4, 75.1, 68.5), 'Tool': (51.8, 47.2, 54.6, 48.8)}
wins = [k for k, v in fig.items() if v[0] == max(v)]; assert wins == ['Apex S', 'Codeforces']; says('V4-Pro-Max wins in two of the seven groups')
assert 'Part 9' not in s and 'and 9' not in open(os.path.join(H, 'results', 'figs_part1.json')).read()   # Part 9 is not written
print('part 1: all equations and numbers hold')
