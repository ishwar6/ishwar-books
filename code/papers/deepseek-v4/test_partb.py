"""Checks each equation and number of the background page from scratch. Usage: python test_partb.py"""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'partb.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
bill = lambda h, m, o: 18 * h + 2 * m + 1 * o
for p, t in (((.028, .28, .42), '$1.484'), ((.028, .14, .28), '= 1.064'), ((.0028, .14, .28), '$0.61'), ((.145, 1.74, 3.48), '$9.57'), ((.0145, 1.74, 3.48), '$7.22')):
    v = bill(*p); assert abs(v - float(t.strip('$= '))) < .005, (v, t); says(t)
assert abs(.28 + .42 - .70) < 1e-9 and abs(.14 + .28 - .42) < 1e-9
says('= $0.70', '= $0.42')
v = bill(.0145 / 4, 1.74 / 4, 3.48 / 4); assert f'{v:.2f}' == '1.81'; says('$1.81')
C = {n: json.load(open(os.path.join(H, '../../deepseek/results/part6_configs', f'DeepSeek-{n}.json'))) for n in ('V3.2', 'V4-Flash', 'V4-Pro')}
v32 = 61 * ((512 + 64 * 2 + 16) + (C['V3.2']['index_head_dim'] + 4)); assert v32 == 48068; says('48,068')
assert 50 < v32 * 2 ** 20 / 1e9 < 50.5; says('about 50 GB')
r = C['V4-Pro']['compress_ratios'][:61]; assert (r.count(4), r.count(128)) == (30, 31); says('30 layers make one stored entry every 4', 'The other 31, the **HCA** layers')
f = C['V4-Flash']['compress_ratios'][:43]; b = f.count(4) * (584 + 68) / 4 + f.count(128) * 584 / 128; assert int(b) == 3514; says('3,514')
assert C['V3.2']['index_topk'] == 2048 and C['V4-Pro']['index_topk'] == 1024 and C['V4-Flash']['index_topk'] == 512 and 512 * 4 == 2048
# 512 cards of CSA: card i uses its own 4 tokens and the 4 before, so cards side by side cover 2,048 tokens and every second card 4,096
cover = lambda cards: len({t for i in cards for t in range(max(0, 4 * i - 4), 4 * i + 4)})
assert cover(range(512)) == 2048 and {cover(range(a, a + 512)) for a in range(1, 2000)} == {2052} and cover(range(1, 1025, 2)) == 4096; says('the first 512 entries cover 2,048', 'in a row cover 2,052', 'up to 4,096')
assert 'V3.2 read only 2,048' not in s and 'stores 890 bytes for each token' not in s and 'ordinary attention' not in s   # the limit is for one layer; 890 is without the window
assert all(c['n_shared_experts'] == 1 for c in C.values()) and C['V3.2']['max_position_embeddings'] == 163840 and 128 * 1024 == 131072; says('131,072', '163,840', '1,048,576')
assert C['V4-Pro']['sliding_window'] == C['V4-Flash']['sliding_window'] == 128
print('background: all equations and numbers hold')
