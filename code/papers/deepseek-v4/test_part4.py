"""Checks each equation and number of Part 4 from scratch. Usage: python test_part4.py"""
import json, math, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part4.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
load = lambda n: json.load(open(os.path.join(H, 'results', f'v4_part4_{n}.json')))
P, F = (json.load(open(os.path.join(H, '../../deepseek/results/part6_configs', f'DeepSeek-V4-{n}.json'))) for n in ('Pro', 'Flash'))
assert 2 ** 20 // 4 == 262144 and P['index_topk'] + P['sliding_window'] == 1152; says('262,144 cards', '1,152 entries')
assert (P['head_dim'], P['q_lora_rank'], P['index_n_heads'], P['index_head_dim'], P['num_attention_heads']) == (512, 1536, 64, 128, 128)
# equations 11 and 12, by hand
C, e = [4, 8, 2, 6], [1, 1, 2, 4]; S = [x / sum(e) for x in e]; assert S == [.125, .125, .25, .5] and sum(a * b for a, b in zip(S, C)) == 5
for i in range(4): says(f'| {i + 1} | {C[i]} | {e[i]} | {S[i]:g} | {S[i] * C[i]:g} |')
says('= 5$$')
d = load('sight'); assert d['err'] < 1e-6 and d['touch'] == [[i // 4] + ([i // 4 + 1] if i < 20 else []) for i in range(24)]; says('token 5 changes card 2 and card 3', 'change only card 6')
# equation 16 and 17, by hand
relu = lambda x: max(0, x); dot = lambda u, v: sum(x * y for x, y in zip(u, v)); fits = [[dot(q, k) for q in ((1, 2), (0, 2))] for k in ((5, -1), (-1, 1))]; assert fits == [[3, -2], [1, 2]]
a, b = (.5 * relu(x) + 1 * relu(y) for x, y in fits); assert (a, b) == (1.5, 2.5) and b > a; says('= 1.5$$', '= 2.5$$')
# equation 19, by hand
w = math.e / (math.e + 1); assert (f'{w:.3f}', f'{1 - w:.3f}', f'{2 * w:.2f}', f'{2 * (1 - w):.2f}') == ('0.731', '0.269', '1.46', '0.54'); says('0.731 and 0.269', '(1.46, 0.54)')
assert 10 // 4 == 2 and 15 // 4 == 3 and 8 // 4 == 2
sees = lambda t: [s for s in range(6) if not s >= (t + 1) // 4]   # the mask in Indexer.forward of DeepSeek's code, counted from 0
assert [len(sees(t - 1)) for t in (3, 8, 10, 15)] == [0, 2, 2, 3]
# grouped output
def out(c, h, d, g, dg): return c * h * d, g * (c * h // g) * dg, g * dg * d
one, g1, g2 = out(512, 128, 7168, P['o_groups'], P['o_lora_rank']); assert round(one / 1e6) == 470 and (int(g1 / 1e6), int(g2 / 1e6)) == (67, 117) and int((g1 + g2) / 1e6) == 184 and f'{one / (g1 + g2):.1f}' == '2.5'
says(r'\approx 470', r'67 + 117 = 184', 'about 2.5 times fewer weights')
one, g1, g2 = out(512, 64, 4096, F['o_groups'], F['o_lora_rank']); assert round(one / 1e6) == 134 and round((g1 + g2) / 1e6) == 67 and one == 2 * (g1 + g2); says(r'\approx 134', r'\approx 67$$ million')
# the runs
m = load('bias'); assert m['layers'] == 21 and (f"{min(m['mean']):.1%}", f"{max(m['mean']):.1%}") == ('10.9%', '13.8%'); says('between 10.9% and 13.8%')
assert (f"{m['p5']:.1%}", f"{m['p95']:.1%}", f"{m['low']:.1%}", f"{m['high']:.1%}") == ('9.7%', '14.6%', '0.6%', '42.0%'); says('between 9.7% and 14.6%', 'smallest is 0.6%', 'largest is 42.0%')
c = {k: sum(v) / len(v) for k, v in load('cards').items()}
assert c['1 plain'] > .9995 and (f"{c['4 plain']:.1%}", f"{c['4 learned']:.1%}") == ('28.5%', '52.2%') and c['16 learned'] < c['16 plain']; says('only 28.5%', '52.2%', '3.1%', '10.7% against 11.6%')
assert (f"{c['16 learned']:.1%}", f"{c['16 plain']:.1%}") == ('10.7%', '11.6%')
# a plain average does not keep the pairs: swap two values on a card, and the card stays. The best guess is then the most frequent of the 4 values.
from collections import Counter; from itertools import product
k, v = [3., 5, 8, 2], [10., 40, 20, 70]; avg = lambda v: sum(x + y for x, y in zip(k, v)) / 4; assert avg(v) == avg([40., 10, 20, 70])
best = sum(max(Counter((0,) + r).values()) for r in product(range(32), repeat=3)) / 32 ** 3 / 4; assert f'{best:.1%}' == '29.5%' and c['4 plain'] < best < c['4 learned']; says('about 29.5%')
assert round(100 / 32, 1) == 3.1; says('$$1/32$$', '32 equally likely')
# card c (from 1) draws on the tokens 1 to 4c: 4 for the first card, 8 for each later one. The window of token 10 holds the tokens 1 to 10.
made = lambda c: [j + 1 for j, t in enumerate(d_touch) if c - 1 in t]; d_touch = load('sight')['touch']
assert made(1) == [1, 2, 3, 4] and made(2) == list(range(1, 9)) and made(3) == list(range(5, 13)) and [t for t in range(1, 11) if t > 10 - P['sliding_window']] == list(range(1, 11))
k4 = open(os.path.join(H, 'sketches_4.mjs')).read(); assert "'card 2', 'tokens 1 to 8'" in k4 and 'tokens 5 to 8' not in k4; says('the tokens 1 to 10 directly')
m4 = open(os.path.join(H, 'maps_4.json')).read(); assert 'read only those' not in m4 and 'reads only those' not in s and 'up to 128 recent tokens' in m4; says('up to 128 recent tokens')
print('part 4: all equations and numbers hold')
