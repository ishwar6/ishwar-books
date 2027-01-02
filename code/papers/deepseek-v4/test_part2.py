"""Checks each equation and number of Part 2 from scratch. Usage: python test_part2.py"""
import json, math, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part2.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
cfg = lambda n: json.load(open(os.path.join(H, '../../deepseek/results/part6_configs', f'DeepSeek-{n}.json')))
F, P = cfg('V4-Flash'), cfg('V4-Pro')
for k, name in (('num_hidden_layers', 'Layers'), ('hidden_size', 'Width: numbers for one token, inside a room'), ('n_routed_experts', 'Experts to choose from, in each layer'),
                ('moe_intermediate_size', 'Inner width of one expert'), ('index_topk', 'CSA cards picked, at most')):
    says(f'| {name} | {F[k]:,} | {P[k]:,} |')
assert F['num_experts_per_tok'] == P['num_experts_per_tok'] == 6 and F['n_shared_experts'] == P['n_shared_experts'] == 1
# the order of the layers
p, f = P['compress_ratios'][:61], F['compress_ratios'][:43]
assert p[:2] == [128, 128] and all(a != b for a, b in zip(p[2:], p[3:])) and set(p) == {4, 128}
assert f[:2] == [0, 0] and all(a != b for a, b in zip(f[2:], f[3:])) and set(f[2:]) == {4, 128}
# the two score functions
sig, sq = lambda x: 1 / (1 + math.exp(-x)), lambda x: math.sqrt(math.log(1 + math.exp(x)))
assert (f'{sig(2):.3f}', f'{sig(8):.4f}', f'{sig(8) / sig(2):.2f}') == ('0.881', '0.9997', '1.13'); says('| Sigmoid | 0.881 | 0.9997 | 1.13 times |')
assert (f'{sq(2):.3f}', f'{sq(8):.3f}', f'{sq(8) / sq(2):.2f}') == ('1.458', '2.828', '1.94'); says('| Sqrt(Softplus) | 1.458 | 2.828 | 1.94 times |')
assert (f'{sq(6):.2f}', f'{sq(12):.2f}') == ('2.45', '3.46'); says('about 2.45 and 3.46')
assert (f'{sig(6):.4f}', f'{sig(12):.5f}') == ('0.9975', '0.99999') and sig(12) > sig(6); says('0.9975 and 0.99999')
# the six scores, as in Gate.forward: divide by the sum, then one fixed factor. The ratio stays
assert (F['routed_scaling_factor'], P['routed_scaling_factor']) == (1.5, 2.5); says('1.5 in Flash and 2.5 in Pro')
six = [sq(x) for x in (2, 8, 3, 4, 5, 6)]
for k in (1.5, 2.5):
    w = [x / sum(six) * k for x in six]; assert abs(sum(w) - k) < 1e-9 and abs(w[1] / w[0] - sq(8) / sq(2)) < 1e-9
# the weights, by hand and by the script
e = 3 * 7168 * 3072; assert e == 66060288; says('66{,}060{,}288')
assert round(61 * 385 * e / 1e9) == 1551 and round(61 * 7 * e / 1e9) == 28; says('1{,}551', r'\approx 28 \text{ billion}')
g = 3 * 4096 * 2048; assert g == 25165824 and round(43 * 257 * g / 1e9) == 278; says('25{,}165{,}824', r'\approx 278$$ billion')
c = json.load(open(os.path.join(H, 'results', 'v4_part2_count.json')))
assert f"{c['V4-Flash']['body'] / 1e9:.1f}" == '284.3' and f"{c['V4-Flash']['active'] / 1e9:.1f}" == '13.3'; says('284.3 billion, and 13.3 billion')
assert f"{c['V4-Pro']['body'] / 1e9:,.0f}" == '1,573' and f"{c['V4-Pro']['active'] / 1e9:.1f}" == '48.9'; says('1,573 billion and 48.9 billion')
# the sums of the shapes in the headers of DeepSeek's weight files (46 and 64 files, read on 2 January 2027; no scales, no expert tables)
for n, body, mtp in (('V4-Flash', 284332240471, 6610048891), ('V4-Pro', 1572997201763, 25840145979)):
    assert (c[n]['body'], c[n]['extra layer (MTP)']) == (body, mtp), f'{n}: the count misses some weights'
w = [f'{x / 1e9:.2f}' for x in c['V4-Pro']['work'].values()]; assert w == ['28.21', '19.47', '0.93', '0.25'] and sum(c['V4-Pro']['work'].values()) == c['V4-Pro']['active']; says('28.21 + 19.47 + 0.93 + 0.25')
for n, q in (('V4-Flash', F), ('V4-Pro', P)):   # place numbers of the card makers that one token does not use, and norms of cards that are not ready
    idle = sum((m - 1) * (2 if m == 4 else 1) * (512 + (128 if m == 4 else 0)) + 512 + (128 if m == 4 else 0) for m in q['compress_ratios'][:q['num_hidden_layers']] if m)
    assert 0 < idle / c[n]['active'] < .001 and f"{(c[n]['active'] - idle) / 1e9:.1f}" == f"{c[n]['active'] / 1e9:.1f}"
says('a tiny bit too many')
assert abs(c['V4-Pro']['experts'] - 61 * 385 * e) < 1 and abs(c['V4-Flash']['experts'] - 43 * 257 * g) < 1
share = [f"{c[n]['experts'] / c[n]['body']:.1%}" for n in ('V4-Pro', 'V4-Flash')]; assert share == ['98.6%', '97.8%']; says('98.6% of the weights of Pro and 97.8% of Flash', 'about 98%')   # the extra layer is in neither number
# the table
h = json.load(open(os.path.join(H, 'results', 'v4_part2_hash.json')))
assert round(100 / 256, 2) == .39; says('0.39')
hi, lo = h['the real text'][0]; assert (f'{hi:.2%}', f'{lo:.2%}') == ('1.45%', '0.15%'); says('1.45%', '0.15%')
a = [x for r in h['every token once'] for x in r]; assert (f'{max(a):.2%}', f'{min(a):.2%}') == ('0.44%', '0.35%'); says('0.35% to 0.44%', 'each table is nearly fair')
assert h['top'][0][0].strip() == 'the' and f"{h['top'][0][1]:.1%}" == '4.9%'; assert h['top'][0][0] == ' the'
b = h['busiest']; assert (b['expert'], b['visits'], b['all'], b['least']) == (50, 25038, 6 * 287737, 2637) and b['from'] == [[' the', 14002], [' of', 6770]]; says('1{,}726{,}422', '25,038', '14,002', '6,770', '2,637')
assert f"{b['visits'] / b['all']:.2%} {b['least'] / b['all']:.2%}" == '1.45% 0.15%' and 14002 / 25038 > .5
x = h['examples']; assert [[t[0] for t in x[k]] for k in (' key', 'key', ' teapot')] == [[3077], [4989], [823, 630, 347]] and x[' key'][0][2][0] == [5, 35, 55, 133, 173, 233]; says('Token 3077', '4989')
assert len({tuple(e) for e in x[' key'][0][2]}) == 3   # each of the three layers has its own table
top = sorted(h['load'], reverse=True); assert 3.5 < top[0] * 256 < 4.5 and sum(x * 256 > 3 for x in top) >= 2, [round(x * 256, 2) for x in top[:6]]
assert f'{top[0] * 256:.1f}' == '3.7'; says('3.7 times an equal share')
assert round(1e6 * h['words'] / h['tokens'], -5) == 700000; assert '700,000 English words' in open(os.path.join(H, 'part1.md')).read()
print('part 2: all equations and numbers hold')
