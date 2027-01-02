"""Checks each equation and number of Part 5 from scratch. Usage: python test_part5.py"""
import json, math, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part5.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
load = lambda n: json.load(open(os.path.join(H, 'results', f'v4_part5_{n}.json')))
assert 2 ** 20 // 128 == 8192 and 8192 + 128 == 8320; says('= 8{,}192$$', '8,320 entries')
sees = lambda t: t // 128   # cards finished at token t, counted from 1: get_compress_topk_idxs in DeepSeek's code
assert [sees(t) for t in (1, 127, 128, 2 ** 20)] == [0, 0, 1, 8192]; says('token 1 reads none, and the last token reads all', 'up to 127 tokens')
assert 128 * 512 == 65536 and 30 + 31 == 61 and 61 - 2 == 59; says('widens them to 65,536', 'The other 59 layers')
assert 127 / (127 + 127) == .5; says('127 / 254 = 0.5')
# RMSNorm
r = math.sqrt((9 + 16) / 2); assert f'{r:.3f}' == '3.536' and (f'{3 / r:.3f}', f'{4 / r:.3f}') == ('0.849', '1.131'); says('3.536', '(0.849, 1.131)')
r2 = math.sqrt((900 + 1600) / 2); assert abs(30 / r2 - 3 / r) < 1e-12
# turning: on a real pair of numbers, the answer depends only on the distance
def turn(v, a): a = math.radians(a); return v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)
a, b, c = (turn(turn((1, .3), 30 * k), -30 * q) for k, q in ((3, 5), (103, 105), (4, 5)))
assert all(abs(x - y) < 1e-9 for x, y in zip(a, b)) and abs(a[0] - c[0]) > .1 and 30 * 3 - 30 * 5 == -60 and 30 * 10 - 30 * 14 == -120; says('= -60°', '−120°')
# equation 27
e = math.exp(2); x = 1 / (2 + e); assert (f'{e:.2f}', f'{x:.2f}', f'{2 * x:.2f}', f'{1 - 2 * x:.2f}', round(math.exp(6))) == ('7.39', '0.11', '0.21', '0.79', 403); says(r'\approx 7.39', r'\approx 0.11', '0.21', '0.79', r'\approx 403')
h = math.exp(6); assert (f'{h / (h + 1 + e):.1%}', f'{h / (h + 1):.1%}', f'{e / (8320 + e):.2%}') == ('98.0%', '99.8%', '0.09%'); says(r'\approx 98.0\%', '99.8%', 'only 0.09%')
# the runs
d = load('pool'); L = {k: d[k][1] for k in ('all', '4', '128', '0')}
assert f"{L['0']:.3f}" == '2.802' and f"{L['0'] - L['all']:.3f}" == '0.372' and f"{d['gain4'][0]:.3f}" == '0.016' and abs(d['gain128'][0]) < .0015; says('goes up by 0.372')
assert [d[k][0] for k in ('all', '4', '128', '0')] == [1921, 129 + 1792 // 4, 129 + 1792 // 128, 129]   # the first entry is always kept
g, r4 = d['gain4'], d['gain4'][0] / (L['0'] - L['all']); assert (f'{g[0]:.4f}', f'{g[1]:.4f}', f'{r4:.1%}') == ('0.0163', '0.0046', '4.4%') and abs(d['gain128'][0]) < 1e-5 and f"{d['gain128'][1]:.5f}" == '0.00016'
says('0.0163 of that, or 4.4%', 'standard error of 0.0046', 'less than 0.00001', 'standard error of 0.00016')
m = load('bias'); assert m['layers'] == 20 and (f"{min(m['mean']):.2f}", f"{max(m['mean']):.2f}", f"{m['layer_high'][2]:.2f}", m['layer_high'][1]) == ('0.98', '1.08', '1.44', 1); says('20 HCA layers', 'between 0.98 and 1.08', 'the first place gets 1.44')
assert [f'{m[k]:.2f}' for k in ('p5', 'p95', 'low', 'high')] == ['0.94', '1.06', '0.28', '1.96']; says('between 0.94 and 1.06', 'smallest is 0.28', 'largest is 1.96')
assert '4.4% of the extra loss' in open(os.path.join(H, 'maps_5.json')).read() and f"{d['gain4'][0] / L['0']:.1%}" == '0.6%'; says('4.4% of the increase in loss')   # 4.4% of the increase, not of the loss
assert 'small card' not in s and 'large card' not in s; says('Tokens 1 to 127 see no card, and token 128 can read the first one')
# CSA with a cut after token 7: card 2 needs the tokens 1 to 8, and the neighbour has 8 and gets 4 to 7
assert set(range(1, 9)) - {8} - set(range(7 - 4 + 1, 8)) == {1, 2, 3} and all(set(range(c - c % 128 + 1, c + 1)) <= set(range(c - 127, c + 1)) for c in range(128, 1024)); says('tokens 1 to 3 arrive')
print('part 5: all equations and numbers hold')
