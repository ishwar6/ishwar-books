"""Checks each equation and number of Part 4. Usage: python test_part4.py"""
import math
from testlib import Page, config, load
from v41_part4_share import E4, E8, KEY, bytes_per_token, lists
p = Page('4'); says = p.says; c = config('V4.1-Flash')['text_config']; r = c['compress_ratios'][:40]; src, idx = c['kv_source_layer_ids'], c['index_source_layer_ids']
assert 12 * 100 == 1200 and 1200 / 2 == 600 and 4 * 50 == 200 and 200 / 1200 == 1 / 6; says(r'= 1{,}200$$', '4 \\times 50 = 200', 'a sixth is left')
assert src == [2, 8, 14, 20] and sorted(set(idx) - set(src)) == [24, 28, 32, 36] and [r[l] for l in src] == [2, 2, 2, 1] and r[:2] == [0, 0]; says('Layers 24, 28, 32 and 36 choose again', 'Layers 2, 8 and 14')
assert len(idx) == 8 and 40 - 2 - 8 == 30; says('$$4 + 4 = 8$$ choices', '40 - 2 - 8 = 30'); assert c['index_topk'] == 512
assert abs(math.exp(1.1) - 3) < .01 and abs((4 + math.exp(1.1) * 8) / (1 + math.exp(1.1)) - 7) < .01; says('(1 \\times 4 + 3 \\times 8) / 4 = 7')
assert (E4, KEY, E4 + KEY, E8) == (288, 68, 356, 584) and 356 * 2.5 == 890 == bytes_per_token(lists('V4.1-Flash'), E4); says('288 bytes', 'small key 68', 'e = 356', '356 \\times 2.5 = 890')
each = [(l, r[l], True) for l in range(2, 40)]; b = bytes_per_token(each, E4); v4 = bytes_per_token(lists('V4-Flash'), E8)
assert len(each) == 38 and b == 356 * (18 / 2 + 20) == 10324 and f'{b / 890:.1f}' == '11.6' and 2.8 < b / v4 < 3.1 and int(v4) == 3514; says('each of the 38 layers', '11.6 times as much room', 'about three times as much room')
assert 356 * 1.5 == 534 and round(100 * (1 - 534 / 890)) == 40; says('= 534$$ bytes. That is 40% less')
t = load('v41_tiny'); own, sh, win = (t[k]['mean'] for k in ('own', 'shared', 'window')); assert t['own']['memories'] == 7 and t['shared']['memories'] == 2 and 1.4e6 < t['own']['weights'] < 1.6e6
says(f'nearly the same: {own:.3f}, {sh:.3f} and {win:.3f}')
from v41_part4_recall import A, B
from v41_tiny import L, W
assert (A, B, L * (W - 1)) == (96, 64, 120) and A + B == 160; says('96 letters', '64 letters', '160 letters away', r'8 \times 15 = 120', r'29 \times 356 = 10{,}324', '6,000 steps')
d = load('v41_part4_recall'); assert all(v['steps'][-1] == 6000 for v in d.values())
r = {k: v['right'] * 100 for k, v in d.items()}; assert f"{r['own']:.1f}" == f"{r['shared']:.1f}" == '99.7' and f"{r['window']:.1f}" == '61.7' and [d[k]['lists'] for k in d] == [7, 2, 0]; says('99.7% of the letters', 'ends at 61.7%')
o, h = d['own']['curve'], d['shared']['curve']; assert o[0] > h[0] + 2 and o[1] > h[1] + 2 and max(abs(a - b) for a, b in zip(o[2:], h[2:])) < .5; says('In the first 1,000 steps')
says(r'$$z_2 = 1.1$$', r'e^{1.1} \approx 3'); assert round(math.exp(1.1)) == 3
L = lists('V4-Flash'); assert E8 + KEY == 652 and {(m, key) for _, m, key in L} == {(4, True), (128, False)} and sum((E8 + KEY * k) / m for _, m, k in L) == v4; says('The 652 bytes are for those with a small key', 'one for 128 tokens, have no key and take 584 bytes')
p.done()
