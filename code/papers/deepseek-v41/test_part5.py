"""Checks each equation and number of Part 5. Usage: python test_part5.py"""
from testlib import Page, config, load
p = Page('5'); says = p.says; d = load('v41_part5_cost'); c = config('V4.1-Flash')['text_config']; o = config('V4-Flash'); o = o.get('text_config', o)
one = 43 * 128 * 584; assert o['num_hidden_layers'] == 43 and one == d['one'] and f'{one / 1e6:.1f}' == '3.2' and round(one / 3514) == 915; says(r'\approx 3.2 \text{ MB}', r'3{,}514 \approx 915')
share = lambda n: 2 * one / (2 * one + n * 3514); assert abs(share(1829) - .5) < .001 and round(100 * share(1000)) == 65; says('With about 1,800 new tokens', 'the windows take 65%')
new = lambda s: (1 - s) / 4; assert new(.5) == 1 / 8 and round(new(.45), 4) == .1375 and round(new(.4), 2) == .15; says('it gives 0.1375', '= 0.15$$, so 15%')
assert c['num_hidden_layers'] * c['sliding_window'] == 5120 == d['exact']; says('= 5{,}120'); assert 20 * 128 == 2560; says('128 tokens in place of 2,560')
def sees(i, s, w): return list(range(max(s, i - w + 1), i + 1))
assert sees(101, 100, 4) == [100, 101] and 101 - 4 + 1 == 98 and sees(105, 100, 4) == [102, 103, 104, 105]; says('would start at 98', 'sees 2 places', r'\max(100, 102) = 102')
assert sum(len(sees(i, 0, 128)) < 128 for i in range(128)) == 127; says('only the first 127 places')
assert 30 * 64 == 1920 and len(sees(1063, 1000, 64)) == 64 and len(sees(1062, 1000, 64)) == 63; says(r'= 1{,}920$$', r'i = 1{,}063')
r = load('v41_part5_replay'); ex = dict(zip(r['R'], [v - r['exact'] for v in r['loss']])); same = dict(zip(r['R'], r['same'])); far = dict(zip(r['R'], r['far']))
assert abs(ex[64]) < 1e-5 and far[64] < 1e-4 and ex[0] > ex[2] > ex[4] > ex[8] > ex[16] and abs(ex[16]) < 1e-4 and .999 < same[16] < 1
assert round((1 - dict(zip(r["R"], r["same"]))[16]) * 65536) == 1; says(f"lost, it is {r['exact']:.4f}", f'the loss is {ex[0]:.4f} worse', 'changes in one of 65,536 places', 'below 0.0001', f'as much as {far[16]:.2f}')
says('With 1,000 new tokens in a turn', 'at place 1,000', 'For $$i = 105$$', 'Token 105 has')
assert 3514 * 915 // 1000 in (3215, 3216) or abs(one / 3514 - 915) < 1; says('has 3,514 bytes', 'takes 584 bytes', r'\times 584 \text{ bytes}', 'The size of 584 bytes', 'text of 160 bytes', '32 new bytes')
assert 128 + 39 * 127 == 5081; says(r'128 + 39 \times 127 = 5{,}081', "The paper counts 5,120 tokens", 'the upper half reads only the last byte'); assert len('é'.encode()) == 2
p.done()
