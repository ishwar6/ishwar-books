"""Checks each equation and number of the five pages of Part 4. Usage: python test_part4.py"""
import json, os
import math
from testlib import Page, ceil
p = Page('4'); says = p.says; r = p.r; p.outputs()
assert r['fig8']['cow'] == 3 and r['fig8']['same']; says('4 samples made 3 copies, and all 96 tokens'); assert 4 * 24 == 96 and ceil(10, 4) * 3 == 9; says('3 + 2 = 5 blocks', 'it would be 9')
assert round(.4 * .9, 2) == .36 and round(.5 * .2, 2) == .1 and round(math.log(.5), 2) == -.69 and round(math.log(.01), 1) == -4.6; says('0.4 × 0.9 = 0.36 against 0.5 × 0.2 = 0.10', '-0.69', '-4.6')
c = sorted([round(a + b, 1) for a, l in ((-.5, (-.2, -2, -3)), (-1, (-.1, -2.6, -4))) for b in l], reverse=True); assert c[:2] == [-.7, -1.1] and c == [-.7, -1.1, -2.5, -3.5, -3.6, -5.0]; says('score −0.7, −2.5, −3.5, −1.1, −3.6 and −5.0')
assert [round(x, 1) for x in (-1 - .9, -1 - 1.5, -1.2 - .1, -1.2 - 2.4)] == [-1.9, -2.5, -1.3, -3.6]; says('−1.9, −2.5, −1.3 and −3.6')
b = r['fig9']; assert b['cow'] * 4 == 88 and b['contiguous_copy'] == 1029; used = len({x for t in b['tables'] for x in t}); says('88 token slots', '1,029', '14 blocks did the work of 32')
assert used == len(b['refs']) == 12; assert b['steps'][-1] == [14, 32]; says('the final tables name only 12 different blocks')
s = r['sweep']; assert round(s['beam']['4'], 1) == 43.8 and round(s['sampling']['4'], 1) == 34.7; says('43.8% against 34.7%')
d = r['sched']; assert d['swap']['preemptions'] == 356 and d['swap']['swap_out'] == 705 and d['recompute']['recomputed'] == 9115 and round(705 * 16 * 819200 / 2 ** 0 / 1e9 * 2, 2) == 18.48; says('18.48 GB', '9,115 tokens', '356 times')
w = r['swap']; assert round(w['orig_ms'] / w['rec_ms']) == 142 and round(w['rec_ms'], 2) == 9.45; says('142 times less', '9.45 ms')
assert 64 / 32 == 2 and round(2 + 4 * .1, 1) == 2.4 and round(4096 * .1, 1) == 409.6; says('2.4 ms', '409.6 ms'); assert 100 / 20 == 5 and 5 + 10 * .05 == 5.5 and 5 + 1000 * .05 == 55; says('so 5.5 ms', 'so 55 ms')
assert 1 * 3 + 2 * 4 == 11 and round(r['tp']['attn_diff'] * 1e7, 1) == 4.2; says('3 + 8 = 11', r'$$4.2 \times 10^{-7}$$', '18,432 bytes'); assert 2 * 768 * 12 * 2 // 2 == 18432
k = r['kernels']; assert round(k['write_loop'] / k['write_fused']) == 7 and round(k['copy_loop'] / k['copy_fused'], 1) == 2.6 and 819200 * 16 // 40 == 327680; says('7 times faster', '2.6 times', 'about 328 KB'); assert abs(200 * 5.1 - 1020) < 1e-9 and 5 + 20 == 25 and round(1020 / 25) == 41; says('= 1,020 microseconds', 'about 41 times')
assert 4*506 == 2024 and 500 + 4*6 == 524 and round(100 * (1 - 524/2024)) == 74; says('524 blocks instead of 2,024, and save 74%')
_f = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'part4.json')))['sched']['swap']['free']; assert (len(_f), _f.count(0) + _f.count(1)) == (873, 475); says('475 of the 873')
p.known(328, 2024, 475, 524, 199, 214, '0.01', .05, '0.10', .36, .69, 409.6, 1020, 4096, 50000, 300); p.done()
