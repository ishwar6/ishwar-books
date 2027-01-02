"""Checks each equation and number of the five pages of Part 2. Usage: python test_part2.py"""
from testlib import Page, attend, kv
p = Page('2'); says = p.says; r = p.r; p.outputs()
assert round(.1 * .02 * .3, 6) == .0006 and round(.05 * .02 * .1 * .9, 8) == .00009; says('= 0.0006', '= 0.00009')
i = lambda d, n: 2 * d * d * n / (2 * (d * d + 2 * d * n)); assert round(i(4, 1), 2) == .67 and i(4, 2) == 1 and round(i(100, 1), 2) == .98 and round(i(100, 10), 1) == 8.3; says('intensity is 0.67', 'the intensity is 0.98', '= 8.3$$')
m = r['matmul']; assert round(m['64']['ms'] / m['1']['ms'], 1) == 1.2 and round(100 * m['1']['tflops'] / m['128']['tflops']) == 1; says('0.196 ms for 1 token and 0.233 ms for 64 tokens', 'can reach 24.7')
assert round(i(5120, 64), 1) == round(m['64']['intensity'], 1) == 62.4
b = r['batching']; q = b['request']; assert round(100 * q['pad'] / (q['pad'] + q['useful']), 1) == 61.3 and round(q['wait']) == 927 and round(b['iteration']['wait'], 1) == .2; says('61.3%', '927 steps', '0.2 steps')
assert (q['pad'] + q['useful'] - 0) % 1 == 0 and 5 + 20 + 30 + 45 == 100 and round(100 * 80 / 180) == 44; says('80 slot-steps, about 44%')
assert kv(5120, 40) == 819200 and round(819200 * 2048 / 1e9, 2) == 1.68 and round((80 - 26) * 1e9 / (819200 * 2048), 1) == 32.2; says('819,200 bytes per token', '1.68 GB', 'only 32 full requests')
assert kv(9216, 64) // 1024 == 2304 and 21 * 1024 * 1024 == 22020096 and 22020096 // 2304 == 9557 and round(9557 / 2048, 1) == 4.7; says('= 22,020,096 KB', '9,557 tokens', '4.7 requests')
assert round(100 * r['sampling']['dup_share']) == 22; says('22% of the cache'); l = r['lengths']['samples']; assert min(l) == 2 and l.count(200) == 3; says('one answer had 2 tokens, and three were cut off at 200')
assert 2048 - 11 == 2037 and 2048 + 512 == 2560 and 9 + 4 + 2 + 1 == 16 and 2560 - 16 == 2544 and round(100 * 16 / 2560, 2) in (.62, .63); says('0.62%', '2,544', '2,048 − 11 = 2,037')
assert 1024 - 100 == 924 and round(100 * 80 / 1024, 1) == 7.8; says('924 slots', '7.8%'); assert round(r['copy']['ms_12gb']) == 90; says('12 GB would take 90 ms')
w, o = attend([1, 0], [[1, 0], [0, 1], [1, 1]]); says(*(f'{x:.3f}' for x in w + o))
p.known('0.0006', '0.00009', .02, .05, .0747, .198, .401, .599, .802, .707, .67, .98, 24.7, 180, 224, 290, 474, 520, 924, 927, 999, 9557, 10000, 12000, 20000, 20400, 50000, 200000, 819200, 22020096); p.done()
