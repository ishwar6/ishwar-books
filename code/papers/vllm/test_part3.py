"""Checks each equation and number of the four pages of Part 3. Usage: python test_part3.py"""
import math
from testlib import Page, attend, ceil
p = Page('3'); says = p.says; r = p.r; p.outputs()
assert ceil(5, 4) + ceil(1, 4) + ceil(7, 4) + ceil(4, 4) == 6 and 24 - 17 == 7; says('which is 6 blocks: all of them', '7 slots are empty')
w, o = attend([1, 0], [[1, 0], [0, 1], [1, 1]]); assert [round(x, 3) for x in o] == [.802, .599]; says('weights 0.401, 0.198 and 0.401, and the output $$(0.802, 0.599)$$')
e = math.exp(.5 ** .5); assert round(e, 3) == 2.028 and round(e + 1, 3) == 3.028; says('$$e^{0.707} = 2.028$$', '$$e^{0.707} + e^{0} = 3.028$$'); assert round(2 * e + 1, 3) == 5.056
assert 8 * .5 + 4 * .25 == 5 and 12 * .25 == 3; says('The output is 8.')
c = r['check']; assert round(c['attn_max'] * 1e7, 1) == 7.7; says(r'$$7.7 \times 10^{-7}$$', '48 tokens', '0.948', '0.731')
assert 10000 - 2 * 4096 + 7 * 4096 == 30480 and 3 * 4 + 1 == 13 and 9 == 2 * 4 + 1; says('address 10,000 into 30,480 and token 9 into slot 13')
assert [7, 1, 3][3 // 4] * 4 + 3 % 4 == 31; says('the slot is 7 × 4 + 3 = 31')
q = r['waste']; assert round(q['16']['use'], 1) == 91.1 and q['16']['max'] == 15 and round(r['contig']['use'], 1) == 3.7; says('91.1%', '3.7%')
assert r['contig']['held'] == 2000 * 2048 and r['lens']['total'] == 152590
assert [ceil(n, 16) * 16 - n for n in (50, 64, 65)] == [14, 0, 15]; says('64 − 50 = 14', '80 − 65 = 15')
p.known(.25, .693, 90.7, 144, 768, 2037, 2.028, 3.028); p.done()
