"""Checks each equation and number of the two Background pages. Usage: python test_partb.py"""
from testlib import Page, attend, kv
p = Page('b'); says = p.says; r = p.r; p.outputs()
assert round(.01 * .5 * .9, 4) == .0045; says('= 0.0045')
w, o = attend([1, 0], [[1, 0], [0, 1], [1, 1]]); assert [round(x, 3) for x in w] == [.401, .198, .401] and [round(x, 3) for x in o] == [.802, .599]; says('[0.802, 0.599]')
w, o = attend([0, 1], [[1, 0], [0, 1], [1, 1]]); assert [round(x, 3) for x in w] == [.198, .401, .401] and [round(x, 3) for x in o] == [.599, .802]; says('The weights are 0.198, 0.401 and 0.401', '= [0.599, 0.802]')
assert round(r['unchanged_max_diff'], 7) == .0000074 and round(r['layer0_diff'], 8) == .00000006; says('at most 0.0000074', 'agree to 0.00000006')
assert kv(768, 12) == 36864 and kv(5120, 40) == 819200 == 800 * 1024 and round(819200 * 2048 / 1e9, 2) == 1.68; says('36 KB', '800 KB', '1.68')
f = r['frag']; assert round(100 * f['contiguous']['held'], 1) == 81.6 and round(100 * f['blocks']['held'], 1) == 91.9; says('91.9%', '81.6%')
assert divmod(13000, 4096) == (3, 712); says('remainder 712', '0 × 4,096 + 712 = 712'); assert divmod(10000, 4096)[0] == 2 and 7 * 4096 + 10000 % 4096 == 30480; says('30,480')
says('16 were free, but a request for 12 was refused')
p.known('0.0045', '0.0000074', '0.00000006', 1.414, 1.68, 2.03, 5.06, 299, 712, 13000, 36864, 819200); p.done()
