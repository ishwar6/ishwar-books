"""Checks each equation and number of Part 10. Usage: python test_part10.py"""
from testlib import Page, load
from v41_part10_load import SEND, T, share, tokens
p = Page('10'); says = p.says; v, t, tb, vb = T.values(); d = load('v41_part10_load')
assert (v, t, tb, vb, SEND) == (30, 20, 22, 33, 12) and v + t + 2 * SEND + tb + vb == 129 == d['row'] and v + max(t, SEND) + max(tb, SEND) + vb == 105 == d['overlap']; says('+ 33 = 129', '+ 33 = 105')
assert v + max(t, 25) + max(tb, 25) + vb == 113 == 105 + 8; says('+ 33 = 113', '8 units')
rho = d['rho']; assert round(rho) == 338 and d['n'] == 328 and abs(rho - d['mb'] * 1e6 / d['tokens']) < 1e-6; says('| 338 |', '328 pictures')
bt = 3e6 / load('v41_part8_table')['tokens']; assert f'{bt:.1f}' == '4.5' and 73 < rho / bt < 77; says('about 4.5 bytes', 'about 75 times heavier')
c, io, gpu = 6 * 16e9, 1e9, 1e15; assert f'{rho / io * 1e6:.2f}' == '0.34' and round(c / gpu * 1e6) == 96 and round(c / 1000 / gpu * 1e6, 3) == .096; says('0.34 microseconds to load and 96', '0.096 microseconds')
for n in (1, 1000, 10 ** 6):
    for r, q in ((rho, c), (rho, c / 1000)): assert (n * r / io < n * q / gpu) == (r < io / gpu * q)
assert f"{max(d['order']):.2f}" == '1.20' and f"{max(d['plan']):.3f}" == '1.005'; says('1.20 times the average', '1.005 times the average')
e, g = share([9, 1, 1, 1, 1, 1, 1, 1], 2); assert max(e) == 12 and max(g) == 9; assert tokens(840, 420) == 200 and tokens(1344, 1344) == 1024
assert round(96 / 1000, 3) == .096; says('1,000 times less work')
p.done()
