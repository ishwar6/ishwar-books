"""Checks each number of Part 1 from scratch. Usage: python test_part1.py"""
from checks import page, res
s, says = page(1)
knee = lambda w, h: (w + h) / h
assert knee(8, 2) == 5 and knee(8, 4) == 3 and 60 / 2 == 30; says('(8 + 2) / 2 = 5$$', '(8 + 4) / 4 = 3$$', '60 / 2 = 30$$')
for w, h in ((8, 2), (8, 4)):                                                       # the two limits meet at the knee
    n = knee(w, h); assert abs(n / (w + h) - 1 / h) < 1e-12
rows = {int(k): v for k, v in res('sa_part1_attention')['rows'].items()}
for h, R in rows.items():
    for n, x, busy, wait, top in R: assert abs(top - 60 * min(n / (8 + h), 1 / h)) < 1e-9 and x <= top * 1.01, (h, n)      # a run of 200 hours may pass the long-run limit by luck, a little
import sa_part1_attention as sim
assert all(rows[h] == [list(r) for r in sim.table(float(h))] for h in (2, 4))          # all 24 rows, played again
a = {r[0]: r for r in rows[2]}
assert [f'{a[5][3]:.1f}', f'{a[12][3]:.0f}', f'{a[5][1]:.1f}', f'{a[12][1]:.1f}'] == ['2.5', '14', '24.0', '30.0']
says('needs you waits 2.5 minutes on average', 'the average is 14 minutes', 'only from 24.0 to 30.0 an hour')
assert knee(27, 3) == 10 and knee(27, 1.5) == 19; says('(27 + 3) / 3 = 10$$', '(27 + 1.5) / 1.5 = 19$$')
says('X(N) \\le \\min \\left( \\frac{N}{w + h}, \\; \\frac{1}{h} \\right)', 'N^{*} = \\frac{w + h}{h}')
says('only 3 to 5 active sessions at once', 'can follow 3 to 5 active sessions', 'We chose 8, 2 and 4 minutes')
print('part 1: all checks passed')
