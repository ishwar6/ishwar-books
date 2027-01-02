"""Checks each number of the background page from scratch. Usage: python test_partb.py"""
from checks import page, res, tex
s, says = page('b')
R = lambda n, P=5000, g=1000: sum(P + i * g for i in range(n))                     # add up what each call reads
closed = lambda n, k=1, P=5000, g=1000: n * P + g * n * (n / k - 1) / 2
for n in (1, 10, 50, 200): assert R(n) == closed(n)
for k in (1, 2, 5, 10, 20): assert k * R(200 // k) == closed(200, k)
assert R(10) == 95000; says('95,000 tokens', '= 50{,}000$$', '= 45{,}000$$', '15,000 tokens long')
assert 5000 + 10 * 1000 == 15000 and 10 * 5000 == 50000 and 1000 * 10 * 9 // 2 == 45000
d = res('sa_partb_reread'); assert [x[2] for x in d['one']] == [R(x[0]) for x in d['one']] and [x[3] for x in d['cut']] == [x[0] * R(x[1]) for x in d['cut']]
assert R(200) == 20_900_000 and 5 * R(40) == 4_900_000 and f'{R(200) / (5 * R(40)):.1f}' == '4.3'
says('read 20.9 million tokens. In five sessions of 40 steps they read 4.9 million', '200 steps in one session read 20.9 million tokens, and 4.9 million in five', '= 4{,}900{,}000$$', '1{,}000 \\times 100 \\times 39', 'reads 4.3 times as much', 'So 4.3 times the tokens need not mean 4.3 times')
assert 1000 * 100 * 39 + 200 * 5000 == 4_900_000
assert R(4, 2000, 500) == 11000 and R(8, 2000, 500) == 30000 and f'{30000 / 11000:.1f}' == '2.7'; says('= 11{,}000$$', '= 30{,}000$$', '2.7 times the reading')
says('n P + g \\, \\frac{n (n-1)}{2}', 'n P + g \\, \\frac{n}{2} \\left( \\frac{n}{k} - 1 \\right)')
print('background: all checks passed')
