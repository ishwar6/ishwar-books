"""Checks the pages of Part 2. Usage: python test_part2.py"""
from math import log
from testlib import Page
p = Page('part2'); says = p.says
ce = lambda q, x: -q * log(x) - (1 - q) * log(1 - x)
assert round(ce(.5, .99), 3) == 2.308 and round(ce(.5, .5), 3) == .693 and min((ce(.8, i / 1000), i) for i in range(1, 1000))[1] == 800; says('2.308', '0.693')
assert 48170 + 997 == 49167 and round(48170 / 49167, 2) == .98 and 30 / 40 == .75 == 36 / 48; says(r'|E| = 49{,}167', r'30 / 40 = 0.75', r'36 / 48 = 0.75')
assert round(.1 * 291, 1) == 29.1 and round(.1 * 343, 1) == 34.3; says(r'\sigma = 29.1', '34.3', r'0.1 \times 300 = 30')
assert 1 + 8 + 2 == 11; says('11 rounds')
from math import erfc, sqrt as _s
assert round(100 * erfc(20 / 30 / _s(2))) == 50; says('about half, 50%')
says('Its maximum is 0.30', '(2.6 GB)', 'A box is 300 pixels wide')
p.done(49167, 1100, 2026)
