"""Checks the pages of Part 4. Usage: python test_part4.py"""
from math import exp, sqrt
from testlib import Page
p = Page('part4'); says = p.says; sg = lambda x: 1 / (1 + exp(-x))
assert round(3 / 7, 3) == .429 and round(7441 / 13022, 3) == .571 and round(1438 / 59737, 3) == .024; says('3 / 7 = 0.429', r'7{,}441 / 13{,}022 = 0.571', '0.024')
assert 13022 - 7441 == 5581 and 48458 - 47736 == 722 and 50880 - 50127 == 753; says('5,581', '722', '753')
assert round(sg(1), 3) == .731 and round(sg(-1), 3) == .269 and round(sg(1) - .5, 3) == .231; says('0.731', '0.269', r'\delta = 0.231')
assert 32 * 32 * 3 == 3072 and round(4.3 + 5.9, 1) == 10.2 and round(100 * (1129 - 10.2) / 1129, 1) == 99.1; says('3,072', '10.2 million', '99.1%')
assert round(1.1e9 * 14 / 3600 / 24 / 365) == 488 and 14 * 6.5 == 91; says('488')
assert sqrt(.25) == .5 and round(sqrt(.04), 3) == .2 and round(1 - 8 / 8.5, 3) == .059 and round(1 - 12 / 14, 3) == .143 and 9700 / 10000 == .97; says(r'\sqrt{0.25} = 0.5', r'\sqrt{0.04} = 0.2', '8 / 8.5 = 0.059', '0.143', r'9{,}700 / 10{,}000 = 0.97')
assert round(62.9 - 6.7, 1) == 56.2 > 55.8 and round(81 - 1.2, 1) > round(76.3 + 1.1, 1) and round(92.3 - 90.7, 1) == 1.6; says('76.3 ± 1.1', '81.0 ± 1.2', '1.6 points')
assert 3 * (32 ** 2 + 4 * 16 ** 2 + 16 * 8 ** 2) == 9216; says('9,216')
from math import exp, sqrt
assert round(1 / (1 + exp(-1)), 3) == .731 and round(1 / (1 + exp(1)), 3) == .269 and round(exp(-1), 3) == .368 and round(exp(1), 3) == 2.718 and round(sqrt(18), 1) == 4.2; says('1 / (1 + 0.368) = 0.731', '1 / (1 + 2.718) = 0.269', 'from 0.8 to 9.2')
assert round(1500 / 32) == 47 and round(1000 / 32) == 31 and round(503 / 8) == 63 and round(378 / 8) == 47; says('63 × 47', '47 × 31')
assert round(100 * 1129 / (1129 + 10.2), 1) == 99.1 and 30 - 3 - 4 == 23; says('which leaves 27', 'removes 4 more')
assert .75 + .8 - 1 <= .6; says('A-B 0.75, A-C 0.60 and B-C 0.80')
says('6.5× faster')
says('from 44 to 72 masks', 'rose to 72', 'Both numbers are above 0.7', 'IoU of about 85% to 91%', 'disjoint 95% confidence', 'about 95% of such intervals', 'from 1 to 3 point evaluation')
p.done(.368, 2.718, 9.2, 5581, 722, 753, 9700, .04, .059, .544, 2026)
