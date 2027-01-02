"""Checks the two Background pages. Usage: python test_partb.py"""
from math import exp, log, sqrt
from testlib import Page
p = Page('partb'); says = p.says
assert round(-log(.1), 2) == 2.30 and round(-log(.8), 2) == .22; says('2.30', '0.22')
assert 7 * 7 * (2 * 5 + 20) == 1470 and 7 * 7 * (2 * 5 + 80) == 4410; says(r'7 \times 7 \times 30 = 1{,}470', r'49 \times 90 = 4{,}410')
assert 2948 + 20 * 6 == 3068; says(r'2{,}948 + 20 \times')
from math import log as ln, sqrt as rt
assert round((.22 + 2.3) / 2, 2) == 1.26 and round(.49 ** 2, 2) == .24 and round(1.31 ** 2, 2) == 1.72 and 7 < (rt(20) - rt(10)) ** 2 / (rt(110) - rt(100)) ** 2 < 7.3 and round(.6 * .05, 2) == .03 and round(-ln(.03), 2) == 3.51 == round(.51 + 3, 2); says('= 1.26$$', '= 0.24$$', '= 1.72$$', 'about 7 times more', '= 0.03$$', '= 3.51$$')
from math import log as _l; assert round(-_l(.3), 2) == 1.2; says(r'background pixel with $$\hat{y} = 0.7$$ costs 1.20')
says('7 × 7 × 30 = 1,470', 'YOLO learns 80 classes in place of 20', 'Two words with 0.6 and 0.05', 'a probability of 0.999')
p.done(1.26, .24, 1.72, .03, 3.51, 2.3, 1470, 4410, 1.31, .51, .47, 2948, 3068, 2.9, 641, 118000, 2026, 10)
