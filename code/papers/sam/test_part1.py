"""Checks the pages of Part 1. Usage: python test_part1.py"""
from testlib import Page
p = Page('part1'); says = p.says
assert 1024 / 640 == 1.6 and 480 * 1.6 == 768 and 1024 - 768 == 256 and 3 * 1024 ** 2 == 3145728 and 256 * 64 * 64 == 1048576
says(r'\frac{1024}{640} = 1.6', r'1024 - 768 = 256', r'3{,}145{,}728', r'256 \times 64 \times 64 = 1{,}048{,}576')
assert round(640 * 1024 / 480) == 1365 and round(1024 / 1000, 3) == 1.024 and round(800 * 1.024) == 819 and 1024 - 819 == 205; says('819 × 1024, and about 205')
assert 427 + 470 - 424 == 473 and round(424 / 473, 3) == .896 and round(49520 / 307200, 2) == .16; says(r'\frac{424}{473} = 0.896', r'427 + 470 - 424 = 473', r'49{,}520 / 307{,}200 = 0.16')
assert 100 + 80 - 60 == 120; says(r'100 + 80 - 60 = 120$$, so the IoU is $$60 / 120 = 0.5')
enc, rest = 637026048, 6476 + 4058340
assert enc + rest == 641090864 and round(100 * enc / (enc + rest), 1) == 99.4 and round(100 * 89670912 / 93735728, 1) == 95.7; says('95.7% (ViT-B) to 99.4% (ViT-H)', '637.0 million of 641.1 million')
assert round(3069 + 17.5, 1) == 3086.5 and round(306.9 + 17.5) == 324 and round(30.69 + 17.5) == 48 and round(3069 / 82.5) == 37; says(r'3069 + 17.5 \approx 3087', r'306.9 + 17.5 \approx 324', r'30.7 + 17.5 \approx 48', r'3069 / 82.5 \approx 37')
assert round(1129 / 2.7) == 418 and round(1129 / 11) == 103 and 3 * 32 * 32 == 3072; says(r'\approx 418', r'\approx 103')
assert round(756.2 + 17.6) == 774 and 175000 / 641 // 10 == 27; says('about 270 times fewer')
says('123,000 pictures', '28,000')
assert 3069 + 10 * 17.5 == 3244; says(r'3069 + 10 \times 17.5 = 3244$$ ms, or 324 ms', '9,216', '8.3 against 8.5 on VISOR', '7.1 against 9.3 on iShape', '(465 pixels)')
assert 480 * 640 == 307200 and round(640 * 1024 / 480) == 1365; says('480 rows of 640 dots, which is 307,200', r'640 \times 1024 / 480 \approx 1365', 'next nine needs only 17.5 ms', 'drew all 1.1 billion', 'with 1, 10 and 100 clicks. (You should get about 774')
says('about 50 times more pixels', 'corrected the masks of 500 pictures', 'for example 80 types of object', '1.8 billion noisy pairs')
p.done(3244, 1365, .33, 1.024, 641, 4.06, 89.7, 308.3, 3087, 306.9, 30.7, 82.5, 774, 641.1, 3600, 452, 1111, 120000, 180000, 123000, 28000, 2026, 2306.14289)
