"""Checks the page "The whole paper on one page". Usage: python test_summary.py"""
import numpy as np
from testlib import Page
p = Page('summary'); says = p.says
assert np.array([[0, 1, 1, 0], [1, 1, 1, 0], [0] * 4]).sum() == 5; says(r'0 & 1 & 1 & 0 \\ 1 & 1 & 1 & 0 \\ 0 & 0 & 0 & 0', 'The object has 5 pixels')
assert 427 + 470 - 424 == 473 and round(424 / 473, 3) == .896; says('share 424 pixels', '427 + 470 - 424 = 473', '424 / 473 = 0.896', '427 pixels', 'ear with 470', 'cat with 49,520')
assert round(100 * 637.026 / 641.091, 1) == 99.4; says('637.0 of 641.1 million weights, which is 99.4%')
assert int(3069 + 17.5 + .5) == 3087 and round(3069 / 100 + 17.5) == 48; says('3,069 ms on the graphics chip and the second 17.5 ms on', 'about 3,087 ms', r'3{,}069 / 100 + 17.5 \approx 48')
assert np.dot((2, -1), (3, 1)) == 5 and np.dot((2, -1), (1, 4)) == -2 and np.dot((1, 3), (4, -2)) == -2; says(r'2 \times 3 - 1 \times 1 = 5', '2 - 4 = -2', r'1 \times 4 + 3 \times (-2) = -2', 'w = (2, -1)', 'f = (3, 1)', 'f = (1, 4)', '<i>w</i> = (1, 3)', '<i>f</i> = (4, −2)')
assert min(.9, .2, 1.5) == .2; says('0.9, 0.2 and 1.5', '20 \\, L_', '11 rounds', 'clicks there, 8 times', 'Two more rounds')
assert round(95 / 98, 2) == .97 and round(30 / 70, 2) == .43 and 40 / 80 == .5; says('If 95 pixels are above +1 and 98 are above −1', '95 / 98 = 0.97', 'If it is 30 and 70, the stability is 0.43', '40 / 80 = 0.5')
assert 32 * 32 == 1024 and 1024 * 3 == 3072 and 1129 // 2.7 == 418; says('32 × 32 = 1,024', '1,024 clicks gave 3,072 masks', '23 were left', 'about 400 times more', '2.7 million')
says('from 34 to 14 seconds', '4.3 million', '5.9 million', '1.1 billion masks on 11 million', 'about 50,000 masks, and 94% of them kept an IoU above 90%')
says('ahead on 16 of 23', 'ahead on 23 of 23', '0.768 | HED 0.788, EDTER 0.840', '59.3 | ViTDet-H 63.0', '46.5 | ViTDet-H 51.0', '46.6 against 44.7', '8.1 out of 10', 'ViTDet 7.9', '0.601', '0.789', 'about 50 milliseconds')
assert 2000 + 20 == 2020 and 2000 / 50 + 20 == 60; says('needs 2,000 ms and the decoder 20 ms', r'2{,}000 + 20 = 2{,}020', r'2{,}000 / 50 + 20 = 60', 'the 23 datasets', '23 datasets, new to SAM', '0.951, and the real IoU was 0.012', 'above 0.88', 'we got 29', '81.0 on people', '76.3 on people', '44.7 points', '21.4 points', '(BBBC038v1)', '64 × 64 grid', '256 × 256 grid', '32 numbers', 'test with 40 objects', '7 datasets', 'spokes of 1 or 2 pixels')
says('3 rows and 4 columns', '1 on the object, 0 elsewhere')
p.done(641.1, 3087, .43, 50000, 2027, 1)
