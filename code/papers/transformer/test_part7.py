"""Part 7: the model from scratch, the released weights, the date model. Usage: python test_part7.py"""
import math
from testlib import Page, rate
p = Page('7'); C = lambda x: f'{x:,}'.replace(',', '{,}')
p.says(rf'1/\sqrt{{512}} = {512 ** -.5:.4f}$$', 'a standard deviation of 0.96', 'numbers 64 to 127 go to head 1', 'of shape (1536, 512)', 'rows 100, 110 and 111', 'the rows are 100, 100 and 101')
att, ffn, norm = 4 * (512 * 512 + 512), 2 * 512 * 2048 + 2048 + 512, 1024
p.says(f'= {C(att)}$$', f'= {C(ffn)}$$', f'$${C(2 * att)} + {C(ffn)} + {C(3 * norm)} = {C(2 * att + ffn + 3 * norm)}$$', '= 2{,}048$$', f'The sum is {att + ffn + 2 * norm:,}')
assert 259 - 254 == 5 and 2 * 512 * 512 == 524288; p.says('254 of the 259', 'differ by 524,288', '55 real positions', '58,101 tokens')
p.says(rf'= {128 ** -.5:.4f} \times 0.05 = {rate(400, 128, 400):.5f}$$', r'401^{-0.5}'); p.near(rate(401, 128, 400), .004414, 1e-6); p.says(f'still above {math.floor(1e4 * rate(3001, 128, 400)) / 1e4:.4f} at the end')
t, o = .9 + .1 / 41, .1 / 41; p.says(f'= {t:.4f}$$', f'= {o:.5f}$$', f'= {-t * math.log(t):.4f} + {-40 * o * math.log(o):.4f} = {-t * math.log(t) - 40 * o * math.log(o):.3f}', rf'\ln 41 = {math.log(41):.3f}$$')
a, b = -.95 * math.log(.95), -.05 * math.log(.05); p.says(f'= {a:.4f} + {b:.4f} = {a + b:.3f}$$')
import datetime; days = (datetime.date(2100, 1, 1) - datetime.date(1900, 1, 1)).days; p.says(f'There are {days:,} dates', 'keep 2,000 aside'); assert days - 2000 == 71049
p.says('99.4%', '91.8%', '930,944', '249 seconds', '0.684', '0.954 at step 1,250', '0.978 at step 2,750')
p.says('65 million parameters and the big model 213 million', '2 encoder and 2 decoder layers, dropout 0.1', '4 heads, $$d_{ff} = 512$$')
import json
S = [math.exp(x / 2 ** .5) for x in (2, 0, 1)]; p.says(f'gives {S[0]:.3f}, 1 and {S[2]:.3f}, with the sum {sum(S):.3f}', f'22.63 = {.9599 / 512 ** .5:.4f}$$', f'{.958 * 500:.0f} of the 500 whole dates')
W = json.load(open(__file__.replace('test_part7.py', 'results/part7_toy.json')))['example']['weights'][1]
assert round(W[3][5][6], 3) == 1 and all(max(range(11), key=lambda j: W[h][4][j]) in (4, 7) for h in range(4)) and all(max(range(11), key=lambda j: W[h][5][j]) in (4, 7) for h in range(3))
p.done(479, '95.8', '99.5', '0.0424', f'{S[0]:.3f}', f'{S[2]:.3f}', f'{sum(S):.3f}', '0.0442', '0.96', 61000, '0.000000358', 127, 1536, '0.00000025', 110, 111, 101, 2 * att, 3 * norm, '0.000002', 401, '4.38', '0.0016', '0.199', '0.95', f'{a:.4f}', f'{b:.4f}')
