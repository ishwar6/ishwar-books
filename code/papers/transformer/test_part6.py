"""Part 6: BLEU, Table 2, beam search, Table 3, Table 4. Usage: python test_part6.py"""
import math
from testlib import Page, load, row
p = Page('6'); C = lambda x: f'{x:,}'.replace(',', '{,}')
pr = [5 / 6, 3 / 5, 2 / 4, 1 / 3]; g = math.prod(pr) ** .25
p.says(*(f'= {x:.3f} |' for x in pr), rf'= {math.prod(pr):.4f}^{{1/4}} = {g:.3f}$$', f'The score is {100 * g:.1f}', rf'e^{{1 - 6/4}} = {math.exp(-.5):.3f}$$', rf'e^{{1 - 4/3}} = {math.exp(-1 / 3):.3f}$$', 'from 100 to 53.7')
cost = lambda h: h * 3600 * 8 * 9.5e12; p.near(cost(12), 3.3e18, .05e18); p.near(cost(84), 2.3e19, .05e19); p.says(r'3.3 \cdot 10^{18}', r'2.3 \cdot 10^{19}', '84 hours against 12')
lp = lambda n: ((5 + n) / 6) ** .6
p.says(rf'(8/6)^{{0.6}} = {lp(3):.3f}$$', f'$${-1.5 / lp(3):.3f}$$', rf'(12/6)^{{0.6}} = {lp(7):.3f}$$', f'$${-1.9 / lp(7):.3f}$$')
p.says(rf'\ln 4.92 = {math.log(4.92):.2f}$$', rf'\ln 4.33 = {math.log(4.33):.2f}$$', C(4 * 512 ** 2), C(4 * 512 * 512 + 2 * 512 * 2048), C(4 * 256 ** 2), '786,432', f'= {C(21101 * 512)}$$, or 10.8 million'); assert 58101 - 37000 == 21101
T = {'| (A) | 1 head | 5.29 | 24.9 |': '1 512 512 5.29 24.9', '| (A) | 4 heads | 5.00 | 25.5 |': '4 128 128 5.00 25.5', '| (A) | 16 heads | 4.91 | 25.8 |': '16 32 32 4.91 25.8', '| (A) | 32 heads | 5.01 | 25.4 |': '32 16 16 5.01 25.4',
     '| (B) | keys of 16 numbers | 5.16 | 25.1 |': '16 5.16 25.1', '| (B) | keys of 32 numbers | 5.01 | 25.4 |': '32 5.01 25.4', '| (C) | 2 layers | 6.11 | 23.7 |': '2 6.11 23.7', '| (C) | 4 layers | 5.19 | 25.3 |': '4 5.19 25.3', '| (C) | 8 layers | 4.88 | 25.5 |': '8 4.88 25.5',
     '| (D) | no dropout | 5.77 | 24.6 |': '0.0 5.77 24.6', '| (D) | dropout 0.2 | 4.95 | 25.5 |': '0.2 4.95 25.5', '| (D) | no label smoothing | 4.67 | 25.3 |': '0.0 4.67 25.3', '| (D) | label smoothing 0.2 | 5.47 | 25.7 |': '0.2 5.47 25.7', '| (E) | learned positions | 4.92 | 25.7 |': 'instead of sinusoids 4.92 25.7', '| big | wider, 300,000 steps | 4.33 | 26.4 |': '300K 4.33 26.4'}
for mine, theirs in T.items(): p.says(mine); p.ok(row(theirs), f'not in Table 3: {theirs}')
f1 = lambda a, b: 2 * a * b / (a + b); p.says(f'= {f1(.875, .7):.3f}$$', f'= {f1(.75, .6):.3f}$$', r'$$P = 7/8 = 0.875$$', '91.3', '92.7', '93.3', '93.0', '300 tokens longer', 'The beam has 21 sentences')
p.says('28.4', '27.3', '26.36', '41.0 and 41.8', 'the steps between the older rows are 0.06 to 0.87 points')
p.says('drop back to 25.4', 'gives 26.0; a wider feed-forward network gives 26.2', 'the Transformer gets 91.3', 'Dyer et al. with 91.7', 'gets 88.3', r'Its cost is $$3.3 \cdot 10^{18}$$', 'in columns 24 and 25')
p.says(f'The score is {100 * (11 / 14 * 7 / 12 * 4 / 10 * 2 / 8) ** .25:.2f}', r'0.6 \times 0.5 = 0.30', r'0.4 \times 0.9 = 0.36')
tot = 6 * 3152384 + 6 * 4204032; p.says(f'Six of each make {tot:,}', f'Together that is {tot + 37000 * 512:,}')
law = max(h[1] for h in load('part6')['fig4']['attn']); p.says(f'the largest is {law:.3f}, in head 4')
p.says('can be A with probability 0.6 or B with 0.4', r'd_{\text{model}}/h = 64$$; a key size of 16 or 32')
p.done(44138496, f'{law:.3f}', '0.833', '0.600', '0.500', f'{math.prod(pr):.4f}', '53.7', '0.607', '0.87', '0.717', '0.54', '0.48', '0.80', '-0.38', '0.38', f'{lp(3):.3f}', f'{lp(7):.3f}', f'{1.5 / lp(3):.3f}', f'{1.9 / lp(7):.3f}', '1.47', 4 * 512 ** 2, 2 * 512 * 2048, 3145728, '10.8', 21101, 21101 * 512, 262144, 786432, '1.575', '1.225', '0.778', '0.875', '0.700', '0.667', '66.7', '1.35', 2018, 2020)
