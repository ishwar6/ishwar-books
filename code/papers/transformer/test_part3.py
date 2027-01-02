"""Part 3: Equation 1, the root, the heads, the mask. Usage: python test_part3.py"""
import math
from testlib import Page, soft
p = Page('3'); r2 = math.sqrt(2); f = lambda x, d=3: f'{x:.{d}f}'
p.says('the weights are ' + '{}, {} and {}'.format(*map(f, soft(2, 1, 0))))
q = soft(r2, 0, 1 / r2); den = math.exp(r2) + 1 + math.exp(1 / r2)
p.says(rf'\frac{{{f(math.exp(r2))}}}{{{f(den)}}} = {f(q[0])}', rf'\frac{{1}}{{{f(den)}}} = {f(q[1])}', rf'= {f(q[2])}')
w = soft(0, 4 / r2, 2 / r2); p.says('{}, {} and {}'.format(*map(f, w)), 'The scores are 0, 4 and 2', f'the sum {1 + math.exp(4 / r2) + math.exp(r2):.2f}', f'({10 * w[0] + 5 * w[2]:.2f}, {10 * w[1] + 5 * w[2]:.2f})')
p.says(rf'$$0.5 \times 0.5 = {.5 * .5:.2f}$$', r'0.881 \times 0.119 = 0.105'); p.near(soft(2, 0)[0], .881, 5e-4); p.near(1 / (1 + math.exp(-16)), .9999999, 5e-8)
p.says(f'= {3 * 8 * 512 * 64:,}$$'.replace(',', '{,}'), f'= {4 * 768 ** 2 + 4 * 768:,}$$'.replace(',', '{,}'), '$$768 / 12 = 64$$')
c = soft(2, 1); p.says(rf'= {math.exp(2):.3f} / {math.exp(2) + math.e:.3f} = {c[0]:.3f}$$', f'$${c[1]:.3f}$$')
g = soft(1, 3); p.says(f'the sum {math.e + math.exp(3):.3f}', f'The weights are {g[0]:.3f}, {g[1]:.3f}, 0 and 0')
m = soft(-.06, .97); p.near(m[0], .264, 2e-3); p.says('gives 0.264 and 0.736')
p.says('$$(10, 0)$$, $$(0, 10)$$ and $$(5, 5)$$', r'0.576 \times (10, 0) + 0.140 \times (0, 10) + 0.284 \times (5, 5)')
assert 1048576 == 4 * 512 ** 2 and (1 * 16 + 4 * 4 + 4 * 4 + 1 * 16) / 16 == 4
p.done(1048576, *map(f, soft(2, 1, 0)), '4.113', f(den), '2.028', '2.828', '1.39', '8.61', '16.92', '4.11', '22.03', *map(f, w), '0.0001', '0.9999999', '0.0000001', 786432, 768, 2362368, '7.389', '10.107', f(c[0]), f(c[1]), '0.97', '2.718', '20.086', '22.804')
