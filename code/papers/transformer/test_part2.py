"""Part 2: shapes, Add and Norm, feed-forward, the shared table, positions. Usage: python test_part2.py"""
import math, statistics as st
from testlib import Page
p = Page('2')
p.says(rf'$$0.1^6 = {.1 ** 6:.6f}$$', rf'$$1.1^6 = {1.1 ** 6:.2f}$$')
v = (2, 0, -1, 3); m, s = st.mean(v), st.pstdev(v); z = [(x - m) / s for x in v]
p.says(rf'\sigma = {s:.3f}', f'({z[0]:.3f}, {z[1]:.3f}, {z[2]:.3f}, {z[3]:.3f})', rf'\sigma^2 = 10/4 = {s * s:.1f}')
ffn, att = 2 * 512 * 2048 + 2048 + 512, 4 * (512 * 512 + 512); p.says(f'= {ffn:,}'.replace(',', '{,}'), f'= {att:,}'.replace(',', '{,}')); p.near(ffn / (ffn + att), 2 / 3, .01)
p.says(f'about {2 * 58101 * 512 / 1e6:.1f} million numbers', f'is {100 * 58101 * 512 / 74410496:.0f}% of it')
ang = 10000 ** (-2 / 512); p.says(f'= {ang:.4f}$$', rf'\sin {ang:.4f} = {math.sin(ang):.4f}$$', rf'\sin 1 = {math.sin(1):.4f}', rf'\cos 1 = {math.cos(1):.4f}')
slow = 2 * math.pi * 10000 ** (510 / 512); p.says(f'about {round(slow):,}', f'once in {2 * math.pi:.1f} positions'); p.near(math.cos(50 * 10000 ** (-510 / 512)), .99999, 6e-6)
dot = lambda k: sum(math.cos(k * 10000 ** (-2 * i / 512)) for i in range(256)); p.says(f'from {dot(43):.2f} to {dot(44):.2f}')
p.says('a typical length of 24.5 and the position 16', 'a sentence of 12 tokens becomes 12 vectors', '$$xW_1 = (3, 1, -2)$$. Add $$b_1 = (0, -3, 0)$$', 'the shape (1, 12, 1), not (1, 12)', 'With a wave of 6.3 positions')
p.near(22.63 * 1.08, 24.5, .1)
p.says('from 43 to 44 places apart', 'With ids of the shape (1, 12), it gives the shape (1, 12, 512)', 'a column of the shape (12, 1)')
import json; X = json.load(open('results/part2_checks.json')); p.says(f'it would get only {X["die"][0]:.3f}')
p.done('0.414', '0.000001', f'{s:.3f}', *(f'{abs(x):.3f}' for x in z), '0.0037', 512 * 513, '59.5', f'{ang:.4f}', '0.99999', f'{dot(43):.2f}', f'{dot(44):.2f}', '43', round(slow), '0.000003', '0.00006')
