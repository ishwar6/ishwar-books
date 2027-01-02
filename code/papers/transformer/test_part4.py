"""Part 4: the work, the waiting and the path of a layer (§4 and Table 1). Usage: python test_part4.py"""
import math
from testlib import Page
p = Page('4'); n = 27; d = 512
p.says(rf'$$48 / 36 = 4 / 3$$', '$$3^4 = 81$$', '$$3^5 = 243$$', r'$$\lceil 199/2 \rceil = 100$$'); assert 4 * 4 * 3 == 48 and 4 * 9 == 36
p.says(f'{n * n * d:,}', f'{n * d * d:,}'); assert n * d * d == 7077888 and n * n * d == 373248
p.near(d / n, 19, .1)
p.near(.9 ** 0, 1, 0); p.says('1.55 \\times 10^{-9}', 'gets 0.297', 'gets 0.199')
p.says('Self-attention needs 1 layer, the recurrent layer 26 steps, the contiguous convolution 13 la', 'each with 3 multiplications: 48 in all', '36 in all', '1, 3 and 9 positions', 'd = 64, n = 50')
import json, math as M
G = json.load(open(__file__.replace('test_part4.py', 'results/part4.json')))['grad']['attn'][:-1]
p.says(f'between {min(G):.3f} and {max(G):.3f} at every distance'); assert 2 * 8192 / 512 == 32 and 2 * 256 == 512 and 2 * 512 * 2048 == 8 * 512 ** 2 and 2 * 12 + 1 == 25
core, proj = 2 * n * n * d, 4 * n * d * d
p.says(f'{core + proj:,}'.replace(',', '{,}'), f'{2 * n * d * d:,}'.replace(',', '{,}'), 'about twice the work', f'attention needs {n * d * d / core:.1f} times less work at 27', 'meet at 256 tokens', 'at 8,192 attention needs 32 times more', f'it is about {512 / 2 / 39:.1f} times', f'| {17 * n * d:,} | 1 | {M.ceil(26 / 8)} layers', 'would take 26 layers in place of 13', '12 layers reach only 25 positions', '50 slots hold 44 real pairs', r'4 \times 3 \times 4 = 48$$, so the whole core needs 96')
p.says('At 256 tokens, the band does 15 times less work')
p.done('48', '0.297', '0.199', 199, 243, 81, core + proj, 2 * n * d * d, f'{min(G):.3f}', f'{max(G):.3f}', 17 * n * d, '9.5', '6.6', 176, 96)
