"""Background pages: RNN, LSTM, encoder and decoder, the first attention. Usage: python test_partb.py"""
import math
from testlib import Page, soft
p = Page('b'); T = math.tanh
h = [T(.5), T(.9)]; p.near(h[0], .462, 5e-4); p.near(h[1], .716, 5e-4); p.says('$$h_1 = [0.462, 0.716]$$', '$$[0.5, 0.9]$$', '$$W x_1 = [0.5, 0.8]$$')
fade = .5 ** 50; p.says(rf'$$0.5^{{50}} \approx {fade * 1e16:.1f} \times 10^{{-16}}$$')
p.near(1 / (1 + math.exp(-3)), .953, 5e-4); p.says('the sigmoid of 3 is 0.953', 'we add 3 to the bias')
q = .9 * .7 * .6; p.says(rf'= {q:.3f}$$', f'{-math.log(q):.2f}$$, which is the sum', '"le" a probability of 0.9, then "chat" 0.7, then "noir" 0.6')
p.says('the probabilities 0.5, 0.8 and 0.5', rf'$$-\log 0.2 = {-math.log(.2):.2f}$$', '$$0.69 + 0.22 + 0.69 = 1.60$$')
a = soft(-1, 2, 1); e = [f'{math.exp(x):.2f}' for x in (-1, 2, 1)]; t = sum(math.exp(x) for x in (-1, 2, 1))
p.says(rf'[{e[0]},\ {e[1]},\ {e[2]}]}}{{{t:.2f}}}', '[' + r',\ '.join(f'{x:.3f}' for x in a) + ']', f'{100 * a[1]:.0f}% of the weight')
b = soft(2, 0, 2); p.says(f'[{b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}]', f'the sum $${2 * math.exp(2) + 1:.2f}$$', '$$[0.937, 0.532]$$'); p.near(b[0] * 2, .937, 2e-3)
p.near(b[0] + b[1], .532, 1e-3)
assert 96 * 6 == 576 and round(576 / 30.4) == 19; p.says('about a year and seven months', '6 days on 96 GPUs')
p.says('19.2%', '97.4%')
p.says('so it takes 10 layers', '$$s = [2, 0]$$', 'falls only from 3.72 to 2.15', 'after 50 steps', '12 scores')
import math as M
h1 = [M.tanh(.5), M.tanh(.9)]; u = [.9 * h1[0], .1 * h1[0] + .4 * h1[1]]
p.says(f'U h_1 = [{u[0]:.3f}, {u[1]:.3f}]', r'0.5 \times 0.36 = 0.18$$', 'only about 40 bits', 'would get 0.294 and 0.964', 'gives "black" 84%', 'only 10,000 different lists')
S = [3 * M.tanh(2), 3 * (M.tanh(1) + M.tanh(3)), 3 * M.tanh(3)]; assert round(M.exp(S[1]) / sum(map(M.exp, S)), 2) == .84 and round(12 * M.log2(10)) == 40 and round(.035 + .259, 3) == .294
p.near(.5 ** 50, 1e-15, 2e-16); p.says(r'$$0.5^{50} \approx 10^{-15}$$', 'by a factor of 0.5, then after 50 steps', r'[-1, 2] \cdot [1, 1] = -1 + 2 = 1$$', 'At 16 digits, longer than any list')
p.done('0.416', '0.333', 1999, '0.294', '0.964', '0.36', '0.18', '0.8', '0.95', '0.953', f'{fade * 1e16:.1f}', f'{q:.3f}', f'{-math.log(q):.2f}', '1.61', *e, f'{t:.2f}', '71', '52', *(f'{x:.3f}' for x in b), '0.532', f'{2 * math.exp(2) + 1:.2f}', '96', '576')
