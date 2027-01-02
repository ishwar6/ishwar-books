"""The one-page summary: every worked number again, and the table rows against the paper. Usage: python test_summary.py"""
import math, os
from testlib import DIR, Page, paper, rate, row, soft
class Summary(Page):
    def __init__(self):
        open_as = os.path.join(DIR, 'summary.md'); import re
        self.part = 'summary'; self.s = open(open_as).read(); self.bad = []; self.n = 0
        self.text = re.sub(r'\A---.*?\n---|\]\([^)\s]*\)', '', self.s, flags=re.S)
p = Summary(); T = math.tanh; C = lambda x: f'{x:,}'.replace(',', '{,}'); says = p.says
h = [T(1)]
while len(h) < 6: h.append(T(.5 * h[-1]))
says(rf'\tanh(1) = {h[0]:.4f}', rf'\tanh(0.5 \times {h[0]:.4f}) = {h[1]:.4f}', f'holds only $${h[5]:.4f}$$', f'that leaves $${T(.5 * h[5]):.4f}$$', 'six places earlier', 'there are six steps', 'has 12 tokens', '12 tokens take 12 steps')
w = soft(2 / 2 ** .5, 0, 1 / 2 ** .5); V = [(10, 0), (0, 10), (5, 5)]; out = [sum(a * v[i] for a, v in zip(w, V)) for i in (0, 1)]
says('The dot products are 2, 0 and 1', 'That gives 1.414, 0 and 0.707', f'to get {w[0]:.3f}, {w[1]:.3f} and {w[2]:.3f}', f'{math.exp(2 ** .5):.3f}, 1 and {math.exp(.5 ** .5):.3f}', f'The sum is {math.exp(2 ** .5) + 1 + math.exp(.5 ** .5):.3f}', f'e = {math.e:.3f}', f'10000^{{128/512}} = {10000 ** (128 / 512):.0f}$$', f'5/10 = {5 / 10000 ** (2 * 64 / 512):.1f}$$', f'(a full turn is {2 * math.pi:.2f})', rf'{w[0]:.3f} \times (10, 0) + {w[1]:.3f} \times (0, 10) + {w[2]:.3f} \times (5, 5) = ({out[0]:.2f}, {out[1]:.2f})', f'{w[1]:.3f}, {w[0]:.3f} and {w[2]:.3f}', '$$(10, 0)$$, $$(0, 10)$$ and $$(5, 5)$$', '$$(2, 0)$$, $$(0, 2)$$ and $$(1, 1)$$')
says('State 12 needs state 11, which needs state 10', 'groups of 1, 2, 3 and 4 words')
says('With 64 numbers, that is 8', '$$512 / 8 = 64$$', 'has 8 heads', rf'$$\sin 1 = {math.sin(1):.4f}$$', rf'$$\cos 1 = {math.cos(1):.4f}$$', '256 pairs', '256 hands', f'once in {2 * math.pi:.1f} places'); p.near(2 * math.pi * 10000 ** (510 / 512), 60600, 50); says('about 60,600')
says('512 numbers to 2,048', 'the sum is $$(2.5, -1)$$', 'change is $$(0.5, -1)$$', 'the same simple layer six times')
n, d = 12, 512; says(rf'$$12^2 \times 512 = {C(n * n * d)}$$', rf'$$12 \times 512^2 = {C(n * d * d)}$$', f'or {round(d / n)} times as many', 'longer than 512 tokens', '$$2048 / 512 = 4$$', 'needs 4 times as much')
says('about 4.5 million pairs', 'about 25,000 tokens on each side', f'100,000 steps in 12 hours, about {12 * 3600 / 1e5:.2f} seconds each', r'4000^{-1.5}', 'Before step 4,000', f'{512 ** -.5:.4f} \\times {4000 ** -.5:.4f} = {rate(4000):.4f}', 'with a chance of 10%', 'takes 10% of the target', 'again keeps the best 4', 'took 3.5 days on 8 graphics cards')
for cells, line in {'24.6 39.92 2.3 · 1019': r'| 24.6 | 39.92 | $$2.3 \cdot 10^{19}$$ |', '25.16 40.46 9.6 · 1018': r'| 25.16 | 40.46 | $$9.6 \cdot 10^{18}$$ |', '26.36 41.29 7.7 · 1019': r'| 26.36 | 41.29 | $$7.7 \cdot 10^{19}$$ |', '27.3 38.1 3.3 · 1018': r'| 27.3 | 38.1 | $$3.3 \cdot 10^{18}$$ |', '28.4 41.8 2.3 · 1019': r'| **28.4** | 41.0 or 41.8 | $$2.3 \cdot 10^{19}$$ |'}.items():
    says(line); p.ok(row(cells), f'not in Table 2: {cells}')
p.ok('BLEU score of 41.0' in paper().replace('\n', ' '), 'the text says 41.0'); says('the text says 41.0, and Table 2 says 41.8', 'With 41.0, the older group of models (41.29)')
assert 2 < 2.3e19 / 9.6e18 < 3 and abs(7.7 / 2.3 - 3.3) < .06; says('more than twice as much', 'whose cost was 3.3 times higher')
says('With 1 wide head it got 24.9, and with 32 narrow heads 25.4', 'With 2 layers in place of 6 it got 23.7, and without dropout 24.6', 'got 25.7, almost the same', 'about 40,000 training sentences', 'reached 91.3 of 100', 'about 17 million more, it reached 92.7', 'about 300 lines')
says('28.4 BLEU from English to German, over 2 points more', 'group of models', 'the same five test translations', 'the mean is 0.75 and the standard deviation is 1.75', f'{2 * n * n * d + 4 * n * d * d:,} multiplications against {2 * n * d * d:,}', 'used 30%', 'has 25.8, not 27.3')
p.sums(); assert (2.5 - .75) / 1.75 == 1 == -(-1 - .75) / 1.75
p.numbers(12730368, 6291456, '0.75', '1.75', '6.28', 128, 65, 255, '0.0112', '7.141', '2.028', '2.718', '4.113', '60600', 3145728, 73728, 43, '0.0158', '0.0442', '0.0007', f'{h[1]:.4f}', 2048, 2017)
for b in p.bad: print('FAIL summary:', b)
print(f'summary: {p.n} checks, {len(p.bad)} failed'); raise SystemExit(bool(p.bad))
