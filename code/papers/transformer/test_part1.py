"""Part 1: the idea, the loop against the matrix product, teacher forcing, path lengths. Usage: python test_part1.py"""
import math
from testlib import Page, row
p = Page('1'); T = math.tanh
h1 = T(1); h2, h3 = T(.9 * h1), T(.9 * T(.9 * h1))
p.says(rf'\tanh(0.9 \times {h1:.4f}) = \tanh({.9 * h1:.4f}) = {h2:.4f}$$', rf'\tanh(0.9 \times {h2:.4f}) = \tanh({.9 * h2:.4f}) = {h3:.4f}$$')
p.says(rf'$$-\log 0.565 = {-math.log(.565):.3f}$$', 'the mean of 0.203')
assert math.ceil(math.log2(11)) == 4 and math.ceil(10 / 2) == 5; p.says(r'\lceil 3.46 \rceil = 4', 'A recurrent network needs 10 steps')
p.says('28.4 BLEU', 'over 2 BLEU', '3.5 days on eight GPUs', '0.7616', '0.0224')
p.says('with 16, 64 and 256 words', 'with gaps of 1, 2, 4, 8 words', 'word 1 reaches word 30 only through 29 states', 'the shape (32, 12, 12)')
p.says('from shape (1, 1) to (1, 2), (1, 3)', 'The result is 14 log-probabilities')
p.done(f'{h2:.4f}', f'{h3:.4f}', f'{.9 * h1:.4f}', f'{.9 * h2:.4f}', '0.571', f'{math.log2(11):.2f}', '0.00001')
