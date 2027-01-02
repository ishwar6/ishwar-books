"""Checks each equation and number of Part 7. Usage: python test_part7.py"""
import numpy as np
from testlib import Page, load
from v41_part7_passes import traffic
p = Page('7'); says = p.says
X = np.array([[1, 2], [3, 0.]]); A = np.array([.5, .5]); C = np.array([1, .5]); assert (A @ X).tolist() == [2, 1]; Y = 2 * (A @ X); new = X + np.outer(C, Y); assert np.outer(C, Y).tolist() == [[4, 2], [2, 1]] and new.tolist() == [[5, 4], [5, 1]]; says('A X = (2, 1)', r'\begin{pmatrix}5 & 4\\ 5 & 1\end{pmatrix}')
assert 4 * 5120 == 20480; says(r'= 20{,}480')
for n in (2, 4, 8):
    t = traffic(n); assert t['many'][:2] == (3 * n + 2, n + 2) and sum(t['many'][:2]) == 4 * n + 4 and sum(t['two'][:2]) == 3 * n + 2 and sum(t['single'][:2]) == 2 * n + 2 and 4 * n + 4 == 2 * (2 * n + 2)
t = {k: sum(v[:2]) for k, v in traffic(4).items()}; assert t == {'many': 20, 'two': 14, 'single': 10}; says('$$20\\,d$$ for four streams', '= 14\\,d$$', '= 10\\,d$$'); t = {k: sum(v[:2]) for k, v in traffic(8).items()}; assert t == {'many': 36, 'two': 26, 'single': 18}; says('+ 4 = 36', '+ 2 = 26', '+ 2 = 18')
x, w = np.array([3, 4.]), np.array([1, 2.]); r = (x @ x / 2) ** .5; assert x @ w == 11 and f'{r:.2f}' == '3.54' and f'{x @ w / r:.2f}' == '3.11' == f'{.849 + 2 * 1.131:.2f}' and [round(v, 3) for v in x / r] == [.849, 1.131]; says('the result is 3.11', r'\approx 3.11$$')
assert round(1024 * 20480 * 4 / 1e6) == 84; says('take 84 MB')
d = load('v41_part7_passes'); assert d['same'] < 1e-3 and d['input'] > .1; m, s = d['many'], d['single']; says(f"{m['ms']:.1f} against {s['ms']:.1f} milliseconds", f"needs {s['ms12']:.2f} milliseconds in place of {m['ms12']:.2f}, which is {100 * (1 - s['ms12'] / m['ms12']):.0f}% less")
says('4 rows of 5,120 numbers', 'four streams of 5,120 numbers', r'4 \times 5{,}120 = 20{,}480')
says('0.849 + 2')
Z = np.tile(np.array([1., 2, 3]), (4, 1)); assert ((np.array([1, 0, 0, 0]) @ Z) == Z.mean(0)).all(); says('(1, 0, 0, 0)', 'With 12 threads at work', 'with 12 threads at work')
p.done()
