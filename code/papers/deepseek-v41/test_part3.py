"""Checks each equation and number of Part 3. Usage: python test_part3.py"""
import numpy as np
from testlib import Page, config, load
from v41_part3_cost import usual, exact, bounded
p = Page('3'); says = p.says; c = config('V4.1-Flash')['text_config']
assert 20000 * 40 == 800000 == usual(20000); says('800,000 layer steps')
assert (np.array([2, 1]) @ np.array([[1, 0], [1, 3]])).tolist() == [3, 3]; says(r'\begin{pmatrix}1 & 0\\ 1 & 3\end{pmatrix}', '= (3, 3)')
assert c['sliding_window'] * c['num_hidden_layers'] // 2 == 2560; says(r'20 \times 128 = 2{,}560')
# the staircase: needed tokens per layer, from the top down
need = [128 * (i + 1) for i in range(3)]; assert need == [128, 256, 384]
assert (exact(1000), usual(1000), bounded(1000)) == (71200, 40000, 22560) and round(100 * bounded(1000) / usual(1000)) == 56; says('71,200 layer steps', 'only 40,000', 'it is 22,560, or 56%')
assert round(100 * exact(200) / usual(200)) == 690 and round(100 * bounded(200) / usual(200)) == 82; assert abs(exact(10 ** 6) / usual(10 ** 6) - .5) < .002
assert 3000 * 60 == 180000 == 3000 * 30 + 30 * 100 * 30 and 3000 * 30 + 100 * 30 == 93000 and round(100 * 93 / 180) == 52; says(r'= 180{,}000$$', r'= 93{,}000$$, about 52%')
h = load('v41_part3_half'); e, one = h['64'], h['1']
assert h['full'] == 192 * 8 == 1536 and e['steps'] == 192 * 4 + 64 * 4 == 1024 and one['steps'] == 772 and e['memory'] < 2e-5 and e['byte'] < 1e-4 and one['memory'] < 2e-5 and one['byte'] > .01
says(r'= 1{,}536$$ layer steps', r'= 1{,}024$$', 'only ' + f"{100 * one['same_top']:.0f}% of the texts")
says('64 texts of 192 bytes', 'brings 3,000 new tokens', '60 layers and a window of 100')
assert 20 * 128 - 1000 == 1560; says('must also take 1,560 old ones up through the upper half')
p.done()
