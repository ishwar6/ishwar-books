"""Checks each number of Part 5 from scratch. Usage: python test_part5.py"""
import math
from checks import again, page, res
s, says = page(5)
d = res('sa_part5_duplex'); D, t, m = d['tool'], d['second'], d['model']; assert (D, t, m) == (6.0, 2.0, 0.3); says('timers of 6 and 0.3 seconds', 'comes after 2 seconds')
block = m + D - t + 2 * m                                                            # the tool starts after one call; then answer 1, then answer 2
assert abs(block - d['wait'][0]) < .15 and abs(m - d['wait'][1]) < .1 and f'{block:.1f}' == '4.9'; says('waits 4.9 seconds in the blocking loop and 0.3 seconds', 'waited 0.3 seconds and not 4.9')
a = res('sa_part5_ahead'); W, A = a['work'], a['ask']; exact = W - A * (1 - math.exp(-W / A)); assert (W, A) == (20, 30) and f'{exact:.1f}' == '5.4'
assert [r[0] for r in a['rows']] == [1, .5, .25, .1]; says('= \\frac{W}{p}\n', '= \\frac{D}{2}\n', 'costs W / p', '4.3 + 0.3 + 0.3 = 4.9$$', 'runs for 90 seconds', '12-minute jobs early and 3 of 10')
for p, w0, w1, c in a['rows']: assert w0 == W and abs(w1 - exact) < .6 and abs(c - W / p) < W / p * .03
says('from 20 minutes to between 5 and 6', '20 / 0.5 = 40$$', 'it costs 200', '20,000 reports'); assert 20 / .5 == 40 and 20 / .1 == 200
assert abs(sum((90 - x / 100) for x in range(9000)) / 9000 - 45) < .01 and 12 / .3 == 40; says('45 seconds. And $$12 / 0.3 = 40$$', 'costs an unlucky message 5 minutes'); assert 10 / 2 == 5
says('waits nine minutes', 'more than 100 words is refused', 'after five seconds'); assert 10 - 1 == 9
assert a == again('sa_part5_ahead')                                          # the whole script, played again
print('part 5: all checks passed')
