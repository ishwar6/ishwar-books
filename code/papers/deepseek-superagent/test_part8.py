"""Checks each number of Part 8 from scratch. Usage: python test_part8.py"""
from checks import page, res
from superagent_sim import sweep
s, says = page(8)
a, c = 2.5, (3.9 - 2.5) / (2.8 - 1.0); assert f'{c:.3f}' == '0.778' and 60 / a == 24; says('\\approx 0.778\n', 'b = \\frac{\\lambda \\, (a - c)}{1 - \\lambda \\, c}', 'T(b) = a + c \\, (b - 1)', 'k = \\frac{B \\times \\text{time for each decision}}{T}', '60 / 2.5 = 24$$', 'With 30 a minute, six are left', 'sixty wait'); assert (30 - 24) * 10 == 60


def balance(lam, a, c):
    """Let the Router run: the next group is what arrived during this call."""
    b = 1.0
    for _ in range(2000): b = lam * (a + c * (b - 1))
    return b


b = balance(40 / 60, a, c); assert abs(b - (40 / 60) * (a - c) / (1 - 40 / 60 * c)) < 1e-9 and f'{b:.2f}' == '2.38' and f'{balance(.5, a, c):.2f}' == '1.41'
assert f'{1 - 40 / 60 * .778:.3f}' == '0.481' and f'{1.148 / .481:.1f}' == '2.4' and round(60 / .778) == 77
says('2/3 \\times (2.5 - 0.778) \\approx 1.148$$', '1 - 2/3 \\times 0.778 \\approx 0.481$$', '1.148 / 0.481 \\approx 2.4$$', '60 / 0.778 \\approx 77$$', 'the limit is about 69', 'need 374.9 seconds on average', 'our formula says 2.38', 'it is 1.71 against 1.41', 'Do not read 77')
on, off = sweep([1, 30, 40], True), sweep([1, 30, 40], False)
assert [f'{x["mean_batch"]:.2f}' for x in on[1:]] == ['1.71', '2.44'] and [f'{x["mean_wait"]:.1f}' for x in on] == ['2.5', '4.9', '6.2'] and [f'{x["mean_wait"]:.1f}' for x in off[1:]] == ['134.7', '374.9']
says('has 2.44 messages', 'rises from 2.5 to 6.2 seconds', 'grows: from 2.5 to 6.2 seconds', 'we get 2.44')
d = res('sa_part8_batch')['rows']; t = {r[0]: r[2] * 1000 for r in d}; assert [round(t[1]), round(t[32] / 32)] == [169, 13] and f'{t[32] / t[1]:.1f}' == '2.4'
says('take 2.4 times the time', 'from 169 to 13 milliseconds', '32 messages took 2.4 times as long')
k = lambda B, dec, T: B * dec / T; assert f'{k(1, 6.4, 2.5):.1f}' == '2.6' and f'{k(2.8, 1.6, 3.9):.1f}' == '1.1' and 6.4 / 1.6 == 4
assert round(60 * 20 / (a + c * 19)) == 69 and f'{2 / 3 * (2.5 - 7 / 9):.3f}' == '1.148' and f'{1 - 2 / 3 * 7 / 9:.3f}' == '0.481' and 6.4 / (2.5 / (3.9 / 2.8)) > 1.6 * 2
says('6.4 / 2.5 \\approx 2.6$$', '1.6 / 3.9 \\approx 1.1$$', 'a quarter of the time', 'from 2.5 to 3.9 seconds', 'from 6.4 to 1.6 seconds. Under', 'from 1.0 to 2.8. The model time for each decision fell from 6.4 to 1.6')
assert balance(1, 2.5, .5) == 4 and 60 / .5 == 120; says('= 4$$ messages', '120 a minute')
print('part 8: all checks passed')
