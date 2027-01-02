"""Part 12: the dial for thinking. (1) The penalty of Eqs. 9 and 10 with example settings. (2) Appendix C checked by brute force: for each effort, we try every length
and take the best one, and compare it with Eq. 16. (3) The same law against the points of Figures 9 and 12: is the length of an answer a straight line in the effort?"""
import numpy as np
from common import Log, save
from testlib import load

K0, BMIN, TAU, LN, CMAX = .3, 25, 30., 10_000, .5          # our example settings. The paper gives no values
P, S = .9, 6_000.                                          # a problem that is solved with chance P (1 - exp(-length / S))
k = lambda b: K0 * np.exp(-(b - BMIN) / TAU)
r_len = lambda l, b: -np.minimum(CMAX, k(b) * l / LN)
solve = lambda l: P * (1 - np.exp(-l / S))
best = lambda b: float(np.arange(0, 60_001)[np.argmax(solve(np.arange(0, 60_001)) - k(b) * np.arange(0, 60_001) / LN)])
formula = lambda b: S * np.log(P / S * LN) - S * np.log(K0) + S / TAU * (b - BMIN)


def line(x, y):
    """best straight line, and how much of the ups and downs it explains"""
    c = np.polyfit(x, y, 1); e = np.array(y) - np.polyval(c, x); return float(c[0]), float(1 - (e ** 2).sum() / ((y - np.mean(y)) ** 2).sum())


if __name__ == '__main__':
    log, out = Log('v41_part12_dial'), []
    log(f'{"effort":>7}{"k(b)":>9}{"minus for 10,000 tokens":>26}{"best length, tried out":>25}{"Eq. 16":>10}{"solved":>9}')
    for b in (25, 50, 75, 100): l = best(b); out.append([b, float(k(b)), float(r_len(10_000, b)), l, float(formula(b)), float(solve(l))]); log(f'{b:>7}{k(b):>9.4f}{r_len(10_000, b):>26.3f}{l:>25,.0f}{formula(b):>10,.0f}{100 * solve(l):>8.1f}%')
    d = load('v41_read_curves'); fits = {}; log('measured lengths (our readings of the dots): how straight is the line?')
    for n, v in d.items():
        if n[:3] in ('9: ', '12:'): a, r = line(np.array(v['effort'], float), np.array(v['tokens'])); fits[n] = {'slope': a, 'r2': r, 'times': v['tokens'][-1] / v['tokens'][0]}; log(f'  Figure {n:28}{1000 * a:>6.0f} tokens more for each step of the dial, a straight line explains {100 * r:.0f}%')
    save('v41_part12_dial', {'rows': out, 'fits': fits})
