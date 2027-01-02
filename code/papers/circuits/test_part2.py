"""Part 2: as test_part1.py. Run: python test_part2.py [folder]"""
from testlib import *


def main():
    p = Page(2, 'part-2-one-attention-head'); p('0.000006', '(1,2,3)', '(3,2,3)'); p.printed()

    p = Page(2, 'circuits-a-head-moves-information'); x, v = [(1, 1, 0), (0, 1, 0), (0, 0, 1)], [2, 1, 0]
    r3 = .8 * v[0] + .2 * v[1]
    p('W_{\\mathrm{V}}=(1,1,0)', 'W_{\\mathrm{O}}=(0,0,1)^\\top', f'{.8 * 2:g}+{.2 * 1:g}={r3:g}', 'Tea (+2.30)', 'with weight 0.37', 'weight', f'about {2.62 / .493:.1f} to the logit', 'with weight 0.38'); p('has 10 rows', 'with 10 rows', '(10 by 10,'); p.printed()

    p = Page(2, 'circuits-two-matrices-are-the-whole-head'); n = math.sqrt(2)
    p('0.0000006', f'512\\times512=262{{,}}144', f'65{{,}}536', 'from 2.87 down to 1.06', 'from 1.31 down to 0.19', 'below 0.000001', f'{n:.3f}', f'({1 / n:.3f},{1 / n:.3f},0)', '(2,1,0)', '(4,2,0)', 'number 65'); p('The first 80 of the 512', f'$$10^{{-13}}$$', 'by 10 and divide', 'by 10, and'); p.printed()
    close('numbers in the two factors', 2 * 64 * 512, 65536, 0)

    p = Page(2, 'circuits-qk-and-ov-read-as-words')
    p(f'48{{,}}262^2\\approx{48262 ** 2 / 1e9:.2f}$$ billion', '48{,}262\\times48{,}262', 'over 2,000 ordinary tokens', '1,000 to 2,999', '34% of 2,000 tokens', f'about {2.62 / .493:.1f} to the logit'); p('itself for 34% of', 'under 10 seconds'); p.printed()
    finish(2)


if __name__ == '__main__': main()
