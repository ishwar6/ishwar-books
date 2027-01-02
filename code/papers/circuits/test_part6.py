"""Part 6: as test_part1.py. Run: python test_part6.py [folder]"""
from testlib import *


def main():
    p = Page(6, 'part-6-induction-heads')
    p('0.63, 0.93 and 0.98', 'with probability 0.98', 'probability of about 0.001', f"only {J('part6')['sentence']['rows'][2][4]:.4f}, which", '24 in the paper', '16 in ours', 'with weight 0.75 and adds +12.59', "adds +12.59 to the logit", 'right (0.82)', 'weight (0.55)', 'adds +5.69', 'right with 0.82', 'gets 0.00'); p.printed()

    p = Page(6, 'circuits-random-tokens-test')
    avg = sum(1 / n for n in range(52, 102)) / 50
    p(f'25-6={25 - 6}', f'30-11={30 - 11}', f'{2 * 20 - 1} places back', f'is {avg:.4f}, so', f'score about {avg:.3f}', f'\\ln 2\\approx{math.log(2):.2f}', f'about {-math.log(.05):.1f}', f'\\ln 48{{,}}262\\approx{math.log(48262):.2f}', f'e^{{-3.41}}\\approx{math.exp(-3.41):.2f}$$', f'\\ln 4\\approx{math.log(4):.2f}', f'e^{{-3.41}}\\approx{math.exp(-3.41):.3f}$$', f'{30 - 1} places', 'against 10.78', 'from 15.52 to 14.83', 'from 15.04 to 3.41', '55.9% of the time', 'puts 0.52', 'with 0.20', 'puts 0.67', 'How good is 0.67', '0.67 of its weight', 'parks 0.95', 'the probability 0.25', '0.42 on average', 'than the 0.67', 'above 0.01', 'between 52 and 101', 'p=1/48{,}262', '<21549> <15231> <1396>', 'drops to 3.41', 'Read 3.41', 'loss of 3.41', 'costs 10.78')
    close('times an even spread', .67 / avg, 49, 1); r = J('part6')['rep']; c = r['curves']['attn-only-2l'][50:55]
    p(f'still costs {c[0]:.2f} nats', f'cost {c[1]:.1f}, {c[2]:.1f}, {c[3]:.1f} and {c[4]:.1f}', f"probabilities is {r['p_mean']:.3f}, and the median is {r['p_median']:.3f}", 'on tokens 2 to 50'); p('is 20 tokens long', f'always {20 - 1} places', f'stripe {20 - 1} places', '1 to 20, and its second copy 21 to 40', 'at 10, the next is 11', 'then 50 random tokens, then the same 50', 'about 15 nats against', 'near 15 nats', 'from about 15 to', 'at position 51', 'n=52$$ to $$101$$', 'pay about 15', 'string of 30 tokens'); p.printed()

    p = Page(6, 'circuits-how-two-heads-do-it'); w = math.exp(4) / (math.exp(4) + 3)
    p(f'e^4/(e^4+3)\\approx{w:.3f}', f'gets {w:.3f}', f'weight {w:.3f}', 'own score, 30.93', '+4.18 and +2.24', 'gives only +0.05, and its position vector +0.20', 'only +0.05 and +0.20', 'by 4.18 and 2.24', 'only 0.05', 'first 20 sequences', f'"b" gets {2 * w:.3f} and "a" gets {1 + 2 * 2 * (1 - w) / 3:.3f}'); p.printed()

    p = Page(6, 'circuits-prove-it-from-the-weights')
    p(f'(2-1)/(2+1)={1 / 3:.2f}', f'3/5={3 / 5:g}', 'scores +1.00 on both', 'for 99% of tokens 1,000 to 2,999', '(+1.00, +0.98)', 'only 0.03', 'from 3.41 to 3.77', 'between -0.59 and +0.64', '(-0.64)', 'score is −0.64', 'from 0.67 to 0.06', 'For 76% of the same', 'head 1.7 it is 30%', 'spread (0.014)', 'from 3.41 to 11.85', 'unchanged (0.67)', 'rises to 13.04', 'helper (6.33)', 'less than 0.8', 'rises to 17.97', 'from 3.41 to more than 11', '512 × 512')
    p.printed()
    finish(6)


if __name__ == '__main__': main()
