"""The one-page summary: every worked number again, and every measured number against the saved output. Run: python test_summary.py [folder]"""
from testlib import *


def main():
    p = Page('s', 'circuits-the-whole-paper-on-one-page'); l = softmax([0, 2, 1, 0]); R6, x = J('part6'), (1, 0, 0)
    p('(0,\\;2,\\;1,\\;0)', f'{l[0]:.3f}, {l[1]:.3f}, {l[2]:.3f} and {l[3]:.3f}', '52 million', 'of 48,262 pieces', 'and 512 numbers', 'list of 512 numbers')
    out = [a + b + c for a, b, c in zip(x, (0, .5, 0), (.2, 0, -.3))]
    p('$$(1,0,0)$$', '$$(0,0.5,0)$$', '$$(0.2,0,-0.3)$$', f'final stream is $${vec(out)}$$', 'score of 20.645', 'out of sixteen gave 9.63', f'compute {16 * 64:,} numbers and share 512')
    p(f'\\log(2/3)={math.log(2 / 3):.3f}', f'0.8\\times2+0.2\\times1={.8 * 2 + .2:g}', 'weight 0.8 and the second with weight 0.2', 'gives 5.501', 'gives 5.465', 'give 17.19', 'sum is 20.128', 'weight 0.59', 'by 7.67', '76 of 100 cases', '(0.82)', 'probability of 0.83', 'probability is 0.02')
    p(f'4/4={score((3, 1)):g}', 'eigenvalues 3 and 1', '10 of 12 heads show', 'six of eight score above 0.7', 'probability of about 0.001', f'e^4/(e^4+3)={math.exp(4) / (math.exp(4) + 3):.3f}', 'with 0.63, 0.93 and 0.98', f'1+16+64={1 + 16 + 64}', '50 random tokens, and then the same 50', f'costs {math.log(48262):.2f}')
    terms = [float(x) for x in re.findall(r'(?:direct path \(token\)|head 0\.\d \(tokens\)) +([+-][\d.]+)', log(3))]; close('nine paths', len(terms), 9, 0); close('their sum', sum(terms), 17.19, .006)
    a, r = R6['ablate'], R6['rep']
    p(f"one layer {r['attn-only-1l']['second']:.2f}, two layers {r['attn-only-2l']['second']:.2f}", f"head 0.3 needed? | without it, {a['0.3']['second']:.2f}", f"head 1.6 needed? | without it, {a['1.6']['second']:.2f}", 'both scores +1.00 for head 1.6', '| 10 of 12 | paper', '| 5.2 nats | paper', '| 0.3 nats | paper', 'gave 1.13 nats', "the paper's 0.3.", 'only 0.07 to 0.23', f'hold {16 * 48262 ** 2 / 1e9:.1f} billion', 'two thirds of its weights')
    p.printed(1, 2, 3, 4, 5, 6, 7); finish('s')


if __name__ == '__main__': main()
