"""Part 7: as test_part1.py. Run: python test_part7.py [folder]"""
from testlib import *
gelu = lambda z: .5 * z * (1 + math.erf(z / math.sqrt(2)))
YEARS = ('2021', '2022', '2023', '2024', '2025')


def main():
    p = Page(7, 'part-7-after-the-paper'); a, b = gelu(1), gelu(-1)
    p(f'GeLU(1) is {a:.3f}', f'GeLU(−1) is −{-b:.3f}', f'GeLU(−1) = {a + b:.3f}', f'they give {a + b:.3f}', '0.667', '2,048 × 512', '512 × 2,048', '2,048 × 48,262', '2,048 neurons', '2,048 pre', 'the 2,048 numbers', '124-million', '102,000 tokens', '(2 together, $$3+0=3$$', '48,262 numbers'); close('MLP share', 8 / 12, .667, .001); p.printed(free=YEARS)

    p = Page(7, 'circuits-induction-in-large-models'); r = math.sqrt(300)
    p(f'\\sqrt{{300}}\\approx{r:.1f}', f'4.7/17.3\\approx{4.7 / 17.3:.2f}', 'spread of 4.7', '0.43 ± 0.05', '0.36 ± 0.04', 'error of about 0.08', f'has {50 - 1} tokens of context', f'it has {(500 - 1) - (50 - 1)} more', f'the first {50 - 1}.', f'3.1-4.0={3.1 - 4:.1f}', f'0.575/0.216\\approx{.575 / .216:.1f}', '(−0.187 and −0.216)', '(−0.620 and −0.575)', 'near 9.6 to 9.8', 'about 0.2 nats', 'about 0.6 nats', 'and 3.1 at', 'tokens 491 to 510', '300 windows of 512'); p('on page 20', 'page 20 they', 'with 40 layers', '41 to 60', ); p.printed(free=YEARS)

    p = Page(7, 'circuits-superposition')
    L, A = [1.121, 1.079, 1.105, 1.091, 1.073], [31.1, 247.0, 104.5, 319.1, 175.8]; e = lambda j: L[j] * L[0] * math.cos(math.radians(A[j] - A[0]))
    p(f'is {A[2] - A[0]:.1f}°, so', f'1.121\\times1.105\\times\\cos73.4°={e(2):.2f}', f'gives {e(3):.2f} in', 'about −0.21', f'only {e(2) - .207:.2f} and {e(3) - .205:.2f} leak', f'{287.8 - 197.6:.1f}° apart', '31.1°, 104.5°, 175.8°, 247.0° and 319.1°', '336.2° and 156.7°, then 66.8° and 246.4°', f'={1 - .9 ** 5 - 5 * .1 * .9 ** 4:.3f}', f'in {100 * (1 - .081):.0f} inputs', '(0.0676 against 0.0217)', 'sits at 31.1°', 'sits at 104.5°', 'length 1.121', 'length 1.105', '(0.7, -0.7)', '(0.3,0)', 'In 1,000 dimensions', '71° to 73°', 'I_i=0.9^{i-1}')
    S = sorted(A); close('gaps', min(b - a for a, b in zip(S, S[1:])), 71, .5); close('gaps', max(b - a for a, b in zip(S, S[1:])), 73, .5); close('times', .0676 / .0217, 3, .2); p('is off 90% of', f'about {360 / 5:.0f} degrees'); p.printed(free=YEARS)

    p = Page(7, 'circuits-sparse-autoencoders'); d = (.6, .8)
    for x in ((.3, .4), (.6, .8)):
        f = dot(d, x) - .1; p(f'{f:.1f}')
    p('d=(0.6, 0.8)', 'b^{enc}=-0.1', f'0.6\\times0.3+0.8\\times0.4={dot(d, (.3, .4)):g}', f'1.0-0.1={f:g}', vec([f * v for v in d]), 'd=(0.6,0.8)', 'error of 0.0025', f'0.6\\times0.04-0.8\\times0.03={abs(round(.6 * .04 - .8 * .03, 9)):g}', 'directions give 0.60', 'match of 0.64 among 40', '14 to 21 features', 'median cosine of 0.578', 'match was 0.578', 'median of only 0.578', '32 of the 40', 'above 0.99', 'median of 0.9982', 'match, 0.612', 'keeps 82.8%', 'on 2.86 features', 'where 1.99', 'off 95%', f'Up to {100 - 65}%', 'at least 65%', 'The 65%', 'found 32 of them'); p('model, 40 features in 10 dimensions', 'with 40 features on its 10-number', 'all 40 features in 10 dimensions', 'Each of its 10 hidden', 'toy with 40 hidden'); p.printed(free=YEARS)

    p = Page(7, 'circuits-circuit-tracing')
    p(f'2\\times0.5={2 * .5:.1f}', f'3\\times0.1={3 * .1:.1f}', f'1.0+0.3-0.2={1 + .3 - .2:.1f}', f'2\\times0.8={2 * .8:g}', f'1.6+0.3-0.2={1.6 + .3 - .2:g}', 'weight 0.8', 'bias −0.2', '(0.2,0.1)', '0.779 against 0.294', 'puts 0.40', 'weight 0.28', 'gave 1.0 and $$u$$ gave 0.3', 'with weight 0.5', 'the weight 0.5', 'w=0.5', 'w=0.1'); p('first 60 lines'); p.printed(free=YEARS)
    finish(7)


if __name__ == '__main__': main()
