"""Part 5: as test_part1.py. Run: python test_part5.py [folder]"""
from testlib import *


def toy(w1, w2, x=(1, 2, 3)):
    A1, A2 = [[1, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [.5, .5, 0], [0, 0, 1]]; f = lambda A, v, w: [w * dot(r, v) for r in A]
    h1, h2, both = f(A1, x, w1), f(A2, x, w2), f(A2, f(A1, x, w1), w2)
    return x, h1, h2, both, [sum(t) for t in zip(x, h1, h2, both)]


def main():
    p = Page(5, 'part-5-two-layer-models'); x, h1, h2, both, out = toy(.5, 2)
    p(f'x_0={vec(x)}', f'x_1=x_0+w_1A_1x_0={vec([a + b for a, b in zip(x, h1)])}', f'x_2=x_1+w_2A_2x_1={vec(out)}', f'{x[2]}+{g(h1[2])}+{g(h2[2])}+{g(both[2])}={g(out[2])}', vec(both), vec([a - b for a, b in zip(out, both)]), f'and not $${vec(out)}')
    x, h1, h2, both, out = toy(1, 2); p(f'Direct {x[2]}, head 1 gives {h1[2]}, head 2 gives {h2[2]}, both give {both[2]}. The sum is {out[2]}.', f'x_1={x[2] + h1[2]}', '5+2\\times5=15')
    p(f'64/512={64 / 512:g}', f'1+16+64={1 + 16 + 64}', 'to within 0.00005', 'from -18.2 to 25.8', '3,072 tokens'); p('The 81 terms'); p.printed()

    p = Page(5, 'circuits-attention-scores-as-paths'); s = softmax([1, 4])
    for a, b, c, d, t in (((1, 0), (0, 1), (2, 1), (1, 3), '$$q_d\\cdot k_d={}$$, $$q_h\\cdot k_d={}$$, $$q_d\\cdot k_h={}$$ and $$q_h\\cdot k_h={}$$'), ((1, 0), (0, 2), (1, 1), (0, 1), '({}, {}, {} and {}, in the order none, Q, K, both.')):
        v = [dot(a, c), dot(b, c), dot(a, d), dot(b, d)]; p(t.format(*v)); p(f'They add up to {sum(v)}' if sum(v) == 7 else f'The sum is {sum(v)}.')
    p('(1,1)\\cdot(3,4)=7', f'| 0 | 1 | {s[0]:.3f} |', f'| 3 | 4 | {s[1]:.3f} |', f'={s[1]:.3f}$$', f'9\\times9={9 * 9}', '0.00007', 'changes by 0.75', 'changes by only 0.20', 'by only 0.20', '(0.44 to 0.58)', '(0.59 to 0.81)', 'induction score is 0.72', 'above 0.04')
    q = J('part5')['qk']; lo, hi = (f([q[str(h)][k] for h in range(6)]) for f, k in ((min, 'no_K'), (max, 'no_Q')))
    close('no K, least', lo, .44, .005); close('no Q, most', hi, .81, .005); close('1.6 no K', q['6']['no_K'], .75, .005); close('1.6 no Q', q['6']['no_Q'], .20, .005); p.printed()

    p = Page(5, 'circuits-which-heads-talk'); n4 = sorted(q[str(h)]['no_K_per_head'][4] for h in range(6)); p(f'by {n4[0]:.2f} to {n4[-1]:.2f}')
    X, Y = [[1, 2, 0], [0, 1, 1]], [[1, 0], [0, 1], [1, 1]]; F = lambda m: math.sqrt(sum(v * v for r in m for v in r))
    p(mat(X), mat(Y), f'not: {F(mm(X, Y)):.3f} against {F(mm(Y, X)):.3f}', f'1+4+1+4={F(mm(X, Y)) ** 2:.0f}', f'\\sqrt{{1+4+4+0}}={F([[1, 2], [2, 0]]):g}', mat([[1, 2], [2, 0]]), '2/(1\\cdot2)=1', f'norms are 1 and {F(mm([[1], [0]], [[1, 1]])):.3f}', 'traces are 2, and both norms are 2')
    p('with 0.19 of its weight', '(0.081)', f'\\sqrt{{64}}={1 / 8:g}', 'changes by 0.36', 'by 0.32', 'K-composition 0.124', 'with 0.124', 'baseline of 0.044', 'score 0.044', 'above 0.044', 'weight of 0.49', 'is 0.069 and its K-composition 0.068', 'below 0.046', '65% of its weight', '144 possible pairs', '200 pairs of random 512 × 512')
    p.printed(5, 6, 7)

    p = Page(5, 'circuits-which-terms-matter')
    for n, b in ((1 + 24 + 144, '{} paths from'), (12 * 12, '{} of them go through'), (8 * 8, '8\\times8={}$$')): p(b.format(n))
    p(f'\\ln 48262\\approx{math.log(48262):.2f}', f'4.04 of the {.68 + 4.04 + 1.13:.2f} nats', 'gives 4.93 nats', f'only {.68} nats', 'give 1.13 nats, not 0.3', 'rises by 0.72', 'give 0.90 nats', 'give only 0.07', 'puts 60% of', '3.78 nats and the layer-0 heads only 0.26', 'to within 0.0000005', 'puts 0.23', 'only 0.12', 'just 0.02 nats', 'puts 0.76', f'{12 * 11 // 2}\\times144={12 * 11 // 2 * 144:,}'.replace(',', '{,}'), 'direct path 1.8 nats, single heads 5.2, virtual heads 0.3', 'ours: 0.68, 4.04 and 1.13', f'so {3 * 16}.)', 'the direct path 1.8' if 'the direct path 1.8' in p.s else '1.8')
    close('the full loss', math.log(48262) - 5.85, 4.93, .01); p(f'are {12 * 11 // 2} pairs of layers'); p.printed()
    finish(5)


if __name__ == '__main__': main()
