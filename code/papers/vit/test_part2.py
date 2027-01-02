"""Part 2: the equations once more, and what the pages print. Run: python test_part2.py [folder with the pages]"""
import math
from test_vit_pages import J, TABLE1, check, finish, mm, numbers, outputs, page, softmax
from test_part1 import SETS, SIZES, SMALL, YEARS


def weights(D, L, P, N, K=1000): return (P * P * 3 * D + D) + D + (N + 1) * D + L * (12 * D * D + 13 * D) + 2 * D + (D * K + K if K else 0)


def flops(n, D, L): return 2 * L * (12 * n * D * D + 2 * n * n * D)


def main():
    M = J('part2_math')
    s = 'part-2-the-model'; says = page(s); outputs(s)
    x = [[4 * r + c + 1 for c in range(4)] for r in range(4)]; patch = [[x[2 * a + i][2 * b + j] for i in (0, 1) for j in (0, 1)] for a in (0, 1) for b in (0, 1)]
    says(r'\mathbf{x}_p = \begin{pmatrix} ' + r' \\ '.join(' & '.join(map(str, r)) for r in patch), f'1 + 2 - 5 - 6 = {1 + 2 - 5 - 6}', f'1 - 2 + 5 - 6 = {1 - 2 + 5 - 6}', f'768 \\times 768 = {768 ** 2:,}', f'32 \\cdot 32 \\cdot 3 = {32 * 32 * 3:,}', '224 \\times 224')
    check('all four give -2', len({p[0] - p[1] + p[2] - p[3] for p in patch}), 1, 0)
    r, g, b = M['patch0_rgb']; says(f'red {r:.3f}, green −{-g:.3f}, blue −{-b:.3f}'.replace('−', '-'), 'For 17 that is row 1 and column 3'); check('row', 17 // 14, 1, 0); check('column', 17 % 14, 3, 0)
    check('5e-6', M['conv_vs_linear_maxdiff'], 5e-6, 5e-7); says('5 \\times 10^{-6}')
    numbers(s, *SMALL, *SIZES, *YEARS, 13, 15, 195, 255, .5, 40, 3072, 589824, 1000, .937, 632, 3.1, 50176)
    # ----
    s = 'vit-class-token-and-positions'; says, E = page(s), M['eq1']; outputs(s)
    e, q, z = M['patch0_emb_first6'], E['Epos1_first6'], E['z0_1_first6']; f = lambda v: ', '.join(f'{a:.3f}' for a in v[:3]) + ', ' + f'{v[3]:.3f}'
    says(f'starts with {f(e)}', f'starts with {f(q)}', '0.214, -0.148, 0.199 and 3.698', f'prints {z[2]:.3f} for the third')
    check('0.199 by hand', -.248 + .447, .199, 1e-9); check('3.698', 3.689 + .009, 3.698, 1e-9); check('0.214', .058 + .156, .214, 1e-9); check('-0.148', -.024 - .124, -.148, 1e-9)
    says(f'0.25 \\cdot 4 + 0.75 \\cdot 10 = {.25 * 4 + .75 * 10}', 'rows $$(1.1, 0.2)$$ and $$(2, 6)$$', f'50 \\times 768 = {50 * 768:,}', f'197 \\times 768 = {197 * 768:,}', 'the 21,843 classes', 'learns 197 of them', 'matches the library to $$5 \\times 10^{-6}$$', f'224/32 = {224 // 32}')
    numbers(s, *SMALL, *SIZES, *YEARS, 21843, 37, .25, .75, 8.5, .1, .2, 1.1, .199, *(abs(round(v, 3)) for v in e[:4] + q[:4]), 15, 49, 50, 38400, 151296)
    # ----
    s = 'vit-attention-by-hand'; says, A = page(s), J('part2_attn')
    outputs(s, 'q k^T / sqrt(D_h) = q k^T / 1.732 shape (4, 4) (row i = query of token i, column j = key of token j)', 'MSA(z shuffled) shape (4, 6) (MSA(z) in the original order is printed in the Appendix A section)')
    z, joined = A['z'], []
    for h in A['heads']:
        qkv = mm(z, h['U_qkv']); q, k, v = [r[:3] for r in qkv], [r[3:6] for r in qkv], [r[6:] for r in qkv]
        w = [softmax([sum(a * b for a, b in zip(i, j)) / math.sqrt(3) for j in k]) for i in q]; joined.append(mm(w, v))
        for r, saved in zip(joined[-1], h['SA']): [check('SA', a, b, 1e-3) for a, b in zip(r, saved)]
    both = [a + b for a, b in zip(*joined)]
    for i, r in enumerate(both): says(f't{i} ' + ' '.join(f'{v:.3f}' for v in r)); says(f't{i} ' + ' '.join(f'{v:.3f}' for v in r[:3]))
    e = [math.exp(v) for v in (2 / math.sqrt(3), 0, -2 / math.sqrt(3), -2 / math.sqrt(3))]
    says(f'{{{e[0]:.3f}}}{{{sum(e):.3f}}} = {e[0] / sum(e):.3f}', f'\\sqrt{{3}} = {math.sqrt(3):.3f}$$, that is {2 / math.sqrt(3):.3f}', f'= {.661 * 0 - .208 * 2 - .066 * 2 - .066 * 5:.3f}', f'0.416 + 0.727 + 0.367 = {.416 + .727 + .367:.3f}', f'768/12 = {64}', '(3 + 6 + 9)/3 = 6', '(1, -1, 1) + (1, 0, 1) = (2, -1, 2)', 'is $$(0, -2, -2, -5)$$', '$$(1, 0, 0)$$', '2 \\cdot 1 + (-1) \\cdot 0 + 2 \\cdot 0 = 2', 'up to 3.875', 'would have 128 numbers in place of 64')
    numbers(s, *SMALL, *SIZES, *YEARS, 192, 64, 3.173, .315, 4.803, .878, 128, 60, 2362368, 3.2)
    # ----
    s = 'vit-one-encoder-layer'; says, L = page(s), M['layer1']; outputs(s, '... (layers 7 to 11: 1.65e-03 to 1.77e-03, relative 1.0e-06 to 1.1e-06)')
    g = J('part2_math')['layer1']['A_best_grid']; says(f'only about {sum(g[0]) / sum(map(sum, g)):.0%} of the weight on patches', 'between -0.17 and 0'); check('four strongest in the top row', min(sorted(g[0])[-4:]) > max(max(r) for r in g[1:]), 1, 0)
    sd = math.sqrt(5); says('numbers, $$(1, 3, 5, 7)$$. The mean is 4', 'are 9, 1, 1 and 9, with mean 5', '$$(2, 4)$$', 'The result is $$(-1, 1)$$', f'\\sigma = {sd:.3f}', f'(-{3 / sd:.3f}, -{1 / sd:.3f}, {1 / sd:.3f}, {3 / sd:.3f})', f'(0.811 - 0.0034)/0.1869 = {(.811 - .0034) / .1869:.3f}', f'= {.065 * 4.321 + .007:.3f}$$', f'-1 \\times 0.1587 = -{.1587:.3f}', f'2 \\times 0.9772 = {2 * .9772:.3f}')
    says(f"scores {L['scores_cls_first6'][0]:.3f} against itself", f"keeps {L['A_cls_self']:.3f} of the weight", f"{sum(v >= .65 for v in L['A_cls_heads_self'])} of the 12 heads it keeps 0.65", f"at most {max(map(max, L['A_best_grid'])):.4f}", f"Only {L['positive_share']:.1%} of the 3,072", '21 in layer 1', '1,700 in layer 12', '"Egyptian cat", with 0.937')
    check('heads that look outward', [i + 1 for i, v in enumerate(L['A_cls_heads_self']) if v < .65] == [4, 8, 11, 12], 1, 0); check('top row', max(range(14), key=lambda r: max(L['A_best_grid'][r])), 0, 0)
    check('layer 12', M['layers_maxabs'][11], 1700, 50); check('layer 1', M['layers_maxabs'][0], 21, .5); check('last difference', M['layers_maxdiff'][11], 1.8e-3, 5e-5); check('first', M['layers_maxdiff'][0], 6.7e-6, 5e-8); check('logits', M['eq4']['maxdiff_logits'], 2.9e-6, 5e-8)
    says('6.7 \\times 10^{-6}', '2.9 \\times 10^{-6}', '1.8 \\times 10^{-3}')
    numbers(s, 15, .17, *SMALL, *SIZES, *YEARS, 2.236, 1.342, .447, 4.321, .288, .159, 1.954, 1.955, 7.1, 6.7, 1.8, 2.9, 1700, 21, 86, 60, 3072, 4722432)
    # ----
    s = 'vit-sizes-patches-and-weights'; says, T = page(s), J('part3_setup')
    says(f'which is {197 / 50:.2f} times as many', f'about {2 * 196 * 768 * 768 / 1e9:.1f} billion')
    outputs(s); D = 768; n = weights(D, 12, 16, 196)
    for v in (256 * 3 * D + D, 197 * D, 4 * (D * D + D), 8 * D * D + 5 * D, 4 * D, 12 * (12 * D * D + 13 * D), D * 1000 + 1000): says(f'| {v:,} |')
    says(f'| all | | {n:,} |', f'12 \\cdot {12 * D * D + 13 * D:,}', f'= {flops(197, D, 1) / 1e9:.2f}$$ billion, and about {flops(197, D, 12) / 1e9:.1f} billion'); check('the real model', n, M['params_B16']['counted'], 0)
    for name, (l, d, mlp, h, paper), p, N in (('Large', TABLE1['Large'], 16, 196), ('Huge', TABLE1['Huge'], 14, 256), ('Base', TABLE1['Base'], 16, 196)):
        a, b = weights(d, l, p, N, 0) / 1e6, weights(d, l, p, N) / 1e6; says(f'{a:.1f}', f'{b:.1f}', f'The table says {paper}'); check('mlp is 4D', mlp, 4 * d, 0)
    g = {(v['name'], v['res']): v['gflops'] for v in T['variants']}; says(f"{g['ViT-B/16', 224]} against {g['ViT-B/32', 224]} GFLOPs", '4.06 times'); check('4.06', g['ViT-B/16', 224] / g['ViT-B/32', 224], 4.06, .02)
    check('B/32 has more weights', weights(D, 12, 32, 49) / n, 1.019, .0006); says('1.9% *more* weights'.replace('*', ''), f'0.9% of the weights')
    a = 12 * 1024 ** 2; b = 13 * 1024; says(f'= {a:,} + {b:,} = {a + b:,}', f'{24 * (a + b) / 1e6:.1f} million', '64 for Base and Large, 80 for Huge')
    numbers(s, 3.94, .2, *SMALL, *SIZES, 64, 80, 2.91, 4.06, 86.6, 25, 30522, 448, a, b, a + b, 302.3, 4.1)
    # ----
    s = 'vit-what-is-built-in-and-the-hybrid'; says = page(s); outputs(s)
    says(f'56 × 56 = {56 * 56:,} places', f'3,136^2 \\approx {3136 ** 2 / 1e6:.1f}$$ million', f'against {196 ** 2:,} for 196', '7 \\times 7 = 49', 'shape 2,048 × 768', f"smallest was {L['A_cls_min']:.4f}", 'shape 1,024 × 768', 'places with 1,024 numbers')
    numbers(s, *SMALL, *SIZES, 15, .0005, 9.8, 38416, 3.1, 4.1, 50)
    finish(2)


if __name__ == '__main__': main()
