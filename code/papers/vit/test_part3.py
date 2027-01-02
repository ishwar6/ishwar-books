"""Part 3: the recipes by hand, and our runs. Run: python test_part3.py [folder with the pages]"""
import math
from test_vit_pages import J, check, finish, mm, numbers, outputs, page, softmax
from test_part1 import SETS, SIZES, SMALL, YEARS
from test_part2 import flops

TABLE3 = {'JFT': (303e6, (7, 14), .1, 0), 'ImageNet-21k': (14e6, (30, 90), .03, .1), 'ImageNet': (1.28e6, (300,), .3, .1)}     # pictures, epochs, weight decay, dropout


def main():
    s = 'part-3-fine-tuning-and-setup'; says, P, F = page(s), J('part3_posemb'), J('part3_finetune'); outputs(s)
    says('above $$\\ln 10$$', '(0.5, 1, 1.5, 2, 2.5)')
    says(f'-\\ln 0.1 = {-math.log(.1):.4f}', f"starts at {F['step0_random']['loss']:.4f}", f"size {F['step0_random']['body_grad']:.3f} into all 85.8 million"); check('zero', F['step0']['body_grad'], 0, 0); check('ln 10', F['step0']['loss'], math.log(10), 1e-6)
    p = softmax([0, 0]); d = (p[0] - 1, p[1]); says(f'= ({d[0]}, {d[1]})$$', 'rows $$(%g, %g)$$ and $$(%g, %g)$$' % (d[0] * 2, d[0], d[1] * 2, d[1]))
    a, b = flops(197, 768, 12) / 1e9, flops(577, 768, 12) / 1e9
    says(f'about {577 / 197:.1f} times', f'from {197 ** 2:,} to {577 ** 2:,}, about {577 ** 2 / 197 ** 2:.1f} times', f'from about {a:.1f} to {b:.1f} billion')
    y = 5 * 13 / 23; says(f'5 \\times 13/23 = {y:.4f}', f'takes {3 - y:.4f} of old row 2 and {y - 2:.4f} of old row 3')
    g = P['sim14']; near = [g[2][10], g[4][10], g[3][9], g[3][11]]; says(f'({min(near):.2f} to {max(near):.2f})', f'({g[13][0]:.2f})')
    g = P['sim24']; near = [g[4][18], g[6][18], g[5][17], g[5][19]]; says(f'({min(near):.2f} to {max(near):.2f})')
    i = P['interp']; says(f"differ by {i['bil_vs_bic']:.4f} on average", f"average size of {i['mean_abs']:.4f}", '2 \\times 10^{-15}'); check('SciPy', i['maxdiff_scipy'], 2e-15, 1e-15)
    w, h, o, n, z = (f"{r['acc1000']:.2%}" for r in P['acc']); says(f'{h} and {o}, against {w} at 224', f'falls to {n}', f'falls to {z}', '0, 0.5, 1, 1.5 and 2. The values are 0, 2, 4, 5 and 6', '3,925 pictures')
    numbers(s, *SMALL, *SIZES, *SETS, *YEARS, 21843, 18000, 2.3026, 2.9, 38809, 332929, 8.6, 34.9, 110.3, .79, .81, .29, .92, .95, 18, 3.2)
    # ----
    s = 'vit-datasets-and-rivals'; says = page(s); outputs(s)
    says('with mean -1 and variance 10', 'channels 1 and 2 of A form a group')
    a = [1, 3, 9, 9]; m = sum(a) / 4; v = sum((x - m) ** 2 for x in a) / 4; b = [1, 3, -5, -3]; n = sum(b) / 4; u = sum((x - n) ** 2 for x in b) / 4
    says(f'four values is {m} and their variance is {v}', f'$$(1 - {m})/\\sqrt{{{v}}} = {(1 - m) / math.sqrt(v):.3f}$$', f'$$2/\\sqrt{{{u:.0f}}} = {(1 - n) / math.sqrt(u):.3f}$$', f'about {14 / 1.3:.0f} and {303 / 14:.0f} times', f'about {14 / 1.3:.0f} and then {303 / 14:.0f} times', '81 million pictures')
    g = [1, 3, 2, 2]; m = sum(g) / 4; sd = math.sqrt(sum((v - m) ** 2 for v in g) / 4)
    says('1, 3, 2 and 2. The mean is 2', '\\sqrt{(1 + 1 + 0 + 0)/4}', 'channels 1 and 2 of A', f'= {sd:.3f}$$', f'(1 - 2)/{sd:.3f} = {(1 - m) / sd:.3f}', f'(3 - 2)/{sd:.3f} = {(3 - m) / sd:.3f}', '[-1.260, -0.700]', '[0.632, 1.265]', 'The result is -1, 1, -1 and 1', '1.3 million, 14 million and 303 million', 'has 37 breeds', 'has 102 kinds', 'up to 303 million')
    check('31,999 times fewer', 303e6 / 9469, 31999, 1); check('10 to 20 times', 10 < 14 / 1.3 < 303 / 14 < 22, 1, 0)
    numbers(s, 5.5, 12.75, 22, 81, *SMALL, *SIZES, *SETS, *YEARS, 18, 20, 9469, 31999, 37, 102, 152, 88.4, 4.1, 2.1)
    # ----
    s = 'vit-pre-training-recipe'; says = page(s); outputs(s); steps = round(7 * 303e6 / 4096)
    says('w_t = w_{t-1} - \\eta', f'$$0.001 \\times 0.5/\\sqrt{{0.25}} = {.001 * .5 / math.sqrt(.25):.3f}$$', 'm_t = (1 - \\beta_1^t)', 'For step 1 that is $$0.1', 'Dividing by $$1 - \\beta_1^t$$', 'Adam wins 7 of the 10 comparisons')
    says(f'/ 4,096 = {steps:,}', '0.1 \\times 0.5 = 0.05', f'0.001 \\times 0.25 = {.001 * .25:.5f}', '\\hat m_1 = 0.5', '\\hat v_1 = 0.25', f'{300 * 1.28:.0f} million views', 'more than two billion views', 'only 9 million')
    check('507,822', steps - 10000, 507822, 0); check('under 2%', 1e4 / steps, .019, .001); check('almost 11%', 1e4 / (300 * 1.28e6 / 4096), .107, .001); says('under 2%', 'almost 11%', 'remaining 507,822 steps')
    says(*(f'{" or ".join(map(str, e[1]))} on {k}' for k, e in TABLE3.items()), f'weight decay {TABLE3["ImageNet"][2]} and dropout {TABLE3["ImageNet"][3]}', f'smallest of all, {TABLE3["ImageNet-21k"][2]}', 'better in 7 of 10', 'batches of 4,096 pictures', 'warm-up of 10,000 steps')
    w = {'R50': ((77.54, 97.67, 86.07, 91.11, 94.26), (78.24, 97.46, 85.17, 91.00, 92.06)), 'R152x2': ((84.97, 99.06, 92.05, 95.37, 98.62), (84.37, 99.07, 91.06, 94.79, 99.32))}      # Table 7: Adam, SGD
    check('Adam is higher', sum(a > b for A, S in w.values() for a, b in zip(A, S)), 7, 0); [says(f'{sum(v) / 5:.2f}') for p in w.values() for v in p]
    numbers(s, *SMALL, *SIZES, *SETS, *YEARS, 86, 30, 90, .03, 303e6, steps, 507822, 20000, 50, 384, 60, 4.1)
    # ----
    s = 'vit-fine-tuning-recipe'; says = page(s); outputs(s)
    u, w = 0, 1.0; path = []
    for g in (.5, -.1, .3): u = .9 * u + g; w -= .01 * u; path.append((u, w))
    says(f'0.9 \\times 0.5 - 0.1 = {path[1][0]:.2f}', f'g/(1 - 0.9) = {1 / (1 - .9):.0f}g', *(f'{u:.4f}'.rstrip('0') for u, _ in path), 'from 1.0 to 1.0205')
    cos = lambda t: .03 / 2 * (1 + math.cos(math.pi * t / 20000)); says(f'step 10,000 gets {cos(1e4):.3f} and step 15,000 gets {cos(15e3):.4f}', f'\\sqrt{{9 + 16}} = {math.sqrt(25):.0f}', f'\\sqrt{{36 + 64}} = {math.sqrt(100):.0f}', '[0.6]', '[0, 0.8]')
    says(f"{F['clipped']} of the 300 steps", f"ended at {F['final_ema']:.2%}, against {F['final']:.2%}", 'from 10.0% to 98.3%', f"it is {F['hist'][4]['loss']:.4f}", f"{F['n_train']:,} training and {F['n_val']:,} validation", f"{F['steps'] * F['bs']:,} pictures", f"learning rate is {F['lr']}", f"the warm-up {F['warm']} steps", f"factor of {F['ema']}")
    says(f"named {round(1000 * F['curve'][1][1])} of 1,000", f'-\\ln 0.101 = {-math.log(.101):.3f}$$', f'about {.899 / 9:.4f}', f'the loss is only {-math.log(.9):.3f}', f'$$0.45 - 0.6 = {.45 - .6:.2f}$$', f'With the 1,020 training pictures alone it would be {500 * 512 / 1020:.0f} passes')
    check('98.3%', F['curve'][1][1], .983, .0005); check('passes', F['steps'] * F['bs'] / F['n_train'], 1, .02); check('0.0001', 1 - .9999, 1e-4, 1e-12); says('32 × 32 grid of 1,024 patches', f'37 \\times 14', f'37 × 37 = {37 ** 2:,}', 'about 518,000')
    numbers(s, 983, .45, .15, .101, .0999, 2.293, .105, 1020, 251, *SMALL, *SIZES, *SETS, *YEARS, 1992, 512, 518, 1024, 37, 1369, .0001, .9999, .81, 384, 518000, 4096, 70, .06, 24, 9469, 3925, 160, 2.3026, 295, 99.52, 99.57, 36, 64, 4.1, 3.2)
    # ----
    s = 'vit-few-shot-test'; says, K = page(s), J('part3_fewshot'); outputs(s); T = K['tiny']
    says('the new picture (1.5, 0.5) falls on the class-A side', 'scores of +1 for the right class and -1 for')
    a, b, c, d = 7, 5, 5, 15; det = a * d - b * c; inv = [[d / det, -b / det], [-c / det, a / det]]; W = mm(inv, T['XtY'])
    says('\\begin{bmatrix} 7 & 5 \\\\ 5 & 15 \\end{bmatrix}', 'Adding $$\\lambda = 1$$', f'({W[0][0]:.3f}, {W[1][0]:.3f})', f'= {1.5 * W[0][0] + .5 * W[1][0]:.1f}$$ for class A', f'= {W[0][0] + 2 * W[1][0]:.3f}$$, and class B scores {-(W[0][0] + 2 * W[1][0]):.3f}', f'(2 \\cdot 1)/(2^2 + 1) = {2 / 5}', f'it would be {1 / 2}')
    check('W', W[0][0], T['W'][0][0], 1e-9); check('W', W[1][0], T['W'][1][0], 1e-9)
    one, five = (100 * K['grid'][f'pre-logits|1.0|{k}']['mean'] for k in (1, 5))
    says(f'gives {one:.1f}%', f'Five give {five:.1f}%', f"{K['example_scores'][0]:+.2f} for tench", f'we got {one:.1f}% right')
    numbers(s, *SMALL, *SIZES, *SETS, *YEARS, .4, .325, 38, 50, 80, 4.1)
    finish(3)


if __name__ == '__main__': main()
