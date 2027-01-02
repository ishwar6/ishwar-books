"""Part 4: the tables of the paper computed again, and our two experiments. Run: python test_part4.py [folder with the pages]"""
import math
from test_vit_pages import J, TABLE2, TABLE5, check, finish, numbers, outputs, page
from test_part1 import SETS, SIZES, SMALL, YEARS

ROWS = [k for k in TABLE2 if k != 'core-days']


def main():
    T, cost = J('part4_tables'), TABLE2['core-days']
    s = 'part-4-results'; says = page(s); outputs(s)
    for k in ROWS:                                                                      # the log on the page, from Table 2
        h, l, i, b = TABLE2[k][:4]; says(f'{100 - b:.2f} -> {100 - h:.2f}: {(h - b) / (100 - b):.0%} fewer errors', f'{l:.2f} - {b:.2f} = {l - b:+.2f}')
    wins = sum(TABLE2[k][1] > TABLE2[k][3] for k in ROWS); check('wins', wins, 5, 0); check('best rows of H/14', sum(TABLE2[k][0] == max(TABLE2[k]) for k in ROWS), 6, 0); says('5 wins, 1 tie, and one row 0.01 lower', 'best in 6 of 7 rows')
    says(f'{cost[3] / cost[0]:.1f} times less than BiT-L', f'{cost[4] / cost[0]:.1f} times less than Noisy Student', f'for {cost[3] / cost[1]:.1f} times less work', f"{TABLE2['ImageNet'][3] - TABLE2['ImageNet'][2]:.2f} points below BiT-L, for {cost[2]}k core-days against {cost[3]}k", f'BiT-L would take {cost[3] * 1000 / 8:,.0f} days', f'on JFT would take {cost[1] * 1000 / 8:.0f} days', f'needs {cost[0]}k core-days')
    for k, name in (('VTAB', 'VTAB'), ('ImageNet', 'ImageNet'), ('CIFAR-100', 'CIFAR-100'), ('CIFAR-10', 'CIFAR-10'), ('Flowers', 'Flowers')): says(f'{name} ({TABLE2[k][0] - TABLE2[k][1]:+.2f})')
    e = [(TABLE2[k][0] - TABLE2[k][3]) / (100 - TABLE2[k][3]) for k in ROWS]; says(f'makes {min(e):.0%} to {max(e):.0%} fewer', f'(6.3 - 5.0)/6.3 = {1.3 / 6.3:.2f}', f'(2.0 - 1.5)/2.0 = {.5 / 2:.0%}'.replace('%', '\\%'), '4 \\times 10 = 40', f'8 \\times 30 = {240}$$ core-days', 'average is 88.55%', f"with {TABLE2['ImageNet'][0]}% on ImageNet", f"reaches {TABLE2['ImageNet'][2]:.2f}% on ImageNet", 'the errors are 0.63% and 0.50%', '99.37% and 99.50%', 'about 0.04 points', 'spread by 1.70 points')
    numbers(s, 81, *SMALL, *SIZES, *SETS, *YEARS, 24, 152, 87.5, 76.3, 88.4, 40, 88.55, .04, 99.5, 6.3, .21, 85.3, 98, 98.5, 1.5, 25, 60, 4.2, 4.3, 4.4)
    # ----
    s = 'vit-reading-the-scores'; says, P, O = page(s), J('part4_top5'), T['objectnet']; outputs(s)
    L = P['ViT-L/16']; says(f"on {L['n_top1_wrong']} pictures. In {L['n_saved_by_top5']} of them", f"{L['n_saved_by_top5']} of {L['n_top1_wrong']} top-1"); check('top-1', 100 * (1 - L['n_top1_wrong'] / 3925), L['top1'], .006); check('top-5', 100 * (1 - (L['n_top1_wrong'] - L['n_saved_by_top5']) / 3925), L['top5'], .006)
    t, u = TABLE2['ImageNet'], TABLE5; d = (t[0] - u['JFT'][4], t[1] - u['JFT'][2], t[2] - u['ImageNet-21k'][2])
    says(f'worth {d[0]:.2f} and {d[1]:.2f} points for the JFT models, and {d[2]:.2f}', f"({u['JFT'][4]} against {t[3]})", f'the {t[4]} of Noisy Student', f'scores 88.55%', f"{t[0]}%, {u['JFT'][4]}%, {TABLE2['ReaL'][0]}% and {O['top1']}%", f"leads, with {TABLE2['ReaL'][0]}%", f"rise: {TABLE2['ReaL'][0]}%", f"from {t[0]}% to {O['top1']}%", f'add {d[0]:.2f} points', f"{t[0] - O['top1']:.2f} points lower", f"ahead by {O['top1'] - O['bit_top1']:.1f} points top-1 ({O['top1']} against {O['bit_top1']}) and {O['top5'] - O['bit_top5']:.1f} points top-5")
    says(f"still {O['top1'] - O['bit_top1']:.1f} points above", f'1/(1 - 0.9999) = {1 / (1 - .9999):,.0f}', '800/1,000 = 80\\%', '(800 + 150)/1,000 = 95\\%', '50,000 validation pictures'); says(f'R50x1 gains {37.6 - 30.8:.1f} points', f'R152x4 gains {58.7 - 36.0:.1f}')
    says('the 3,163 pictures that got no valid label', '3,791 of our 3,925 pictures')    # 50,000 - 46,837 in the ReaL paper; file names in Imagenette
    numbers(s, 3163, 3791, *SMALL, *SIZES, *SETS, *YEARS, 90.72, 160, .9999, .0001, 10000, 87.54, 88.4, 40, 45, 113, 200, 150, 800, 95)
    # ----
    s = 'vit-vtab-nineteen-tasks'; says, V = page(s), T['vtab']; outputs(s)
    h, l, i = (V[k]['groups'] for k in ('ViT-H/14 (JFT)', 'ViT-L/16 (JFT)', 'ViT-L/16 (I21k)')); S = 'Structured'
    says(f"averages {h['Natural']:.1f}, {h['Specialized']:.1f} and {h[S]:.1f}", f'from {i[S]:.1f} to {l[S]:.1f}, by {l[S] - i[S]:.1f} points', f'from {l[S]:.1f} to {h[S]:.1f}, by 2.0 points', f'adds {l[S] - i[S]:.1f} points', 'average of 77.63', f'The average is {(99.7 + 33.2) / 2:.0f}', 'gets 99.7 points in botany and 33.2', 'from 33.2 to 99.7'); check('2.0', h[S] - l[S], 2.0, .08)
    gap = dict(T['vtab_gap_top'] + T['vtab_gap_bottom']); says(f"gains {gap['Clevr-Count']} points", f"gains only {gap['Flowers102']}", f"loses {-gap['dSpr-Ori']}", 'from 70 to 75.67, a gain of 5.67', '15/3 = 5'); check('75.67', (91 + 81 + 55) / 3, 75.67, .005); check('70', (90 + 80 + 40) / 3, 70, 0)
    says(f'{65.0 - 57.5:.1f} points, against {86.7 - 83.3:.1f} for Natural and {87.0 - 84.7:.1f} for Specialized')
    numbers(s, 7.5, 3.4, 2.3, *SMALL, *SIZES, *SETS, *YEARS, 99.7, 66, 65, 70, 80, 50, 99.3, 5.5, 90, 40, 91, 81, 55, 75.67, 5.67, 15)
    # ----
    s = 'vit-how-much-data'; says = page(s); outputs(s); d = {k: v[2] - v[0] for k, v in TABLE5.items()}
    says(f"is {-d['ImageNet']:.2f} points below ViT-B/16", f"it is {d['ImageNet-21k']:.2f} above, and after JFT-300M {d['JFT']:.2f} above", 'wins by 3 points', f"gains {TABLE5['JFT'][0] - TABLE5['ImageNet'][0]:.2f} points and ViT-L/16 gains {TABLE5['JFT'][2] - TABLE5['ImageNet'][2]:.2f}", f"({TABLE5['ImageNet-21k'][4]} against {TABLE5['ImageNet-21k'][2]})")
    names = ('ViT-B/16', 'ViT-B/32', 'ViT-L/16', 'ViT-L/32', 'ViT-H/14')
    for v in TABLE5.values(): says(' > '.join(n for _, n in sorted(zip(v, names), reverse=True)))
    says(f'({1 - .1 + .1 / 4:.3f}, {.1 / 4:.3f}, {.1 / 4:.3f}, {.1 / 4:.3f})', f'1 - 0.2 + 0.02 = {1 - .2 + .02:.2f}', 'For $$K = 4$$ and', 'with $$K = 10$$ and', '0.82 + 9 \\times 0.02 = 1', '9, 30, 90 and 303 million', 'between 9 and 90 million', 'win with 90 million or more', 'on 1.3 million pictures')
    says(f'86.30 - 84.15 = {86.30 - 84.15:.2f} points', f'({86.30 - 84.15:.2f} with equally long training)', f'about {783 / 563:.1f} times as much as its ResNet', f'about {(91.87 - 90.49 + 94.04 - 92.52) / 2:.1f} points behind')    # Tables 5 and 6
    numbers(s, 1.5, 86.30, 2.15, 1.4, *SMALL, *SIZES, *SETS, *YEARS, .1, .925, .025, 384, 30, 90, 50, .2, .02, .82, 4.3)
    # ----
    s = 'vit-two-experiments'; says, R, F = page(s), J('part4_scratch')['runs'], J('part4_fewshot'); outputs(s)
    gap = {k: R[k]['resnet'] - R[k]['vit'] for k in R}; says(f'by {min(gap.values()):.1f} to {max(gap.values()):.1f} points', f"ViT gets {R['1000']['vit']:.1f}% and the ResNet {R['1000']['resnet']:.1f}%", f"ViT gains {R['50000']['vit'] - R['1000']['vit']:.1f} points and the ResNet {R['50000']['resnet'] - R['1000']['resnet']:.1f}", f'million, {9e6 / 50000:.0f} times more', f'is {9e6 / 50000:.0f} times larger', f'only about {2500 * 128 / 50000:.0f} passes', '2,500 steps of 128 pictures', 'test every 250 steps', 'use 5,000 of')
    C, D = F['CIFAR-100'], F['Oxford-IIIT Pets']; A = lambda X, m, k: f"{X[m]['acc'][str(k)][0]:.1f}"; r = 'ResNet-50 (ImageNet-1k)'
    for X in (C, D):
        for m in X: says(' '.join('%.1f ± %.1f' % tuple(X[m]['acc'][k]) for k in ('1', '2', '5', '10')))
    v = [C[m]['acc']['10'][0] for m in C if 'ViT' in m]
    says(f"names {A(C, 'ViT-L/16', 1)}% of the CIFAR-100", f"ten it reaches {A(C, 'ViT-L/16', 10)}%", f'score {min(v):.1f}% to {max(v):.1f}%, the two ResNets {A(C, "BiT R50x1", 10)}% and {A(C, r, 10)}%', f'leads with {A(D, r, 10)}%', f"follow with {A(D, 'ViT-B/16', 10)}%", f"{A(C, 'ViT-H/14', 10)}% against {A(C, 'ViT-L/16', 10)}% on CIFAR-100", f"ViT-B/32 ({A(C, 'ViT-B/32', 10)}%) is level with ViT-B/16 ({A(C, 'ViT-B/16', 10)}%)", f"reaches {A(C, 'ViT-L/16', 1)}% on CIFAR-100", f"and {A(C, 'ViT-L/16', 10)}% from ten", f"gives {TABLE2['CIFAR-100'][2]}%", f"At least {len(F['pets_in_imagenet1k'])} of the 37", f'5 \\times 37 = {185}', f'5 \\times 100 = {500}', '1,000 and 1,110 pictures', 'We used 1,000', 'where guessing gives 1%', 'lies above 9 million')
    says('93.82 against 93.44')    # Table 5, CIFAR-100
    numbers(s, 21000, 93.82, 93.44, *SMALL, *SIZES, *SETS, 180, 37, 38, 39, 1110, 93.25, 85.13, 85.15, 91.97, 91.67, 185, 500, 250, 20, 5000, 20)
    finish(4)


if __name__ == '__main__': main()
