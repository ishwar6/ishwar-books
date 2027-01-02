"""The summary page: each worked number, quoted result and measured number. Run: python test_summary.py [folder with the pages]"""
import math
from test_vit_pages import J, TABLE1, TABLE2, TABLE5, check, finish, numbers, page, softmax


def main():
    s = 'vit-the-whole-paper-on-one-page'; says = page(s); n, px = 224 * 224 // 16 ** 2, 224 * 224
    says(f'20 \\times 20 = {20 * 20}$$ pairs', f'the list has {px:,} items', f'{px:,}^2$$, about {px ** 2 / 1e9:.1f} billion', f'fills {4 * px ** 2 / 1e9:.0f} GB', f'\\frac{{224 \\cdot 224}}{{16^2}} = {n}', f'196^2 = {n * n:,}', f'16 \\cdot 16 \\cdot 3 = {16 * 16 * 3}', f'9 + 8 - 1 - 2 = {9 + 8 - 1 - 2}', 'patches of side $$P$$', '(9, 8, 1, 2)', '(1, 1, -1, -1)')
    says('$$(3, 5)$$ and the position $$(-1, 1)$$ give $$(2, 6)$$', f'197 rows of 768', '(2, 6)$$ and the block says $$(0.5, -1)$$, the result is $$(2.5, 5)', 'place 15 lies below place 1'); check('below', 1 + 14, 15, 0)
    e = [math.exp(v) for v in (2, 1, 0)]; p = softmax([2, 1, 0]); says(f'e = {math.e:.3f}', f'{e[0]:.3f}, {e[1]:.3f} and 1', f'together {sum(e):.3f}', f'weights are {p[0]:.3f}, {p[1]:.3f} and {p[2]:.3f}', 'the scores are 16, 8 and 0', 'they are 2, 1 and 0', f'\\sqrt{{64}} = {math.sqrt(64):.0f}', f'0.665 \\cdot 10 + 0.245 \\cdot 4 + 0.090 \\cdot 0 = {.665 * 10 + .245 * 4:.2f}$$', f'here {768 // 12}', '5 pictures per class', f'197^2 = {197 ** 2:,}', f'12 \\cdot 64 = {12 * 64}', 'the lead is %.2f points' % (86.30 - 84.15), 'reached 85.30%, for 230 core-days', '14 passes over the pictures, against 7')
    says('reached 61.4%, and with them about 64.2%', '12 such heads', '12 such layers and about 86 million weights', f"probability {J('part1')['vit']['top5'][0][1]:.3f}", '14 million pictures, or JFT-300M with 303 million', f'\\ln 10 = {math.log(10):.3f}'); check('61.4', 61.382, 61.4, .05); check('64.2', 64.206, 64.2, .05)
    F, P = J('part3_finetune'), J('part3_posemb')['acc']
    says(f"first loss was {F['step0']['loss']:.3f}", f"named {F['curve'][1][1]:.1%} of 1,000 test pictures", 'After 5 small steps', f'24 \\times 24 = {24 * 24}', 'from 14 × 14 places to 24 × 24', f"At 224 pixels it had {P[0]['acc1000']:.1%}", f"At 384 pixels it had {P[1]['acc1000']:.1%}", f"and {P[3]['acc1000']:.1%} with the table stretched as a plain list", '384 × 384')
    a, b, c = TABLE5['ImageNet'], TABLE5['JFT'], TABLE2; says(f'{a[2]}% against {a[0]}%', f'{b[2]} - {b[0]} = {b[2] - b[0]:.2f}$$ points', 'With 1.3 million pictures, the large', 'With 9 million pictures, the CNN wins. With 90 million or more', '9 million')
    for k, name in (('ImageNet', 'ImageNet, 1,000 classes'), ('CIFAR-100', 'CIFAR-100, tiny pictures'), ('VTAB', 'VTAB, mean of 19 small tasks')): says(f'| {name} | {c[k][0]:.2f}% | {c[k][1]:.2f}% | {c[k][3]:.2f}% |')
    w = [round(1000 * v) for v in c['core-days']]; says(f'| {w[0]:,} | {w[1]:,} | {w[3]:,} |', f'{w[3]:,} / {w[0]:,} = {w[3] / w[0]:.1f}$$ times', f'with {w[3] / w[0]:.1f} times less work', f"is {c['ImageNet'][0] - c['ImageNet'][3]:.2f} points above BiT-L, and ViT-L/16 only {c['ImageNet'][1] - c['ImageNet'][3]:.2f}", f"had {c['ImageNet'][4]}% on ImageNet, for {w[4]:,} core-days", f"with {TABLE1['Huge'][4]} million weights", f"reached {c['ImageNet'][0]}% on ImageNet", 'patches of 14 × 14')
    says('about 2 to 4 times less computing', 'finds about 2 to 4 times', '4 times as many patches and about 16 times as many pairs', 'reached 79.9% on ImageNet', '2 points better', '4 points behind', '38,416 pairs of patches in place of 2.5 billion', 'pixels that is 2.5 billion pairs', f'With 196 patches it is {196 ** 2:,}', f'320/16 = {320 // 16}', f'400$$ patches and {401} tokens', f'401^2 = {401 ** 2:,}', 'behind the base one after 1.3 million pictures, and ahead after 303 million', 'becomes 196 patches', 'list of 197 tokens', 'With 14 million it catches up. With 303 million')
    numbers(s, 7.63, 38809, 2.15, 85.30, 230, 3925, 83.1, *range(1, 13), 0, 14, 15, 16, 19, 20, 21, 24, 32, 196, 197, 224, 300, 303, 384, 400, 401, 768, 1000, 2020, .5, 1.3, 2.5, px, n * n, *(round(v, 3) for v in e + p), 2.718, 11.107, 61.4, 64.2, 64, 86, .937, 2.303, 98.3, 576, 84.8, 48.4, a[2], a[0], b[2], b[0], 2.97, 90, *(c[k][i] for k in ('ImageNet', 'CIFAR-100', 'VTAB') for i in (0, 1, 3)), *w, 1.01, .22, 88.4, 632, 79.9, 320, 401 ** 2, 2000, 100)
    finish('s')


if __name__ == '__main__': main()
