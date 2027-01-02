"""Part 1: worked numbers, program outputs and quoted results. Run: python test_part1.py [folder with the pages]"""
import math
from test_vit_pages import J, TABLE1, TABLE2, TABLE5, check, finish, numbers, outputs, page, softmax

SMALL = range(13)
SIZES = (14, 16, 32, 196, 197, 224, 768, 14 * 14, 224 ** 2, 3 * 224 ** 2, 16 * 16)
SETS = (21, 300, 1.3, 14, 303, 1000, 50000, 19, 100)          # ImageNet-21k, JFT-300M, millions of pictures, classes, VTAB's tasks
YEARS = (1989, 2012, 2015, 2016, 2017, 2018, 2019, 2020, 2021)


def main():
    s = 'part-1-the-big-idea'; says = page(s); outputs(s)
    says(f'14 × 14 = {14 * 14} of them', f'dots, {224 ** 2:,} in all', f'3 × 224 × 224 = {3 * 224 ** 2:,} numbers', f'320 / 16 = {320 // 16}', f'20 \\times 20 = {20 * 20}', f'16 \\times 16 \\times 3 = {16 * 16 * 3}', 'A 224×224 picture gives',
         'about 1.3 million training photos in 1,000 classes, and 50,000 validation photos', f'({3 * 9} for a colour picture)', '60,000 tiny 32×32 pictures in 100 classes, 50,000 of them', '15.3%, against 26.2%', '14 million to 300 million', 'weights that add up to 1')
    numbers(s, *SMALL, *SIZES, *SETS, *YEARS, 15.3, 26.2, 152, 49, 27, 60000, 320, 20, 400, 2010.11929)
    # ----
    s = 'vit-one-picture'; says, P = page(s), J('part1')
    outputs(s, 'top-5 classes: (ViT-B/16)')
    e = [math.exp(x) for x in (3, 1, 0)]; p, q = softmax([3, 1, 0]), softmax([2, 0])
    says(f'e^3 = {e[0]:.3f}', f'e^1 = {e[1]:.3f}', f'together {sum(e):.3f}', f'{p[0]:.3f}, {p[1]:.3f} and {p[2]:.3f}', f'e^2 = {math.exp(2):.2f}', f'together {math.exp(2) + 1:.2f}', f'= {q[0]:.3f}', f'= {q[1]:.3f}')
    r = [[1, 0, 3], [0, 4, 1]]; says('$$(2, 1)$$', f'2 \\cdot (1, 0, 3) + 1 \\cdot (0, 4, 1) = {tuple(2 * a + b for a, b in zip(*r))}', 'scores 3, 1 and 0', 'e^0 = 1', 'makes the sum 1', 'N + 1 = 197', 'P = 16')
    a, b = P['vit']['top5'][0], P['resnet']['top5'][0]
    says(f'with a probability of {a[1]:.0%}', f'in third place, with {P["resnet"]["top5"][2][1]:.4f}', f'{a[0]} with probability {a[1]:.3f}', f'{b[0]} with {b[1]:.3f}', f"{P['resnet']['params'] / 1e6:.1f} million parameters", f"ViT-B/16 {P['vit']['params'] / 1e6:.1f} million", f"{P['picture']['width']}×{P['picture']['height']} pixels")
    numbers(s, *SMALL, *SIZES, *SETS, 640, 480, 94, 86, *(round(x, 3) for x in e), round(sum(e), 3), *(round(x, 3) for x in p + q), .937, .942, 25.6, 86.6, 7.39, 8.39)
    # ----
    s = 'vit-why-patches-not-pixels'; says, C = page(s), J('part1_math')['cost']; outputs(s)
    says(f'197 tokens it has {197 ** 2:,} entries', f'{4 * 197 ** 2 / 1e3:.0f} kB', f'50,176^2 \\approx {50176 ** 2 / 1e9:.1f}', f'{4 * 50176 ** 2 / 1e9:.0f} GB', f'50^2 = {50 ** 2:,}', f'7 \\times 7 = {49}', f'about {197 ** 2 / 2500:.1f} times fewer', f'6 \\times 6 = {36}', f"{C['ratio_cost']:,}")
    says(f'about {12 * 12 * 4 * 50176 ** 2 / 1e9:,.0f} GB for one picture', f'$$(1, 2) \\cdot (3, 4) = 3 + 8 = {1 * 3 + 2 * 4}$$', f'a key of {768 // 12} numbers', f'so {12 * 12} such tables')
    check('65,000 times', round(50176 ** 2 / 197 ** 2, -3), 65000, 0)
    says('213 million parameters', '340 million for BERT-large', '175 billion for GPT-3', '600 billion for GShard', '86 million to 632 million', '3.5 billion', '3.57% error')
    numbers(s, *SMALL, *SIZES, *SETS, *YEARS, 2.5, 155, 1450, 64, 65000, 36, 49, 50, 2500, 15.5, 50176, 101, 152, 3.57, 213, 340, 175, 600, 86, 632, 512, 3.5)
    # ----
    s = 'vit-attention-on-images-before-vit'; says = page(s); outputs(s); n = 64 * 64
    says(f'64×64 = {n:,}', f'| {n:,} | {n * n:,} |', f'64 + 64 = {128} | {n * 128:,}', f'| {7 * 7} | about {round(n * 49, -5):,}', f'112 \\times 112 = {112 ** 2:,}', f'\\approx {112 ** 4 / 1e6:.0f}$$ million', f'and {196 ** 2:,} pairs', f'gives {16 * 16} tokens', f'about {50176 ** 2 / 1e9:.1f} billion', 'patches of 2×2', '14×14×1024 feature map')
    numbers(s, *SMALL, *SIZES, *SETS, *YEARS, 50176, 2.5, 64, n, n * n, 128, n * 128, 49, 200000, 1024, 112, 12544, 157, 38416, 72, 512, 85, 88, 3.1)
    # ----
    s = 'vit-inductive-bias'; says, S = page(s), J('part1_math'); outputs(s)
    says('from 81.28 to 80.73', f'With 7 each, the lead is {86.30 - 84.15:.2f}', '14 passes over the pictures against 7')
    says(f'= {1 / math.sqrt(2):.3f}', *(f'{TABLE2[k][0]:.2f}%' for k in ('ImageNet', 'ReaL', 'CIFAR-100', 'VTAB')))
    k = S['equiv']['kernel']; says(f'1 \\cdot 1 + 2 \\cdot 1 + 1 \\cdot 1 = {sum(r[2] for r in k):.0f}', r'\sum_{u=0}^{2} \sum_{v=0}^{2}', r'(1, 1)$$ it is $$1 / (1 \cdot \sqrt{2})', 'bright 5×5 square on a dark 12×12 picture', f"largest difference is exactly {S['equiv']['max_diff']}", 'A 3×3 filter', '88.55% top-1', 'average of 19 tasks')
    for row in TABLE5.values(): says(f'{row[0]:.2f} and {row[2]:.2f} after')
    i, j = TABLE5['ImageNet'], TABLE5['JFT']
    says(f'({i[0]} against {i[2]})', f'({j[2]} against {j[0]})', f'{j[2] - j[0]:.2f} points ahead', f'with {TABLE1["Huge"][4]} million parameters'); check('the picture moves by 2', S['equiv']['shift'], 2, 0)
    numbers(s, 81.28, 80.73, 2.15, *SMALL, *SIZES, *SETS, .707, *(r[k] for r in TABLE5.values() for k in (0, 2)), *(TABLE2[k][0] for k in ('ImageNet', 'ReaL', 'CIFAR-100', 'VTAB')), 2.97, 4.3, 21000, 18000, 384, 632)
    finish(1)


if __name__ == '__main__': main()
