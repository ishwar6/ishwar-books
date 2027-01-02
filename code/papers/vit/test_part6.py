"""Every worked number and every measured number of Part 6, as in test_part5.py. Run: python test_part6.py [folder with the pages]"""
import math
from test_part5 import J, check, finish, macs, page, softmax


def spread(shifted, n=56):
    """who knows the news after each of six layers, with windows of 7 x 7"""
    know, out = {(24, 24)}, []
    for l in range(6):
        s = 3 if shifted and l % 2 else 0
        hot = {((r + 7 - s) // 7, (c + 7 - s) // 7) for r, c in know}
        know |= {(r, c) for r in range(n) for c in range(n) if ((r + 7 - s) // 7, (c + 7 - s) // 7) in hot}
        out.append(len(know))
    return out


def main():
    # ---- 6.1
    says = page('part-6-impact-and-summary')
    p = softmax([2, 1, 0]); a, b = -math.log(p[0]), -math.log(p[1])
    says(f'{p[0]:.3f}, {p[1]:.3f} and {p[2]:.3f}', f'({a:.3f} + {b:.3f}) = {(a + b) / 2:.3f}', f'loss is only {a:.3f}')
    full, win = (lambda s: 4 * s * s * 96 ** 2 + 2 * s ** 4 * 96), (lambda s: 4 * s * s * 96 ** 2 + 2 * 49 * s * s * 96)
    says(f'56 \\times 56 = {56 * 56:,}', f'costs {full(56) / 1e6:,.0f} million', f'cost {win(56) / 1e6:.0f} million', f'That is {full(56) / win(56):.1f} times less', f'only {full(14) / win(14):.1f} times')
    s = spread(True); says(', '.join(f'{v:,}' for v in s[:-1]) + f' and {s[-1]:,}', f'{spread(False)[-1]} patches know it after six layers')
    says(f'{21743 / 632:.0f} times more'); hot = softmax([20, 10, 0]); says(f'{hot[0]:.3f}, {hot[1]:.3f} and {hot[2]:.3f}')
    q, k = (300, -100, 200, 0), (150, 50, -250, 50); dot = lambda x, y: sum(i * j for i, j in zip(x, y))
    size = lambda v: math.sqrt(dot(v, v)); safe = 2 * dot(q, k) / (size(q) * size(k))      # LayerNorm without centring
    says(f'{dot(q, k):,}' + f' / 2 = {dot(q, k) / 2:,.0f}', f'lengths are {size(q):.1f} and {size(k):.0f}', f'= {safe:.2f}', f'It can never pass {4 / 2:.0f}')
    # ---- 6.2
    says, S = page('vit-learning-without-labels'), J('part6_selfsup')
    says(f'\\ln 8192 = {math.log(8192):.2f}', f'({-math.log(.5):.3f} + {-math.log(.25):.3f})/2 = {-(math.log(.5) + math.log(.25)) / 2:.3f}', f'({.2 ** 2:.2f} + {.1 ** 2:.2f})/2 = {(.2 ** 2 + .1 ** 2) / 2:.3f}')
    x, y = macs(197, 1024, 24, 16), macs(50, 1024, 24, 16); check('MAE, all', x / 1e9, S['mae'][0], 0.001); check('MAE, visible', y / 1e9, S['mae'][1], 0.001)
    says(f"gives {S['mae'][0]:.1f} billion multiply-adds for 196 patches and {S['mae'][1]:.1f} billion for 49", f"That is {S['mae'][2]:.1f} times less")
    says(f'-0.9 \\ln 0.6 - 0.1 \\ln 0.4 = {-.9 * math.log(.6) - .1 * math.log(.4):.3f}', f'0.996 + 0.008 = {.996 + .004 * 2:.3f}')
    M = [[4, 1, 0], [2, 3, 1], [0, 1, 2]]; rows = [-math.log(softmax(r)[i]) for i, r in enumerate(M)]; cols = [-math.log(softmax(c)[i]) for i, c in enumerate(zip(*M))]
    says(f'= {softmax(M[0])[0]:.3f}$$, and its loss is {rows[0]:.3f}', 'rows give ' + f'{rows[0]:.3f}, {rows[1]:.3f} and {rows[2]:.3f}', 'columns give ' + f'{cols[0]:.3f}, {cols[1]:.3f} and {cols[2]:.3f}', f'both means is {(sum(rows) + sum(cols)) / 6:.3f}')
    d, v = S['DINO ViT-S/16'], S['ViT-B/16 with labels']
    says(f"DINO has {d['spread']:.2f} patches and the labelled ViT has {v['spread']:.2f}", f"on {S['tighter']} of the 200", f"would have {S['even']:.2f}", f"gets {S['clip the right names']:.1%} right", f"falls to {S['clip ten made-up words']:.1%}")
    # ---- 6.3
    says, S = page('vit-limits-and-the-paper-on-one-page'), J('part6_limits')
    at = lambda m, px: (lambda r: (100 if max(r) <= 1 else 1) * r[S['sizes'].index(px)])(list(S['small'][m].values()) if isinstance(S['small'][m], dict) else S['small'][m])
    V, R = (lambda px: f"{at('ViT-B/16', px):.1f}%"), (lambda px: f"{at('ResNet-50', px):.1f}%")
    says(f'ViT gets {V(224)} and the ResNet {R(224)}', f'ViT gets {V(56)} and the ResNet {R(56)}', f'it is {V(28)} against {R(28)}', f'about {(56 / 16) ** 2:.0f} patches')
    for px in (224, 384, 1024): n = (px // 16) ** 2; says(f'| {px:,} | {n:,} | {n * n:,} |')
    says(f'grows {1024 / 224:.1f} times and the pairs {(1024 / 224) ** 4:.0f} times', f'gains {87.12 - 76.53:.1f} points')
    p = softmax([1, 0, 0]); says(f'{p[0]:.3f}, {p[1]:.3f} and {p[2]:.3f}', '21.4% on average')
    finish(6)


if __name__ == '__main__':
    main()
