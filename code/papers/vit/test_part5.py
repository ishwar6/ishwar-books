"""Every worked number and every measured number of Part 5: computed again here (or read from results/), then looked for
on its page. Run: python test_part5.py [folder with the pages]"""
import json, math, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = sys.argv[1] if len(sys.argv) > 1 else f'{HERE}/../../../content/papers/vit'
J = lambda n: json.load(open(f'{HERE}/results/{n}.json'))
done, bad = [0], []


def page(slug):
    raw = open(f'{PAGES}/{slug}.md').read()
    raw = re.sub(r'<svg[\s\S]*?</svg>', '', raw).replace('{,}', ',').replace('−', '-')
    text = re.sub(r'\s+', ' ', re.sub(r'[*`]', '', raw))

    def says(*parts):
        for p in parts:
            done[0] += 1
            if re.sub(r'\s+', ' ', p) not in text: bad.append(f'{slug}: not on the page: {p}')
    return says


def check(name, a, b, tol):
    done[0] += 1
    if abs(a - b) > tol: bad.append(f'{name}: {a} against {b}')


def softmax(v):
    e = [math.exp(x) for x in v]; return [x / sum(e) for x in e]


def macs(N, D, L, P): return L * (12 * N * D * D + 2 * N * N * D) + (N - 1) * P * P * 3 * D


def mm(a, b): return [[sum(x * y for x, y in zip(r, c)) for c in zip(*b)] for r in a]


def finish(part):
    print('\n'.join(bad) if bad else f'part {part}: all {done[0]} checks pass')
    sys.exit(bool(bad))


def main():
    # ---- 5.1
    says, S = page('part-5-scaling-and-inside-vit'), J('part5_scaling')
    b16 = macs(197, 768, 12, 16)
    says(f'12 \\times 5 \\times 16 = {12 * 5 * 16}', f'2 \\times 25 \\times 4 = {2 * 25 * 4}', f'makes {12 * 5 * 16 + 2 * 25 * 4:,}', f'= {2 * b16 / 1e9:.2f}$$ billion FLOPs')
    says(f'{b16 / 1e9:.2f} billion |', f'{196 * 768 * 768 / 1e9:.2f} billion |', f'= {2 * b16 * 3 * 303e6 * 7 / 1e20:.2f} \\times 10^{{20}}$$, or {2 * b16 * 3 * 303e6 * 7 / 1e18:.0f} exaFLOPs')
    says(f'does {12 * 8 * 197 * 768 ** 2 / 1e9:.2f} of the {b16 / 1e9:.2f} billion', f'pairs do {12 * 2 * 197 ** 2 * 768 / 1e9:.2f}')
    check('pairs are 4% of the work', 12 * 2 * 197 ** 2 * 768 / b16, 0.04, 0.005); check('PyTorch', S['forward_gflops'], S['torch_gflops'], 1e-9)
    runs = {(n, e): (o, t) for n, e, o, t in S['runs']}
    check('exact matches with Table 6', sum(round(o) == t for o, t in runs.values()), 4, 0)
    says('Four of the six match exactly', 'off by one exaFLOP', 'four out of 4,262')
    check('B/32', round(runs['ViT-B/32', 7][0]) - 55, 1, 0); check('H/14', 4262 - round(runs['ViT-H/14', 14][0]), 4, 0)
    row = (80.73, 98.61, 90.49, 93.40, 99.27)
    says(*(f'{v:.2f} on' for v in row), f'The mean is {sum(row) / 5:.2f}')
    avg = {(r['name'], r['epochs']): (r['avg5'], r['exa']) for r in S['rows']}
    (a, xa), (b, xb) = avg['ResNet152x1', 7], avg['ResNet152x2', 7]; t = (92.5 - a) / (b - a)
    says(f'{{{92.5:.3f} - {a:.3f}}}{{{b:.3f} - {a:.3f}}} = {t:.3f}', f'{xa} \\times \\left(\\frac{{{xb}}}{{{xa}}}\\right)^{{{t:.3f}}} = {xa * (xb / xa) ** t:.0f}')
    for n, e, price, ratio in S['ratio']:
        if price: says(f'| {n} | {avg[n, e][1]} | {price:,.0f} | {ratio:.1f} |')
        else: says(f'| {n}' + (f', {e} epochs' if 'L/16' in n else '') + f' | {avg[n, e][1]:,} | none reaches {avg[n, e][0]:.2f} |')
    for n, e, gain, more in S['hybrid']:
        says(f"| {n[4:]}, {e} epochs | {avg[n, e][0]:.2f} | {avg[n, e][0] + gain:.2f} | {gain:+.2f} | × {more:.1f} |")
    # ---- 5.2
    says, S = page('vit-shape-speed-and-axial-attention'), J('part5_shape')
    g = {k: (p, m) for k, p, m in S['grow']}
    says(f"grows {g['patch 32 -> 16'][1]:.2f} times", f"to {g['patch 32 -> 16'][0]:.2f} times", f"cost {g['depth 8 -> 64'][1]:.1f} times")
    says(f'6 \\times 768 = {6 * 768:,}', f'about {16 * math.sqrt(6 * 768):,.0f} pixels', f'196 \\times 196 = {196 ** 2:,}', f'196 \\times 28 = {196 * 28:,}')
    ms, mc = S['ms']['ViT-B/16'], S['macs']['ViT-B/16']
    says(f'count by formula grows {mc[4] / mc[2]:.1f} times and our clock says {ms[4] / ms[2]:.1f} times', f'patches grows {1024 / 196:.1f} times, and the number of pairs {(1024 / 196) ** 2:.1f} times')
    check('ResNet-50 is the faster one at every size', all(a < b for a, b in zip(S['ms']['ResNet-50'], ms)), 1, 0)
    says(f"cost {S['blocks'][1][3]:.2f} times"); check('two axial blocks', S['blocks'][1][3], 1.92, 0.01)
    says('6.0 \\times 10^{-8}', f"{S['axial']['reach'][0]} of 16 outputs change")
    # ---- 5.3
    says, S = page('vit-filters-and-positions'), J('part5_positions')
    f = S['filters']; says(f"That left {f['keep28']:.1%} of the differences between the patches", f"would keep {f['best28']:.1%}", f'9 / 14 = {100 * 9 / 14:.0f}\\%', f'{3 * 4 + 4 * 3} / 25 = {24 / 25}', f'4/2 + 1/2 = {4 / 2 + 1 / 2}')
    p = S['pos']['ViT-L/32']; says(f"mean cosine of {p['near']:.2f}", f"column have {p['other']:.2f}")
    none, rest = 61.382, [64.206, 63.964, 64.292, 64.001, 64.046, 64.022, 64.032]
    says(f'gets {none:.2f}%', f'between {min(rest):.2f}% and {max(rest):.2f}%', f'about {rest[0] - none:.1f} points', f'lie within {max(rest) - min(rest):.2f} points')
    (a, b) = (S['shuffle'][k] for k in ('with positions', 'without positions'))
    v = lambda d: [x for x in (d.values() if isinstance(d, dict) else d)]
    nums = [round(100 * x) for x in v(a) + v(b) if x <= 1 and x > 0.01]; check('shuffle', nums == [80, 14, 18, 18], 1, 0); says('from 80% to 14%', '18% in both cases', '2.2 \\times 10^{-5}')
    # ---- 5.4
    says, S = page('vit-where-the-model-looks'), J('part5_attention')
    says(f'0.5 \\times 0 + 0.3 \\times 16 + 0.2 \\times 32 = {0.3 * 16 + 0.2 * 32:.1f}')
    D = S['distance']; low, high = sum(D[:6], []), sum(D[12:], [])
    says(f'reaches {min(D[0]):.1f} pixels and the longest {max(D[0]):.1f}', f'{sum(x < 40 for x in low)} of {len(low)} heads', f'from {min(low):.1f} to {max(low):.1f} pixels', f'from {sum(D[0]) / 16:.1f} pixels in layer 1 to {sum(D[5]) / 16:.1f} in layer 6', f'to {sum(D[23]) / 16:.1f} in layer 24', f"mean distance of {S['even']:.0f} pixels")
    check('no near head in layers 13 to 24', sum(x < 40 for x in high), 0, 0); check('the mean is lowest in layer 6', min(range(24), key=lambda l: sum(D[l])), 5, 0)
    A1, A2 = [[.2, .6, .2], [0, 1, 0], [0, 0, 1]], [[.2, .2, .6], [0, 1, 0], [0, 0, 1]]
    h = lambda A: [[v / 2 + (i == j) / 2 for j, v in enumerate(r)] for i, r in enumerate(A)]; fm = lambda r, d: ', '.join(f'{x:.{d}f}' for x in r)
    R = mm(h(A2), h(A1))[0]
    says(f'({fm(mm(A2, A1)[0], 2)})', f'({fm(h(A2)[0], 1)})', f'({fm(h(A1)[0], 1)})', f'0.6 \\times 0.6 = {R[0]:.2f}', f'0.6 \\times 0.3 + 0.1 \\times 1 = {R[1]:.2f}', f'0.6 \\times 0.1 + 0.3 \\times 1 = {R[2]:.2f}')
    H = S['hide']; says(f"{H['nothing']:.1%} are right", f"and {H['most rollout 50%']:.1%} are left", f"it is {H['random 50%']:.1%}", f"still {H['least rollout 50%']:.1%}", f"only {S['top20']:.0%} of the rollout")
    # ---- 5.5
    says, S = page('vit-masked-patch-prediction'), J('part5_masked')
    step = [v // 32 for v in (200, 120, 40)]; says(f'64 \\times {step[0]} + 8 \\times {step[1]} + {step[2]} = {64 * step[0] + 8 * step[1] + step[2]}', f'64 × 2 + 8 × 2 + 2 = {73 * (90 // 32)}', f'\\ln 512 = {math.log(512):.2f}')
    says(f'({-math.log(.5):.3f} + {-math.log(.25):.3f})/2 = {(-math.log(.5) - math.log(.25)) / 2:.3f}', f'are {1e6 * 4096 / 1e9:.1f} billion looks', f'that is {1e6 * 4096 / 303e6:.1f} rounds')
    m = {k: sum(r[k] for r in S['runs']) / len(S['runs']) for k in ('fill', 'pre', 'scratch', 'long')}
    check('three runs', len(S['runs']), 3, 0); check('the same order in each run', all(r['scratch'] < r['pre'] < r['long'] for r in S['runs']), 1, 0)
    says(f"for {m['fill']:.1%} of the hidden patches", f"from {m['scratch']:.1%} to {m['pre']:.1%}", f"gets {m['long']:.1%}", f"right for {S['guess']:.1%}", '83.97%', '84.15%'); check('a third of the gap', (79.9 - 77.91) / (83.97 - 77.91), 1 / 3, 0.02)
    finish(5)


if __name__ == '__main__':
    main()
