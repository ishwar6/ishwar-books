"""Figures of part2.md. Writes results/figs_part2.json. Numbers: results/o2_*.json."""
import json, math, os
from common import RESULTS, load
from figlib import svg, text, esc, heatmap
F = {}


def chart(label, xs, series, xlab, ylab, yr, yticks, xticks, xlog=False, ylog=False, h=320, fx=lambda v: f'{v:,g}', fy=lambda v: f'{v:g}', dots=True, right=150, marks=()):
    """series: (name, values, colour number). Both axes can grow by factors. marks: (x, y, text, anchor)."""
    w, L, T, B = 720, 64, 34, 50; lx, ly = (math.log10 if xlog else float), (math.log10 if ylog else float)
    X = lambda v: L + (lx(v) - lx(xs[0])) / (lx(xs[-1]) - lx(xs[0])) * (w - L - right); Y = lambda v: T + (h - T - B) * (ly(yr[1]) - ly(min(max(v, yr[0]), yr[1]))) / (ly(yr[1]) - ly(yr[0]))
    b = []
    for t in yticks: b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{w - right}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, fy(t), 't-tick', 'end')]
    for v in xticks: b.append(text(X(v), h - B + 20, fx(v), 't-tick', 'middle'))
    b.append(f'<line class="axis" x1="{L}" y1="{h - B}" x2="{w - right}" y2="{h - B}"/>'); ends = []
    for n, vals, c in series:
        b.append(f'<polyline class="l{c}" points="' + ' '.join(f'{X(x):.1f},{Y(y):.1f}' for x, y in zip(xs, vals)) + '"/>')
        if dots:
            for x, y in zip(xs, vals): b.append(f'<g class="mark"><title>{esc(n)}, {fx(x)}: {y:.3g}</title><circle class="s{c} ring" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4.5"/></g>')
        ends.append([Y(vals[-1]), n, c])
    ends.sort()
    for i in range(1, len(ends)): ends[i][0] = max(ends[i][0], ends[i - 1][0] + 18)
    for y, n, c in ends: b += [f'<rect class="s{c}" x="{w - right + 14}" y="{y - 5:.1f}" width="10" height="10" rx="2"/>', text(w - right + 30, y + 4, n, 't-note')]
    for x, y, s, a in marks: b.append(text(X(x), Y(y), s, 't-note', a))
    b += [text((L + w - right) / 2, h - 10, xlab, 't-tick', 'middle'), text(14, T - 14, ylab, 't-tick')]
    return svg(w, h, label, b)


et = [.01 * 10 ** (i / 20) for i in range(41)]
F['o2_two'] = chart('Two costs against the learning rate. Being slow costs 1 divided by twice the rate. Jumping costs 50 times the rate. The lines cross at 0.1, where the sum is lowest.', et,
    [('too slow', [1 / (2 * e) for e in et], 1), ('jumping', [50 * e for e in et], 2), ('both', [1 / (2 * e) + 50 * e for e in et], 3)], 'learning rate (equal distances are equal factors)', 'cost', (0, 52), (0, 10, 20, 30, 40, 50), (.01, .03, .1, .3, 1), xlog=True, dots=False, marks=[(.1, 15, 'best: 0.1', 'middle')])

A = load('o2_adagrad')['film']; shift = [1, 2, 3, 4, 5]
def film():
    rates = {n: [r[0] for r in A[n]] for n in ('plain', 'momentum 0.9', 'AdaGrad')}; xs = sorted({x for v in rates.values() for x in v}); w, h, L, T, B, R = 720, 330, 64, 34, 50, 150
    X = lambda v: L + (math.log10(v) - math.log10(xs[0])) / (math.log10(xs[-1]) - math.log10(xs[0])) * (w - L - R); Y = lambda v: T + (h - T - B) * (32 - v) / 22
    b = []
    for t in (10, 15, 20, 25, 30): b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{w - R}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, t, 't-tick', 'end')]
    for x in xs: b.append(text(X(x), h - B + 20, f'{x:g}', 't-tick', 'middle'))
    b.append(f'<line class="axis" x1="{L}" y1="{h - B}" x2="{w - R}" y2="{h - B}"/>')
    for k, (n, c) in enumerate((('plain', 2), ('momentum 0.9', 1), ('AdaGrad', 4))):
        b.append(f'<polyline class="l{c}" points="' + ' '.join(f'{X(r[0]):.1f},{Y(r[1]):.1f}' for r in A[n]) + '"/>')
        for r in A[n]: b.append(f'<g class="mark"><title>{n}, rate {r[0]:g}: {r[1]:.1f}% wrong</title><circle class="s{c} ring" cx="{X(r[0]):.1f}" cy="{Y(r[1]):.1f}" r="5"/></g>')
        b += [f'<rect class="s{c}" x="{w - R + 14}" y="{T + 2 + 22 * k}" width="10" height="10" rx="2"/>', text(w - R + 30, T + 11 + 22 * k, n, 't-note')]
    k = min(A['AdaGrad'], key=lambda r: r[1]); b += [text(X(k[0]), Y(k[1]) + 22, f'{k[1]:.1f}%', 't-note', 'middle'), text((L + w - R) / 2, h - 10, 'learning rate (equal distances are equal factors)', 't-tick', 'middle'), text(14, T - 14, '% of new reviews wrong', 't-tick')]
    return svg(w, h, 'Wrong answers on new film reviews for three rules, each at five learning rates. The lowest points: ' + ', '.join(f'{n} {min(r[1] for r in A[n]):.1f}%' for n in rates) + '.', b)
F['o2_film'] = film()

S = load('o2_rmsprop')['sizes']; n = len(S['AdaGrad']); xs = list(range(1, n + 1))
F['o2_forget'] = chart('Step length over 400 steps. At step 101 the slope becomes 100 times smaller. Both step lengths drop. RMSProp climbs back to 1 by about step 250. AdaGrad stays near 0.001.', xs,
    [('AdaGrad', S['AdaGrad'], 4), ('RMSProp 0.9', S['RMSProp, beta 0.9'], 3)], 'step', 'step length (each line is 10 times the last)', (.0008, 5), (.001, .01, .1, 1), (1, 100, 200, 300, 400), ylog=True, dots=False)

b = [[t, (1 - .9 ** t) / math.sqrt(1 - .999 ** t)] for t in sorted({round(10 ** (i / 12)) for i in range(0, 49)})]; xs = [r[0] for r in b]
F['o2_start'] = chart(f'Step length for a steady slope. Without the correction it starts at 3.2, rises to 6.6 at step 12 and is still {(1 - .9 ** 1000) / math.sqrt(1 - .999 ** 1000):.2f} at step 1,000. With it, it is always 1.', xs,
    [('not corrected', [r[1] for r in b], 'x'), ('corrected', [1] * len(b), 3)], 'step (equal distances are equal factors)', 'step length / learning rate', (0, 7), (0, 1, 2, 3, 4, 5, 6, 7), (1, 10, 100, 1000, 10000), xlog=True, dots=False).replace('class="lx"', 'class="l2"').replace('class="sx"', 'class="s2"')

if os.path.exists(os.path.join(RESULTS, 'o2_adamw.json')):
    W = load('o2_adamw'); T2 = W['two']; xs = [0] + [r[0] for r in T2['AdamW']]; col = lambda k, i: [1.] + [r[i] for r in T2[k]]
    F['o2_two_w'] = chart('Two weights over 3,000 steps. Adam with L2: the loud weight ends at 0.97, the quiet one at 0.07. AdamW: both end at 0.74.', xs,
        [('L2, loud', col('Adam with L2', 1), 2), ('L2, quiet', col('Adam with L2', 2), 4), ('AdamW, both', col('AdamW', 1), 3)], 'step', 'weight', (0, 1.02), (0, .25, .5, .75, 1), (0, 1000, 2000, 3000), dots=False)
    G = W['grid']; lo = min(x for g in G.values() for r in g['err'] for x in r)
    def grids():
        b, cw, ch = [], 50, 34
        for k, (name, g) in enumerate(G.items()):
            x0 = 74 + k * 335; b.append(text(x0, 26, name, 't-title'))
            for j, d in enumerate(g['W']): b.append(text(x0 + j * cw + cw / 2, 52, f'{d:g}', 't-tick', 'middle'))
            for i, lr in enumerate(W['LR']):
                if k == 0 or True: b.append(text(x0 - 8, 62 + i * ch + 21, f'{lr:g}', 't-tick', 'end'))
                for j, e in enumerate(g['err'][i]):
                    a = max(0, min(1, 1 - (e - lo) / 4)); best = [i, j] == [W['LR'].index(g['best'][1]), list(g['W']).index(g['best'][2])]
                    b.append(f'<g class="mark"><title>{name}, rate {lr:g}, decay {g["W"][j]:g}: {e:.2f}% wrong</title><rect class="s3" opacity="{.08 + .8 * a * a:.2f}" x="{x0 + j * cw + 1}" y="{62 + i * ch + 1}" width="{cw - 2}" height="{ch - 2}" rx="4"/>' + (f'<rect class="box-on" fill="none" style="fill:none" x="{x0 + j * cw + 1}" y="{62 + i * ch + 1}" width="{cw - 2}" height="{ch - 2}" rx="4"/>' if best else '') + '</g>'); b.append(text(x0 + j * cw + cw / 2, 62 + i * ch + 22, f'{e:.1f}', 't-note', 'middle'))
            b.append(text(x0 + len(g['W']) * cw / 2, 62 + 4 * ch + 20, 'decay', 't-tick', 'middle'))
        b.append(text(14, 52, 'rate', 't-tick')); return svg(720, 232, 'Two tables of wrong answers in percent. Rows are learning rates and columns are decays. Best: ' + ', '.join(f'{n} {g["best"][0]:.1f}%' for n, g in G.items()) + '.', b)
    F['o2_grid'] = grids()

if os.path.exists(os.path.join(RESULTS, 'o2_repairs.json')):
    R = load('o2_repairs'); P = R['ams']; xs = list(range(0, 3001, 3))
    F['o2_ams'] = chart('The weight x over 3,000 steps. Adam rises to plus 1 and stays there. AMSGrad falls to minus 1.', xs, [('Adam', [P['Adam'][i] for i in xs], 2), ('AMSGrad', [P['AMSGrad'][i] for i in xs], 3)], 'step', 'x', (-1.05, 1.05), (-1, -.5, 0, .5, 1), (0, 1000, 2000, 3000), dots=False, right=130)
    from o2_common import rectify
    xs = sorted({6} | {round(10 ** (i / 12)) for i in range(10, 49)}); F['o2_rect'] = chart('The factor of RAdam over 10,000 steps. It starts at step 6, with 0.03. Then 0.05 at step 10, 0.2 at step 100, 0.65 at step 1,000, and 1 at the end.', xs, [('RAdam', [rectify(t)[1] for t in xs], 1)], 'step (equal distances are equal factors)', 'part of the step of Adam', (0, 1.02), (0, .25, .5, .75, 1), (10, 100, 1000, 10000), xlog=True, dots=False, right=120)

if os.path.exists(os.path.join(RESULTS, 'o2_adam.json')):
    Q = load('o2_adam')['lm']; cs = {'plain': 2, 'momentum 0.9': 1, 'RMSProp': 3, 'Adam': 4}; cur = {k: min(v['rows'], key=lambda r: r[1])[2] for k, v in Q.items()}; xs = [p[0] for p in cur['Adam']][1:]
    F['o2_lm'] = chart('Loss of a small language model on new text over 1,000 steps, each rule at its best rate. At the end: ' + ', '.join(f'{k} {v[-1][1]:.2f}' for k, v in cur.items()) + '.', xs, [(k, [p[1] for p in v][1:], cs[k]) for k, v in cur.items()], 'step', 'loss on new text', (1.5, 3.5), (1.5, 2, 2.5, 3, 3.5), xs[1::2], right=160)
json.dump(F, open(os.path.join(RESULTS, 'figs_part2.json'), 'w'), indent=1); print({k: len(v) for k, v in F.items()})
