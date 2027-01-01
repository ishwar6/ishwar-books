"""Read two plots of the long version (arXiv v2) with numbers, for Part 5: Figure 7 (the language reward ablation, on
DeepSeek-R1-Distill-Qwen-7B) and Figure 6 (reward hacking). Both are vector drawings, so the PDF holds every point.
Also checks the sums of Table 5 (the 800k samples)."""
import os
import numpy as np
import pymupdf
import common

log = common.Log('r1_part5_plots')
D = pymupdf.open(os.path.expanduser('~/.cache/papers/2501.12948.pdf'))


def axis(p0, v0, p1, v1):
    return lambda p: v0 + (p - p0) / (p1 - p0) * (v1 - v0)


def curves(page, n, open_only=True):
    out = []
    for x in D[page].get_drawings():
        if x['fill'] is None and len(x['items']) == n:
            it = x['items']
            out.append((tuple(round(c, 1) for c in x['color']), [(q.x, q.y) for q in [it[0][1]] + [i[2] for i in it]]))
    return out


# Figure 7 (page 37): blue = with the language reward, green = without it. Three panels, 50 points each.
panels = [('language consistency', axis(84.2217, 0, 213.3417, 5000), axis(416.5347, .86, 304.4008, 1.00)),
          ('LiveCodeBench pass@1', axis(235.6493, 0, 364.7693, 5000), axis(404.9637, .38, 314.0760, .50)),
          ('AIME accuracy', axis(387.0768, 0, 516.1968, 5000), axis(406.4655, .45, 311.2707, .625))]
C = curves(36, 49)
save = {}
log('long version, Figure 7: 50 points for each line, steps 100 to 5,000')
for (name, X, Y), pair in zip(panels, [C[0:2], C[2:4], C[4:6]]):
    for colour, pts in pair:
        who = 'with' if colour == (0, 0, 1) else 'without'
        a = np.array([(X(x), Y(y)) for x, y in pts])
        save[f'{name} {who}'] = a.round(4).tolist()
        log(f'  {name:22s} {who:8s} first {a[0, 1]:.3f} (step {a[0, 0]:.0f}), last {a[-1, 1]:.3f} (step {a[-1, 0]:.0f}), '
            f'mean of the last 10 points {a[-10:, 1].mean():.3f}, mean of all 50 {a[:, 1].mean():.3f}')

# Figure 6 (page 36): blue points = reward (left axis), red points = pass@1 on CodeForces (right axis)
X, L, R = axis(123.77, 0, 470.02, 700), axis(525.99, 3.00, 260.0, 5.00), axis(510.3, .28, 260.0, .36)
rew = [(X(x), L(y)) for x, y in curves(35, 69)[0][1]]
perf = [(X(x), R(y)) for x, y in curves(35, 12)[0][1]]
log('long version, Figure 6, pass@1: ' + ', '.join(f'{s:.0f}: {v:.3f}' for s, v in perf))
r = np.array(rew)
log(f'  reward: mean of the first 10 points {r[:10, 1].mean():.2f}, mean of the last 10 points {r[-10:, 1].mean():.2f} ({len(r)} points)')
save['fig6 reward'], save['fig6 perf'] = rew, perf

T5 = dict(Math=(395285, 6094.2), Code=(211129, 7435.7), STEM=(10124, 4928.8), Logic=(10395, 2739.0), General=(177812, 1419.8))
n = sum(a for a, _ in T5.values()); tok = sum(a * b for a, b in T5.values())
reason = n - T5['General'][0]
log(f"Table 5: total {n:,} samples, mean {tok / n:.1f} tokens; the four reasoning domains {reason:,}, general {T5['General'][0]:,}; "
    f"maths and code {100 * (395285 + 211129) / n:.1f}% of the samples")
log(f"  tokens: {tok / 1e9:.2f} billion in one pass; general is {100 * T5['General'][0] / n:.1f}% of the samples but {100 * T5['General'][0] * 1419.8 / tok:.1f}% of the tokens")
save['table5'] = dict(total=n, mean=tok / n, reasoning=reason, tokens=tok)
common.save('r1_part5_plots', save)
