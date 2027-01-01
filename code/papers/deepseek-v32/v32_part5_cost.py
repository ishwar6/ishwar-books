"""Part 5b: from the curves of Figure 3 to speeds, slopes and whole prompts.
The corner points come from the PDF's own vector lines (code/deepseek/part5_fig3_read.py, results/part5_fig3.json)."""
import json, os
from common import HERE, Log, save

log = Log('v32_part5_cost')
F = json.load(open(os.path.join(HERE, '..', '..', 'deepseek', 'results', 'part5_fig3.json')))
L, K, READ, READ_MHA, LOOK = 131072, 2048, 139264, 40960, 8192


def at(curve, x):
    """The cost at position x, on the straight piece between two corners."""
    x = min(max(x, curve[0][0]), curve[-1][0])
    for (xa, ya), (xb, yb) in zip(curve, curve[1:]):
        if xa <= x <= xb:
            return ya + (yb - ya) * (x - xa) / (xb - xa)


def average(curve, n):
    """The mean cost of the tokens 0 .. n: the area under the line, divided by n."""
    return sum(at(curve, (i + 0.5) * n / 4096) for i in range(4096)) / 4096


log('-- dollars per million tokens -> tokens per second of one GPU, at 2 dollars an hour')
rows = {}
for panel in ('prefill', 'decode'):
    t, s = F[panel]['V3.1-Terminus'], F[panel]['V3.2']
    for name, c in (('V3.1-Terminus', t), ('V3.2', s)):
        usd = at(c, L)
        log(f'{panel:<8}{name:<14} at 128K: ${usd:.3f} -> {2 / 3600 / usd * 1e6:>6,.0f} tokens a second')
    rows[panel] = {str(n): [average(t, n), average(s, n)] for n in (4096, 8192, 32768, L)}

log()
log('-- one token at the end is not the whole text: mean cost over all its tokens')
for panel in ('prefill', 'decode'):
    for n, (a, b) in rows[panel].items():
        log(f'{panel:<8}{int(n):>8,} tokens: V3.1-Terminus ${a:.3f}, V3.2 ${b:.3f}, cost ratio {a / b:.2f}')

log()
log('-- steepness of the lines: dollars per million tokens, for each 1,000 places further')
steep = {}
for panel in ('prefill', 'decode'):
    t, s = F[panel]['V3.1-Terminus'], F[panel]['V3.2']
    sl = lambda p, q: (q[1] - p[1]) / (q[0] - p[0]) * 1000
    a, b, c = sl(t[0], t[-1]), sl(s[0], s[1]), sl(s[1], s[-1])
    full = READ_MHA if panel == 'prefill' else READ
    log(f'{panel:<8} V3.1-Terminus {a:.5f} | V3.2 before the bend {b:.5f}, after {c:.5f}')
    log(f'         before the bend: {b / a:.2f} times as steep (our count {(full + LOOK) / full:.2f})'
        f' | after: {a / c:.1f} times flatter (our count {full / LOOK:.0f})')
    steep[panel] = [a, b, c, s[1][0]]
save('v32_part5_cost', {'mean': rows, 'steep': steep})
