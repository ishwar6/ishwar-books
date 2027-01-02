"""Figure for Part 11: DeepSeek's reported scores with a 95% range from the number of tasks. Writes results/figs_part11.json."""
import json, math, os
from figlib import svg, text
from common import RESULTS

# DeepSeek-V4.1-Flash-1214 model card: scores of -1017 and -1214; 82 offline OSWorld tasks, 65 THU-ResearchMath problems
ROWS = [('OSWorld V2.1 (computer use), 82 tasks', 82, 74.9, 83.3), ('THU-ResearchMath (private), 65 problems', 65, 42.7, 65.7)]
half = lambda p, n: 1.96 * 100 * math.sqrt(p / 100 * (1 - p / 100) / n)
W, L, R = 780, 130, 740
X = lambda v: L + (v - 20) / 80 * (R - L)
b = []
for t in range(20, 101, 20):
    b += [f'<line class="grid" x1="{X(t):.1f}" y1="34" x2="{X(t):.1f}" y2="262"/>', text(X(t), 284, str(t), 't-tick', 'middle')]
for i, (name, n, *scores) in enumerate(ROWS):
    y = 48 + i * 116
    b.append(text(20, y, name, 't-title'))
    for j, (who, p) in enumerate(zip(('October', 'December'), scores)):
        yy, h, c = y + 30 + j * 34, half(p, n), j + 1
        b += [text(20, yy + 5, who, 't-note'),
              f'<g class="mark"><title>{name}, {who}: {p}, range {p - h:.1f} to {p + h:.1f}</title>'
              f'<line class="l{c}" x1="{X(p - h):.1f}" y1="{yy}" x2="{X(p + h):.1f}" y2="{yy}"/>'
              + ''.join(f'<line class="l{c}" x1="{X(v):.1f}" y1="{yy - 7}" x2="{X(v):.1f}" y2="{yy + 7}"/>' for v in (p - h, p + h))
              + f'<circle class="s{c} ring" cx="{X(p):.1f}" cy="{yy}" r="6"/></g>',
              text(X(p), yy - 11, f'{p}', 't-note', 'middle')]
b.append(text((L + R) / 2, 308, 'score, out of 100 (line = our 95% range)', 't-tick', 'middle'))
json.dump({'noise': svg(W, 320, 'Scores with 95 percent ranges. OSWorld, 82 tasks: October 74.9, December 83.3, and the ranges overlap. THU-ResearchMath, 65 problems: October 42.7, December 65.7, and the ranges only just meet.', b)},
          open(os.path.join(RESULTS, 'figs_part11.json'), 'w'), indent=1)
for name, n, *s in ROWS: print(name, [f'{p} +- {half(p, n):.1f}: {p - half(p, n):.1f} to {p + half(p, n):.1f}' for p in s])
