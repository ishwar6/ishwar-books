"""The chart of the one-page summary: Figure 9 of the paper (MRCR, 8 needles). Writes results/figs_summary.json. CSS classes only, no colours."""
import json, os
from figlib import svg, text

HERE = os.path.dirname(os.path.abspath(__file__))
LENGTHS = ['8k', '16k', '32k', '64k', '128k', '256k', '512k', '1024k']
PRO = [0.90, 0.85, 0.94, 0.90, 0.92, 0.82, 0.66, 0.59]
FLASH = [0.91, 0.84, 0.87, 0.85, 0.87, 0.76, 0.60, 0.49]


def mrcr():
    X, Y = lambda i: 62 + i * 76, lambda v: 270 - v * 200
    b = [text(20, 24, 'How well does V4 repeat the right passage?', 't-title'),
         '<circle class="s1" cx="68" cy="46" r="6"/>', text(80, 51, 'V4-Pro-Max'), '<circle class="s2" cx="200" cy="46" r="6"/>', text(212, 51, 'V4-Flash-Max')]
    for v in (0, .2, .4, .6, .8, 1):
        b += [f'<line class="grid" x1="48" y1="{Y(v):.0f}" x2="608" y2="{Y(v):.0f}"/>', text(40, Y(v) + 5, f'{v:g}', 't-tick', 'end')]
    for i, l in enumerate(LENGTHS):
        b.append(text(X(i), 290, l, 't-tick', 'middle'))
    b.append(text(328, 312, 'length of the text, in tokens', 't-note', 'middle'))
    for name, vals, k in (('V4-Flash-Max', FLASH, 2), ('V4-Pro-Max', PRO, 1)):
        b.append(f'<polyline class="l{k}" fill="none" points="{" ".join(f"{X(i)},{Y(v):.1f}" for i, v in enumerate(vals))}"/>')
        b += [f'<g class="mark"><title>{name}, {LENGTHS[i]}: {v:.2f}</title><circle class="s{k} ring" cx="{X(i)}" cy="{Y(v):.1f}" r="6"/></g>' for i, v in enumerate(vals)]
        b.append(text(X(7) + 14, Y(vals[-1]) + 5, f'{vals[-1]:.2f}', 't-strong'))
    return svg(660, 322, 'Two lines over eight lengths. ' + ' '.join(f'{l}: Pro {p:.2f}, Flash {f:.2f}.' for l, p, f in zip(LENGTHS, PRO, FLASH)), b)


if __name__ == '__main__':
    json.dump({'mrcr': mrcr()}, open(os.path.join(HERE, 'results', 'figs_summary.json'), 'w'), indent=1)
    print('1 figure')
