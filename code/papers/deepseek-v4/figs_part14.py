"""Figures for Part 14. Writes results/figs_part14.json. CSS classes only. Numbers: Figure 11 and Tables 8, 9, 11 to 14."""
import json, os
from figlib import svg, text, box, bar_path

HERE = os.path.dirname(os.path.abspath(__file__))


def wins():
    R = [('daily writing', 1986, 103, 1081), ('creative: wishes', 1703, 15, 1119), ('creative: quality', 2198, 5, 634), ('hard writing', 90, 4, 102), ('search', 269, 588, 99), ('office, Max', 53, 10, 37)]; X = 4.4     # the last row: percentages from Figure 11, the paper prints no counts
    b = [text(20, 28, 'V4-Pro: won, tied, lost (percent)', 't-title')]
    for i, (n, w, t, l) in enumerate(R):
        y = 46 + i * 42; s = w + t + l; x = 190.0; b.append(text(20, y + 20, n, 't-strong'))
        for v, c in ((w, 'box-1'), (t, 'box'), (l, 'box-2')):
            p = 100 * v / s; b.append(box(round(x, 1), y, round(max(2, p * X - 2), 1), 30, c, 4))
            if p > 5: b.append(text(round(x + p * X / 2, 1), y + 15, f'{p:.0f}', 't-node', 'middle'))
            x += p * X
    b.append(text(190, 314, 'blue: won   grey: tied   orange: lost', 't-note'))
    return svg(720, 328, 'Six bars. Daily writing 63 won and 34 lost. Creative writing, following the wishes: 60 and 39. Creative writing, quality: 77 and 22. Hard writing 46 and 52. Search 28 won, 62 tied, 10 lost. Office work, both models in Max mode: 53 won, 10 tied, 37 lost.', b)


def code():
    b = [text(20, 28, 'Solved coding tasks of 30, worked out from the percentages', 't-title')]
    for i, (n, v) in enumerate((('Haiku 4.5', 4), ('Sonnet 4.5', 14), ('V4-Pro-Max', 20), ('Opus 4.5', 21), ('Opus 4.5, thinking', 22), ('Opus 4.6, thinking', 24))):
        y = 46 + i * 34; b += [text(20, y + 17, n, 't-strong'), f'<path class="{"s1" if n == "V4-Pro-Max" else "s4"}" d="{bar_path(210, y, v * 18, 24, True)}"/>', text(222 + v * 18, y + 17, str(v), 't-strong')]
    return svg(720, 262, 'Bars, worked out from the percentages: Haiku 4.5 solved 4, Sonnet 4.5 14, V4-Pro-Max 20, Opus 4.5 21, Opus 4.5 with thinking 22, Opus 4.6 with thinking 24.', b)


json.dump({'wins': wins(), 'code': code()}, open(os.path.join(HERE, 'results', 'figs_part14.json'), 'w'), indent=1)
print('2 figures')
