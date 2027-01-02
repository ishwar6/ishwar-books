"""Figures for Part 11. Writes results/figs_part11.json. CSS classes only. Numbers: the example by hand and results/v4_part11_kl.json."""
import json, os
from figlib import svg, text, bar_path

HERE = os.path.dirname(os.path.abspath(__file__)); d = json.load(open(os.path.join(HERE, 'results', 'v4_part11_kl.json')))


def words():
    b = [text(20, 28, 'How likely is the next word?', 't-title')]
    for i, (w, p, q) in enumerate((('cat', .5, .7), ('dog', .3, .2), ('bird', .2, .1))):
        y = 50 + i * 62; b.append(text(20, y + 26, w, 't-strong'))
        for k, (v, c, n) in enumerate(((p, 's1', 'student'), (q, 's2', 'teacher'))): b += [f'<path class="{c}" d="{bar_path(90, y + k * 25, v * 620, 21, True)}"/>', text(100 + v * 620, y + k * 25 + 15, f'{n} {v:.1f}', 't-note')]
    return svg(720, 240, 'Student: cat 0.5, dog 0.3, bird 0.2. Teacher: cat 0.7, dog 0.2, bird 0.1.', b)


def noise():
    b = [text(20, 28, 'Gradient of the scores, averaged over 726 places', 't-title')]
    for i, (n, v, c) in enumerate((('length of the exact one', d['slope'], 's1'), ('RMS error, one word', d['err'], 's2'))):
        y = 48 + i * 42; b += [text(20, y + 20, n, 't-strong'), f'<path class="{c}" d="{bar_path(240, y, v * 520, 28, True)}"/>', text(252 + v * 520, y + 20, f'{v:.3f}', 't-strong')]
    return svg(720, 144, 'Two bars. The exact gradient has an average length of 0.183. The root-mean-square error of a guess from one word is 0.615.', b)


json.dump({'words': words(), 'noise': noise()}, open(os.path.join(HERE, 'results', 'figs_part11.json'), 'w'), indent=1)
print('2 figures')
