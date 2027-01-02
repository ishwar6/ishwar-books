"""Figures for Part 11. Writes results/figs_part11.json. Numbers: results/v41_part11_place.json."""
import json, os
from figlib import svg, text, bar_path, box, arrow
from testlib import load

HERE = os.path.dirname(os.path.abspath(__file__))


def full():
    d = load('v41_part11_place')['runs']; b = [text(20, 28, 'The fullest of 200 machines, each with room for 40 (our simulation)', 't-title')]; k = 1.45; base = 236
    for i, (s, n) in enumerate(((1, '1 step old'), (5, '5 steps old'), (20, '20 steps old'))):
        x = 90 + i * 210
        for j, (c, cl) in enumerate((('False', 's2'), ('True', 's1'))):
            v = d[f'{s} {c}']['worst']; h = v * k; b += [f'<g class="mark"><title>{v}</title><path class="{cl}" d="{bar_path(x + j * 66, base - h, 56, h)}"/></g>', text(x + 28 + j * 66, base - h - 6, str(v), 't-strong', 'middle')]
        b.append(text(x + 61, base + 20, n, 't-tick', 'middle'))
    b += [f'<line class="base-line" x1="60" y1="{base - 40 * k}" x2="690" y2="{base - 40 * k}"/>', text(54, base - 40 * k + 4, '40', 't-tick', 'end'), '<rect class="s2" x="150" y="272" width="12" height="12" rx="2"/>', text(168, 283, 'machines accept everything', 't-note'), '<rect class="s1" x="400" y="272" width="12" height="12" rx="2"/>', text(418, 283, 'machines may refuse', 't-note')]
    return svg(720, 296, 'Without refusal the fullest machine has 48, 76 and 132 sandboxes as the view gets older. With refusal it never has more than 40.', b)


def factory():
    st = [('Can it run?', 'choose a project', 'box-2'), ('Build it', 'remove the traces', 'box-2'), ('Try it', 'several solvers', 'box-1'), ('Inspect', 'find mistakes', 'box-1')]; b = [text(20, 28, 'From a code project to a practice task', 't-title')]
    for i, (a, c, k) in enumerate(st):
        x = 20 + i * 174; b += [box(x, 50, 146, 70, k), text(x + 73, 80, a, 't-strong', 'middle'), text(x + 73, 102, c, 't-tick', 'middle')]
        if i < 3: b.append(arrow(x + 148, 85, x + 170, 85))
    b += [box(194, 168, 320, 56, 'box'), text(354, 192, 'Repair', 't-strong', 'middle'), text(354, 212, 'fix errors, make it harder or easier', 't-tick', 'middle'), '<path class="edge" d="M615 122 V196 H518" marker-end="url(#ah)"/>', '<path class="edge" d="M267 166 V124" marker-end="url(#ah)"/>', text(625, 164, 'not good', 't-note'), text(120, 156, 'and check again', 't-note')]
    return svg(720, 236, 'Four steps: can it run, build it, try it, inspect. If the inspection fails, a repair step fixes the task and it is checked again.', b)


json.dump({'full': full(), 'factory': factory()}, open(os.path.join(HERE, 'results', 'figs_part11.json'), 'w'), indent=1)
print('2 figures')
