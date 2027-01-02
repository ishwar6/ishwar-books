"""Figures for Part 13. Writes results/figs_part13.json. CSS classes only. Numbers: results/v4_part13_read.json (from Tables 6 and 7)."""
import json, os
from figlib import svg, text, bar_path, lines_chart

HERE = os.path.dirname(os.path.abspath(__file__)); d = json.load(open(os.path.join(HERE, 'results', 'v4_part13_read.json')))


def best():
    b = [text(20, 28, f"Best score in how many of the {d['n6']} tests of Table 6?", 't-title')]
    for i, (n, v) in enumerate(zip(['Opus 4.6', 'GPT-5.4', 'Gemini 3.1 Pro', 'K2.6', 'GLM-5.1', 'V4-Pro'], d['best'])):
        y = 46 + i * 34; b += [text(20, y + 17, n, 't-strong'), f'<path class="{"s1" if n == "V4-Pro" else "s2" if i > 2 else "s4"}" d="{bar_path(170, y, max(3, v * 62), 24, True)}"/>', text(182 + v * 62, y + 17, str(v), 't-strong')]
    return svg(720, 262, 'Bars. Opus 4.6 has 5, GPT-5.4 has 5, Gemini 3.1 Pro 7, K2.6 2, GLM-5.1 0 and V4-Pro 3.', b)


def think():
    t = d['think']; names = ['HMMT 2026 Feb', 'GPQA Diamond', 'SWE Verified']
    return lines_chart(720, 310, 'Scores of V4-Pro without thinking, with High and with Max. HMMT jumps from 31.7 to 94.0. GPQA rises from 72.9 to 89.1, SWE Verified from 73.6 to 79.4.', [0, 1, 2],
                       [(n, t[n], f'l{i + 1}', f's{i + 1}') for i, n in enumerate(names)], '0: no thinking, 1: High, 2: Max', 'score', 20, 100, [20, 40, 60, 80, 100], fmt=lambda v: f'{v:g}', right=190)


json.dump({'best': best(), 'think': think()}, open(os.path.join(HERE, 'results', 'figs_part13.json'), 'w'), indent=1)
print('2 figures')
