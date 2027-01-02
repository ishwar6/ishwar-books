"""Figures for Part 10. Writes results/figs_part10.json. CSS classes only, no colours. Numbers: Tables 2 and 9 of the paper, results/v32_part10_luck.json."""
import json, os
from figlib import svg, text, bar_path

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'results', 'v32_part10_luck.json')))
# Table 2: Sonnet 4.5, GPT-5 High, Gemini 3.0 Pro | Kimi-K2 Thinking, MiniMax M2 | V3.2 (Codeforces is a rating and is left out)
T2 = [('MMLU-Pro', 88.2, 87.5, 90.1, 84.6, 82.0, 85.0), ('GPQA Diamond', 83.4, 85.7, 91.9, 84.5, 77.7, 82.4), ('HLE', 13.7, 26.3, 37.7, 23.9, 12.5, 25.1),
      ('LiveCodeBench', 64.0, 84.5, 90.7, 82.6, 83.0, 83.3), ('AIME 2025', 87.0, 94.6, 95.0, 94.5, 78.3, 93.1), ('HMMT Feb 2025', 79.2, 88.3, 97.5, 89.4, None, 92.5),
      ('HMMT Nov 2025', 81.7, 89.2, 93.3, 89.2, None, 90.2), ('IMOAnswerBench', None, 76.0, 83.3, 78.6, None, 78.3), ('Terminal Bench 2.0', 42.8, 35.2, 54.2, 35.7, 30.0, 46.4),
      ('SWE Verified', 77.2, 74.9, 76.2, 71.3, 69.4, 73.1), ('SWE Multilingual', 68.0, 55.3, None, 61.1, 56.5, 70.2), ('BrowseComp, plain', 24.1, 54.9, None, None, 44.0, 51.4),
      ('BrowseCompZh', 42.4, 63.0, None, 62.3, 48.5, 65.0), ('HLE with search', 32.0, 35.2, 45.8, 44.9, 31.8, 40.8), ('τ²-Bench', 84.7, 80.2, 85.4, 74.3, 76.9, 80.3),
      ('MCP-Universe', 46.5, 47.9, 50.7, 35.6, 29.4, 45.9), ('MCP-Mark', 33.3, 50.9, 43.1, 20.4, 24.4, 38.0), ('Tool-Decathlon', 38.6, 29.0, 36.4, 17.6, 16.0, 35.2)]
T9 = [('Terminal Bench 2.0', 37.1, 46.4), ('SWE Verified', 72.1, 73.1), ('SWE Multilingual', 68.9, 70.2), ('τ²-bench', 77.2, 80.3), ('MCP-Universe', 38.6, 45.9), ('MCP-Mark', 26.5, 38.0), ('Tool-Decathlon', 25.6, 35.2)]


def place():
    X = lambda v: 190 + v * 5
    b = [text(20, 26, 'V3.2 against the best closed and the best other open model', 't-title')]
    for i, (c, n, x) in enumerate((('s1', 'V3.2', 190), ('s2', 'best closed', 280), ('s3', 'best other open', 410))):
        b += [f'<circle class="{c} ring" cx="{x}" cy="48" r="7"/>', text(x + 14, 53, n, 't-note')]
    for t in range(0, 101, 20):
        b += [f'<line class="grid" x1="{X(t)}" y1="66" x2="{X(t)}" y2="{74 + 25 * 18}"/>', text(X(t), 92 + 25 * 18, str(t), 't-tick', 'middle')]
    for i, (n, *v) in enumerate(T2):
        y = 82 + i * 25
        cl, op = max(x for x in v[:3] if x is not None), max(x for x in v[3:5] if x is not None)
        b += [text(174, y + 5, n, 't-note', 'end'), f'<line class="grid" x1="{X(min(cl, op, v[5])):.1f}" y1="{y}" x2="{X(max(cl, op, v[5])):.1f}" y2="{y}"/>']
        for c, val, nm, up in (('s2', cl, 'best closed', -6), ('s1', v[5], 'V3.2', 0), ('s3', op, 'best other open', 6)):      # three lanes, so close dots stay apart
            b.append(f'<g class="mark"><title>{n}, {nm}: {val}</title><circle class="{c} ring" cx="{X(val):.1f}" cy="{y + up}" r="4.5"/></g>')
    return svg(720, 556, 'Dots for 18 rows of Table 2. V3.2 has the best reported open score in 14 rows, and in 11 of these both open rivals have a score. It is behind the best reported closed score in 16 rows.', b)


def gaps():
    R = D['rows']
    X = lambda v: 462 + v * 8
    b = [text(20, 26, 'V3.2 minus GPT-5 High, with a rough margin (one run, independent)', 't-title')]
    for t in (-20, -10, 0, 10, 20):
        b += [f'<line class="{"axis" if t == 0 else "grid"}" x1="{X(t)}" y1="44" x2="{X(t)}" y2="{52 + 25 * 18}"/>', text(X(t), 70 + 25 * 18, f'{t:+d}' if t else '0', 't-tick', 'middle')]
    for i, (n, N, x, y_, g, m) in enumerate(R):
        y, c = 60 + i * 25, 's2' if n in ('SWE Verified', 'HLE, search') else 's4' if abs(g) <= m else 's1'
        b += [text(172, y + 5, n.replace('tau2', 'τ²'), 't-note', 'end'), text(238, y + 5, f'{N:,}', 't-muted', 'end'),
              f'<g class="mark"><title>{n}: {x} against {y_}, gap {g:+.1f}, margin {m:.1f}</title><rect class="{c}" x="{X(g - m):.1f}" y="{y - 4}" width="{2 * m * 8:.1f}" height="8" rx="4" style="fill-opacity:.35"/>'
              f'<circle class="{c} ring" cx="{X(g):.1f}" cy="{y}" r="6"/></g>']
    b.append(text(238, 522, 'tasks', 't-muted', 'end'))
    b += [text(X(0), 544, 'left: GPT-5 is ahead · right: V3.2 is ahead', 't-tick', 'middle')]
    return svg(720, 556, 'For 18 rows, the gap with its margin. Four bars miss zero: MMLU-Pro, SWE Multilingual, MCP-Mark and HLE with search. In HLE with search and in SWE Verified the two models probably had different questions, so these two do not count.', b)


def luck():
    h = {int(k): v for k, v in D['hist'].items()}
    b = [text(20, 26, 'The same student, 20,000 exams of 30 questions', 't-title')]
    top = max(h.values())
    for i, k in enumerate(range(22, 31)):
        x, H = 50 + i * 72, 170 * h[k] / top
        b += [f'<path class="{"s1" if k == 28 else "s4"}" d="{bar_path(x, 222 - H, 54, max(H, 1))}"/>' if H > 1 else '', text(x + 27, 214 - H, f'{h[k]:.1%}', 't-strong', 'middle'),
              text(x + 27, 242, f'{k}', 't-note', 'middle'), text(x + 27, 259, f'{k / .3:.1f}', 't-muted', 'middle')]
    b += ['<line class="axis" x1="40" y1="222" x2="700" y2="222"/>', text(370, 282, 'right answers out of 30, and the score in percent', 't-tick', 'middle')]
    return svg(720, 294, 'Histogram. ' + ', '.join(f'{k} right: {h[k]:.1%}' for k in range(22, 31)) + '.', b)


def think():
    b = [text(20, 26, 'Table 9: what thinking adds', 't-title')]
    for i, (n, a, c) in enumerate(T9):
        y = 46 + i * 46
        b.append(text(172, y + 22, n, 't-note', 'end'))
        for j, (v, cl, nm) in enumerate(((a, 's4', 'without'), (c, 's1', 'with thinking'))):
            b += [f'<path class="{cl}" d="{bar_path(184, y + j * 18, v * 4.2, 15, True)}"/>', text(192 + v * 4.2, y + j * 18 + 12, f'{v} {nm}', 't-note')]
        b.append(text(700, y + 22, f'+{c - a:.1f}', 't-strong', 'end'))
    return svg(720, 376, 'Pairs of bars for seven benchmarks. Thinking adds 9.3, 1.0, 1.3, 3.1, 7.3, 11.5 and 9.6 points.', b)


if __name__ == '__main__':
    v = [(r[6] > max(x for x in r[4:6] if x is not None), r[6] < max(x for x in r[1:4] if x is not None)) for r in T2]
    print('ahead of both other open models:', sum(a for a, _ in v), '| behind the best closed model:', sum(b for _, b in v), 'of', len(v))
    F = {'place': place(), 'gaps': gaps(), 'luck': luck(), 'think': think()}
    json.dump(F, open(os.path.join(HERE, 'results', 'figs_part10.json'), 'w'), indent=1)
    print(len(F), 'figures')
