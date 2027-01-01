"""Figures for Part 11. Writes results/figs_part11.json. CSS classes only, no colours.
Numbers: Table 3 of the paper (v32_part11_extra.py), Figure 6 read from the PDF (v32_part11_fig6.py), our toy agent (v32_part11_context.py)."""
import json, os
from figlib import svg, text, bar_path, box, arrow
from v32_part11_extra import T

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part11_{n}.json')))


def axes(L, T0, pw, ph, xticks, yticks, X, Y, xl, yl, fx=str, fy=str):
    b = [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{L + pw}" y2="{Y(t):.1f}"/>' + text(L - 8, Y(t) + 4, fy(t), 't-tick', 'end') for t in yticks]
    b += [text(X(t), T0 + ph + 20, fx(t), 't-tick', 'middle') for t in xticks]
    return b + [f'<line class="axis" x1="{L}" y1="{T0 + ph}" x2="{L + pw}" y2="{T0 + ph}"/>', text(L + pw / 2, T0 + ph + 42, xl, 't-tick', 'middle'), text(L - 46, T0 - 14, yl, 't-tick')]


def dot(x, y, c, tip, r=5.5):
    return f'<g class="mark"><title>{tip}</title><circle class="{c} ring" cx="{x:.1f}" cy="{y:.1f}" r="{r}"/></g>'


def tokens():
    """Table 3 as score against tokens. HLE (25 to 38) and Codeforces (a rating) lie outside this window."""
    L, T0, pw, ph = 60, 70, 500, 380
    X, Y = (lambda v: L + v / 50 * pw), (lambda v: T0 + ph - (v - 76) / 24 * ph)
    b = [text(20, 24, 'What the extra thinking buys, test by test', 't-title')] + axes(L, T0, pw, ph, [0, 10, 20, 30, 40, 50], [80, 85, 90, 95, 100], X, Y, 'output tokens for one answer, in thousands', 'score')
    for t, (v, s, g) in T.items():
        if t == 'HLE': continue
        b.append(f'<line class="path" x1="{X(v[1]):.1f}" y1="{Y(v[0]):.1f}" x2="{X(s[1]):.1f}" y2="{Y(s[0]):.1f}"/>')
        b += [dot(X(v[1]), Y(v[0]), 's1', f'V3.2, {t}: {v[0]} with {v[1]}k'), dot(X(s[1]), Y(s[0]), 's2', f'Speciale, {t}: {s[0]} with {s[1]}k'), dot(X(g[1]), Y(g[0]), 's4', f'Gemini 3.0 Pro, {t}: {g[0]} with {g[1]}k', 4)]
    b += [text(X(46), Y(84.5) + 5, 'IMOAnswerBench'), text(X(16), Y(85.7) - 12, 'GPQA', 't-note', 'middle'), text(X(28), Y(88.7) + 5, 'LiveCodeBench'), text(X(28), Y(99.2) + 5, 'HMMT Feb'), text(X(26), Y(94.4) + 5, 'HMMT Nov'), text(X(15.6), Y(91.9), 'AIME', 't-note', 'end')]
    for i, (c, n) in enumerate((('s1', 'V3.2'), ('s2', 'Speciale'), ('s4', 'Gemini 3.0 Pro'))):
        b += [f'<circle class="{c}" cx="{330 + (0, 80, 176)[i]}" cy="44" r="5.5"/>', text(342 + (0, 80, 176)[i], 49, n)]
    return svg(680, 506, 'Score against output tokens for six tests of Table 3. On each test a line goes from V3.2 to Speciale, up and to the right. Gemini 3.0 Pro stands on the left, with fewer tokens than Speciale.', b)


NAMES = (('Parallel-fewest-step', 's4', 'l4'), ('Summary', 's2', 'l2'), ('Discard-75%', 's3', 'l3'), ('Discard-all', 's1', 'l1'))


def fig6():
    d = load('fig6'); L, T0, pw, ph = 60, 44, 560, 320
    X, Y = (lambda v: L + v / 900 * pw), (lambda v: T0 + ph - (v - 50) / 20 * ph)
    b = axes(L, T0, pw, ph, [0, 200, 400, 600, 800], [50, 55, 60, 65, 70], X, Y, 'average number of real steps', 'BrowseComp score')
    for n, c, l in NAMES:
        b.append(f'<polyline class="{l}" points="' + ' '.join(f'{X(x):.1f},{Y(y):.1f}' for x, y in d[n]) + '"/>')
        b += [dot(X(x), Y(y), c, f'{n}: {x:.0f} steps, {y:.1f}') for x, y in d[n]]
    b += [text(X(395), Y(68.3), 'Discard-all: 67.7 at 411', 't-note', 'end'), text(X(560), Y(64.9), 'Parallel: 67.8 at 700'), text(X(385), Y(60.0), 'Summary: 60.2 at 365'),
          text(X(270), Y(55.6), 'Discard-75%: 57.6 at 160'), f'<line class="edge" x1="{X(266):.1f}" y1="{Y(55.9):.1f}" x2="{X(167):.1f}" y2="{Y(57.4):.1f}"/>', text(X(132), Y(51.2), 'one plain run: 51.5 at 87'), f'<line class="edge" x1="{X(129):.1f}" y1="{Y(51.5):.1f}" x2="{X(95):.1f}" y2="{Y(51.5):.1f}"/>']
    return svg(640, 420, 'The dots of Figure 6, joined by straight lines. Discard-all climbs from 51.0 at 118 steps to 67.7 at 411. Parallel needs 700 steps for 67.8. Summary ends at 60.2 with 365 steps, Discard-75% at 57.6 with 160.', b)


def saw():
    """Tokens in the context, step by step, for an agent that adds 1,200 tokens a step to a question of 1,000."""
    L, pw, ph, b = 66, 560, 84, [text(20, 24, 'How full is the window? 1,200 new tokens in each step', 't-title')]
    for k, (n, keep, c) in enumerate((('Summary', lambda u: 9_000, 'l2'), ('Discard-75%', lambda u: 1_000 + 0.25 * (u - 1_000), 'l3'), ('Discard-all', lambda u: 1_000, 'l1'))):
        T0 = 62 + k * 128
        X, Y = (lambda v: L + v / 300 * pw), (lambda v: T0 + ph - v / 131_072 * ph)
        used, pts, resets = 1_000, [(0, 1_000)], 0
        for i in range(1, 301):
            used += 1_200; pts.append((i, used))
            if used > 0.8 * 131_072:
                used = keep(used); pts.append((i, used)); resets += 1
        b += [text(L, T0 - 8, f'{n}: {resets} clean-ups in 300 steps', 't-note'), f'<line class="edge" stroke-dasharray="5 4" x1="{L}" y1="{Y(104_858):.1f}" x2="{L + pw}" y2="{Y(104_858):.1f}"/>', text(L - 6, Y(104_858) + 4, '80%', 't-tick', 'end'),
              f'<line class="axis" x1="{L}" y1="{T0 + ph}" x2="{L + pw}" y2="{T0 + ph}"/>', text(L - 6, T0 + ph + 4, '0', 't-tick', 'end'), f'<polyline class="{c}" points="' + ' '.join(f'{X(x):.1f},{Y(y):.1f}' for x, y in pts) + '"/>']
    b += [text(L + pw * t / 300, 62 + 2 * 128 + ph + 20, str(t), 't-tick', 'middle') for t in (0, 100, 200, 300)] + [text(L + pw / 2, 62 + 2 * 128 + ph + 40, 'step', 't-tick', 'middle')]
    return svg(650, 448, 'Three saw-tooth lines. Each rises to 80 percent of the window and drops. Summary drops to 9,000 tokens, Discard-75% to about a quarter, Discard-all to the 1,000 tokens of the question.', b)


def worlds():
    d = load('context'); b = [text(20, 24, 'Solved questions of our pretend agent', 't-title')]
    for k, (w, t) in enumerate((('A', 'World A: every lead is good'), ('B', 'World B: half are false'))):
        x0 = 120 + k * 290; b.append(text(x0, 56, t, 't-note'))
        for i, (r, c) in enumerate((('stop', 's4'), ('summary', 's2'), ('discard-75', 's3'), ('discard-all', 's1'))):
            y, v = 70 + i * 40, d[w][r][0]
            if not k: b.append(text(110, y + 17, r, 't-note', 'end'))
            b += [f'<path class="{c}" d="{bar_path(x0, y, 200 * v, 24, True)}"/>', text(x0 + 200 * v + 7, y + 17, f'{v:.0%}', 't-note')]
    return svg(680, 240, 'Bars. World A: stop 70%, summary 100%, discard-75 98%, discard-all 97%. World B: stop 35%, summary 51%, discard-75 50%, discard-all 76%.', b)


F = {'tokens': tokens(), 'fig6': fig6(), 'saw': saw(), 'worlds': worlds()}
json.dump(F, open(os.path.join(HERE, 'results', 'figs_part11.json'), 'w'), indent=1)
print(len(F), 'figures')
