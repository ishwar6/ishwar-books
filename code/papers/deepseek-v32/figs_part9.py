"""Figures for Part 9. Writes results/figs_part9.json. CSS classes only, no colours. Numbers: Table 1, Table 5 and results/v32_part9_*.json."""
import json, math, os
from figlib import svg, text, box, arrow, bar_path

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part9_{n}.json')))


def tasks():
    rows = [('search', 50275, 's1'), ('code', 24667, 's2'), ('code interpreter', 5908, 's3'), ('general', 4417, 's4')]
    total = sum(r[1] for r in rows)
    b = [text(20, 26, f'{total:,} practice tasks', 't-title')]
    for i, (n, v, c) in enumerate(rows):
        y, w = 46 + i * 40, 400 * v / 50275
        b += [text(140, y + 18, n, 't-note', 'end'), f'<path class="{c}" d="{bar_path(150, y, w, 26, True)}"/>', text(158 + w, y + 18, f'{v:,}  ({v / total:.1%})', 't-strong')]
    return svg(720, 212, 'Bars of Table 1: search 50,275, code 24,667, code interpreter 5,908, general agent 4,417.', b)


def steps():
    b = [text(20, 26, 'One environment, built by an agent', 't-title')]
    def node(x, y, w, h, a, c, cls='box'):
        return [box(x, y, w, h, cls, 8), text(x + w / 2, y + h / 2 - 3, a, 't-node', 'middle'), text(x + w / 2, y + h / 2 + 16, c, 't-muted', 'middle')]
    b += node(20, 50, 190, 62, '1. fill a database', 'cities, hotels, prices', 'box-1') + node(264, 50, 190, 62, '2. write tools', 'one function for each look-up', 'box-1')
    b += node(508, 50, 190, 62, '3. propose a task', 'simple at first', 'box-1') + [arrow(210, 81, 261, 81, True), arrow(454, 81, 505, 81, True)]
    b += node(508, 168, 190, 62, 'solution function', 'may use only the tools', 'box-2') + node(264, 168, 190, 62, 'verifier', 'checks every rule', 'box-3')
    b += [arrow(603, 112, 603, 165, True), arrow(508, 199, 457, 199, True)]
    b += node(20, 168, 190, 62, 'accepted?', 'what the verifier says') + [arrow(264, 199, 213, 199, True)]
    b += ['<path class="path" d="M115,168 L115,140 L560,140 L560,165" fill="none" style="fill:none" marker-end="url(#ah-on)"/>', text(300, 133, 'no: repair the solution or the verifier, test again', 't-strong', 'middle')]
    b += node(264, 288, 190, 62, 'make it harder', 'new rules, maybe a tool', 'box-on') + [arrow(115, 230, 261, 312, True), text(150, 290, 'yes', 't-strong')]
    b.append('<path class="path" d="M454,319 C680,330 728,260 728,150 C728,110 720,92 701,86" fill="none" style="fill:none" marker-end="url(#ah-on)"/>')
    b += [text(600, 344, 'repeat', 't-strong', 'middle')]
    return svg(740, 366, 'The workflow: fill a database, write tools, propose a simple task, write a solution that uses only the tools, and check it with a verifier. If it fails, repair. If it passes, make the task harder and repeat.', b)


def levels():
    d = load('trip'); rows = [('1. right city, no repeats', d['v1'], 'all'), ('2. + the day-2 rules', d['v2'], f'{d["v2"] / d["v1"]:.0%}'), ('3. + trip at most 1,900', d['v3'], f'1 in {d["v1"] // d["v3"]:,}')]
    b = [text(20, 26, 'Right plans among the tidy ones (bars drawn to true length)', 't-title')]
    for i, (n, v, share) in enumerate(rows):
        y, w = 46 + i * 40, 280 * v / d['v1']
        b.append(text(200, y + 18, n, 't-note', 'end'))
        b.append(f'<path class="s1" d="{bar_path(210, y, w, 26, True)}"/>' if w > 2 else f'<line class="l2" x1="210" y1="{y}" x2="210" y2="{y + 26}"/>')
        b.append(text((210 + w if w > 2 else 210) + 8, y + 18, f'{v:,}  ({share})', 't-strong'))
    return svg(720, 176, f'Right plans: {d["v1"]:,} in version 1, {d["v2"]:,} in version 2, {d["v3"]:,} in version 3, which is too small to see as a bar.', b)


def chart(title, xs, series, xlab, label, xt, logx=False, right=150, h=320):
    L, T, pw, ph = 56, 44, 720 - 56 - right, h - 100
    lo, hi = (math.log10(xs[0]), math.log10(xs[-1])) if logx else (xs[0], xs[-1])
    X = lambda v: L + pw * ((math.log10(v) if logx else v) - lo) / (hi - lo)
    Y = lambda v: T + ph - ph * v
    b = [text(20, 24, title, 't-title')]
    for t in (0, .25, .5, .75, 1):
        b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{L + pw}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, f'{t:.0%}', 't-tick', 'end')]
    for v, s in xt:
        b.append(text(X(v), T + ph + 20, s, 't-tick', 'middle'))
    for name, pts, lc, dc, dash in series:
        b.append(f'<polyline class="{lc}"{" stroke-dasharray=\'5 5\'" if dash else ""} points="' + ' '.join(f'{X(x):.1f},{Y(v):.1f}' for x, v in pts) + '"/>')
        if dc:
            b += [f'<g class="mark"><title>{name}: {v:.0%}</title><circle class="{dc} ring" cx="{X(x):.1f}" cy="{Y(v):.1f}" r="5"/></g>' for x, v in pts]
            b.append(text(X(pts[-1][0]) + 12, Y(pts[-1][1]) + 4, name, 't-note'))
    b += [f'<line class="axis" x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}"/>', text(L + pw / 2, h - 12, xlab, 't-tick', 'middle')]
    return svg(720, h, label, b)


def keep():
    xs = [10 ** (-4 + i / 20) for i in range(61)]
    f = lambda p: 1 - (1 - p) ** 100
    pts = [(p, f(p)) for p in (0.001, 0.01, 0.03)]
    b = chart('The task is kept if at least 1 of 100 tries passes', xs, [('', [(p, f(p)) for p in xs], 'l1', None, False)], 'chance that one try passes', 'The chance to keep a task: 1 percent at a pass rate of 0.01 percent, 9.5 percent at 0.1 percent, 63 percent at 1 percent, 95 percent at 3 percent.',
              [(1e-4, '0.01%'), (1e-3, '0.1%'), (1e-2, '1%'), (1e-1, '10%')], logx=True, right=40)
    extra = ''
    for p, v in pts:
        x = 56 + 624 * (math.log10(p) + 4) / 3; y = 44 + 220 - 220 * v
        extra += f'<circle class="s2 ring" cx="{x:.1f}" cy="{y:.1f}" r="6"/>' + text(x + 12, y + 16, f'{v:.1%}', 't-strong')
    return b.replace('</svg>', extra + '</svg>')


def table5():
    d = load('passk')['table5']; ks = [1, 2, 4]
    s = []
    for (m, short, l, c) in [('GPT-5-Thinking', 'GPT-5, paper', 'l1', 's1'), ('V3.2-Exp', 'V3.2-Exp, paper', 'l2', 's2')]:
        a = d[m]
        s.append((short, list(zip(ks, [a[0] / 100, a[1] / 100, a[2] / 100])), l, c, False))
        s.append(('if tasks were equal', list(zip(ks, [a[0] / 100, a[3] / 100, a[4] / 100])), l, c, True))
    return chart('Tasks solved at least once in k tries', ks, s, 'k, the number of tries', 'GPT-5 goes from 62 to 75 to 82 percent. Equal tasks would give 62, 86 and 98. V3.2-Exp goes from 12 to 18 to 26. Equal tasks would give 12, 23 and 40.',
                 [(1, '1'), (2, '2'), (4, '4')], right=170)


F = {'tasks': tasks(), 'steps': steps(), 'levels': levels(), 'keep': keep(), 'table5': table5()}
json.dump(F, open(os.path.join(HERE, 'results', 'figs_part9.json'), 'w'), indent=1)
print(len(F), 'figures')
