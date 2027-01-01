"""Figures for Part 5. Writes results/figs_part5.json. CSS classes only, no colours.
Numbers: the V3.2-Exp model card, results/v32_part5_*.json and the vector lines of Figure 3 (code/deepseek/results/part5_fig3.json)."""
import json, math, os
from figlib import svg, text, box, bar_path

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part5_{n}.json')))

# The model card of DeepSeek-V3.2-Exp: benchmark, V3.1-Terminus, V3.2-Exp (Codeforces is a rating, so it is left out here)
CARD = [('MMLU-Pro', 85.0, 85.0), ('GPQA-Diamond', 80.7, 79.9), ("Humanity's Last Exam", 21.7, 19.8), ('LiveCodeBench', 74.9, 74.1),
        ('AIME 2025', 88.4, 89.3), ('HMMT 2025', 86.1, 83.6), ('Aider-Polyglot', 76.1, 74.5), ('BrowseComp', 38.5, 40.1), ('BrowseComp-zh', 45.0, 47.9),
        ('SimpleQA', 96.8, 97.1), ('SWE Verified', 68.4, 67.8), ('SWE-bench Multilingual', 57.8, 57.9), ('Terminal-bench', 36.7, 37.7)]


def parity():
    b = [text(20, 26, 'V3.2-Exp minus V3.1-Terminus, in points', 't-title')]
    X = lambda v: 440 + v * 70
    for t in (-3, -2, -1, 0, 1, 2, 3):
        b += [f'<line class="{"axis" if t == 0 else "grid"}" x1="{X(t)}" y1="44" x2="{X(t)}" y2="{56 + 26 * 13}"/>', text(X(t), 72 + 26 * 13, f'{t:+d}' if t else '0', 't-tick', 'middle')]
    for i, (n, a, c) in enumerate(CARD):
        y, d = 52 + i * 26, c - a
        b.append(text(212, y + 13, n, 't-note', 'end'))
        if abs(d) > 1e-9:
            x0, x1 = sorted((X(0), X(d)))
            b.append(f'<g class="mark"><title>{n}: {a} to {c}</title><rect class="{"s1" if d > 0 else "s2"}" x="{x0:.1f}" y="{y}" width="{x1 - x0:.1f}" height="17" rx="2"/></g>')
        b.append(text(X(d) + (8 if d >= 0 else -8), y + 13, f'{d:+.1f}' if abs(d) > 1e-9 else '0.0', 't-strong', 'start' if d >= 0 else 'end'))
    b += [f'<line class="grid" x1="20" y1="{48 + 26 * 7}" x2="680" y2="{48 + 26 * 7}"/>', text(700, 62, 'thinking tests', 't-muted', 'end'), text(700, 66 + 26 * 7, 'tool tests', 't-muted', 'end'),
          text(X(-1.6), 92 + 26 * 13, 'new model lower', 't-muted', 'middle'), text(X(1.6), 92 + 26 * 13, 'new model higher', 't-muted', 'middle')]
    return svg(720, 440, 'Bars for 13 benchmarks. Six go up, six go down, one does not move. The largest drop is 2.5 points on HMMT, the largest gain is 2.9 points on BrowseComp-zh.', b)


def arena():
    A = load('elo')['arena']
    X = lambda v: 220 + (v - 1395) / 70 * 440
    b = [text(20, 26, 'Arena ratings on 9 November 2025, with 95% ranges', 't-title')]
    for t in (1400, 1420, 1440, 1460):
        b += [f'<line class="grid" x1="{X(t):.1f}" y1="44" x2="{X(t):.1f}" y2="216"/>', text(X(t), 236, f'{t:,}', 't-tick', 'middle')]
    for i, (n, (r, lo, hi, v)) in enumerate(A.items()):
        y, c = 66 + i * 42, 's2' if 'Exp' in n else 's1'
        b += [text(200, y, n, 't-note', 'end'), text(200, y + 15, f'{v:,} votes', 't-muted', 'end'),
              f'<rect class="{c}" x="{X(lo):.1f}" y="{y - 3}" width="{X(hi) - X(lo):.1f}" height="8" rx="4" style="fill-opacity:.35"/>',
              f'<circle class="{c} ring" cx="{X(r):.1f}" cy="{y + 1}" r="7"/>', text(X(r), y - 12, f'{r:,.1f}', 't-strong', 'middle')]
    return svg(720, 250, 'Four ratings with their ranges. All four ranges overlap between 1,415.1 and 1,427.2.', b)


def span():
    g, h = load('elo')['gaps']['V3.2-Exp thinking']
    X = lambda v: 300 + v * 15
    b = [text(20, 26, 'V3.2-Exp minus V3.1-Terminus, both thinking, in rating points', 't-title')]
    for t in (-10, 0, 10, 20):
        b += [f'<line class="{"axis" if t == 0 else "grid"}" x1="{X(t)}" y1="52" x2="{X(t)}" y2="116"/>', text(X(t), 134, f'{t:+d}' if t else '0: equal', 't-tick', 'middle')]
    b += [f'<rect class="s2" x="{X(g - h):.1f}" y="86" width="{2 * h * 15:.1f}" height="10" rx="5" style="fill-opacity:.35"/>', f'<circle class="s2 ring" cx="{X(g):.1f}" cy="91" r="8"/>',
          text(X(g), 74, f'{g:+.1f}', 't-strong', 'middle'), text(X(g - h) - 8, 95, f'{g - h:+.1f}', 't-note', 'end'), text(X(g + h) + 8, 95, f'{g + h:+.1f}', 't-note'),
          text(20, 156, 'new model worse', 't-muted'), text(700, 156, 'new model better', 't-muted', 'end')]
    return svg(720, 168, 'A bar from minus 7.6 to plus 16.2 points, with a dot at plus 4.3. Zero, which means equal, is inside the bar.', b)


def curves():
    F = json.load(open(os.path.join(HERE, '..', '..', 'deepseek', 'results', 'part5_fig3.json')))
    b = []
    for k, (panel, top, ticks, bend, why) in enumerate((('prefill', 0.25, (0, 0.05, 0.1, 0.15, 0.2, 0.25), 6746, 'sparse reading, we think'),
                                                  ('decode', 0.5, (0, 0.1, 0.2, 0.3, 0.4, 0.5), 2107, 'k = 2,048 is full'))):
        L0, W, T, H = 60 + k * 370, 270, 50, 210
        X = lambda v: L0 + v / 24576 * W
        Y = lambda v: T + H - v / top * H
        b.append(text(L0, 26, {'prefill': 'Prefill', 'decode': 'Decoding'}[panel] + ', the first 24,576 places', 't-title'))
        for t in ticks:
            b += [f'<line class="grid" x1="{L0}" y1="{Y(t):.1f}" x2="{L0 + W}" y2="{Y(t):.1f}"/>', text(L0 - 8, Y(t) + 4, f'${t:.2f}', 't-tick', 'end')]
        for t in (0, 8192, 16384, 24576):
            b.append(text(X(t), T + H + 20, f'{t:,}', 't-tick', 'middle'))
        for name, lc in (('V3.1-Terminus', 'l1'), ('V3.2', 'l2')):
            pts, c = [], F[panel][name]
            for (xa, ya), (xb, yb) in zip(c, c[1:]):
                if xa < 24576:
                    xe = min(xb, 24576); pts += [(xa, ya), (xe, ya + (yb - ya) * (xe - xa) / (xb - xa))]
            b.append(f'<polyline class="{lc}" points="' + ' '.join(f'{X(x):.1f},{Y(y):.1f}' for x, y in pts) + '"/>')
            b.append(text(X(24576) - 2, Y(pts[-1][1]) + (-10 if name != 'V3.2' else 20), name, 't-note', 'end'))
        bx, by = F[panel]['V3.2'][1]
        cx = F[panel]['cross']
        b += [f'<circle class="s2 ring" cx="{X(bx):.1f}" cy="{Y(by):.1f}" r="6"/>', text(X(bx) + 4, T + H - 34, f'bend at {bx:,}', 't-strong'), text(X(bx) + 4, T + H - 16, why, 't-muted'),
              f'<line class="grid" x1="{X(bx):.1f}" y1="{Y(by) + 7:.1f}" x2="{X(bx):.1f}" y2="{T + H}"/>',
              text(X(cx), T + 14 if panel == 'prefill' else T + 40, f'lines cross near {cx:,}', 't-note', 'middle' if panel == 'prefill' else 'start'),
              f'<circle class="s4 ring" cx="{X(cx):.1f}" cy="{Y(F[panel]["V3.1-Terminus"][0][1] + (F[panel]["V3.1-Terminus"][-1][1] - F[panel]["V3.1-Terminus"][0][1]) * cx / 131072):.1f}" r="5"/>',
              f'<line class="grid" x1="{X(cx):.1f}" y1="{(T + 20) if panel == "prefill" else (T + 46):.1f}" x2="{X(cx):.1f}" y2="{Y(by) - 10:.1f}"/>']
    b.append(text(360, 306, 'place of the token in the text, against dollars per million tokens', 't-tick', 'middle'))
    return svg(720, 316, 'Zoom on the left end of Figure 3. In prefill, V3.2 bends at 6,746 tokens and crosses V3.1-Terminus near 10,637. In decoding it bends at 2,107 and crosses near 4,872.', b)


def whole():
    m = load('cost')['mean']
    rows = [('prefill', '4096', 'short prompt, 4,096'), ('prefill', '131072', 'long prompt, 131,072'), ('decode', '4096', 'decoding, places 0 to 4,096'), ('decode', '131072', 'decoding, places 0 to 131,072')]
    b = [text(20, 26, 'Mean cost per million tokens, over the whole text', 't-title')]
    for i, (p, n, lab) in enumerate(rows):
        a, c = m[p][n]; y = 50 + i * 62
        b.append(text(238, y + 24, lab, 't-note', 'end'))
        for j, (v, cl, nm) in enumerate(((a, 's1', 'V3.1-Terminus'), (c, 's2', 'V3.2'))):
            b += [f'<path class="{cl}" d="{bar_path(250, y + j * 21, max(4, v * 270), 18, True)}"/>', text(258 + max(4, v * 270), y + j * 21 + 14, f'{nm} ${v:.3f}', 't-note')]
    return svg(720, 304, 'Bars. Short prompt: 0.062 against 0.073 dollars. Long prompt: 0.359 against 0.140. Short decoding: 0.103 against 0.133. Long decoding: 1.112 against 0.196.', b)


if __name__ == '__main__':
    F = {'parity': parity(), 'arena': arena(), 'range': span(), 'curves': curves(), 'whole': whole()}
    json.dump(F, open(os.path.join(HERE, 'results', 'figs_part5.json'), 'w'), indent=1)
    print(len(F), 'figures')
