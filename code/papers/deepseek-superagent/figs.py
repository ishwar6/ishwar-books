"""SVG figures for the DeepSeek Super-agent explainer. Colours come from the site's CSS classes (box-1, s1, l1, ...),
so every figure follows the dark and light themes. Numbers come from results/superagent_sim.json (our simulation).

    python figs.py     # writes results/figs.json: {name: svg}, and checks that no text runs outside its figure
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, 'results', 'superagent_sim.json')))
CHAR_W = 6.6     # rough width of one 12 px character, for the overflow check

DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path class="arrow" d="M0,0L10,5L0,10z"/></marker>'
        '<marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs>')


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def svg(w, h, label, body):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">{DEFS}{"".join(body)}</svg>'


def text(x, y, s, cls='t-note', anchor='start'):
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{esc(s)}</text>'


def box(x, y, w, h, cls='box', rx=8):
    return f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"/>'


def arrow(x1, y1, x2, y2, on=False):
    return (f'<line class="{"path" if on else "edge"}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'marker-end="url(#{"ah-on" if on else "ah"})"/>')


F = {}

# ---------------------------------------------------------------- 1. three ways to organise sessions (Part 1)
b = []
cols = [('One session for everything', 'box-1', ['shared context: yes', 'speed: one step at a time']),
        ('A new session per event', 'box-2', ['shared context: no', 'speed: high, but many voices']),
        ('Two levels: Router + Workers', 'box-on', ['shared context: in the Router', 'speed: Workers in parallel'])]
for c, (title, cls, notes) in enumerate(cols):
    x0 = 20 + c * 240
    b.append(text(x0 + 100, 26, title, 't-tick t-strong', 'middle'))
    ev = [x0 + 8 + k * 68 for k in range(3)]
    for k, ex in enumerate(ev):
        b += [box(ex, 40, 56, 24, 'box', 6), text(ex + 28, 56, f'event {k + 1}', 't-tick', 'middle')]
    if c == 0:
        b += [box(x0, 118, 200, 46, cls), text(x0 + 100, 138, 'one Session', 't-tick t-strong', 'middle'),
              text(x0 + 100, 155, 'reads and does everything', 't-tick', 'middle')]
        b += [arrow(ex + 28, 64, x0 + 100 + (ex + 28 - (x0 + 100)) * 0.4, 114) for ex in ev]
    elif c == 1:
        for k, ex in enumerate(ev):
            b += [box(ex, 118, 56, 46, cls), text(ex + 28, 145, f'S{k + 1}', 't-tick t-strong', 'middle'),
                  arrow(ex + 28, 64, ex + 28, 114)]
    else:
        b += [box(x0, 86, 200, 30, cls), text(x0 + 100, 106, 'Router', 't-tick t-strong', 'middle')]
        b += [arrow(ex + 28, 64, ex + 28, 82) for ex in ev]
        for k, ex in enumerate(ev):
            b += [box(ex, 144, 56, 28, 'box-1', 6), text(ex + 28, 163, f'W{k + 1}', 't-tick t-strong', 'middle'),
                  arrow(ex + 28, 116, ex + 28, 140, True)]
    for i, n in enumerate(notes):
        b.append(text(x0 + 100, 196 + i * 18, n, 't-tick', 'middle'))
F['sessions'] = svg(740, 236, 'Three ways to organise sessions. One session for everything shares context but works one step at a time. '
                    'A new session per event is fast but shares no context and replies with many voices. Two levels put the '
                    'shared context in a Router and run Workers in parallel.', b)

# ---------------------------------------------------------------- 2. completion times in our simulation (Parts 1 and 2)
D = R['designs']
names = [('single session', 'One session does everything'), ('Router + Workers, no pass-through', 'Router + Workers, no pass-through'),
         ('Router + Workers, pass-through', 'Router + Workers, pass-through')]
b, L, W, y = [], 250, 400, 52
vmax = 40.0
b.append(text(20, 24, 'Our simulation: minutes from work request to result (100 tasks per design)', 't-title'))
for key, label in names:
    b.append(text(L - 10, y + 22, label, 't-tick', 'end'))
    for j, (stat, cls) in enumerate([('p50', 's1'), ('p95', 's2')]):
        v = D[key][stat]
        yy = y + j * 18
        b += [f'<g class="mark"><title>{esc(label)}, {stat}: {v:.1f} min</title>'
              f'<rect class="{cls}" x="{L}" y="{yy:.1f}" width="{max(2, v / vmax * W):.1f}" height="15" rx="3"/></g>',
              text(L + max(2, v / vmax * W) + 6, yy + 12, f'{stat} {v:.1f}', 't-val')]
    y += 52
for t in (0, 10, 20, 30, 40):
    b += [f'<line class="grid" x1="{L + t / vmax * W:.1f}" y1="44" x2="{L + t / vmax * W:.1f}" y2="{y - 6}"/>',
          text(L + t / vmax * W, y + 10, f'{t} min', 't-tick', 'middle')]
b.append(text(20, y + 34, 'Same 300-message morning, 5 seeds. Timers stand in for model calls and coding work.', 't-note'))
F['completion'] = svg(740, y + 44, 'Bar chart of our simulation. One session doing everything: p50 '
                      f'{D["single session"]["p50"]:.1f} min, p95 {D["single session"]["p95"]:.1f} min. Router and Workers, with or '
                      f'without pass-through: p50 {D["Router + Workers, pass-through"]["p50"]:.1f} min, p95 '
                      f'{D["Router + Workers, pass-through"]["p95"]:.1f} min.', b)

# ---------------------------------------------------------------- 3. what pass-through saves (Part 1 preview, Part 2)
a, p = D['Router + Workers, no pass-through'], D['Router + Workers, pass-through']
groups = [('Router decisions per run', a['router_decisions'], p['router_decisions'], '{:,.0f}'),
          ('Context the Router re-reads per run (units)', a['router_ctx_read'], p['router_ctx_read'], '{:,.0f}')]
b, L, W, y = [], 250, 360, 50
b.append(text(20, 24, 'Our simulation: the Router\'s load, without and with pass-through', 't-title'))
for title, va, vp, fmt in groups:
    b.append(text(20, y, title, 't-tick t-strong'))
    m = max(va, vp)
    for j, (lab, v, cls) in enumerate([('no pass-through', va, 's2'), ('pass-through', vp, 's1')]):
        yy = y + 10 + j * 24
        b += [text(L - 10, yy + 13, lab, 't-tick', 'end'),
              f'<g class="mark"><title>{esc(title)}, {lab}: {fmt.format(v)}</title>'
              f'<rect class="{cls}" x="{L}" y="{yy:.1f}" width="{v / m * W:.1f}" height="18" rx="3"/></g>',
              text(L + v / m * W + 6, yy + 13, fmt.format(v), 't-val')]
    y += 84
F['passthrough'] = svg(740, y - 6, f'Bar chart of our simulation. Without pass-through the Router makes {a["router_decisions"]:.0f} decisions '
                       f'per run and re-reads {a["router_ctx_read"]:,.0f} units of context; with pass-through it makes '
                       f'{p["router_decisions"]:.0f} decisions and re-reads {p["router_ctx_read"]:,.0f} units.', b)


# ---------------------------------------------------------------- 4 and 5. the Router alone: batching (Part 2)
def lines(w, h, label, title, xs, series, ymax, yticks, ylabel, fmt, right=230):
    Lm, T, B = 60, 52, 48
    pw, ph = w - Lm - right, h - T - B
    X = lambda v: Lm + (v - xs[0]) / (xs[-1] - xs[0]) * pw
    Y = lambda v: T + ph - min(v, ymax) / ymax * ph
    b = [text(20, 22, title, 't-title')]
    for t in yticks:
        b += [f'<line class="grid" x1="{Lm}" y1="{Y(t):.1f}" x2="{Lm + pw}" y2="{Y(t):.1f}"/>', text(Lm - 8, Y(t) + 4, fmt(t), 't-tick', 'end')]
    for v in xs:
        b.append(text(X(v), T + ph + 18, f'{v}', 't-tick', 'middle'))
    b.append(f'<line class="axis" x1="{Lm}" y1="{T + ph}" x2="{Lm + pw}" y2="{T + ph}"/>')
    ends = []
    for name, vals, lc, dc in series:
        b.append(f'<polyline class="{lc}" points="' + ' '.join(f'{X(x):.1f},{Y(v):.1f}' for x, v in zip(xs, vals)) + '"/>')
        for x, v in zip(xs, vals):
            b.append(f'<g class="mark"><title>{esc(name)}, {x} per minute: {fmt(v)}</title>'
                     f'<circle class="{dc} ring" cx="{X(x):.1f}" cy="{Y(v):.1f}" r="5"/></g>')
        ends.append([Y(vals[-1]), f'{name}: {fmt(vals[-1])}', dc, Y(vals[-1])])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 17)
    for ly, lab, dc, ty in ends:
        b += [f'<line class="grid" x1="{X(xs[-1]) + 6}" y1="{ty:.1f}" x2="{X(xs[-1]) + 16}" y2="{ly:.1f}"/>',
              f'<rect class="{dc}" x="{X(xs[-1]) + 20}" y="{ly - 5:.1f}" width="10" height="10" rx="2"/>',
              text(X(xs[-1]) + 36, ly + 4, lab, 't-note')]
    b += [text(Lm + pw / 2, h - 8, 'Triggers that need a decision, per minute', 't-tick', 'middle'), text(Lm - 44, T - 18, ylabel, 't-tick')]
    return svg(w, h, label, b)


on, off = R['batching']['batching_on'], R['batching']['batching_off']
rates = R['batching']['rates']
F['batching'] = lines(740, 300, 'Line chart of our simulated Router with batching. As Triggers arrive faster, from 1 to 40 per minute, '
                      f'the mean batch grows from {on[0]["mean_batch"]:.2f} to {on[-1]["mean_batch"]:.2f}, the time per call from '
                      f'{on[0]["time_per_request"]:.2f} to {on[-1]["time_per_request"]:.2f} s, and the time per decision falls from '
                      f'{on[0]["time_per_decision"]:.2f} to {on[-1]["time_per_decision"]:.2f} s.',
                      'Our simulation: one Router, Triggers merged into each call', rates,
                      [('Triggers per call', [r['mean_batch'] for r in on], 'l3', 's3'),
                       ('seconds per call', [r['time_per_request'] for r in on], 'l2', 's2'),
                       ('seconds per decision', [r['time_per_decision'] for r in on], 'l1', 's1')],
                      4.0, [0, 1, 2, 3, 4], '', lambda v: f'{v:.2f}' if v % 1 else f'{v:.0f}')
F['wait'] = lines(740, 280, 'Line chart of our simulated Router. Mean wait from arrival to decision: with batching it stays between '
                  f'{on[0]["mean_wait"]:.1f} and {on[-1]["mean_wait"]:.1f} s; with one Trigger per call it reaches '
                  f'{off[-2]["mean_wait"]:.0f} s at 30 per minute and {off[-1]["mean_wait"]:.0f} s at 40 per minute.',
                  'Our simulation: mean wait for a decision, with and without batching', rates,
                  [('one Trigger per call', [r['mean_wait'] for r in off], 'l2', 's2'),
                   ('batching', [r['mean_wait'] for r in on], 'l1', 's1')],
                  400, [0, 100, 200, 300, 400], 'seconds', lambda v: f'{v:.0f}' if v >= 10 or v == 0 else f'{v:.1f}')


# ---------------------------------------------------------------- overflow check: every text inside its figure
def check(name, s):
    w, h = map(float, re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', s).groups())
    bad = []
    for m in re.finditer(r'<text class="([^"]*)" x="([\d.-]+)" y="([\d.-]+)" text-anchor="(\w+)">([^<]*)</text>', s):
        cls, x, y, anchor, t = m.group(1), float(m.group(2)), float(m.group(3)), m.group(4), m.group(5)
        tw = len(t.replace('&amp;', '&')) * CHAR_W * (1.12 if 'title' in cls or 'strong' in cls else 1)
        x0 = x - tw if anchor == 'end' else x - tw / 2 if anchor == 'middle' else x
        if x0 < 0 or x0 + tw > w or y > h or y < 10:
            bad.append(t)
    print(f'{name:<12} {int(w)}x{int(h)}  {"ok" if not bad else "OUTSIDE: " + "; ".join(bad)}')
    return not bad


ok = all(check(k, v) for k, v in F.items())
json.dump(F, open(os.path.join(HERE, 'results', 'figs.json'), 'w'), indent=1)
print('all figures pass the overflow check' if ok else 'FIX THE FIGURES ABOVE')
