"""Charts of source part 3, from saved results of the h3_* scripts and from tables in the papers. Writes results/figs_part3.json."""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '../papers/deepseek-v32'))
from figlib import svg, text
path = lambda n: os.path.join(HERE, 'results', n + '.json')
res = lambda n: json.load(open(path(n)))
F = {}
dot = lambda x, y, c, t, r=5: f'<g class="mark"><title>{t}</title><circle class="{c} ring" cx="{x:.1f}" cy="{y:.1f}" r="{r}"/></g>'


def frame(L, T, pw, ph, yt, Y, xt, X, xl, yl, fy=str, fx=str):
    b = []
    for t in yt: b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{L + pw}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, fy(t), 't-tick', 'end')]
    for t in xt: b.append(text(X(t), T + ph + 20, fx(t), 't-tick', 'middle'))
    return b + [f'<line class="axis" x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}"/>', text(L + pw / 2, T + ph + 42, xl, 't-tick', 'middle'), text(8, T - 14, yl, 't-tick')]


# 1. Table 2 of Attention Is All You Need: English to German, BLEU and training cost in floating point operations
M = [('GNMT + RL', 24.6, 2.3e19, 's2', 1), ('ConvS2S', 25.16, 9.6e18, 's2', 1), ('MoE', 26.03, 2.0e19, 's2', -1), ('GNMT + RL, ensemble', 26.30, 1.8e20, 's2', -1), ('ConvS2S, ensemble', 26.36, 7.7e19, 's2', -1),
     ('Transformer (base)', 27.3, 3.3e18, 's1', 1), ('Transformer (big)', 28.4, 2.3e19, 's1', 1)]
L, T, pw, ph = 50, 36, 630, 260
X = lambda v: L + (math.log10(v) - 18.2) / 2.4 * pw
Y = lambda v: T + ph - (v - 24) / 5 * ph
b = frame(L, T, pw, ph, range(24, 30), Y, (1e19, 1e20), X, 'calculations in training (each mark is ten times more)', 'BLEU, higher is better', fx=lambda v: '10¹⁹' if v < 5e19 else '10²⁰')
for n, v, c, k, s in M: b += [dot(X(c), Y(v), k, f'{n}: BLEU {v}, {c:.1e} operations', 6), text(X(c) + 11 * s, Y(v) + {'ConvS2S, ensemble': -8, 'GNMT + RL, ensemble': 22}.get(n, 5), f'{n}, {v:g}', 't-note', 'start' if s > 0 else 'end')]
F['bleu'] = svg(720, 344, 'BLEU for English to German against training work. ' + ' '.join(f'{n}: {v}, {c:.1e}.' for n, v, c, _, _ in M), b)

# 2. METR time horizons, p50 in minutes, CC BY 4.0
M = [('GPT-2', 2019 + 1.5 / 12, .054), ('GPT-3', 2020 + 4.9 / 12, .14), ('GPT-3.5', 2022 + 2.5 / 12, .60), ('GPT-4', 2023 + 2.5 / 12, 3.99), ('GPT-4o', 2024 + 4.4 / 12, 6.99), ('Claude 3.5 Sonnet', 2024 + 5.6 / 12, 11.4), ('o1', 2024 + 11.2 / 12, 38.8),
     ('Claude 3.7', 2025 + 1.8 / 12, 60.4), ('o3', 2025 + 3.5 / 12, 119.7), ('GPT-5', 2025 + 7.2 / 12, 203.), ('Gemini 3 Pro', 2025 + 10.6 / 12, 224.3), ('Claude Opus 4.5', 2025 + 10.8 / 12, 293.), ('GPT-5.2', 2025 + 11.4 / 12, 352.2), ('Gemini 3.1 Pro', 2026 + 1.6 / 12, 384.1), ('Claude Opus 4.6', 2026 + 1.1 / 12, 718.8), ('Claude Mythos Preview, uncertain', 2026 + 3.2 / 12, 1044.8)]
L, T, pw, ph = 74, 36, 590, 320; lo, hi = math.log10(.03), math.log10(1600)
X = lambda v: L + (v - 2019) / 7.5 * pw
Y = lambda v: T + ph - (math.log10(v) - lo) / (hi - lo) * ph
name = lambda m: f'{m * 60:.0f} seconds' if m < 1 else f'{m:.0f} min' if m < 60 else f'{m / 60:.0f} h'
b = frame(L, T, pw, ph, (.1, 1, 10, 60, 960), Y, range(2019, 2027), X, 'release of the model', 'length of the task for a skilled person', fy=lambda m: '6 s' if m < 1 else name(m))
side = {'GPT-2', 'GPT-3', 'GPT-3.5', 'GPT-4'}; show = side | {'GPT-4o', 'o1', 'o3', 'GPT-5', 'Claude Opus 4.6', 'Claude Mythos Preview, uncertain'}
for n, t, v in M:
    b.append(dot(X(t), Y(v), 's1', f'{n}: {name(v)}'))
    if n in show: b.append(text(X(t) + (10 if n in side | {'GPT-4o'} else -10), Y(v) + (-10 if 'Mythos' in n else 7 if 'Opus' in n else 5), n, 't-note', 'start' if n in side | {'GPT-4o'} else 'end'))
F['horizon'] = svg(720, 404, 'Time horizon at 50 percent success. ' + ' '.join(f'{n}: {name(v)}.' for n, _, v in M), b)

# 3. our small scaling law
if os.path.exists(path('h3_scaling')):
    r = res('h3_scaling'); R = r['rows']; L, T, pw, ph = 62, 36, 560, 260
    lo, hi = math.log10(R[0][0] * .6), math.log10(R[-1][0] * 1.7); ys = [q[3] for q in R]; a0, a1 = math.log(min(ys) * .93), math.log(max(ys) * 1.07)
    X = lambda v: L + (math.log10(v) - lo) / (hi - lo) * pw
    Y = lambda v: T + ph - (math.log(v) - a0) / (a1 - a0) * ph
    fit = lambda n: math.exp(r['c'] - r['alpha'] * math.log(n))
    b = frame(L, T, pw, ph, [v / 10 for v in range(10, 36, 2) if a0 < math.log(v / 10) < a1], Y, [v for v in (1e4, 1e5, 1e6) if lo < math.log10(v) < hi], X, 'parameters (each mark is ten times more)', 'loss on new text, for each character', fx=lambda v: f'{int(v):,}')
    n0, n1 = R[0][0] * .75, R[-1][0] * 1.35; b.append(f'<line class="l2" stroke-dasharray="6 5" x1="{X(n0):.1f}" y1="{Y(fit(n0)):.1f}" x2="{X(n1):.1f}" y2="{Y(fit(n1)):.1f}"/>')
    for n, d, l, v in R: b += [dot(X(n), Y(v), 's1', f'{n:,} parameters: loss {v:.3f}'), text(X(n) + 4, Y(v) - 12, f'{v:.2f}', 't-note')]
    F['scaling'] = svg(720, 344, f'Seven tiny models. The loss falls from {ys[0]:.2f} to {min(ys):.2f} as the models grow, close to a straight line on two log axes.', b)

# 4. the diffusion toy
if os.path.exists(path('h3_diffusion')):
    fr = res('h3_diffusion')['frames']; b = []
    for i, t in enumerate(('100', '15', '5', '0')):
        x0 = 8 + i * 178; b += [f'<rect class="box" x="{x0}" y="30" width="168" height="168" rx="8"/>', text(x0 + 84, 20, {'100': 'start: only noise', '0': 'after 100 steps'}.get(t, f'after {100 - int(t)} steps'), 't-title', 'middle')]
        b += [f'<circle class="s{1 if t == "0" else 4}" cx="{x0 + 84 + x * 30:.1f}" cy="{114 - y * 30:.1f}" r="1.8"/>' for x, y in fr[t] if abs(x) < 2.7 and abs(y) < 2.7]
    F['roll'] = svg(720, 208, 'Four frames. A round cloud of random points turns into a spiral in 100 steps.', b)

# 5. chains of steps
if os.path.exists(path('h3_chain')):
    r = res('h3_chain'); q_end = lambda key: f'{r[key][-1]} of {r["n"]}'; L, T, pw, ph = 56, 36, 480, 250; n = r['n']
    X = lambda k: L + k / 20 * pw
    Y = lambda v: T + ph - v * ph
    b = frame(L, T, pw, ph, (0, .25, .5, .75, 1), Y, (0, 5, 10, 15, 20), X, 'steps', 'chains still right', fy=lambda v: f'{v:.0%}')
    b.append('<polyline class="l4" stroke-dasharray="6 5" points="' + ' '.join(f'{X(k):.1f},{Y(r["p"] ** k):.1f}' for k in range(21)) + '"/>')
    for key, c, lab in (('checked', 3, 'with a check'), ('plain', 1, 'without a check')):
        v = [1] + [q / n for q in r[key]]; b.append(f'<polyline class="l{c}" points="' + ' '.join(f'{X(k):.1f},{Y(q):.1f}' for k, q in enumerate(v)) + '"/>')
        b += [dot(X(k), Y(q), f's{c}', f'{lab}, {k} steps: {q:.0%}', 4) for k, q in enumerate(v)]; b.append(text(X(20) + 12, Y(0) - (44 if key == 'checked' else 2), f'{lab}: {q_end(key)}'))
    b.append(text(X(20) + 12, Y(0) - 23, f'the formula: {r["p"] ** 20:.0%}'))
    F['chain'] = svg(745, 334, f'After 20 steps, {r["plain"][-1] / n:.0%} of the chains without a check are right, and {r["checked"][-1] / n:.0%} of the chains with a check.', b)
json.dump(F, open(path('figs_part3'), 'w')); print(list(F))
