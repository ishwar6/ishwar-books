"""Charts of source part 7, from saved results of the h7_* scripts and from numbers in the labs' own reports. Writes results/figs_part7.json."""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '../papers/deepseek-v32'))
from figlib import bar_path, lines_chart, svg, text
res = lambda n: json.load(open(os.path.join(HERE, 'results', n + '.json')))
F = {}


def frame(L, T, pw, ph, yt, Y, xt, X, xl, yl, fy=str, fx=str):
    b = []
    for t in yt: b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{L + pw}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, fy(t), 't-tick', 'end')]
    for t in xt: b.append(text(X(t), T + ph + 20, fx(t), 't-tick', 'middle'))
    return b + [f'<line class="axis" x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}"/>', text(L + pw / 2, T + ph + 42, xl, 't-tick', 'middle'), text(8, T - 12, yl, 't-tick')]


dot = lambda x, y, c, t: f'<g class="mark"><title>{t}</title><circle class="{c} ring" cx="{x:.1f}" cy="{y:.1f}" r="5"/></g>'

# 1. bits for one more letter
r = res('h7_letters'); L, T, pw, ph = 56, 36, 400, 250
X = lambda v: L + v / 6 * pw
Y = lambda v: T + ph - v / 5 * ph
b = [f'<rect class="s3" opacity="0.25" x="{L}" y="{Y(1.3):.1f}" width="{pw + 170}" height="{Y(0.6) - Y(1.3):.1f}"/>'] + frame(L, T, pw, ph, range(0, 6), Y, range(7), X, 'letters that the counting table sees', 'bits for one more letter')
b.append('<polyline class="l1" points="' + ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(r['count'])) + '"/>')
b += [dot(X(i), Y(v), 's1', f'{i} letters before: {v:.2f} bits') for i, v in enumerate(r['count'])]
b += [f'<line class="l2" x1="{L}" y1="{Y(r["gpt2"]):.1f}" x2="{L + pw + 170}" y2="{Y(r["gpt2"]):.1f}"/>', text(L + pw + 12, Y(r['count'][6]) - 8, f'counting: {r["count"][6]:.2f}'), text(L + pw + 12, Y(r['gpt2']) - 8, f'GPT-2: {r["gpt2"]:.2f}'), text(L + pw + 12, Y(0.6) + 20, 'people, 1951: 0.6 to 1.3')]
F['h7_letters'] = svg(720, 334, f'Bits for each letter fall from {r["count"][0]:.2f} with no context to {r["count"][6]:.2f} with six letters. GPT-2 needs {r["gpt2"]:.2f}. Shannon estimated 0.6 to 1.3 for a person.', b)

# 2. the small scaling law
r = res('h7_scaling'); L, T, pw, ph = 62, 36, 470, 250; lo, hi = math.log10(3e3), math.log10(4e6)
ys = [q[2] for q in r['rows']]; a0, a1 = math.log(min(ys + [r['guess']]) * 0.96), math.log(max(ys) * 1.07)
X = lambda v: L + (math.log10(v) - lo) / (hi - lo) * pw
Y = lambda v: T + ph - (math.log(v) - a0) / (a1 - a0) * ph
yt = [v / 10 for v in range(10, 30, 2) if a0 < math.log(v / 10) < a1]
b = frame(L, T, pw, ph, yt, Y, (1e4, 1e5, 1e6), X, 'parameters (each step to the right is ten times more)', 'test loss, nats for each letter', fx=lambda v: f'{int(v):,}')
n0, n1 = r['rows'][0][1] * 0.7, r['rows'][-1][1] * 1.5
lx, ly = zip(*[(math.log(n), math.log(v)) for d, n, v in r['rows'][:4]]); mx, my = sum(lx) / 4, sum(ly) / 4      # the line through the four smaller models
k4 = sum((p - mx) * (q - my) for p, q in zip(lx, ly)) / sum((p - mx) ** 2 for p in lx); fit = lambda n: math.exp(my + k4 * (math.log(n) - mx)); n1 = r['rows'][-1][1]
assert abs(fit(n1) - r['guess']) < 1e-3
b.append(f'<line class="l2" stroke-dasharray="6 5" x1="{X(n0):.1f}" y1="{Y(fit(n0)):.1f}" x2="{X(n1):.1f}" y2="{Y(fit(n1)):.1f}"/>')
b += [f'<circle class="l2" fill="none" cx="{X(n1):.1f}" cy="{Y(fit(n1)):.1f}" r="6"/>', text(X(n1) + 12, Y(fit(n1)) + 5, f'guess: {r["guess"]:.2f}', 't-note')]
for i, (d, n, v) in enumerate(r['rows']): b += [dot(X(n), Y(v), 's1', f'width {d}, {n:,} parameters: loss {v:.3f}'), text(X(n) + 12, Y(v) - 6, f'{v:.2f}' if i < 4 else f'measured: {v:.2f}', 't-note')]
F['h7_scaling'] = svg(720, 334, 'Test loss of five small Transformers against the number of parameters, on two log axes, with the straight line through the four smaller ones. It guesses 1.23 for the largest; measured was 1.39.', b)

# 3. one sentence, four languages
r = res('h7_tokens'); b = []
for i, (k, (g, q)) in enumerate(r['langs'].items()):
    y = 34 + i * 58
    b += [text(86, y + 26, k, 't-note', 'end'), f'<path class="s2" d="{bar_path(98, y, 6 * g, 19, True)}"/>', f'<path class="s1" d="{bar_path(98, y + 22, 6 * q, 19, True)}"/>', text(106 + 6 * g, y + 14, str(g)), text(106 + 6 * q, y + 37, str(q))]
b += ['<rect class="s2" x="98" y="6" width="12" height="12" rx="2"/>', text(116, 16, 'GPT-2, 2019'), '<rect class="s1" x="230" y="6" width="12" height="12" rx="2"/>', text(248, 16, 'Qwen3, 2025')]
F['h7_tokens'] = svg(720, 272, 'Tokens for one short sentence. ' + ' '.join(f'{k}: GPT-2 {g}, Qwen3 {q}.' for k, (g, q) in r['langs'].items()), b)

# 4. MinHash, formula and measurement
r = res('h7_clean'); L, T, pw, ph = 62, 36, 470, 230
X = lambda v: L + (v - 0.4) / 0.6 * pw
Y = lambda v: T + ph - v * ph
b = frame(L, T, pw, ph, (0, .25, .5, .75, 1), Y, (.4, .5, .6, .7, .8, .9, 1), X, 'true overlap J of two pages', 'chance to be called a copy', fy=lambda v: f'{v:.0%}')
b.append('<polyline class="l2" points="' + ' '.join(f'{X(j / 100):.1f},{Y(1 - (1 - (j / 100) ** 8) ** 14):.1f}' for j in range(40, 101)) + '"/>')
b += [dot(X(j), Y(h), 's1', f'overlap {j:.2f}: {h:.1%} of 500 pairs') for j, h, _ in r['pairs']]
b += [text(X(1) + 12, Y(1) + 4, 'line: the formula'), text(X(1) + 12, Y(1) + 24, 'dots: our 500 pairs each')]
F['h7_minhash'] = svg(720, 314, 'The chance that two pages are called copies rises from 5 percent at an overlap of 0.5 to almost 100 percent at 0.9.', b)

# 5. the layer, one change at a time
r = res('h7_layer'); b = []; m = [(a[2] + a[3]) / 2 for a in r]; lo = min(min(a[2:]) for a in r) - 0.03; k = 380 / (max(max(a[2:]) for a in r) - lo)
for i, a in enumerate(r):
    y = 36 + i * 42; x = lambda v: 226 + (v - lo) * k
    b += [text(214, y + 5, a[0], 't-note', 'end'), f'<line class="l1" x1="{x(min(a[2:])):.1f}" y1="{y}" x2="{x(max(a[2:])):.1f}" y2="{y}"/>', dot(x(a[2]), y, 's1', f'seed 0: {a[2]:.3f}'), dot(x(a[3]), y, 's1', f'seed 1: {a[3]:.3f}'), text(x(max(a[2:])) + 14, y + 5, f'{m[i]:.3f}')]
b += [text(226, 12, 'test loss, lower (left) is better; each dot is one seed, the number is the mean', 't-tick')]
F['h7_layer'] = svg(720, 46 + 42 * len(r), 'Mean test loss: ' + ', '.join(f'{a[0]} {v:.3f}' for a, v in zip(r, m)) + '.', b)

# 6. all weights and working weights, from the reports
M = [('Switch-C, 2021', 1571, None), ('Mixtral 8x7B, 2023', 47, 13), ('DeepSeek-V3, 2024', 671, 37), ('Kimi K2, 2025', 1040, 32), ('gpt-oss-120b, 2025', 116.8, 5.1), ('DeepSeek-V4-Pro, 2026', 1600, 49), ('Mistral Large 4, 2026', 1000, 52), ('MiniMax-M4, 2026', 2740, 66), ('Kimi K3, 2026', 2800, 104)][1:]
b = ['<rect class="s2" x="186" y="4" width="12" height="12" rx="2"/>', text(204, 14, 'all weights'), '<rect class="s1" x="300" y="4" width="12" height="12" rx="2"/>', text(318, 14, 'weights that work for one token')]
for i, (n, tot, act) in enumerate(M):
    y = 30 + i * 36; w = lambda v: 400 * v / 2800
    b += [text(176, y + 18, n, 't-note', 'end'), f'<path class="s2" d="{bar_path(186, y, w(tot), 13, True)}"/>', f'<path class="s1" d="{bar_path(186, y + 14, max(2, w(act)), 11, True)}"/>', text(194 + w(tot), y + 12, (f'{tot / 1000:g}T' if tot >= 1000 else f'{tot:g}B') + f', {act:g}B work ({100 * act / tot:.1f}%)')]
F['h7_moe'] = svg(760, 30 + 36 * len(M), 'All weights and working weights of eight open models: ' + '; '.join(f'{n}: {t:g} and {a:g} billion' for n, t, a in M) + '.', b)

# 7. the router with two favourites
r = res('h7_experts'); b = []
for j, (k, n) in enumerate((('none', 'no help'), ('loss', 'balance loss (Switch)'), ('bias', 'moving bias (DeepSeek-V3)'))):
    x0 = 40 + j * 232; b.append(text(x0 + 92, 18, n, 't-title', 'middle'))
    for i, v in enumerate(r[k][0]):
        h = v * 5.2; b += [f'<path class="s{j + 1}" d="{bar_path(x0 + i * 23, 206 - h, 18, h)}"/>', text(x0 + i * 23 + 9, 200 - h, f'{v:.0f}', 't-tick', 'middle')]
    b += [f'<line class="axis" x1="{x0 - 4}" y1="206" x2="{x0 + 188}" y2="206"/>', f'<line class="grid" stroke-dasharray="4 4" x1="{x0 - 4}" y1="{206 - 12.5 * 5.2:.1f}" x2="{x0 + 188}" y2="{206 - 12.5 * 5.2:.1f}"/>']
b.append(text(360, 232, 'percent of the tokens for each of 8 experts, busiest first; the dashed line is an even share, 12.5%', 't-tick', 'middle'))
F['h7_router'] = svg(740, 244, 'Share of tokens for eight experts. Without help from ' + ' to '.join(f'{r["none"][0][i]:.1f}' for i in (0, 7)) + ' percent; with the balance loss from ' + ' to '.join(f'{r["loss"][0][i]:.1f}' for i in (0, 7)) + '; with a moving bias from ' + ' to '.join(f'{r["bias"][0][i]:.1f}' for i in (0, 7)) + '.', b)

# the two layers side by side, from the older page, with a correct label for MLA
old = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'figs_old7.json')))['old7_5']; assert old.count('GQA or MLA: shared K, V') == 1
F['h7_layers'] = old.replace('GQA or MLA: shared K, V', 'GQA or MLA: smaller store')

# 8. how often to save
r = res('h7_failures'); S = r['sim']
F['h7_saves'] = lines_chart(720, 320, 'Share of useful time against minutes between saves: it is highest near 18 minutes.', [s[0] for s in S], [('useful', [100 * s[1] for s in S], 'l1', 's1')], 'minutes of work between two saves (log scale)', 'share of the 54 days that is useful work, %', 30, 90, range(30, 91, 10), xlog=True, fmt=lambda v: f'{v:.1f}' if isinstance(v, float) else f'{v}', right=130)
import re
c = re.findall(r'<circle[^>]*?cx="([\d.]+)" cy="([\d.]+)"', F['h7_saves']); top = max(S, key=lambda s: s[1]); cx, cy = map(float, c[S.index(top)])
F['h7_saves'] = F['h7_saves'].replace('</svg>', text(cx, cy - 12, f'{top[0]} minutes: {100 * top[1]:.1f}%', 't-note', 'middle') + '</svg>')

# 9. the student and the teacher
r = res('h7_distill'); m = r['mean']; b = []
for g, size in enumerate(('1000', '60000')):
    y0 = 24 + g * 150; b.append(text(224, y0, f'{int(size):,} pictures for the student', 't-title'))
    for i, (n, v, c) in enumerate((('from the labels', m[size]['labels'], 's2'), ("from the teacher", m[size]['teacher'], 's1'), ('from the teacher, no 3s', m[size]['no3'], 's3'))):
        y = y0 + 12 + i * 36; w = (v - 0.7) / 0.3 * 400
        b += [text(212, y + 18, n, 't-note', 'end'), f'<path class="{c}" d="{bar_path(224, y, w, 26, True)}"/>', text(232 + w, y + 18, f'{100 * v:.1f}%')]
b.append(text(224, 308, f'right answers on 10,000 test digits; bars start at 70%; teacher: {100 * r["teacher"]:.1f}%', 't-tick'))
F['h7_distill'] = svg(720, 320, 'Right answers of the student. ' + ' '.join(f'With {int(q):,} pictures: from labels {100 * m[q]["labels"]:.1f} percent, from the teacher {100 * m[q]["teacher"]:.1f}, from the teacher without 3s {100 * m[q]["no3"]:.1f}.' for q in ('1000', '60000')), b)

json.dump(F, open(os.path.join(HERE, 'results', 'figs_part7.json'), 'w')); print(len(F), 'figures')
