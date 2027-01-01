"""Figures of source 5 (position), drawn from results/part5_*.json. Every number in them is measured or read from a config file."""
import json, math
from figlib import svg, text, lines_chart, bar_path

P, T, Q, L = (json.load(open(f'results/part5_{n}.json')) for n in ('position', 'tiny', 'rope', 'long'))
F = {}
log = lambda vals: [math.log2(v) for v in vals]
unlog = lambda v: f'{2 ** v:,.0f}' if 2 ** v >= 100 else f'{2 ** v:.1f}'


def dashed(s, x, label, y=44, anchor='start'):
    """A dashed vertical line with a label, put on top of a finished chart."""
    return s.replace('</svg>', f'<line class="edge" stroke-dasharray="5 4" x1="{x:.1f}" y1="30" x2="{x:.1f}" y2="{s_h(s) - 50}"/>' + text(x + (8 if anchor == 'start' else -8), y, label, 't-tick', anchor) + '</svg>')


def s_h(s): return int(s.split('viewBox="0 0 ')[1].split('"')[0].split()[1])


# ---- page 1
d = [1, 2, 5, 10, 50, 100, 300]
F['p5_learned'] = lines_chart(760, 300, 'Mean cosine between two learned position vectors by the distance of their places, for GPT-2 and BERT.', d,
                              [('GPT-2', [P['gpt2']['cosine'][str(k)] for k in d], 'l1', 's1'), ('BERT', [P['bert-base-uncased']['cosine'][str(k)] for k in d], 'l2', 's2')],
                              'places between the two vectors (log scale)', 'cosine: 1 = same direction', -0.6, 1, [-0.5, 0, 0.5, 1], xlog=True, fmt=lambda v: f'{v:.2f}')

mid = [128 + 256 * i for i in range(8)]
names = dict(sine='waves', none='no position', rope='RoPE', alibi='ALiBi')
F['p5_tiny'] = dashed(lines_chart(760, 340, 'Perplexity per byte by place for four small models trained on 256 bytes. Waves, no position, RoPE and ALiBi, read up to 2,048 bytes. The model with learned vectors stops at 256.', mid,
                      [(names[k], log(T[k]['perplexity']), f'l{c}', f's{c}') for k, c in (('sine', 2), ('none', 4), ('rope', 1), ('alibi', 3))],
                      'place in the text, in bytes (middle of each block of 256)', 'perplexity for each byte (log scale)', 1.8, 5, [2, 3, 4, 5], xticks=[128, 640, 1152, 1664], fmt=unlog, right=180),
                      64 + 128 / (mid[-1] - mid[0]) * (760 - 64 - 180), 'trained up to here')

# ---- page 2
i = list(range(1, 33))
W = Q['waves']
pick = [('base 10,000', 'RoFormer paper, 10,000', 3), ('150,000', 'gpt-oss, 150,000', 4), ('1,000,000', 'Qwen2.5, 1,000,000', 1), ('10,000,000', 'Qwen3-Next, 10,000,000', 2)]
s = lines_chart(760, 340, 'Wavelength of each of the 32 pairs for the bases 10,000, 150,000, 1,000,000 and 10,000,000.', i,
                [(n, [math.log10(v) for v in W[k]['waves']], f'l{c}', f's{c}') for n, k, c in pick], 'pair, from the fastest to the slowest', 'places for one full turn (log scale)', 0, 8, [1, 2, 3, 4, 5, 6],
                xticks=[1, 8, 16, 24, 32], fmt=lambda v: f'{10 ** v:,.0f}', right=250)
y = 30 + 260 * (1 - math.log10(32768) / 8)
F['p5_waves'] = s.replace('</svg>', f'<line class="edge" stroke-dasharray="5 4" x1="64" y1="{y:.1f}" x2="510" y2="{y:.1f}"/>' + text(72, y - 8, '32,768 places', 't-tick') + '</svg>')


def bars(x0, w, vals, ymax, ticks, title, fmt, cls):
    T0, ph = 50, 180; b = [text(x0, 24, title, 't-title')]
    Y = lambda v: T0 + ph * (1 - v / ymax)
    for t in ticks: b += [f'<line class="grid" x1="{x0 + 34}" y1="{Y(t):.1f}" x2="{x0 + w}" y2="{Y(t):.1f}"/>', text(x0 + 28, Y(t) + 4, fmt(t), 't-tick', 'end')]
    step = (w - 40) / len(vals)
    for k, v in enumerate(vals):
        h = max(1.5, abs(v) / ymax * ph); x = x0 + 38 + k * step
        b.append(f'<g class="mark"><title>pair {k + 1}: {v:.3f}</title><path class="{cls} bar-mark" d="{bar_path(round(x, 1), round(T0 + ph - h, 1), round(step * .72, 1), round(h, 1), r=2)}"/></g>')
    b += [f'<line class="axis" x1="{x0 + 34}" y1="{T0 + ph}" x2="{x0 + w}" y2="{T0 + ph}"/>', text(x0 + 38, T0 + ph + 20, 'pair 1, fast', 't-tick'), text(x0 + w, T0 + ph + 20, 'pair 32, slow', 't-tick', 'end')]
    return b


F['p5_pairs'] = svg(760, 268, 'Left: the lead of the word before, split over the 32 pairs, for layer 8 head 7 of Qwen2.5-0.5B. Right: the share of the size of queries and keys in each pair, mean over 336 heads.',
                    bars(6, 356, Q['pairs']['8.7']['lead'], 8, [0, 2, 4, 6, 8], 'Lead of the word before, one head', lambda v: f'{v:.0f}', 's1')
                    + bars(396, 356, Q['size_by_pair'], .16, [0, .05, .1, .15], 'Share of the size, all heads', lambda v: f'{v:.0%}', 's2'))

# ---- page 3
if 'stretch' in T:
    Z, A = T['stretch']['zero_shot'], T['stretch']['after_training']
    F['p5_stretch'] = dashed(lines_chart(760, 340, 'Perplexity per byte by place for the small RoPE model trained on 256 bytes, with the rotation as trained, interpolated, NTK-aware and YaRN, without more training.', mid,
                             [(n, log(Z[k]), f'l{c}', f's{c}') for n, k, c in (('as trained', 'none', 2), ('all pairs / 8', 'pi', 4), ('NTK-aware', 'ntk', 3), ('YaRN', 'yarn', 1))],
                             'place in the text, in bytes (middle of each block of 256)', 'perplexity for each byte (log scale)', 1.8, 5.2, [2, 3, 4, 5], xticks=[128, 640, 1152, 1664], fmt=unlog, right=230),
                             64 + 128 / (mid[-1] - mid[0]) * (760 - 64 - 230), 'trained up to here')
m = L['tables']['models']['DeepSeek-V3']['slower']
th = [10000 ** (-2 * k / 64) for k in range(32)]
nb = [(40 ** (2 * k / 62)) for k in range(32)]
F['p5_slower'] = lines_chart(760, 320, 'How much each of the 32 pairs is slowed for a text 40 times longer, for position interpolation, NTK-aware scaling and YaRN with the settings of DeepSeek-V3.', i,
                             [('interpolation', [math.log2(40)] * 32, 'l4', 's4'), ('NTK-aware', log(nb), 'l3', 's3'), ('YaRN (DeepSeek-V3)', log(m), 'l1', 's1')],
                             'pair, from the fastest to the slowest', 'slowed by this factor (log scale)', 0, 5.6, [0, 1, 2, 3, 4, 5], xticks=[1, 8, 16, 24, 32], fmt=lambda v: f'{2 ** v:.0f}×', right=230)
if 'far_none' in L:
    k = [4096 + 8192 * j for j in range(8)]
    v = [L['far_' + w]['blocks'] for w in ('none', 'pi', 'yarn')]
    top = max(map(max, v))
    F['p5_far'] = dashed(lines_chart(760, 320, 'Perplexity of Qwen2.5-0.5B on one text of 65,536 tokens, by place, as trained, interpolated by 2 and with YaRN for 2 times the length.', k,
                         [(n, a, f'l{c}', f's{c}') for n, a, c in zip(('as trained', 'all pairs / 2', 'YaRN'), v, (2, 4, 1))], 'place in the text, in tokens (middle of each block of 8,192)', 'perplexity', 0, math.ceil(top / 10) * 10,
                         [10 * j for j in range(0, math.ceil(top / 10) + 1, 1 if top < 60 else 2)], xticks=[k[0], k[2], k[4], k[6]], fmt=lambda a: f'{a:.1f}', right=190), 64 + (32768 - 4096) / (k[-1] - k[0]) * (760 - 64 - 190), 'trained up to here')
if 'middle' in L:
    a = L['middle']['accuracy']; x = [int(j) for j in a]
    F['p5_middle'] = lines_chart(760, 290, 'Share of correct answers of Qwen2.5-1.5B-Instruct by the line that holds the answer, among 140 lines.', x, [('correct', list(a.values()), 'l1', 's1')],
                                 'line that holds the answer, of 140', 'share of correct answers', 0, 1, [0, .25, .5, .75, 1], fmt=lambda v: f'{v:.0%}', right=150)

json.dump(F, open('results/figs_part5.json', 'w'))
print(len(F), 'figures:', list(F))
