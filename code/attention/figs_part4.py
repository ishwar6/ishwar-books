"""Figures for Part 4, drawn from results/part4.json and results/part4_train.json."""
import json, math, os, re
from figlib import svg, text, box, arrow, bar_path, lines_chart

R = json.load(open('results/part4.json'))
TR = json.load(open('results/part4_train.json')) if os.path.exists('results/part4_train.json') else None
F = {}


def smooth(keep, w, h, label, xs, *a, **k):
    """A line drawn from many computed points. Only the points in `keep` get a mark."""
    s = lines_chart(w, h, label, xs, *a, **k)
    return re.sub(r'<g class="mark"><title>.*?, ([\d,]+): .*?</g>', lambda m: m[0] if int(m[1].replace(',', '')) in keep else '', s)


c = R['capacity']
F['p4_capacity'] = lines_chart(760, 300, 'Error when reading back n random facts from a 64 by 64 memory, for linear attention and the delta rule.',
                               c['n'], [('linear attention', c['linear'], 'l2', 's2'), ('delta rule', c['delta'], 'l1', 's1')],
                               'facts stored in a 64 × 64 memory (log scale)', 'read-back error (0 = perfect)', 0, 2.2, [0, 0.5, 1.0, 1.5, 2.0],
                               xlog=True, xticks=[4, 16, 64, 256], fmt=lambda v: f'{v:.2f}', right=190)

fd = R['fade']
days = list(range(0, 501, 2))
F['p4_fade'] = smooth((0, 10, 50, 100, 250, 500), 760, 290, 'How much of a stored fact remains after t more tokens, for forget gates alpha of 0.9, 0.99 and 0.999.',
                      days, [(f'α = {a}', [float(a) ** n for n in days], f'l{i + 1}', f's{i + 1}') for i, a in enumerate(fd['alphas'])],
                      'tokens since the fact was written', 'strength left (α^t)', 0, 1, [0, 0.25, 0.5, 0.75, 1.0],
                      xticks=[0, 100, 250, 500], fmt=lambda v: f'{v:.2f}', right=160)


def strips():
    rows = [('Qwen3-Next-80B (48 layers)', ['g' if (i + 1) % 4 else 'a' for i in range(48)]),
            ('Kimi Linear 48B (27 layers)', ['a' if i + 1 in (4, 8, 12, 16, 20, 24, 27) else 'g' for i in range(27)]),
            ('Nemotron-H-8B (52 layers)', [{'M': 'm', '-': 'f', '*': 'a'}[ch] for ch in 'M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-'])]
    cls = {'g': 's1', 'a': 's2', 'm': 's3', 'f': 'box'}
    tip = {'g': 'linear (Gated DeltaNet / KDA)', 'a': 'full attention', 'm': 'Mamba-2', 'f': 'MLP only (no token mixing)'}
    b = []
    for r, (name, pat) in enumerate(rows):
        y = 30 + r * 64
        b.append(text(20, y, name, 't-note'))
        w = min(12, 720 / len(pat))
        for i, k in enumerate(pat):
            b.append(f'<g class="mark"><title>layer {i + 1}: {tip[k]}</title><rect class="{cls[k]}" x="{20 + i * w:.1f}" y="{y + 10}" width="{w - 2:.1f}" height="26" rx="2"/></g>')
    ly = 30 + 3 * 64 + 4
    for j, (k, lab) in enumerate((('g', 'linear: Gated DeltaNet or KDA'), ('m', 'Mamba-2'), ('a', 'full attention'), ('f', 'MLP only'))):
        x = 20 + j * 190
        b += [f'<rect class="{cls[k]}" x="{x}" y="{ly}" width="12" height="12" rx="2"/>', text(x + 18, ly + 11, lab, 't-tick')]
    return svg(760, ly + 26, 'Layer patterns of three hybrid models: Qwen3-Next, Kimi Linear and Nemotron-H. Most layers are linear or Mamba-2; only a few are full attention.', b)
F['p4_hybrids'] = strips()

m = R['memory']['qwen3_next']['curve']
# both formulas are exact lines: bytes per token and layer from the measured end point, plus the fixed state
ctx, per, fixed = m['context'], m['all_attention_gib'][-1] / 48 / m['context'][-1], R['memory']['qwen3_next']['gdn_state_mib'] / 1024
many = sorted({round(ctx[0] * (ctx[-1] / ctx[0]) ** (i / 120)) for i in range(121)} | set(ctx))
for n, a, y in zip(ctx, m['all_attention_gib'], m['hybrid_gib']):
    assert abs(48 * per * n - a) < 1e-6 and abs(12 * per * n + fixed - y) < 0.01, (n, a, y)
F['p4_memory'] = smooth(ctx, 760, 300, 'Memory for one conversation in Qwen3-Next-80B: if all 48 layers were attention, versus the real hybrid with 12 attention layers plus fixed Gated DeltaNet state.',
                        many, [('all 48 layers attention', [48 * per * n for n in many], 'l2', 's2'), ('hybrid, 16-bit memory', [12 * per * n + fixed for n in many], 'l1', 's1')],
                        'tokens in the conversation (log scale)', 'memory, GiB', 0, 24, [0, 6, 12, 18, 24], xlog=True,
                        xticks=[4096, 16384, 65536, 262144], fmt=lambda v: f'{v:.2f}', right=220)

t = R['decode_timing']['results']
ns = [int(n) for n in t]
F['p4_decode'] = lines_chart(760, 300, 'Time for one decode step of one layer: gated softmax attention over a growing cache versus one Gated DeltaNet state update.',
                             ns, [('attention', [t[str(n)]['attention_ms'] for n in ns], 'l2', 's2'),
                                  ('Gated DeltaNet', [t[str(n)]['gdn_ms'] for n in ns], 'l1', 's1')],
                             'tokens so far (log scale)', 'milliseconds per step', 0, 6, [0, 2, 4, 6], xlog=True,
                             xticks=[4096, 16384, 65536, 262144], fmt=lambda v: f'{v:.2f}', right=190)

if TR:
    order = [k for k in ('softmax', 'gated', 'linear', 'gdn', 'hybrid') if k in TR]
    nice = {'softmax': 'softmax attention', 'gated': 'gated attention', 'linear': 'linear attention', 'gdn': 'Gated DeltaNet', 'hybrid': 'hybrid 3 GDN : 1 gated'}
    colour = {'softmax': 's2', 'gated': 's4', 'linear': 's3', 'gdn': 's1', 'hybrid': 's1'}
    L, W, T0, band = 210, 760, 14, 36
    lo, hi = 0, max(TR[k]['val_bits_per_byte'] for k in order) + 0.05
    b = []
    for i, k in enumerate(order):
        v = TR[k]['val_bits_per_byte']; y = T0 + i * band
        bw = (v - lo) / (hi - lo) * (W - L - 90)
        b += [f'<g class="mark"><title>{nice[k]}: {v:.3f} bits per byte</title><path class="{colour[k]} bar-mark" d="{bar_path(L, y, bw, 22, horizontal=True)}"/></g>',
              text(L - 10, y + 16, nice[k], 't-tick', 'end'), text(L + bw + 8, y + 16, f'{v:.3f}', 't-val')]
    b.append(text(L, T0 + len(order) * band + 18, f'bits per byte on a held-out book (lower is better)', 't-tick'))
    F['p4_lm'] = svg(W, T0 + len(order) * band + 30, 'Next-byte prediction on a held-out book for three small models that differ only in their token-mixing layers.', b)
    ns2 = [32, 64, 128, 256]
    EXTRA = json.load(open('results/part4_runs/extra_seed1.json'))['gated']
    F['p4_recall'] = lines_chart(760, 320, 'Recall accuracy as the number of stored facts grows, for the three small models after 3,000 training steps, with a second run of gated attention.',
                                 ns2, [(nice[k], [TR[k]['recall_accuracy'][str(n)] for n in ns2], f'l{c}', f's{c}') for k, c in (('softmax', 2), ('gated', 4), ('linear', 3)) if k in TR]
                                 + [('gated, second start', [EXTRA['recall_accuracy'][str(n)] for n in ns2], 'l1', 's1')],
                                 'facts to remember (log scale)', 'share of lookups answered correctly', 0, 1, [0, 0.25, 0.5, 0.75, 1.0],
                                 xlog=True, xticks=ns2, fmt=lambda v: f'{v:.2f}', right=230)

json.dump(F, open('results/figs_part4.json', 'w'))
print(len(F), 'figures:', list(F))
