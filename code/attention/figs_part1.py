"""Figures for the pages of part1.md, drawn from results/part1*.json."""
import json
from figlib import svg, text, box, arrow, heatmap, lines_chart

R = json.load(open('results/part1.json'))
F = {}


t = R['toy']
F['p1_toy'] = svg(760, 290, 'The attention matrix of the four-token example: each row is one token, masked future positions are empty, and every row sums to 1.',
                  heatmap(230, 40, t['A'], t['tokens'], t['tokens'], 54, show_values=True, mask_upper=True, label_w=70)
                  + [text(560, 70, 'each row: where one token looks', 't-tick'), text(560, 90, 'empty cells: the future (masked)', 't-tick'),
                     text(560, 110, 'every row sums to 1', 't-tick')])

s = R['scaling']
ds = [int(k) for k in s]
F['p1_scaling'] = lines_chart(760, 300, 'The largest softmax weight as the vector size grows, with and without dividing the scores by the square root of d.',
                              ds, [('without ÷√d', [s[str(d)]['max_weight_raw'] for d in ds], 'l2', 's2'),
                                   ('with ÷√d', [s[str(d)]['max_weight_scaled'] for d in ds], 'l1', 's1')],
                              'vector length d (log scale)', 'largest share in a softmax over 64 keys', 0, 1, [0, 0.25, 0.5, 0.75, 1.0], xlog=True,
                              fmt=lambda v: f'{v:.2f}')


def heads():
    b = [box(20, 112, 80, 40, 'box'), text(60, 137, 'x', 't-math', 'middle')]
    for i in range(4):
        y = 22 + i * 58
        b += [arrow(102, 132, 150, y + 20), box(150, y, 150, 40, 'box-1' if i == 0 else 'box', 8),
              text(225, y + 25, f'head {i + 1}: own Wq, Wk, Wv', 't-tick', 'middle'),
              arrow(302, y + 20, 340, y + 20), box(340, y, 70, 40, 'box', 8), text(375, y + 25, f'A{i + 1}·V{i + 1}', 't-tick', 'middle'),
              arrow(412, y + 20, 470, 132)]
    b += [box(470, 104, 110, 56, 'box-2', 10), text(525, 129, 'concatenate', 't-note', 'middle'), text(525, 148, 'all heads', 't-tick', 'middle'),
          arrow(582, 132, 620, 132), box(620, 112, 70, 40, 'box-3', 8), text(655, 137, '× Wo', 't-math', 'middle'),
          text(400, 270, 'Each head learns its own pattern; the output projection blends them back into one vector per token.', 't-tick', 'middle')]
    return svg(760, 284, 'Multi-head attention runs several attention heads in parallel, each with its own projections, concatenates their outputs and mixes them with an output projection.', b)
F['p1_heads'] = heads()

r = R['real']
words = r['tokens']
b = []
for k, (key, title) in enumerate((('sink', 'attention sink'), ('previous', 'previous token'), ('coref', 'pronoun → noun'))):
    h = r[key]
    b += heatmap(10 + k * 252, 44, h['matrix'], words, words, 15.5, title=f"{title} (L{h['layer']} H{h['head']})", mask_upper=True, label_w=62)
F['p1_real'] = svg(770, 300, 'Three real attention heads from Qwen2.5-0.5B on the sentence “The cat sat on the mat because it was tired”: one puts its attention on the first token, one looks at the previous token, one links “it” to “cat”.', b)

import math

def vectors():
    words = [('cat', [0.8, -1.2, 0.3, 2.1]), ('dog', [0.7, -1.0, 0.5, 1.9]), ('mat', [-1.4, 0.6, 1.1, -0.2])]
    b = [text(20, 26, 'Each token becomes a list of numbers (a vector). Real models use hundreds or thousands of numbers per token.', 't-tick')]
    for i, (w, v) in enumerate(words):
        y = 50 + i * 62
        b += [box(20, y, 90, 40, 'box', 8), text(65, y + 25, w, 't-strong', 'middle'), arrow(112, y + 20, 160, y + 20)]
        for j, n in enumerate(v):
            b += [box(164 + j * 70, y + 2, 62, 36, 'box-1' if i < 2 else 'box-2', 6), text(195 + j * 70, y + 25, f'{n:+.1f}', 't-val', 'middle')]
        b.append(text(470, y + 25, '…', 't-strong'))
    b += [text(520, 81, '"cat" and "dog" get similar numbers:', 't-tick'), text(520, 99, 'they mean similar things.', 't-tick'),
          text(520, 205, '"mat" gets different numbers.', 't-tick')]
    return svg(780, 250, 'Every token is turned into a vector: a list of numbers. Similar words get similar numbers.', b)
F['p1_vectors'] = vectors()


def dot_product():
    b = []
    cases = [('nearly the same direction', 18, 'big and positive'), ('at a right angle', 90, 'zero'), ('nearly opposite', 162, 'negative')]
    for i, (lab, ang, word) in enumerate(cases):
        cx, cy = 130 + i * 250, 130
        a = math.radians(ang)
        val = math.cos(a)                              # dot product of two unit-length vectors
        b += [f'<line class="path" x1="{cx}" y1="{cy}" x2="{cx + 80}" y2="{cy}" marker-end="url(#ah-on)"/>',
              f'<line class="key-line" x1="{cx}" y1="{cy}" x2="{cx + 78 * math.cos(a):.1f}" y2="{cy - 78 * math.sin(a):.1f}" marker-end="url(#ah-2)"/>',
              f'<circle class="node" cx="{cx}" cy="{cy}" r="4"/>',
              text(cx + 10, 40, lab, 't-title', 'middle'), text(cx + 10, 205, f'dot product: {val:+.2f}', 't-val', 'middle'),
              text(cx + 10, 225, f'({word})', 't-tick', 'middle')]
    b.append(text(20, 262, 'Blue: a query. Orange: a key. Both have length 1, so the dot product is the cosine of the angle between them.', 't-tick'))
    return svg(780, 276, 'The dot product is large when two vectors point the same way, zero when they are at a right angle, and negative when they point in opposite directions.', b)
F['p1_dot'] = dot_product()


# ---- induction heads, FlashAttention and cross-attention: part1_heads.py, part1_flash.py, part1_cross.py
H = json.load(open('results/part1_heads.json'))['induction']['Qwen/Qwen2.5-0.5B']
P = H['pattern']
F['p1_induction'] = svg(620, 500, 'The attention of one induction head on eight words that are repeated in the same order. In the second copy, every word looks at the word that followed its first copy, so the dark cells form a second diagonal.',
                        heatmap(20, 40, P['matrix'], P['tokens'], P['tokens'], 24, mask_upper=True, label_w=80, title=f"Layer {P['layer']}, head {P['head']}: rows look at columns")
                        + [text(490, 300, 'the second copy', 't-note'), text(490, 320, 'finds its place', 't-note'), text(490, 340, 'in the first', 't-note')])

R2 = json.load(open('results/part1_flash.json'))['runs']
get = lambda kind, back, what: [r[what] for r in R2 if r['kind'] == kind and r['device'] == 'cpu' and r['back'] == back]
ns = [1024, 2048, 4096, 8192]
F['p1_flash'] = lines_chart(760, 310, 'Extra memory of one attention layer, forward and backward, for 1,024 to 8,192 tokens. The written-out version grows four times with each doubling, PyTorch stays near the bottom.',
                            ns, [('written out', [v / 1024 for v in get('written', True, 'extra_MB')], 'l2', 's2'), ('PyTorch', [v / 1024 for v in get('pytorch', True, 'extra_MB')], 'l1', 's1')],
                            'tokens (log scale)', 'extra memory, GiB', 0, 7, [0, 1, 2, 3, 4, 5, 6, 7], xlog=True, fmt=lambda v: f'{v:.2f}' if v % 1 else f'{v:.0f}')

C = json.load(open('results/part1_cross.json'))['real']
clean = lambda w: [x.replace('\u2581', '').replace('</s>', 'end') for x in w]
F['p1_align'] = svg(560, 510, 'Cross-attention of a translation model. Rows are the German tokens, columns the English tokens. Katze looks at cat, sie looks at it, and müde looks at tired.',
                    heatmap(20, 36, C['layers'][4], clean(C['german']), clean(C['english']), 27, label_w=80, title='German rows look at English columns'))

json.dump(F, open('results/figs_part1.json', 'w'))
print(len(F), 'figures:', list(F))
