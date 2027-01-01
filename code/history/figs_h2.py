"""Figures of source part 2. Writes results/figs_part2.json (key -> svg). CSS classes only, no colours.
Our numbers come from results/h2_*.json. Paper numbers: Russakovsky et al. 2015 (Tables 5 to 7, section 6.4), He et al. 2015 (Table 5), Bahdanau et al. 2014 (Table 1)."""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', 'papers', 'deepseek-v32'))
from figlib import svg, text, box, esc, bar_path, lines_chart, heatmap
load = lambda n: json.load(open(os.path.join(H, 'results', f'h2_{n}.json'))) if os.path.exists(os.path.join(H, 'results', f'h2_{n}.json')) else None
F = {}


def bars(title, rows, unit, top, label, note=None, left=230):
    """rows: (name, value, class, text). Horizontal bars with the value at the end."""
    b = [text(20, 28, title, 't-title')]; y = 52
    for name, v, cls, *rest in rows:
        if name is None: y += 14; continue
        w = max(2, (700 - left - 80) * v / top); b.append(text(left - 10, y + 17, name, 't-note', 'end'))
        b.append(f'<g class="mark"><title>{esc(name)}: {v}{unit}</title><path class="{cls}" d="{bar_path(left, y, w, 24, True)}"/></g>'); b.append(text(left + w + 8, y + 17, f'{v:g}{unit}', 't-strong')); y += 34
    if note: y += 18; b.append(text(20, y, note, 't-muted')); 
    return svg(720, y + 18, label, b)


d = load('return'); g = {(r['name'], r['n']): round(r['mean'], 1) for r in d['rows']}; rows = []
for n, t in (('sigmoid, old start', 'old recipe'), ('ReLU, new start', 'ReLU, new start'), ('ReLU, new start, dropout', 'and dropout')):
    rows += [(f'{t}, 1,000 images', g[n, 1000], 's2'), (f'{t}, 60,000 images', g[n, 60000], 's1'), (None, 0, '')]
F['return'] = bars('Test error on handwritten digits (lower is better)', rows[:-1], '%', 100, 'Test error of one eight-layer network. Old recipe: ' + '; '.join(f'{a}: {b} percent' for a, b, *_ in rows if a), 'Guessing gives about 90%. Mean of 3 seeds.', 262)
F['ilsvrc2012'] = bars('ImageNet contest 2012: top-5 error (lower is better)', [('SuperVision (AlexNet)', 16.4, 's1'), ('ISI, Tokyo', 26.2, 's2'), ('VGG, Oxford', 27.0, 's2'), ('XRCE and INRIA', 27.1, 's2'), ('UvA, Amsterdam', 29.6, 's2'), ('LEAR and XRCE', 34.5, 's2')], '%', 40,
    'Top-5 error of the six teams in 2012: SuperVision 16.4 percent, ISI 26.2, VGG of Oxford 27.0, XRCE and INRIA 27.1, University of Amsterdam 29.6, LEAR and XRCE 34.5.', 'Blue: a deep network. Orange: features designed by hand.')
e = load('eye')
F['eye'] = lines_chart(720, 330, f"Accuracy against the shift in pixels. The convolutional network falls from {e['convolutional']['acc'][0]:.1f} to {e['convolutional']['acc'][-1]:.1f} percent, the plain one from {e['plain']['acc'][0]:.1f} to {e['plain']['acc'][-1]:.1f}.",
    e['shifts'], [('convolutional', e['convolutional']['acc'], 'l1', 's1'), ('plain', e['plain']['acc'], 'l2', 's2')], 'pixels moved to the right', 'correct (%)', 0, 100, [0, 25, 50, 75, 100], fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}', right=190)


def winners():
    data = [(2010, 28.2, 'NEC', 's2'), (2011, 25.8, 'XRCE', 's2'), (2012, 16.4, 'AlexNet', 's1'), (2013, 11.7, 'Clarifai', 's1'), (2014, 6.7, 'GoogLeNet', 's1'), (2015, 3.57, 'ResNet', 's1')]
    L, B, Ht = 60, 330, 250; b = [text(20, 28, 'ImageNet contest: top-5 error of the winner', 't-title')]; Y = lambda v: B - Ht * v / 30
    for t in (0, 10, 20, 30): b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="700" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, f'{t}%', 't-tick', 'end')]
    for i, (y, v, n, c) in enumerate(data):
        x = L + 22 + i * 106
        b += [f'<g class="mark"><title>{y} {n}: {v}%</title><path class="{c}" d="{bar_path(x, round(Y(v), 1), 62, round(B - Y(v), 1))}"/></g>', text(x + 31, Y(v) - 8 if i < 4 else Y(5.1) - 20 if i == 4 else Y(5.1) - 8, f'{v:g}%', 't-strong', 'middle'), text(x + 31, B + 20, y, 't-tick', 'middle'), text(x + 31, B + 38, n, 't-note', 'middle')]
    b += [f'<line class="edge" stroke-dasharray="6 5" x1="{L}" y1="{Y(5.1):.1f}" x2="700" y2="{Y(5.1):.1f}"/>', text(20, B + 66, 'Dashed line: one trained person, 5.1%. Blue: deep networks. No extra training data.', 't-muted')]
    return svg(720, B + 82, 'Winners by year: 2010 NEC 28.2 percent, 2011 XRCE 25.8, 2012 AlexNet 16.4, 2013 Clarifai 11.7, 2014 GoogLeNet 6.7, 2015 ResNet 3.57. One trained person made 5.1 percent.', b)


F['winners'] = winners()
F['bleu'] = bars('English to French, BLEU (higher is better)', [('one vector, 30 words', 13.93, 's2'), ('attention, 30 words', 21.5, 's1'), (None, 0, ''), ('one vector, 50 words', 17.82, 's2'), ('attention, 50 words', 26.75, 's1'), ('attention, trained longer', 28.45, 's1'), (None, 0, ''), ('phrase tables (Moses)', 33.3, 's3')], '', 38,
    'BLEU scores. One vector with 30 words 13.93, attention with 30 words 21.5. One vector with 50 words 17.82, attention 26.75, attention trained longer 28.45. Phrase tables 33.3.')
a = load('attention')
if a:
    x = a['example']; F['align'] = svg(560, 420, 'A table of weights. Rows are the digits written, columns are the digits read. The strong cells run from the top right to the bottom left: the network reads from right to left.',
        [text(20, 26, 'Input', 't-title'), *[text(90 + 46 * j + 23, 26, v, 't-strong', 'middle') for j, v in enumerate(x['x'])], *heatmap(20, 40, x['a'], [str(v) for v in x['y']], [''] * 8, 46, show_values=True)[:-8]])


def fold():
    f = load('fold'); b = []
    for k, x0, t in (('2CBA', 10, 'carbonic anhydrase 2'), ('1CDL', 365, 'calmodulin')):
        P, Q = np.array(f[k]['pred']), np.array(f[k]['real']); m = Q.mean(0); _, _, V = np.linalg.svd(np.concatenate([P - m, Q - m]), full_matrices=False); p, q = (P - m) @ V[:2].T, (Q - m) @ V[:2].T
        al = np.concatenate([p, q]); lo, hi = al.min(0), al.max(0); s = min(330 / (hi[0] - lo[0]), 250 / (hi[1] - lo[1])); c = (lo + hi) / 2; pt = lambda z: ' '.join(f'{x0 + 172 + s * (u - c[0]):.1f},{185 + s * (v - c[1]):.1f}' for u, v in z)
        b += [f'<polyline class="l2" points="{pt(q)}"/>', f'<polyline class="l1" points="{pt(p)}"/>', text(x0 + 172, 28, t, 't-title', 'middle'), text(x0 + 172, 344, f"GDT {f[k]['gdt']:.1f}", 't-strong', 'middle')]
    b += ['<rect class="s1" x="200" y="362" width="12" height="12" rx="2"/>', text(218, 373, 'predicted', 't-note'), '<rect class="s2" x="330" y="362" width="12" height="12" rx="2"/>', text(348, 373, 'measured', 't-note')]
    return svg(720, 388, 'Chains drawn as lines. For carbonic anhydrase 2 the predicted and the measured chain cover each other. For calmodulin the predicted chain is long and open and the measured one is folded around another molecule.', b)


F['fold'] = fold()
json.dump(F, open(os.path.join(H, 'results', 'figs_part2.json'), 'w'), indent=1); print(list(F))


def filters():
    """The learned kernels and their maps, as a picture: light = high."""
    from PIL import Image, ImageDraw, ImageFont
    W = Image.new('RGB', (1180, 420), 'white'); dr = ImageDraw.Draw(W); ft = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 22)
    im = lambda M, lo, hi, s: Image.fromarray((255 * np.clip((np.array(M) - lo) / (hi - lo), 0, 1)).astype('uint8')).resize((s, s), Image.NEAREST)
    dr.text((20, 12), 'the 7, and the eight learned kernels of 7 by 7 (light: positive weight, dark: negative)', 'black', ft); dr.text((20, 212), 'the map that each kernel makes from the 7 (light: strong answer)', 'black', ft)
    W.paste(im(e['digit'], 0, 1, 126), (20, 52)); K = np.array(e['filters']); M = np.array(e['maps'])
    for i in range(8): w = np.abs(K[i]).max(); W.paste(im(K[i], -w, w, 112), (166 + i * 126, 59)); W.paste(im(M[i], 0, max(M[i].max(), 1e-6), 112), (166 + i * 126, 252))
    W.crop((0, 0, 1180, 384)).save(os.path.join(H, '..', '..', 'public', 'img', 'writings', 'history', 'h2-filters.png'), optimize=True)


filters()
