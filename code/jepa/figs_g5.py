"""Charts of page group 5 -> results/figs_g5.json.  Run: python code/jepa/figs_g5.py
Numbers of papers are typed from the tables named beside them. The hours come from results/g5_arith.json."""
import json, os
from common import RESULTS
from figlib import bar_path, esc, svg, text

F = {}
read = lambda n: json.load(open(os.path.join(RESULTS, n + '.json')))


def pairs(rows, names, label, left=190, w=700, lo=0, hi=100, unit='', step=50, fmt='{:.1f}', gap=18):
    """Horizontal bars in groups: rows = [(name, values)], names = [(series, class)]. None leaves a bar out."""
    pw, b, n = w - left - 70, [], len(names)
    X = lambda v: pw * (v - lo) / (hi - lo)
    for j, (s, cls) in enumerate(names):
        x = left + j * (pw + 60) / n
        b += [f'<rect class="{cls}" x="{x:.0f}" y="12" width="11" height="11" rx="2"/>', text(x + 17, 22, s, 't-note')]
    for i, (name, vals) in enumerate(rows):
        y = 42 + i * step
        b.append(text(left - 12, y + n * gap / 2 + 5, name, 't-note', 'end'))
        for j, v in enumerate(vals):
            if v is None:
                continue
            b.append(f'<g class="mark"><title>{esc(name)}, {esc(names[j][0])}: {fmt.format(v)}{unit}</title><path class="{names[j][1]}" d="{bar_path(left, y + j * gap, max(2, X(v)), gap - 3, True)}"/></g>')
            b.append(text(left + max(2, X(v)) + 8, y + j * gap + gap - 6, fmt.format(v) + unit, 't-val'))
    end = 42 + len(rows) * step
    b.append(f'<line class="axis" x1="{left}" y1="36" x2="{left}" y2="{end - 6}"/>')
    return svg(w, end + 6, label, b)


# 1. V-JEPA, Table 6 (page 7): one frozen attentive probe ---------------------------------------------------------------
F['g5_frozen'] = pairs([('V-JEPA, H at 384 px', (72.2, 77.4)), ('VideoMAE, H', (66.2, 72.3)), ('MVD, L', (66.5, 73.3)), ('DINOv2, g', (50.6, 86.2)), ('I-JEPA, H at 512 px', (50.0, 84.4)), ('OpenCLIP, G', (34.8, 85.3))],
                       [('motion: Something-Something v2', 's3'), ('still pictures: ImageNet', 's1')],
                       'Accuracy of frozen encoders. On the motion test Something-Something v2, V-JEPA has 72.2 percent, VideoMAE 66.2, MVD 66.5, DINOv2 50.6, I-JEPA 50.0 and OpenCLIP 34.8. On ImageNet, V-JEPA has 77.4, VideoMAE 72.3, MVD 73.3, DINOv2 86.2, I-JEPA 84.4 and OpenCLIP 85.3.', unit='%')

# 2. V-JEPA 2: hours that exist (Table 1, page 6) and hours that are shown (our estimate) ---------------------------------
H = read('g5_arith')['hours']
order = [('YT-Temporal-1B', 's1'), ('HowTo100M', 's3'), ('Kinetics', 's2'), ('SSv2', 's4'), ('ImageNet, still', None)]
b, w, L = [], 720, 14
have = {k: (H['sources'][k]['have'] or 0) for k, _ in order}
seen = {k: H['sources'][k]['seen'] for k, _ in order}
for y, title, d in ((34, f"hours that the sources hold: {sum(have.values()) / 1e6:.2f} million", have), (138, f"hours of clips shown in training: {sum(seen.values()) / 1e6:.2f} million (our estimate)", seen)):
    b.append(text(L, y - 12, title, 't-title')); x = L
    for k, cls in order:
        ww = (w - 2 * L) * d[k] / sum(d.values())
        if ww < 0.2: continue
        b.append(f'<g class="mark"><title>{esc(k)}: {d[k]:,.0f} hours</title><rect class="{cls or "box"}" x="{x:.1f}" y="{y}" width="{max(1.2, ww - 2):.1f}" height="44" rx="3"/></g>')
        if ww > 30: b.append(text(x + ww / 2, y + 62, f'{100 * d[k] / sum(d.values()):.0f}%', 't-val', 'middle'))
        x += ww
for j, (k, cls) in enumerate(order):
    x = L + j * 142
    b += [f'<rect class="{cls or "box"}" x="{x}" y="226" width="11" height="11" rx="2"/>', text(x + 17, 236, {'ImageNet, still': 'ImageNet (still)', 'YT-Temporal-1B': 'YT-Temp.-1B'}.get(k, k), 't-note')]
F['g5_hours'] = svg(w, 248, 'Two bars. Of the 1.73 million hours that the sources hold, YT-Temporal-1B has 92 percent and HowTo100M 8 percent. Of the 0.98 million hours of clips shown in training, by our estimate, YT-Temporal-1B has 19 percent, HowTo100M 32, Kinetics 19, Something-Something 6 and still pictures of ImageNet 25.', b)

# 3. Two judges: SSv2 in the V-JEPA 2 paper (Table 4, page 16) and in the DINOv3 paper (Table 6, page 23, several clips, TTA) ----
F['g5_judges'] = pairs([('V-JEPA 2, g', (75.3, 75.4)), ('PEcore, G', (55.4, 70.4)), ('DINOv2, g', (50.7, 68.4)), ('SigLIP 2, g', (49.9, 70.2))],
                       [('judge 1: the V-JEPA 2 paper', 's3'), ('judge 2: the DINOv3 paper', 's1')],
                       'Accuracy on Something-Something v2 measured by two papers. V-JEPA 2: 75.3 and 75.4. PEcore: 55.4 and 70.4. DINOv2: 50.7 and 68.4. SigLIP 2: 49.9 and 70.2.', unit='%')

# 4. V-JEPA 2.1, Table 1 (page 7) ---------------------------------------------------------------------------------------
F['g5_price'] = pairs([('V-JEPA 2 recipe, ViT-L', (82.2, 22.2)), ('+ context loss', (72.6, 33.8)), ('+ four depths', (80.8, 38.6)), ('+ more pictures', (81.6, 40.8)), ('+ two patch cutters', (81.6, 41.4)), ('+ ViT-G', (84.8, 47.1)), ('+ cooldown', (85.5, 47.9))],
                      [('ImageNet accuracy, %', 's1'), ('ADE20K segments, mIoU', 's3')],
                      'ImageNet accuracy and ADE20K mIoU after each step of the recipe. V-JEPA 2: 82.2 and 22.2. Context loss: 72.6 and 33.8. Four depths: 80.8 and 38.6. More pictures: 81.6 and 40.8. Two patch cutters: 81.6 and 41.4. ViT-G: 84.8 and 47.1. Cooldown: 85.5 and 47.9.')

# 5. IntPhys before and after the repair: JEP-AV paper, Table S11 (page 32), paired accuracy; 50 is chance --------------
F['g5_repair'] = pairs([('V-JEPA 2, L', (70.3, 58.4)), ('V-JEPA 2, H', (87.3, 69.4)), ('V-JEPA 2, g', (64.3, 64.7)), ('V-JEPA 2.1, G', (92.4, 64.6)), ('JEP-AV, L', (98.4, 69.3)), ('AVJ-WM', (99.4, 70.8))],
                       [('first release of IntPhys', 's2'), ('repaired release, v1.1', 's3')],
                       'Accuracy on pairs of IntPhys before and after the repair, drawn from 50 percent, which is chance. V-JEPA 2 L: 70.3 and 58.4. V-JEPA 2 H: 87.3 and 69.4. V-JEPA 2 g: 64.3 and 64.7. V-JEPA 2.1 G: 92.4 and 64.6. JEP-AV L: 98.4 and 69.3. AVJ-WM: 99.4 and 70.8.', lo=50, unit='%')

json.dump(F, open(os.path.join(RESULTS, 'figs_g5.json'), 'w'), indent=1); print(list(F))
