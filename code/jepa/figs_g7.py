"""Charts of page group 7 and the small data file of its 3D scenes. Reads results/g7_grid.json and g7_rooms.json.
   ~/.venvs/attn/bin/python code/jepa/figs_g7.py   -> results/figs_g7.json, results/g7_scene.json"""
import json, os, statistics as st
from figlib import svg, text
HERE = os.path.dirname(os.path.abspath(__file__)); R = lambda n: json.load(open(f'{HERE}/results/{n}.json'))
F = {}; T, B = 34, 54


def frame(w, h, L, right, lo, hi, ticks, unit='%'):
    Y = lambda v: T + (h - T - B) * (1 - (v - lo) / (hi - lo)); b = []
    for t in ticks: b += [f'<line class="grid" x1="{L}" y1="{Y(t):.1f}" x2="{w - right}" y2="{Y(t):.1f}"/>', text(L - 8, Y(t) + 4, f'{t}{unit}', 't-tick', 'end')]
    return Y, b


def bars(x, y0, y, w, cls, tip): return f'<g class="mark"><title>{tip}</title><rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w}" height="{max(1, y0 - y):.1f}" rx="3"/></g>'


# ---- LeWorldModel: Figure 6 of the paper ----
tasks = [('Two rooms', (87, 97, 100, 0)), ('Reacher', (86, 78, 79, 10)), ('Push-T', (96, 78, 74, 2)), ('Cube', (74, 65, 86, 48))]
names = ('LeWorldModel', 'PLDM', 'DINO-WM', 'random'); cls = ('s1', 's2', 's3', '')
Y, b = frame(720, 360, 56, 20, 0, 100, (0, 25, 50, 75, 100))
for i, (n, v) in enumerate(tasks):
    for j, k in enumerate(v):
        x = 72 + i * 162 + j * 35; b += [bars(x, Y(0), Y(k), 30, cls[j] if j < 3 else 'node', f'{n}, {names[j]}: {k}%'), text(x + 15, Y(k) - 6, k, 't-note', 'middle')]
    b.append(text(72 + i * 162 + 67, Y(0) + 22, n, 't-note', 'middle'))
for j, n in enumerate(names): b += [f'<rect class="{cls[j] if j < 3 else "node"}" x="{92 + j * 150}" y="338" width="11" height="11" rx="2"/>', text(109 + j * 150, 348, n)]
F['g7_lewm_results'] = svg(720, 362, 'Success in percent for LeWorldModel, PLDM, DINO-WM and a random policy. ' + ' '.join(f'{n}: {", ".join(map(str, v))}.' for n, v in tasks), b)

# ---- the grid: stopped at different times ----
g = R('g7_grid'); alone = g['time']; both = [alone[0]] + g['time_sigreg']; Y, b = frame(720, 360, 64, 30, 0, 100, (0, 25, 50, 75, 100)); X = lambda i: 100 + i * 94 + (16 if i else 0)
for c, rows in (('3', both), ('2', alone)):
    b.append(f'<polygon class="box-{c}" style="stroke:none;opacity:.45" points="' + ' '.join(f'{X(i)},{Y(r["highest"]):.1f}' for i, r in enumerate(rows)) + ' ' + ' '.join(f'{X(i)},{Y(rows[i]["lowest"]):.1f}' for i in reversed(range(len(rows)))) + '"/>')
for c, rows, name in (('3', both, 'with SIGReg'), ('2', alone, 'prediction alone')):
    b.append(f'<polyline class="l{c}" points="' + ' '.join(f'{X(i)},{Y(r["success"]):.1f}' for i, r in enumerate(rows)) + '"/>')
    for i, r in enumerate(rows):
        up = r['success'] >= (alone if c == '3' else both)[i]['success'] and not (c == '3' and i > 4)
        b += [f'<g class="mark"><title>{name}, {r["updates"]} updates: mean {r["success"]:.1f}%, lowest {r["lowest"]:.1f}%, highest {r["highest"]:.1f}%</title><circle class="s{c} ring" cx="{X(i)}" cy="{Y(r["success"]):.1f}" r="5"/></g>']
        if i or c == '2': b.append(text(X(i), Y(r['success']) + (-12 if up else 21), f'{r["success"]:.0f}', 't-note', 'middle'))
b += [text(X(i), Y(0) + 20, f'{r["updates"]:,}', 't-tick', 'middle') for i, r in enumerate(alone)]
b += [text(X(3), 348, 'updates before we stopped', 't-tick', 'middle'), text(64, 18, 'trips that arrive', 't-tick'), text(X(6) - 2, Y(78), 'with SIGReg', 't-note', 'end'), text(X(6) - 2, Y(22), 'prediction alone', 't-note', 'end')]
F['g7_grid_time'] = svg(720, 360, 'Trips that arrive. ' + ' '.join(f'{r["updates"]} updates: {r["success"]:.0f} percent without SIGReg, {q["success"]:.0f} percent with it.' for r, q in zip(alone, both)), b)

# ---- the range of a perfect planner ----
d = R('g7_range'); H = [r['H'] for r in d['rows']]; Y, b = frame(720, 350, 64, 30, 0, 100, (0, 25, 50, 75, 100)); X = lambda h: 84 + (h - 1) / 24 * 590
for key, c, lab, dy in (('walk', 'l3', 'walking distance', -12), ('other', 'l1', 'straight distance', 24)):
    b.append(f'<polyline class="{c}" points="' + ' '.join(f'{X(r["H"]):.1f},{Y(r[key]):.1f}' for r in d['rows']) + '"/>')
    for r in d['rows']: b.append(f'<g class="mark"><title>{lab}, looks {r["H"]} ahead: {r[key]:.1f}%</title><circle class="s{c[1]} ring" cx="{X(r["H"]):.1f}" cy="{Y(r[key]):.1f}" r="5"/></g>')
b += [text(X(H[0]) + 4, Y(100) + 22, 'walking distance: 100% at every horizon', 't-note'), text(X(10) + 14, Y(63.2) + 22, 'straight distance', 't-note')]
b += [text(X(r['H']), Y(0) + 20, r['H'], 't-tick', 'middle') for r in d['rows'] if r['H'] not in (2, 12)]
b += [text(379, 340, 'steps that the planner looks ahead', 't-tick', 'middle'), text(64, 18, 'trips through the door that arrive', 't-tick')]
F['g7_plan_range'] = svg(720, 350, 'Trips through the door with a perfect model and a perfect search. Straight distance: ' + ', '.join(f'{r["other"]:.0f} percent at {r["H"]}' for r in d['rows']) + '. Walking distance: 100 percent always.', b)

# ---- H-JEPA: Table 1 and page 8 ----
Y, b = frame(720, 350, 56, 20, 0, 100, (0, 25, 50, 75, 100)); deep = [(1, 18.0, 3.5, None, None), (2, 39.3, 3.7, 31.3, 2.7), (3, 73.3, 3.5, 22.0, 2.3), (4, 63.3, 7.7, 26.7, 2.9)]
for i, (n, a, ea, f, ef) in enumerate(deep):
    x = 96 + i * 152
    for v, e, k, x0 in ((a, ea, 's3', x), (f, ef, 's1', x + 56)):
        if v is None: continue
        b += [bars(x0, Y(0), Y(v), 48, k, f'{n} level(s): {v} ± {e}%'), f'<line class="axis" x1="{x0 + 24}" y1="{Y(v - e):.1f}" x2="{x0 + 24}" y2="{Y(v + e):.1f}"/>', text(x0 + 24, Y(v + e) - 7, f'{v:.1f}', 't-note', 'middle')]
    b.append(text(x + (24 if f is None else 52), Y(0) + 22, f'{n} level' + 's' * (n > 1), 't-note', 'middle'))
b += ['<rect class="s3" x="120" y="330" width="11" height="11" rx="2"/>', text(137, 340, 'the whole hierarchy'), '<rect class="s1" x="330" y="330" width="11" height="11" rx="2"/>', text(347, 340, 'flat plan, best distance of a higher level')]
F['g7_h_depth'] = svg(720, 352, 'AntMaze success. Hierarchy: 18.0, 39.3, 73.3 and 63.3 percent with one to four levels. Flat plan with the best distance of a higher level: 31.3, 22.0 and 26.7 percent.', b)

# ---- the small data file of the 3D scenes ----
r4 = lambda v: float(f'{v:.4g}'); out = dict(film={k: dict(success=round(v['success'], 1), frames=[dict(update=f['update'], loss=r4(f['loss']), spread=[r4(s) for s in f['spread']], points=[[r4(c) for c in p] for p in f['points']]) for f in v['frames']]) for k, v in g['film'].items()})
rooms = R('g7_rooms')['runs'].get('sigreg32_0')
if rooms: out['land'] = {k: [r4(v) for v in rooms['land'][k]] for k in ('straight', 'along', 'walk')}; out['paths'] = rooms['paths']
json.dump(out, open(f'{HERE}/results/g7_scene.json', 'w')); json.dump(F, open(f'{HERE}/results/figs_g7.json', 'w'), indent=1); print(list(F), list(out))
