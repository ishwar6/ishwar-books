"""Every worked example and every number of our own runs on the four pages of group 5."""
import json, math, os, subprocess
import numpy as np
from common import RESULTS

J = lambda n: json.load(open(os.path.join(RESULTS, n + '.json')))
m, a, p = J('g5_masks'), J('g5_arith'), J('g5_physics')
near = lambda x, y, t=0.005: np.allclose(x, y, atol=t)
here = os.path.dirname(os.path.abspath(__file__))
page = {s: open(os.path.join(here, 'pages', s + '.md')).read() for s in ('jepa-v-jepa', 'jepa-v-jepa-2', 'jepa-v-jepa-2-1', 'jepa-intuitive-physics')}

# jepa-v-jepa: tokens, leaks, blocks, the sampler, L1, the probe
assert 16 // 2 * 14 * 14 == 1568 and near(.9 ** 7, .478, .0005) and near(1 - .9 ** 7, .522, .0005)
assert near(m['seen_90']['independent'], .523, .0006) and m['seen_90']['tubes'] == 0 == m['seen_75']['tubes'] and near(m['seen_75']['independent'], .868, .0006)
n = int(196 * .15); assert (n, round(math.sqrt(n * .75)), round(math.sqrt(n / .75)), 5 * 6 * 8) == (29, 5, 6, 240)
for k, want in (('short-range', (.37, .23, 5.7, .16)), ('long-range', (.19, .06, 3.6, .50))):
    got = [m[k][x] for x in ('visible_before', 'visible_after', 'time_steps', 'targets_later')]
    assert [round(got[0], 2), round(got[1], 2), round(got[2], 1), round(got[3], 2)] == list(want), (k, got)
y = np.array([0, 0, 10]); err = lambda g: np.abs(y - g).mean()
assert near(err(0), 3.33) and near(err(10 / 3), 4.44) and np.median(np.abs(y - np.median(y))) == 0
grid = np.linspace(0, 10, 1001); assert grid[np.argmin([err(g) for g in grid])] == 0
e = np.exp([0, 0, 2]); w = e / e.sum(); assert near(e[2], 7.39) and near(w, [.11, .11, .79]) and near(w @ y, 7.9, .05)
k3 = m['long-range 384']; assert round(k3['visible_after'], 2) == .09 and round(k3['targets_later'], 2) == .38
assert near([m['distance']['random tubes, 90%'], m['distance']['long-range']], [1.8, 4.5], .05) and 300e6 < a['vit_l'] < 304e6 and near(a['ema_end'], .9996, 1e-9)
assert near([72.9 - 51.5, 67.4 - 46.4], [21.4, 21.0], .01) and near([73.7 - 56.7, 66.2 - 50.1], [17, 16.1], .01) and near([54 - 42.9, 67.9 - 61], [11.1, 6.9], .01)

# jepa-v-jepa-2: hours, 3D-RoPE, tokens, slow copy
h = a['hours']; S = h['sources']
assert h['main'] == 819200 and h['cooldown'] == 163840 and h['total'] == 983040 and near(S['ImageNet, still']['seen'] / h['total'], .25)
assert [round(S[k]['seen'], -3) for k in ('SSv2', 'Kinetics', 'HowTo100M', 'YT-Temporal-1B', 'ImageNet, still')] == [55000, 185000, 313000, 185000, 246000]
assert [round(S[k]['seen'] / S[k]['have']) for k in ('SSv2', 'Kinetics')] == [328, 301] and near(S['HowTo100M']['seen'] / 134000, 2.33) and S['YT-Temporal-1B']['seen'] / 1.6e6 < .12
c = lambda *d: sum(math.cos(math.radians(36 * x)) for x in d)
assert near([c(0, 0, 0), c(1, 0, 0), c(0, 0, 2)], [3, 2.809, 2.309], .0005) and near(sorted(a['rope'].values()), sorted([3, 2.809, 2.809, 2.309, 1.691]), .0005)
assert 8 * 16 * 16 == 2048 and 32 * 24 * 24 == 18432 == 9 * 2048 and round(a['ema_half_life']) == 924 and round(1e6 / 24 / 365) == 114
assert near([68.4 - 50.7, 75.3 - 50.7, 75.4 - 68.4], [17.7, 24.6, 7.0], .01) and round(h['stills_16'], -3) == 952000
assert near(a['released_rope']['1'], .44) and near(math.cos(1) ** 2 + math.sin(.398) ** 2, .44) and near(a['figure5']['ratio'], 3, .05) and round(a['figure5']['progressive'], -2) == 7300 and round(a['figure5']['single'], -2) == 21900
rot = lambda t: np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); u, v = np.array([.3, -1.2]), np.array([2., .7])
assert near((rot(.4 * 5) @ u) @ (rot(.4 * 9) @ v), u @ rot(.4 * 4) @ v, 1e-12)

# jepa-v-jepa-2-1
assert near([.5 / math.sqrt(d) for d in (1, 4, 9)], [.5, .25, .17]) and near([47.1 - 41.4, 47.9 - 38.6 - 5.7, 33.8 - 32.2, 62.5 - 61.5, .188 / .75], [5.7, 3.6, 1.6, 1.0, .25], .01) and near((.5 * .2 + .25 * .4) / 2, .1)
assert near([33.8 - 22.2, 82.2 - 72.6, 72.8 - 62.5, 72.8 - 53.8, 47.9 - 38.6], [11.6, 9.6, 10.3, 19, 9.3], .01)
assert near([77.7 - 70.1, 77.7 - 69.8, 55.9 - 47.9, 54.8 - 47.8, 88.4 - 85.5, 73.8 - 70.1], [7.6, 7.9, 8, 7, 2.9, 3.7], .01)

# jepa-intuitive-physics
assert abs(1 - 1) + abs(2 - 1) + 0 == 1 and abs(1 - 0) + abs(2 - 0) + abs(0 - 3) == 6 and near((6480 - 12) / 6480, .998, .0005)
assert 47 + 19 + 24 + 60 == 150 and near((19 + 24) / 150, .287, .0005) and near(196 * math.sqrt(.25 / 6480), 1.2, .05) and near(196 * math.sqrt(.25 / 506), 4.3, .1)
assert len(p['seeds']) == 5 and p['detector_spliced'] == 1 and p['detector_repaired'] == .5
for k, want in (('trained_spliced', (94.1, 89.6, 99.7)), ('trained_repaired', (94.2, 89.7, 99.7)), ('untrained_spliced', (52.7, 42.7, 75.0)), ('untrained_repaired', (52.6, 41.5, 74.6))):
    assert near([100 * p[k][x] for x in ('mean', 'min', 'max')], want, .06), k
    assert f'{want[0]}%' in page['jepa-intuitive-physics']
for k, want in (('trained_repaired_gone', (88.4, 79.4, 99.4)), ('trained_repaired_new', (100, 100, 100)), ('untrained_repaired_gone', (32.9, 0, 93)), ('untrained_repaired_new', (72.2, 37.2, 100))):
    assert near([100 * p[k][x] for x in ('mean', 'min', 'max')], want, .06), k
assert round(100 * (47 + 19) / 150) == 44 and round(100 * (47 + 24) / 150) == 47

import torch
from g5_physics import quads, switch_detector
A, B, AB, BA, _ = quads(500, torch.Generator().manual_seed(7), False)
assert switch_detector(A, AB) == 0 and switch_detector(B, BA) == 1     # the 50% after the repair: every ball that vanishes wrong, every ball that appears right

# the maps: every number in a note is on its page
import re
plain = lambda t: re.sub(r'[,$\\{}]', '', t).replace('times', '×')
for s, mp in json.load(open(os.path.join(here, 'maps_g5.json'))).items():
    for b in mp['branches']:
        for note in b['n']:
            for x in re.findall(r'\d[\d,.]*\d|\d', note):
                assert x.replace(',', '') in plain(page[s]), (s, note, x)
print('group 5: all worked examples and own numbers hold')
