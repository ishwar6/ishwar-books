"""Charts of JEPA page group 9, drawn from results/g9_*.json. Writes results/figs_g9.json."""
import json, os
from figlib import lines_chart
HERE = os.path.dirname(os.path.abspath(__file__))
res = lambda n: json.load(open(os.path.join(HERE, f'results/{n}.json')))
F = {}

# 37: the speed of p in the model with one layer and one predictor
q = res('g9_learning')['linear']
ps = [round(i * .05, 2) for i in range(20)]
speed = lambda n: [round(p * p * (q[n]['b'] - q[n]['a'] * p) - .1 * p, 4) for p in ps]
F['g9_speed'] = lines_chart(720, 340, 'Speed of p against p, for weight decay 0.1. Number 1 is above zero between 0.11 and 0.89, so it has a healthy rest at 0.89. Number 2 is below zero for every p above 0, so it always shrinks.',
    ps, [('number 1', speed('number 1'), 'l3', 's3'), ('number 2', speed('number 2'), 'l2', 's2')], 'p, the size of the predictor (and of the layer)', 'speed of p', -.3, .1, [-.3, -.2, -.1, 0, .1], xticks=[0, .2, .4, .6, .8], fmt=lambda v: f'{round(v, 2):g}'.replace('-', '−'), right=170)
# 38: the growing error, and the distance on the bent rail
import math
g = res('g9_acting')['grow']; hs = list(range(11))
F['g9_grow'] = lines_chart(720, 320, 'Error after H steps for a fresh error of 0.2 per step. Stretching world, A 1.1: 3.19 after 10 steps. Rail, A 1: 2. Forgetting world, A 0.9: 1.30.',
    hs, [('A = 1.1', g['1.1'], 'l2', 's2'), ('A = 1', g['1'], 'l1', 's1'), ('A = 0.9', g['0.9'], 'l3', 's3')], 'steps without looking', 'error in metres', 0, 3.4, [0, 1, 2, 3], xticks=[0, 2, 4, 6, 8, 10], fmt=lambda v: f'{v:.1f}'.replace('.0', ''), right=150)
ws = [round(k * .25, 2) for k in range(25)]
F['g9_bend'] = lines_chart(720, 320, 'Squared straight distance against the way along the arc. It rises from 0 to 4 at half a circle, 3.14, and falls again to 1.43 at a way of 5.',
    ws, [('bent rail', [2 - 2 * math.cos(w) for w in ws], 'l2', 's2')], 'the way that the cart must go', 'squared distance', 0, 4.4, [0, 1, 2, 3, 4], xticks=[0, 1, 2, 3, 4, 5, 6], fmt=lambda v: f'{v:.2f}'.replace('.00', ''), right=170)
json.dump(F, open(os.path.join(HERE, 'results/figs_g9.json'), 'w'), indent=1); print(list(F))
