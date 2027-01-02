"""Every worked example and every number of our own runs on the four pages of group 6."""
import json, math, os, sys
import numpy as np
from common import RESULTS

J = lambda n: json.load(open(os.path.join(RESULTS, n + '.json')))
p, e = J('g6_planning'), J('g6_examples')
near = lambda a, b, t=0.006: np.allclose(a, b, atol=t)

# the example by hand, again and without the script
plans = dict(A=[(1, 0), (1, 0), (1, 0)], B=[(1, 1), (1, 0), (0, 0)], C=[(0, 1), (0, 1), (1, 0)], D=[(1, 0), (1, 1), (1, 0)], E=[(1, -1), (1, 0), (1, 0)], F=[(-1, 0), (0, 0), (1, 1)])
en = [sum((sum(a[i] for a in q) - g) ** 2 for i, g in enumerate((3, 1))) for q in plans.values()]
assert en == [1, 1, 5, 0, 4, 9] == p['hand']['energy']
assert near(p['hand']['cem_mean'], [[1, .33], [1, .33], [.67, 0]]) and near(p['hand']['cem_end'], [2.67, .67]) and near(p['hand']['cem_energy'], .22)
assert near(p['hand']['cem_std'], [[0, .47], [0, .47], [.47, 0]])
w = [math.exp(-x) for x in en]; s = sum(w)
assert near([x / s for x in w], [.209, .209, .004, .568, .010, .000], .0006) and near(s, 1.761, .001)
assert near(p['hand']['mppi']['1.0']['end'], [2.78, .77]) and near(p['hand']['mppi']['1.0']['energy'], .098, .001)
assert near(p['hand']['mppi']['0.25']['w'][3], .965, .0006) and near(p['hand']['mppi']['100.0']['energy'], 1.06) and near(p['hand']['mppi']['100.0']['w'], [1 / 6] * 6, .011)
assert near(p['hand']['gradient'][:4], [10, 1.6, .256, .041], .0005) and near((1 - 2 * .1 * 3) ** 2, .16)

# two rooms
row = lambda **k: [r for r in p['rooms'] if all(r[a] == b for a, b in k.items())][0]
for name, steps in (('CEM', 12.0), ('MPPI', 12.0), ('gradient', 15.6)):
    assert row(planner=name, where='same room', every=True)['won'] == [100] * 3
    bad = row(planner=name, where='other room', energy='straight line', H=5)
    assert bad['won'] == [0] * 3 and near(bad['stuck'], [5, 2], .05)
    good = row(planner=name, energy='way on foot')
    assert good['won'] == [100] * 3 and near(good['steps'], steps, .06)
assert row(planner='CEM', where='same room', every=False)['won'] == [75, 80, 90] and round(row(planner='CEM', where='same room', every=False)['mean']) == 82
assert row(planner='CEM big', H=5)['won'] == row(planner='CEM big', H=15)['won'] == row(planner='CEM', H=15)['won'] == [0] * 3
assert p['by_hand']['energy'] < 1e-4 and p['by_hand']['steps'] == 12
assert p['calls'] == {'PlaNet': 120000, 'V-JEPA 2-AC': 8000, 'Cosmos in the V-JEPA 2 paper': 800, 'V-JEPA 2.1, long plan': 36000, 'ours': 5000, 'ours, gradient': 10000}
t = p['through']
assert t == dict(plans=1800000, through=3572, elite=14, at_goal=0) and 490 < t['plans'] / t['through'] < 510
assert near(p['at_wall']['straight line'], [46.5, 101.5], .05) and near(p['at_wall']['way on foot'], [748.6, 436.5], .05)
assert near(5 * 3.05 ** 2, 46.5, .05) and 2.5 ** 2 + 5.5 ** 2 == 36.5
assert e['pldm']['over_time']['best_guess'] == [0] * 4 and near(e['pldm']['over_time']['wall'], .99, 1e-6)
iv = {k: [round(100 * x) for x in v] for k, v in p['interval'].items()}
assert iv['8/10'] == [44, 97] and iv['6/10'] == [26, 88] and iv['7/10'] == [35, 93] and iv['10/10'] == [69, 100] and iv['0/50'] == [0, 7] and iv['35/50'] == [55, 82]
assert near(p['block']['std'], .447, .002)

# the other worked examples
assert e['state'] == dict(truth=[6, 4], one_guess=5.0, one_error=1.0, two_guess=[6, 4], two_error=0.0) and e['controller'] == 867
assert e['pldm']['wall'] == dict(prediction=0, variance=0, covariance=0, smoothness=0, inverse=1) and near(e['pldm']['wall_std'], 1.155, .001)
assert near([e['pldm']['where'][k] for k in ('prediction', 'variance', 'covariance', 'smoothness', 'inverse')], [0, 0, 0, 1, 0], 1e-9)
assert near(e['chain']['forced_error'], [.1] * 6, 1e-9) and near(e['chain']['free_error'], [.1, .2, .3, .4, .5, .6], 1e-9)
assert near(e['loss']['0.9'], [.1, .2, .8], 1e-9) and near(e['loss']['1.0'], [0, 0, 1], 1e-9) and near(e['loss']['0.5'], [.5, 1, 0], 1e-9)
assert near([e['best']['right'], e['best']['wrong'], e['best']['old_code']], [1, .5, .5], .001) and near(e['fisher']['8 and 1'], .0055, .0001)
assert all(near(3 * abs(1 - w), sum(x for x in e['loss'][str(w)][:2]), 1e-9) and near(abs(1 - w) + abs(1 - 2 * w), e['loss'][str(w)][0] + e['loss'][str(w)][2], 1e-9) for w in (.5, .9, 1.0))
# small sums that the pages print
assert 16 * 16 == 256 and 14 * 14 == 196 and 8000 / 16 == 500 and round(103.2 / 10.6, 1) == 9.7 and round(5763 / 673, 1) == 8.6
assert round(240 / 800, 3) == .3 and 16 / 8000 == .002 and round(240 / 800 / (16 / 8000)) == 150 and 1000 * 10 * 12 == 120000
assert round(1.1 ** 5, 2) == 1.61 and round(0.075 * math.sqrt(3), 2) == 0.13
print('test_g6: all good')
