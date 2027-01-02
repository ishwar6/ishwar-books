"""Checks of group 4: the worked examples and every number of our own runs that the pages print.   python code/jepa/test_g4.py"""
import json, math, os, re
import torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); res = lambda n: json.load(open(f'{HERE}/results/{n}.json'))
page = lambda s: open(f'{HERE}/pages/{s}.md').read()
near = lambda a, b, e=.005: abs(a - b) <= e
P1, P2 = page('jepa-i-jepa'), page('jepa-i-jepa-results')

# --- the block by hand
n = int(196 * .15); assert n == 29 and near(math.sqrt(n * .75), 4.66) and near(math.sqrt(n / .75), 6.22)
assert (round(math.sqrt(n * .75)), round(math.sqrt(n / .75))) == (5, 6) and (5 * 16, 6 * 16) == (80, 96)
# --- the masks
m = res('g4_masks'); e, r = m['example'], m['runs'][0]
assert (e['hidden'], e['counted'], e['context']) == (115, 120, 54) and m['context_sizes'] == [[13, 13]] and 54 + 30 == 84
assert round(100 * r['before'] / 196) == 42 and round(100 * r['after'] / 196) == 26 and r['pictures'] == 12800
assert round(r['rows'][0], 2) == .75 and max(r['rows'][-3:]) < .08 and r['rows'][-1] == 0
# --- the losses
s, g = torch.tensor([1., -1.]), torch.tensor([.5, -1.]); assert ((g - s) ** 2).sum() == .25 and 4 * .25 == 1
assert torch.allclose(F.layer_norm(torch.tensor([[3., 1.]]), (2,)), s[None], atol=1e-4)
assert near(F.smooth_l1_loss(g, s).item(), .0625, 1e-6) and F.smooth_l1_loss(torch.tensor([3.]), torch.zeros(1)).item() == 2.5
# --- the slow copy
assert near(.9 * 2 + .1, 1.9, 1e-9) and round(math.log(.5) / math.log(.996)) == 173 and round(math.log(.5) / math.log(.998)) == 346
steps = 1281167 // 2048; assert steps == 625 and 187000 <= steps * 300 < 188000
# --- the probes
p = torch.softmax(torch.tensor([3., 2.]), 0)[0].item(); assert near(p, .731, .001) and 1280 * 1000 + 1000 == 1281000
a, b = math.exp(-.1 / .07), math.exp(-.2 / .07); assert near(a, .24) and near(b, .06) and near(a + b, .30)
# --- differences that the text of page 15 prints, from the paper's numbers
assert near(79.3 - 77.2, 2.1, .01) and near(79.5 - 79.4, .1, .01) and 54.2 - 42.4 > 11.5 and 16 * 72 < 1200
for q in ('54.2', '66.9', '40.7', '67.3', '56.1'): assert q in P2
assert 4 * 1280 * 1000 + 1000 == 5121000 and round(1600 / 300 / 1.07) == 5 and near(87.8 - 87.1, .7, 1e-6) and near(83.3 - 81.5, 1.8, 1e-6) and near(80 - 79.1, .9, 1e-6)
sizes = [(round(math.sqrt(n * a)), round(math.sqrt(n / a))) for n, a in ((int(196 * (.15 + .05 * r)), .75 + .75 * r) for r in [k / 1000 for k in range(1000)])]
assert sizes[0] == (5, 6) and sizes[-1] == (8, 5) and all(h > w for h, w in sizes[-300:])
# --- page 16: every number of our runs, and every line of code
P3 = page('jepa-train-your-own'); last = lambda n: res('g4_' + n)['log'][-1]; f = lambda v, d=1: f'{v:.{d}f}'
pix, un, dead, sig, lab, long = last('pixels_e0_s0'), res('g4_ijepa_e10_s0')['log'][0], last('collapse_e4_s0'), last('sigreg_e10_s0'), last('labels_e10_s0'), last('ijepa_e20_s0')
seeds = [last(f'ijepa_e10_s{i}') for i in range(3)]; mean = lambda k: sum(r[k] for r in seeds) / 3
def has(name, *v):
    line = next(l for l in P3.split('\n') if l.startswith('|') and name in l)
    for x in v: assert x in line, (name, x, line)
has('Raw pixels', f(pix['knn']), f(pix['linear'])); has('Untrained network', f(un['std'], 3), f(un['rank']), f(un['knn']), f(un['linear']))
has(f"No protection, 4 epochs | {dead['std']:.4f}", f(dead['rank']), f(dead['knn']), f(dead['linear']))
has('10 epochs, 3 seeds', *(f(g(r['std'] for r in seeds), 3) for g in (min, max)), *(f(g(r['rank'] for r in seeds)) for g in (min, max)), f(mean('knn')), f(mean('linear')))
has('I-JEPA, 20 epochs', f(long['std'], 3), f(long['rank']), f(long['knn']), f(long['linear']))
has('SIGReg in place', f(sig['std'], 3), f(sig['rank']), f(sig['knn']), f(sig['linear'])); has('With labels', f(lab['std'], 3), f(lab['rank']), f(lab['knn']), f(lab['linear']))
assert max(r['linear'] for r in seeds) - min(r['linear'] for r in seeds) < .1 and near(mean('linear') - pix['linear'], 7.5, .06) and near(100 * math.sqrt(.25 / 10000), .5, 1e-9)
assert .4 < (mean('linear') - un['linear']) / (lab['linear'] - un['linear']) < .5 and near(dead['linear'] - un['linear'], 6.6, .05) and 260 < un['std'] / dead['std'] < 290 and 780 < 1 / dead['std'] < 880
for e, line in ((.5, '| 0.5 | 0.00020 | 0.0044 | 5.9 | 32.6 | 36.4 |'), (2, '| 2 | 0.00002 | 0.0016 | 9.1 | 29.9 | 39.6 |')):
    q = next(r for r in res('g4_collapse_e4_s0')['log'] if near(r['epoch'], e, .01)); assert line in P3 and line == f"| {e:g} | {q['loss']:.5f} | {q['std']:.4f} | {q['rank']:.1f} | {q['knn']:.1f} | {q['linear']:.1f} |", q
a = res('g4_after'); n = a['noise']
has('No protection, 4 epochs | 40.0', f(n['collapse_e4_s0']['noisy']['linear']), f(n['collapse_e4_s0']['noisy']['knn'])); has('I-JEPA, 10 epochs | 48.6', f(n['ijepa_e10_s0']['noisy']['linear']), f(n['ijepa_e10_s0']['noisy']['knn']))
assert [round(100 * a['inside_no_address'][k]) for k in ('ijepa_init_default_e0_s0', 'ijepa_e10_s0', 'sigreg_e10_s0')] == [71, 57, 31] and 'it is 71%, in our I-JEPA 57%' in P3
assert 5.5 < a['penalty']['real'] / a['penalty']['gaussian'] < 6.5 and .05 * a['penalty']['real'] / sig['loss'] > .7
by = lambda n, e: next(r for r in res('g4_' + n)['log'] if near(r['epoch'], e, .01))
assert f(by('ijepa_p128_e5_s0', 2.5)['linear']) == '40.3' and by('ijepa_p128_e5_s0', 2.5)['step'] == last('ijepa_p256_e5_s0')['step'] == 975
rise = [last(f'ijepa_e10_s{i}')['loss'] / by(f'ijepa_e10_s{i}', 2)['loss'] for i in range(3)]; assert sorted(r > 1.5 for r in rise) == [False, True, True]
assert by('ijepa_e20_s0', 12)['loss'] > long['loss'] and by('ijepa_e20_s0', 12)['linear'] < long['linear'] and f(by('collapse_e4_s0', 2)['linear']) == '39.6'
other = res('g3_train')['runs']; k = lambda arm, j: sum(r[j]['knn'] for r in other[arm]) / 3; assert (round(k('lambda 0.02', 0)), round(k('lambda 0.02', -1))) == (29, 47) and len(other['lambda 0.02']) == 3
assert {round(math.sqrt(n * t)) * round(math.sqrt(n / t)) for n in range(9, 13) for t in [.75 + .75 * i / 2000 for i in range(2001)]} == {8, 9, 12}
g = res('g4_ijepa_e10_s0')['log']; assert [f(g[1]['loss'], 3), f(g[-1]['loss'], 3), f(g[1]['linear']), f(g[-1]['linear'])] == ['0.032', '0.054', '40.3', '48.6']
assert [f(last(f'ijepa_p{b}_e5_s0')['linear']) for b in (256, 128)] == ['37.4', '42.4'] and (50000 // 256 * 5, 50000 // 128 * 5) == (975, 1950)
assert [round(100 * last(f'ijepa_init_{k}_e0_s0')['position']) for k in ('default', 'small')] == [22, 76] and 4 * 4 * 3 == 48 and 16 * 16 * 3 == 768
assert near(math.exp(-(.9 * math.log(.9) + .1 * math.log(.1))), 1.38)
code = open(f'{HERE}/g4_train.py').read()
for block in re.findall(r'```python\n(.*?)```', P3, re.S):
    for l in block.split('\n'): assert l.strip() in ('', '...') or l in code, l
assert near(long['knn'], 54.1, .05) and 660 < long['seconds'] < 690 and '@@' not in P3
print('group 4: all checks passed')
