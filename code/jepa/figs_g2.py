"""Charts of JEPA page group 2, drawn from results/g2_*.json. Writes results/figs_g2.json."""
import json, math, os, statistics as st
from figlib import lines_chart
HERE = os.path.dirname(os.path.abspath(__file__))
res = lambda n: json.load(open(os.path.join(HERE, f'results/{n}.json')))
F = {}

# 7: the energy loss looks fine first, and then goes flat
d = res('g2_energy'); xs = [r['epoch'] for r in d['energy'][0]][1:]
mean = lambda kind: [round(st.mean(run[k + 1]['error'] for run in d[kind]), 3) for k in range(len(xs))]
F['g2_flat'] = lines_chart(720, 350, 'Distance between the lowest point of the energy and the true curve, against epochs, mean of five seeds. With the energy loss alone it stays near 0.05 until about epoch 500 and then climbs to 0.29. With a loss that also pushes wrong answers up it falls to 0.002.',
    xs, [('attract only', mean('energy'), 'l2', 's2'), ('attract and push', mean('square'), 'l3', 's3')], 'epochs', 'curve error', 0, .3, [0, .1, .2, .3], xlog=True, xticks=[5, 20, 60, 150, 500, 1500], fmt=lambda v: f'{v:g}', right=190)

# 10: a slow copy without a predictor
d = res('g2_teacher')['slow']; xs = [r['step'] for r in d['0.99'][0]]
SUP = str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹')
def small(v):
    v = 10 ** v
    if v >= .001: return f'{v:.3f}'.rstrip('0').rstrip('.')
    a, b = f'{v:.0e}'.split('e-'); return ('' if a == '1' else a + '×') + '10⁻' + str(int(b)).translate(SUP)
F['g2_ema'] = lines_chart(720, 360, 'Spread of the embeddings against training steps, on a logarithmic scale, mean of three seeds. Without memory the spread falls to about two millionths. With momentum 0.9 it falls below one ten-thousandth. With 0.99 it stays near 0.02, and with 0.999 near 0.05.',
    xs, [(f'momentum {m}' if m != '0.0' else 'no slow copy', [math.log10(st.mean(run[k]['std'] for run in d[m])) for k in range(len(xs))], l, s) for m, l, s in (('0.0', 'l2', 's2'), ('0.9', 'l4', 's4'), ('0.99', 'l1', 's1'), ('0.999', 'l3', 's3'))],
    'training steps', 'spread (std)', -6, 0, [-6, -4, -2, 0], xticks=[0, 2000, 5000, 10000], fmt=small, right=200)
json.dump(F, open(os.path.join(HERE, 'results/figs_g2.json'), 'w'), indent=1); print(list(F))
