"""Part 7a: Equations 8 and 9 on a group of three answers, with plain loops and with PyTorch. Then the size of the pushes."""
import math
import torch
from common import Log, save

log = Log('v32_part7_mask')
DELTA, EPS = 0.1, 0.2
ANSWERS = {'A': (0.50, [0.25, 0.4], [0.20, 0.25]), 'B': (-0.25, [0.125, 0.8], [0.12, 0.8]), 'C': (-0.25, [0.5, 0.2], [0.1, 0.4])}
#               advantage, old p of 2 tokens, new p


def drift(old, new):
    """The left side of Equation 9: average of log(old / new) over the tokens of one answer."""
    return sum(math.log(o / n) for o, n in zip(old, new)) / len(old)


def mask(adv, old, new, delta=DELTA):
    return 0 if adv < 0 and drift(old, new) > delta else 1  # both conditions, or the answer stays


def value(adv, old, new):
    r = [n / o for o, n in zip(old, new)]
    return sum(min(x * adv, max(1 - EPS, min(x, 1 + EPS)) * adv) for x in r) / len(r)


total = {True: 0, False: 0}
log('answer  advantage   drift   mask   reward part')
for name, (a, old, new) in ANSWERS.items():
    m, v = mask(a, old, new), value(a, old, new)
    total[True] += m * v / 3; total[False] += v / 3
    log(f'{name:<7} {a:>+9.2f} {drift(old, new):>+7.3f} {m:>6} {v:>+13.4f}')
log(f'group: {total[False]:+.4f} without the mask, {total[True]:+.4f} with it')

a = torch.tensor([v[0] for v in ANSWERS.values()])
lo, ln = (torch.tensor([v[i] for v in ANSWERS.values()]).log() for i in (1, 2))
M = ~((a < 0) & ((lo - ln).mean(1) > DELTA))
r = (ln - lo).exp()
J = (torch.minimum(r * a[:, None], r.clamp(1 - EPS, 1 + EPS) * a[:, None]).mean(1) * M).mean()
log(f'PyTorch gives mask {M.int().tolist()} and {J.item():+.4f}')
assert abs(J.item() - total[True]) < 1e-6

log()
log('-- how hard is a token pushed? (slope of its value for log new, advantage +1 or -1)')
log('   ratio    advantage +1   advantage -1')
rows = []
for x in (0.1, 0.5, 0.9, 1.1, 2.0, 5.0, 10.0):
    s = []
    for adv in (1.0, -1.0):
        l = torch.tensor(math.log(x), dtype=torch.float64, requires_grad=True)
        torch.minimum(l.exp() * adv, l.exp().clamp(1 - EPS, 1 + EPS) * adv).backward()
        s.append(l.grad.item())
    rows.append([x, *s]); log(f'{x:>8} {s[0]:>+13.1f} {s[1]:>+14.1f}')
save('v32_part7_mask', {'rows': rows, 'total': [total[False], total[True]]})
