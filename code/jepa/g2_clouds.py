"""Snapshots for the 3D scenes of pages 7, 8 and 9, from the toy world of g2_toy.py (seed 0).

cloud:  embeddings of 3 numbers, 40 balls with two looks each, at 8 moments of the training (numbers times 100)
tiles:  embeddings of 8 numbers, the covariance matrix at the same moments (numbers times 100)
run: ~/.venvs/attn/bin/python code/jepa/g2_clouds.py     (CPU, about 20 seconds)"""
import json, os, torch
from common import Log, RESULTS
from g2_toy import train, balls, look
import g2_toy
MARKS = [0, 25, 50, 100, 200, 400, 800, 2000]
log, out = Log('g2_clouds'), dict(marks=MARKS, cloud={}, tiles={})

def nums(r): return [round(r['loss'], 5), round(r['std'], 4), round(r['rank'], 2), round(max(0., r['r2']), 2)]

for arm in ('agree', 'no_cov', 'vicreg', 'cosine', 'infonce'):
    c = []; rows, _ = train(arm, 0, d=3, marks=MARKS, cloud=c)
    ball = arm in ('cosine', 'infonce'); pts = []
    for s in c:
        a, b = s['a'][:40], s['b'][:40]
        if ball: a, b = [torch.nn.functional.normalize(v, dim=1) for v in (a, b)]
        else: m = torch.cat([a, b]).mean(0); a, b = a - m, b - m          # the picture follows the middle of the cloud
        pts.append([[round(float(v) * (100 if ball else 1000)) for v in z.flatten()] for z in (a, b)])
    # mean cosine between looks at different balls, and between the two looks at one ball
    extra = []
    for s in c:
        a, b = [torch.nn.functional.normalize(s[k][:40], dim=1) for k in 'ab']   # the 40 balls of the picture
        M = a @ b.T; n = len(M)
        extra.append([round((M.trace() / n).item(), 3), round(((M.sum() - M.trace()) / (n * n - n)).item(), 3)])
    out['cloud'][arm] = dict(points=pts, rows=[nums(r) for r in rows], cos=extra)
    log(arm); [log(f'  step {r["step"]:5d}  loss {r["loss"]:8.5f}  std {r["std"]:.4f}  RankMe {r["rank"]:.2f}  R^2 {r["r2"]:.2f}  cosine same ball {e[0]:.3f}, other ball {e[1]:.3f}') for r, e in zip(rows, extra)]

def cov(net):
    with torch.no_grad(): z = net(look(balls(4000, torch.Generator().manual_seed(99)), torch.Generator().manual_seed(98))); z = z - z.mean(0)
    return [round(v * 100) for v in (z.T @ z / (len(z) - 1)).flatten().tolist()]
g2_toy.clouds = cov
for arm in ('vicreg', 'no_inv', 'no_var', 'no_cov'):
    c = []; rows, _ = train(arm, 0, marks=MARKS, cloud=c)
    out['tiles'][arm] = dict(c=c, rows=[nums(r) for r in rows])
    log(f'{arm}: covariance at the end, first row {c[-1][:8]} (times 100)', [r['step'] for r in rows][-1], nums(rows[-1]))
path = os.path.join(RESULTS, 'g2_clouds.json'); json.dump(out, open(path, 'w'), separators=(',', ':')); log(os.path.getsize(path) // 1000, 'kB')
