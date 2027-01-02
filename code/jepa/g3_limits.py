"""What SIGReg sees and does not see. Sampling only, no training. For jepa-lejepa-tested. CPU, about ten minutes.
QUICK=1 takes table 1 from the saved file and computes the rest again."""
import json, math, os
import torch
from common import Log, save
from g3_sigreg_code import epps_pulley, exact, sigreg

torch.set_num_threads(3)
log, out = Log('g3_limits'), {}
D, DRAWS = 64, 300

log(f'1. LOST DIMENSIONS. {D} numbers in each embedding, only r of them used (length kept the same). Share of batches that the test finds suspicious,')
log(f'   when it also suspects 5% of the good batches. {DRAWS} batches for each cell.')


def batch(n, r):      # N(0, d/r) in r directions, 0 in the others: the same total variance as the full cloud
    z = torch.zeros(n, D); z[:, :r] = torch.randn(n, r) * math.sqrt(D / r); return z


old = {(q['n'], q['slices']): q for q in json.load(open('results/g3_limits.json'))['lost']} if os.environ.get('QUICK') else {}
out['lost'] = []
log(f'{"batch":<8}{"slices":<8}{"limit":<8}' + ''.join(f'{"r = " + str(r):<10}' for r in (60, 48, 32, 16)) + 'own spread 2/N, tilt for r = 48')
for slices in (256, 1024):
    for n in (128, 256, 512, 1024, 2048):
        if old: limit, row = old[n, slices]['limit'], {int(r): v for r, v in old[n, slices]['seen'].items()}
        else:
            torch.manual_seed(0)
            limit = float(torch.stack([sigreg(batch(n, D), slices) for _ in range(DRAWS * 2)]).quantile(.95))
            row = {r: float((torch.stack([sigreg(batch(n, r), slices) for _ in range(DRAWS)]) > limit).float().mean()) for r in (60, 48, 32, 16)}
        out['lost'].append(dict(n=n, slices=slices, limit=limit, seen=row))
        log(f'{n:<8}{slices:<8}{limit:<8.3f}' + ''.join(f'{100 * v:<10.0f}' for v in row.values()) + f'{2 / n:.4f}, {2 * (D - 48) / (48 * (D + 2)):.4f}')

log('\n2. THE PUSH AT COLLAPSE. 256 points in one dimension with the scale s. Length of the gradient on the points.')
out['push'] = []
log(f'{"scale s":<10}{"SIGReg / N":<13}{"SIGReg push":<14}{"(1 - std)^2 push":<18}')
torch.manual_seed(0); base = torch.randn(256, 1, dtype=torch.float64); base = (base - base.mean()) / base.std()
for s in (.001, .01, .1, .5):
    row = [s]
    for f in (lambda z: epps_pulley(z)[0], lambda z: (1 - z.std()) ** 2):
        z = (base * s).requires_grad_(True); v = f(z); v.backward(); row += [float(v.detach()), float(z.grad.norm())]
    out['push'].append(dict(s=s, value=row[1] / 256, sigreg=row[2], std=row[4]))
    log(f'{s:<10}{row[1] / 256:<13.4f}{row[2]:<14.3f}{row[4]:<18.3f}')
log('closed form, price / N: ' + ', '.join(f's = {s}: {exact(s):.4f}' for s in (0, .1, .25, .5, 1, 1.5, 2)))

log('\n3. THE WALLPAPER. Background sign A stays with chance 0.95 (correlation 0.9), label sign D with chance 0.8 (correlation 0.6).')
torch.manual_seed(0); M = 1_000_000
A, B = (torch.where(torch.rand(M) < .5, -1., 1.) for _ in range(2))
A2, B2 = torch.where(torch.rand(M) < .95, A, -A), torch.where(torch.rand(M) < .8, B, -B)
out['wall'] = []
for t in (0, .05, .1, .2, .4):
    z, z2 = math.sqrt(1 - t * t) * A + t * B, math.sqrt(1 - t * t) * A2 + t * B2
    label = torch.sign(z - math.sqrt(1 - t * t) * torch.sign(z)) if t else torch.ones(M)
    out['wall'].append(dict(t=t, loss=float(((z - z2) ** 2).mean() / 4), formula=.05 + .15 * t * t, acc=float((label == B2).float().mean())))
    w = out['wall'][-1]; log(f'share of the label in the embedding t = {t:<5}: two views disagree by {w["loss"]:.4f} (formula {w["formula"]:.4f}), next label right {100 * w["acc"]:.1f}%')

log('\n4. THE FULL LOSS, two views, lambda 0.05, batch 128, expected value by integration. First two walls, then many walls (a bell curve)')
t_ = torch.linspace(0, 10, 4001, dtype=torch.float64); w_ = torch.exp(-t_ ** 2 / 2)
def expected(cf, n=128): return float(2 * torch.trapezoid(((1 - cf ** 2) + n * (cf - w_) ** 2) * w_, t_))
out['full'] = []
for t in (0, .1, .2, .4):
    a = math.sqrt(1 - t * t); two, many = (expected(cf * torch.cos(t_ * t)) for cf in (torch.cos(t_ * a), torch.exp(-(t_ * a) ** 2 / 2)))
    agree = .05 + .15 * t * t; row = dict(t=t, two=.95 * agree + .05 * two, many=.95 * agree + .05 * many); out['full'].append(row)
    log(f't = {t:<4}: two walls: SIGReg {two:6.2f}, loss {row["two"]:.4f}    many walls: SIGReg {many:.4f}, loss {row["many"]:.4f}')
save('g3_limits', out)
