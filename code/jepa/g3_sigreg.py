"""SIGReg written from its formula (Epps-Pulley on random slices), and checks on clouds that we know. For the page jepa-sigreg.
CPU, about two minutes."""
import math
import torch
import torch.nn.functional as F
from common import Log, save
from g3_sigreg_code import epps_pulley, exact, sigreg

torch.set_num_threads(3)
log, out = Log('g3_sigreg'), {}


log('1. THREE POINTS BY HAND: -1, 0, 1, with t = 0, 1, 2, 3')
for name, pts in (('spread', [-1., 0., 1.]), ('collapsed', [0., 0., 0.])):
    x = torch.tensor(pts); rows = []
    for t in (0, 1, 2, 3):
        arrow = float((x * t).cos().mean()); bell = math.exp(-t * t / 2); up = float((x * t).sin().mean())
        rows.append([t, arrow, bell, (arrow - bell) ** 2 + up ** 2, bell * ((arrow - bell) ** 2 + up ** 2)])
        log(f'{name:<10} t={t}  average arrow {arrow:7.4f}   bell {bell:.4f}   gap^2 {rows[-1][3]:.4f}   times window {rows[-1][4]:.5f}')
    ep = float(epps_pulley(x[:, None], 3.0, 4)); fine = float(epps_pulley(x[:, None].double(), 8.0, 4001))
    out[name] = dict(rows=rows, ep4=ep, ep_fine=fine)
    log(f'{name:<10} Epps-Pulley with these 4 points {ep:.4f}, with a fine grid {fine:.4f}')

log('\n2. KNOWN CLOUDS: 512 points in 2-D, mean of 200 batches, 256 slices')
gen = lambda n: torch.randn(n, 2)
sign = lambda n: torch.where(torch.rand(n) < .5, -1., 1.)
def x_shape(n): t = torch.randn(n); return torch.stack([t, t * sign(n)], 1)
def lumps(n): return torch.stack([0.95 * sign(n) + math.sqrt(1 - .95 ** 2) * torch.randn(n), torch.randn(n)], 1)
def line(n): t = torch.randn(n); return torch.stack([t, t], 1)
def ring(n): a = torch.rand(n) * 2 * math.pi; return math.sqrt(2) * torch.stack([a.cos(), a.sin()], 1)
CLOUDS = {'Gaussian': gen, 'two lumps': lumps, 'ring': ring, 'X shape': x_shape, 'line': line, 'Gaussian, half size': lambda n: gen(n) / 2, 'one point': lambda n: gen(n) * 0}
def second(z):       # the part of VICReg that looks at the statistics: 25 * hinge on the std + squared covariance
    z = z - z.mean(0); c = z.T @ z / (len(z) - 1)
    return 25 * F.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean() + (c - torch.diag(torch.diag(c))).square().sum() / z.shape[1]
out['clouds'] = {}
torch.manual_seed(0)
log(f'{"cloud":<22}{"SIGReg":<10}{"std of the batches":<20}{"VICReg terms":<14}')
for name, f in CLOUDS.items():
    v = torch.stack([torch.stack([sigreg(z), second(z)]) for z in (f(512) for _ in range(200))])
    out['clouds'][name] = dict(sigreg=float(v[:, 0].mean()), sd=float(v[:, 0].std()), vicreg=float(v[:, 1].mean()))
    log(f'{name:<22}{v[:, 0].mean():<10.2f}{v[:, 0].std():<20.2f}{v[:, 1].mean():<14.4f}')
out['floor'] = math.sqrt(2 * math.pi) * (1 - 1 / math.sqrt(3))
log(f'expected value for Gaussian samples, by formula: {out["floor"]:.3f}; one point, by formula: {512 * exact(0):.1f}')

log('\n3. THE X CLOUD FROM ONE SIDE AT A TIME (20000 points, statistic divided by n)')
torch.manual_seed(0); big = x_shape(20000); out['angles'] = {}
for deg in range(0, 91, 15):
    a = torch.tensor([math.cos(math.radians(deg)), math.sin(math.radians(deg))]); p = big @ a
    out['angles'][deg] = float(epps_pulley(p[:, None])[0] / len(p))
    log(f'{deg:>3} degrees: std {p.std():.3f}   statistic / n {out["angles"][deg]:.5f}')

log('\n4. FREE POINTS: 512 points in 2-D, Adam 0.01, 3000 steps, three seeds')
def stats(z):
    c = z - z.mean(0); S = c.T @ c / len(c); r2 = (c @ torch.linalg.pinv(S) * c).sum(1)
    return dict(std=z.std(0).tolist(), cov=float(S[0, 1]), kurt=float((r2 ** 2).mean()), far=float(z.norm(dim=1).max()),
                sigreg=float(torch.stack([sigreg(z) for _ in range(20)]).mean()), vicreg=float(second(z)))
runs, pics = [], {}
log(f'{"start":<9}{"loss":<9}{"seed":<6}{"step":<6}{"std":<14}{"cov":<9}{"kurtosis":<10}{"SIGReg":<9}{"VICReg terms":<13}{"farthest"}')
for name, f in (('X', x_shape), ('ring', ring), ('clump', lambda n: .01 * gen(n)), ('line', line)):
    for seed in range(3):
        for loss_name, loss in (('SIGReg', lambda z: sigreg(z, 64)), ('VICReg', second)):
            torch.manual_seed(seed); z = (f(512) + 1e-4 * gen(512)).requires_grad_(True); opt = torch.optim.Adam([z], lr=.01)
            if seed == 0: pics.setdefault(name, {})['start'] = [[round(float(a), 2) for a in p] for p in z.detach()[:200]]
            for step in range(3001):
                if step in (0, 1500, 3000):
                    s = stats(z.detach()); runs.append(dict(start=name, loss=loss_name, seed=seed, step=step, **s))
                    log(f'{name:<9}{loss_name:<9}{seed:<6}{step:<6}{s["std"][0]:.2f}, {s["std"][1]:.2f}    {s["cov"]:<9.3f}{s["kurt"]:<10.2f}{s["sigreg"]:<9.2f}{s["vicreg"]:<13.4f}{s["far"]:.1f}')
                if step == 3000: break
                l = loss(z); opt.zero_grad(); l.backward(); opt.step()
            if seed == 0: pics[name][loss_name] = [[round(float(a), 2) for a in p] for p in z.detach()[:200]]
out['runs'] = runs
save('g3_sigreg', out); save('g3_sigreg_points', pics)
