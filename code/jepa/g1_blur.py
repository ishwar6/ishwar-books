"""A ball goes left (-1) or right (+1). Nothing in x tells which. Three learners answer the question "where will it be?"
  1. one guess, trained with squared error      2. one guess, trained with absolute error
  3. a small diffusion model, trained with squared error on the NOISE, and sampled in 50 small steps
Two worlds: a fair one (50% right) and a lopsided one (70% right). Three seeds each.
Run: ~/.venvs/attn/bin/python code/jepa/g1_blur.py   (about a minute on a laptop CPU)"""
import numpy as np, torch
from torch import nn
from common import Log, save, timer

torch.set_num_threads(3)
STEPS, WOBBLE, N = 50, 0.05, 20000
SHOW = [50, 40, 30, 22, 15, 8, 0]      # the moments of the sampling that the 3D scene shows
EDGES = np.linspace(-3, 3, 31)


def world(n, right):
    side = (torch.rand(n, 1) < right).float() * 2 - 1
    return side + WOBBLE * torch.randn(n, 1)


def net(inputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))


def one_guess(loss, right):
    f = net(1); opt = torch.optim.Adam(f.parameters(), 3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2000)
    for _ in range(2000):
        x, y = torch.randn(512, 1), world(512, right)        # x is pure noise: it says nothing about y
        l = loss(f(x) - y).mean()
        opt.zero_grad(); l.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return f(torch.randn(N, 1))


beta = torch.linspace(1e-3, 0.2, STEPS); alpha = 1 - beta; bar = torch.cumprod(alpha, 0)


def diffusion(right):
    f = net(2); opt = torch.optim.Adam(f.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
    for _ in range(4000):
        y, t, eps = world(512, right), torch.randint(0, STEPS, (512,)), torch.randn(512, 1)
        noisy = bar[t, None].sqrt() * y + (1 - bar[t, None]).sqrt() * eps
        l = ((f(torch.cat([noisy, t[:, None] / STEPS], 1)) - eps) ** 2).mean()      # squared error, as in DDPM
        opt.zero_grad(); l.backward(); opt.step(); sched.step()
    with torch.no_grad():
        y = torch.randn(N, 1); film = {STEPS: y.numpy().copy()}
        for t in reversed(range(STEPS)):
            eps = f(torch.cat([y, torch.full((N, 1), t / STEPS)], 1))
            y = (y - beta[t] / (1 - bar[t]).sqrt() * eps) / alpha[t].sqrt()
            if t: y = y + beta[t].sqrt() * torch.randn(N, 1)
            film[t] = y.numpy().copy()
    return y, film


def main():
    log, clock, out = Log('g1_blur'), timer(), {}
    log(f'{"world":>10} {"seed":>4} {"learner":>15} {"mean answer":>11} {"sq. error":>9} {"abs. error":>10} {"right side":>10} {"in between":>10}')
    for right in (0.5, 0.7):
        rows = []
        for seed in range(3):
            torch.manual_seed(seed)
            test = world(N, right)
            out.setdefault('real balls between -0.5 and 0.5', []).append((test.abs() < 0.5).sum().item())
            ans = {'squared error': one_guess(lambda d: d ** 2, right), 'absolute error': one_guess(torch.abs, right)}
            ans['diffusion'], film = diffusion(right)
            for name, a in ans.items():
                r = dict(seed=seed, learner=name, mean=a.mean().item(), spread=a.std().item(), sq=((a - test) ** 2).mean().item(), ab=(a - test).abs().mean().item(),
                         right=(a > 0).float().mean().item(), between=(a.abs() < 0.5).float().mean().item())
                rows.append(r)
                log(f'{right:>10} {seed:>4} {name:>15} {r["mean"]:>11.2f} {r["sq"]:>9.2f} {r["ab"]:>10.2f} {r["right"]:>10.1%} {r["between"]:>10.1%}')
            if seed == 0:
                h = lambda a: (np.histogram(np.clip(a, -2.99, 2.99), EDGES)[0] / N).round(4).tolist()
                out[f'film_{right}'] = dict(edges=EDGES.round(2).tolist(), truth=h(test.numpy()), at=SHOW, hist=[h(film[t]) for t in SHOW], left=[bar[t - 1].item() if t else 1.0 for t in SHOW],
                                           mid=[float((np.abs(film[t]) < 0.5).mean()) for t in SHOW])      # share of answers where no ball goes
        out[str(right)] = rows
    log('real balls in between, six tests of 20,000:', *out['real balls between -0.5 and 0.5'])
    log(f'{clock():.0f} s')
    save('g1_blur', out)


main()
