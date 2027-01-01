"""Page 5. 1. One gradient, three ways: on one machine, on four machines with a quarter of the batch each, and with each matrix cut in two.
2. How often should a long run save its work? We simulate 54 days with the failure rate that Meta reports for Llama 3 405B
(466 stops in 54 days). Our own assumptions: one save takes 1 minute and one restart takes 10 minutes. Young's rule of 1974 gives the best interval."""
import math, random
import torch
from h7_common import Log, save, timer


def grad(x, y, A, B):
    A, B = A.clone().requires_grad_(), B.clone().requires_grad_()
    ((torch.relu(x @ A) @ B - y) ** 2).mean().backward()
    return torch.cat([A.grad.flatten(), B.grad.flatten()])


def run(every, days=54.0, mtbf=54 * 24 / 466, save_h=1 / 60, restart_h=10 / 60, seed=0):
    """hours of useful work in `days`, if a save happens after every `every` hours of work"""
    r, t, done, end = random.Random(seed), 0.0, 0.0, days * 24
    fail = r.expovariate(1 / mtbf)
    while t < end:
        step = every + save_h
        if t + step <= fail:
            t += step; done += every if t <= end else 0
        else:                                       # the work since the last save is lost
            t = fail + restart_h; fail = t + r.expovariate(1 / mtbf)
    return done / end


if __name__ == '__main__':
    log, out, t = Log('h7_failures'), {}, timer()
    torch.manual_seed(0); torch.set_default_dtype(torch.float64)
    x, y, A, B = torch.randn(64, 32), torch.randn(64, 32), torch.randn(32, 128), torch.randn(128, 32)
    one = grad(x, y, A, B)
    four = sum(grad(a, b, A, B) for a, b in zip(x.chunk(4), y.chunk(4))) / 4
    halves = sum(torch.relu(x @ a) @ b for a, b in zip(A.chunk(2, 1), B.chunk(2, 0)))
    log('-- the same step, shared')
    log(f'largest difference, 1 machine against 4 with a quarter of the batch: {(one - four).abs().max():.1e}')
    log(f'largest difference, whole matrices against two halves added up:      {(halves - torch.relu(x @ A) @ B).abs().max():.1e}')
    out |= dict(data=(one - four).abs().max().item(), tensor=(halves - torch.relu(x @ A) @ B).abs().max().item())
    mtbf = 54 * 24 / 466
    log('-- 54 days with a stop every', f'{mtbf:.2f} hours on average; a save costs 1 minute, a restart 10 minutes')
    log('save after      share of the time that is useful work'); out['sim'] = []
    for m in (2, 5, 10, 18, 30, 60, 120, 240):
        u = sum(run(m / 60, seed=s) for s in range(200)) / 200
        log(f'{m:4d} minutes       {u:6.1%}  ' + '#' * round(40 * u)); out['sim'].append([m, u])
    y = math.sqrt(2 * (1 / 60) * mtbf) * 60
    log(f"Young's rule: sqrt(2 x 1 minute x {mtbf * 60:.0f} minutes) = {y:.1f} minutes"); out |= dict(mtbf=mtbf, young=y)
    log(f'({t():.0f} seconds)'); save('h7_failures', out)
