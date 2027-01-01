"""Page 3: a diffusion model small enough to see. The data are points on a Swiss roll, the toy of Figure 1 in Sohl-Dickstein et al. (2015).
Forward: add a little noise T = 100 times. A small network learns to predict the noise (the simple loss of DDPM, 2020).
Backward: start from pure noise and remove a little, 100 times. We measure the distance of each made point to the nearest true point."""
import torch, torch.nn as nn
from h3_common import Log, heavy, save

T = 100


def roll(n, g=None):
    a = 1.5 * torch.pi * (1 + 2 * torch.rand(n, generator=g))
    return torch.stack((a * a.cos(), a * a.sin()), 1) / 7.5 + .02 * torch.randn(n, 2, generator=g)


def near(x, ref):
    return torch.cdist(x, ref).min(1).values


if __name__ == '__main__':
    log = Log('h3_diffusion'); torch.manual_seed(0)
    beta = torch.linspace(1e-3, .12, T); keep = torch.cumprod(1 - beta, 0)
    data, ref = roll(20000), roll(20000)
    net = nn.Sequential(nn.Linear(2 + 16, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))
    w = 2 ** torch.arange(8) * torch.pi / 8
    inp = lambda x, t: torch.cat((x, (t[:, None] / T * w).sin(), (t[:, None] / T * w).cos()), 1)
    log(f'network: {sum(p.numel() for p in net.parameters()):,} parameters; {T} noise steps; picture kept after the last step: {keep[-1].sqrt():.3f}')
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    with heavy('h3_diffusion'):
        for k in range(12001):
            for q in opt.param_groups: q['lr'] = 1e-3 * (1 - k / 12500)
            x = data[torch.randint(len(data), (512,))]; t = torch.randint(T, (512,)); e = torch.randn_like(x); a = keep[t][:, None]
            loss = ((net(inp(a.sqrt() * x + (1 - a).sqrt() * e, t)) - e) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if k % 3000 == 0: log(f'training step {k:6d}: mean squared error of the predicted noise {loss.item():.3f}')
        log(); frames = {}
        with torch.no_grad():
            x = torch.randn(2000, 2)
            for t in range(T, -1, -1):
                if t in (100, 15, 5, 0):
                    frames[t] = x[:420].tolist(); d = near(x, ref)
                    log(f'{T - t:3d} noise steps removed: middle distance to the true roll {d.median():.3f}, points closer than 0.1: {(d < .1).float().mean():.0%}')
                if t == 0: break
                i = t - 1; e = net(inp(x, torch.full((len(x),), i)))
                x = (x - beta[i] / (1 - keep[i]).sqrt() * e) / (1 - beta[i]).sqrt() + (beta[i].sqrt() * torch.randn_like(x) if i else 0)
    log(f'for comparison, fresh true points: {near(roll(2000), ref).median():.3f}')
    save('h3_diffusion', {'frames': frames})
