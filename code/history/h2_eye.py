"""The idea of LeNet on a laptop. A small convolutional network and a plain network learn the same digits in the middle of the image.
Then every test digit moves a few pixels to the side, which neither network has seen."""
import numpy as np, torch
from torch import nn
from h2_common import Log, save, heavy, mnist
log = Log('h2_eye'); dev = 'mps'
I = torch.tensor([[0., 0, 1]] * 3); K = torch.tensor([[-1., 0, 1]] * 3); flat = torch.ones(3, 3)
log('Kernel, each row: -1 0 1'); log('on an edge (0 0 1):', int((I * K).sum())); log('on a flat patch (1 1 1):', int((flat * K).sum())); log('')
xa, ya, xt, yt = [torch.tensor(a) for a in mnist()]
xa, xt = xa[:, None].to(dev), xt[:, None].to(dev); ya, yt = ya.to(dev), yt.to(dev)


def cnn(): return nn.Sequential(nn.Conv2d(1, 8, 7, padding=3), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 5, padding=2), nn.ReLU(), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(32, 10))
def plain(): return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def shift(x, d): return torch.roll(x, d, 3) if d == 0 else torch.cat([torch.zeros_like(x[..., :d]), x[..., :-d]], 3)


SHIFTS = [0, 1, 2, 3, 4, 5, 6]; out = {'shifts': SHIFTS}
with heavy('h2_eye'):
    for name, make in (('convolutional', cnn), ('plain', plain)):
        acc = []
        for seed in range(3):
            torch.manual_seed(seed); m = make().to(dev); opt = torch.optim.Adam(m.parameters(), 2e-3); f = nn.CrossEntropyLoss()
            for s in range(2400):
                i = torch.randint(0, 60000, (128,), device=dev); opt.zero_grad(); f(m(xa[i]), ya[i]).backward(); opt.step()
            with torch.no_grad(): acc.append([100 * (m(shift(xt, d)).argmax(1) == yt).float().mean().item() for d in SHIFTS])
            if name == 'convolutional' and seed == 0:
                out['filters'] = m[0].weight.detach().cpu()[:, 0].numpy().round(3).tolist(); k = int((yt == 7).nonzero()[0]); out['digit'] = xt[k, 0].cpu().numpy().round(2).tolist()
                with torch.no_grad(): out['maps'] = m[1](m[0](xt[k:k + 1]))[0].cpu().numpy().round(2).tolist()
        n = sum(p.numel() for p in m.parameters()); out[name] = dict(params=n, acc=np.mean(acc, 0).tolist(), all=acc)
c, p = out['convolutional'], out['plain']
log(f"adjustable weights: convolutional {c['params']:,}, plain {p['params']:,}"); log('')
log('test digits moved right by   convolutional     plain')
for d, a, b in zip(SHIFTS, c['acc'], p['acc']): log(f'{d} pixels                       {a:5.1f} %        {b:5.1f} %')
log(''); log('correct answers on 10,000 test digits, mean of 3 seeds')
save('h2_eye', out)
