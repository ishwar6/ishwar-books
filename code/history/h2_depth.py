"""The ResNet puzzle, small: plain and residual networks of 20 and 56 layers (He et al. 2015, section 4.2) on 20,000 CIFAR-10 photos.
We look at the TRAINING error: a deeper network that learns worse even on its own training pictures is not overfitting."""
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from datasets import load_dataset
from h2_common import Log, save, heavy
log = Log('h2_depth'); dev = 'mps'; EPOCHS, N, B = 10, 20000, 128
d = load_dataset('uoft-cs/cifar10', split='train').select(range(N)).with_format('numpy'); im = d.column_names[0]; lb = d.column_names[1]
X = torch.tensor(np.stack(d[im])).permute(0, 3, 1, 2).float() / 255; X = ((X - X.mean((0, 2, 3), keepdim=True)) / X.std((0, 2, 3), keepdim=True)).to(dev); Y = torch.tensor(np.array(d[lb])).to(dev)


class Block(nn.Module):
    def __init__(s, a, b, skip):
        super().__init__(); st = 1 if a == b else 2; s.skip, s.a, s.b, s.st = skip, a, b, st
        s.c1, s.c2 = nn.Conv2d(a, b, 3, st, 1, bias=False), nn.Conv2d(b, b, 3, 1, 1, bias=False); s.n1, s.n2 = nn.BatchNorm2d(b), nn.BatchNorm2d(b)

    def forward(s, x):
        y = s.n2(s.c2(F.relu(s.n1(s.c1(x)))))
        if s.skip: y = y + F.pad(x[:, :, ::s.st, ::s.st], (0, 0, 0, 0, 0, s.b - s.a))     # the shortcut: no weights
        return F.relu(y)


def net(n, skip):
    w, L = 16, [nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()]
    for b in (16, 32, 64):
        for _ in range(n): L.append(Block(w, b, skip)); w = b
    m = nn.Sequential(*L, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))
    for p in m.modules():
        if isinstance(p, nn.Conv2d): nn.init.kaiming_normal_(p.weight, nonlinearity='relu')
    return m.to(dev)


out = {}
with heavy('h2_depth'):
    for skip in (False, True):
        for n in (3, 9):
            torch.manual_seed(0); m = net(n, skip); opt = torch.optim.SGD(m.parameters(), 0.1, 0.9, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=EPOCHS * (N // B)); curve = []
            for e in range(EPOCHS):
                wrong = 0
                for i in torch.randperm(N, device=dev)[:N // B * B].view(-1, B):
                    o = m(X[i]); l = F.cross_entropy(o, Y[i]); opt.zero_grad(); l.backward(); opt.step(); sch.step(); wrong += (o.argmax(1) != Y[i]).sum()
                curve.append(100 * wrong.item() / (N // B * B))
            k = f"{'residual' if skip else 'plain'}-{6 * n + 2}"; out[k] = dict(curve=curve, params=sum(p.numel() for p in m.parameters())); print(k, curve, flush=True)
log(f'CIFAR-10, {N:,} training photos, {EPOCHS} passes, 1 seed. Error on the training photos in the last pass:'); log('')
log('network         20 layers    56 layers')
for k in ('plain', 'residual'): log(f"{k:14s}  {out[k + '-20']['curve'][-1]:5.1f} %      {out[k + '-56']['curve'][-1]:5.1f} %")
log(''); log('y = F(x) + x: the slope of y at x is the slope of F plus 1.'); save('h2_depth', out)
