"""Part 5.5, masked patch prediction (Section 4.6 and Appendix B.1.2).
1. The target of the paper by hand: the mean colour of a patch, in 3 bits for each channel, as one class out of 512.
2. The damage: 50% of the patch embeddings, of them 80% [mask], 10% another patch, 10% left as they are.
3. A small copy of the experiment: a ViT with 2.8M numbers learns to fill in colours on 9,469 pictures without labels,
   then learns the ten classes. The same model also learns the classes from a random start. Three seeds each.
Writes results/part5_masked.json and p5-run-masked.png. About 27 minutes on a laptop GPU."""
import math, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from common import Log, save
from tint import put, tiles
from vit_tiny import DEV, Tiny, patches, pictures, ready, whole

log = Log('part5_masked')
R = {}
P, N = 12, 64


def colour_class(p):
    """p: (..., 3 P P) with values -1..1 -> class 0..511"""
    mean = (p.reshape(*p.shape[:-1], 3, -1).mean(-1) + 1) * 127.5          # one mean for each channel, 0..255
    r, g, b = (mean / 32).floor().clamp(0, 7).long().unbind(-1)            # 8 steps of 32: 3 bits
    return 64 * r + 8 * g + b


def corrupt(e, mask):
    """e: patch embeddings (B, N, D). Returns the damaged copy and which patches were chosen."""
    B, n, D = e.shape
    chosen = torch.rand(B, n, device=e.device) < 0.5
    dice = torch.rand(B, n, device=e.device)
    other = e[:, torch.randperm(n, device=e.device)]
    out = torch.where((chosen & (dice < 0.8))[..., None], mask, e)
    return torch.where((chosen & (dice >= 0.8) & (dice < 0.9))[..., None], other, out), chosen


log('== 1. one patch ==')
mean = torch.tensor([200., 120., 40.])
p = (mean[:, None].expand(3, P * P) / 127.5 - 1).reshape(-1)
c = colour_class(p).item(); R['hand'] = c
log(f'  mean colour (200, 120, 40): steps (6, 3, 1), class 64 x 6 + 8 x 3 + 1 = {c}')

Xa, ya, Xv, yv = pictures()
log('')
log(f'== 2. {len(Xa):,} training pictures of {Xa.shape[-1]} pixels, {N} patches of {P} x {P} ==')
torch.manual_seed(0)
t = colour_class(patches(ready(Xa, False).cpu()))
counts = torch.bincount(t.reshape(-1), minlength=512); R['guess'] = (counts.max() / counts.sum()).item(); R['used'] = int((counts > 0).sum())
q = counts[counts > 0] / counts.sum(); R['prior_loss'] = -(q * q.log()).sum().item()
log(f"  {R['used']} of the 512 colours occur; always the most common one is right {R['guess']:.1%} of the time")
log(f"  loss of a blind guess over 512 colours: ln 512 = {math.log(512):.2f}; with the right shares: {R['prior_loss']:.2f}")


def train(model, steps, lr, loss_of, params=None):
    opt = torch.optim.AdamW(params or model.parameters(), lr=lr, weight_decay=0.05); model.train(); track = []
    for k in range(steps):
        for g in opt.param_groups: g['lr'] = lr * min(1, (k + 1) / (steps * 0.1)) * 0.5 * (1 + math.cos(math.pi * k / steps))
        ix = torch.randint(0, len(Xa), (128,)); loss = loss_of(ready(Xa[ix], True), ya[ix].to(DEV))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if k % 50 == 0 or k == steps - 1: track.append((k, loss.item()))
    return track


def accuracy(model):
    model.eval()
    with torch.no_grad(): return sum((model(ready(b, False)).argmax(1).cpu() == y).sum().item() for b, y in zip(Xv.split(256), yv.split(256))) / len(Xv)


PRE, FINE = (int(a) for a in (sys.argv[1:3] or (2000, 600)))
R['steps'] = [PRE, FINE]; R['runs'] = []
for seed in range(3):
    t0 = time.time(); torch.manual_seed(seed)
    model = Tiny().to(DEV); mask = torch.nn.Parameter(torch.zeros(192, device=DEV)); guess = torch.nn.Linear(192, 512).to(DEV)

    def fill(x, y):
        target = colour_class(patches(x)); e, chosen = corrupt(model.embed(patches(x)), mask)
        return F.cross_entropy(guess(model.body(e)[:, 1:][chosen]), target[chosen])
    track = train(model, PRE, 1e-3, fill, [*model.parameters(), mask, *guess.parameters()])
    with torch.no_grad():
        model.eval(); hit = all_ = 0
        for b in Xv.split(256):
            x = ready(b, False); e = model.embed(patches(x)); ch = torch.rand(e.shape[:2], device=DEV) < 0.5
            o = guess(model.body(torch.where(ch[..., None], mask, e))[:, 1:][ch]).argmax(-1); hit += (o == colour_class(patches(x))[ch]).sum().item(); all_ += len(o)
        if seed == 0:
            pics = []
            for k in (30, 500, 900, 1290, 2100, 3300):
                x = ready(Xv[k:k + 1], False); ch = (torch.rand(1, N, device=DEV, generator=torch.Generator(DEV).manual_seed(k)) < 0.5)
                o = guess(model.body(torch.where(ch[..., None], mask, model.embed(patches(x))))[:, 1:]).argmax(-1)
                rgb = torch.stack([o // 64, o // 8 % 8, o % 8], -1) * 32 + 16                     # the middle of each step
                px = ((patches(x).reshape(1, N, 3, P * P) + 1) * 127.5)
                show = lambda q: whole(q.reshape(1, N, -1))[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy().repeat(2, 0).repeat(2, 1)
                hidden = torch.where(ch[..., None, None], torch.full_like(px, 128), px); filled = torch.where(ch[..., None, None], rgb[..., None].expand_as(px).float(), px)
                pics.append(np.concatenate([show(hidden), np.full((5, 192, 3), 255, np.uint8), show(filled), np.full((5, 192, 3), 255, np.uint8), show(px)]))
            drawn = put(tiles(pics, 6, 6), 'p5-run-masked.png')
    sup = lambda x, y: F.cross_entropy(model(x), y)
    R['filled'] = R.get('filled', []) + [hit / all_]
    train(model, FINE, 5e-4, sup); pre = accuracy(model)
    torch.manual_seed(seed + 10); model = Tiny().to(DEV); train(model, FINE, 5e-4, sup); scratch = accuracy(model)
    torch.manual_seed(seed + 20); model = Tiny().to(DEV); train(model, FINE + PRE, 5e-4, sup); long = accuracy(model)
    R['runs'].append(dict(seed=seed, fill=hit / all_, pre=pre, scratch=scratch, long=long, loss=track))
    log(f'  seed {seed}: fills {hit / all_:.1%} of the hidden colours; classes after {FINE} steps: {pre:.1%} pre-trained, {scratch:.1%} from a random start, {long:.1%} random start with {FINE + PRE} steps   [{time.time() - t0:.0f} s]')
    save('part5_masked', R)
avg = lambda k: sum(r[k] for r in R['runs']) / 3
R['mean'] = {k: avg(k) for k in ('fill', 'pre', 'scratch', 'long')}
R['size'] = sum(p.numel() for p in model.parameters())
log(f"  mean of three: {avg('pre'):.1%} pre-trained, {avg('scratch'):.1%} from scratch, {avg('long'):.1%} from scratch with as many steps in all. {len(yv):,} test pictures, {R['size']:,} numbers in the model")
log('  picture: ' + drawn)
save('part5_masked', R)
