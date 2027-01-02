"""Adafactor and 8-bit Adam: the same step from much less memory.
1. how good is "rows times columns"?   2. one byte for each number   3. a letter model trained with each rule."""
from o3_common import *
log, R = Log('o3_memory'), {}

log('== rows times columns: four squared gradients from two row sums and two column sums')
V = torch.tensor([[4., 8.], [1., 3.]]); r, c = V.sum(1), V.sum(0); A = r[:, None] * c[None] / V.sum()
log(f'true {V.tolist()}   rows {r.tolist()}  columns {c.tolist()}  sum {V.sum():.0f}   rebuilt {[[round(x, 2) for x in q] for q in A.tolist()]}')

a, _ = letters(300_000); m = Letters(0); opt = torch.optim.Adam(m.parameters(), 3e-3); g = torch.Generator().manual_seed(0)
names, W, v = [n for n, _ in m.named_parameters()], list(m.parameters()), None
for t in range(200):
    b = a[torch.randint(0, len(a) - 65, (32,), generator=g)[:, None] + torch.arange(65)]
    opt.zero_grad(); F.cross_entropy(m(b[:, :-1]).flatten(0, 1), b[:, 1:].flatten()).backward(); opt.step()
state = [opt.state[p] for p in W]
log('\n== the average of squared gradients inside a letter model after 200 steps of Adam: true value against rebuilt value')
R['rank1'] = []
for n, p, s in zip(names, W, state):
    if p.dim() < 2 or not any(k in n for k in ('tok', 'blocks.0', 'head')): continue
    v = s['exp_avg_sq'].double(); q = v.sum(1, keepdim=True) @ v.sum(0, keepdim=True) / v.sum()
    ratio = (q / v.clamp(min=1e-30)).sqrt().flatten(); within = ((ratio < 2) & (ratio > 0.5)).double().mean().item()
    R['rank1'].append((n, tuple(p.shape), v.numel(), sum(p.shape), within)); log(f'{n:<22} {tuple(p.shape)!s:<11} {v.numel():>7,} numbers from {sum(p.shape):>4}   step size within a factor of 2: {within:.1%}')

log('\n== one byte for each number: the average gradient of the same model, 409,600 numbers')
x = torch.cat([s['exp_avg'].flatten() for s in state]); R['bits'] = {}
for name, codes, block in (('even levels, one scale', linear_codes, None), ('even levels, blocks of 2048', linear_codes, 2048), ('dense near zero, one scale', dynamic_codes, None), ('dense near zero, blocks', dynamic_codes, 2048)):
    y = unpack(pack(x, codes(), block), codes(), x.shape); rel = ((y - x).abs() / x.abs().clamp(min=1e-30)).median().item(); zero = ((y == 0) & (x != 0)).double().mean().item()
    R['bits'][name] = (rel, zero); log(f'{name:<29} middle error {rel:6.1%}   became exactly zero: {zero:.1%}')

log('\n== letter model, 409,600 weights, 400 steps, 5 learning rates on 2 seeds, then 3 new seeds')
LR = [1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2]
runs = dict(AdamW=(adam, LR, dict(wd=0.1)), Adafactor=(adafactor, [2e-2, 4e-2, 8e-2, 1.6e-1, 3.2e-1], {}))
runs['8-bit Adam'] = (adam8, LR, dict(wd=0.1)); runs['8-bit, naive'] = (adam8, LR, dict(wd=0.1, block=None, codes=linear_codes))
for n, (rule, lrs, k) in runs.items():
    R[n] = o = tune(n, rule, lrs, log, **k); log(f'{"":<22} memory between steps {o["bytes"]:>9,} bytes, {o["bytes"] / o["weights"]:.2f} for each weight')
save('o3_memory', R)
