"""Checks each equation and number of Part 6. Usage: python test_part6.py"""
import torch
from testlib import Page, load
from v41_part6_fp4 import E2M1, e2m1, e4m3, fp4
p = Page('6'); says = p.says
v = sorted({s * (m / 2 * 2. ** (1 - 1) if e == 0 else (1 + m / 2) * 2. ** (e - 1)) for s in (1, -1) for e in range(4) for m in range(2)}); assert len(v) == 15 and [x for x in v if x >= 0] == E2M1.tolist(); says('0, 0.5, 1, 1.5, 2, 3, 4 and 6', '15 different values')
grid = torch.tensor(v); y = torch.linspace(-6, 6, 4801); near = grid[(y[:, None] - grid).abs().argmin(1)]; assert ((e2m1(y) - y).abs() - (near - y).abs()).abs().max() < 1e-5
assert e2m1(torch.tensor([5.1, 2.4])).tolist() == [6, 2]
x = torch.tensor([.9, -.3, .05, 2.4, -1.1, .6, .2, -.7]); k = e4m3(x.abs().max() / 6).item(); assert k == .40625 and round(2.4 / 6, 2) == .4; y = x.clone(); y[3] = 10; q = e4m3(y.abs().max() / 6).item(); assert q == 1.625 and (x.abs() < k / 4).sum() == 1 and (y.abs() < q / 4).sum() == 3 and e4m3(torch.tensor(.375)).item() == .375 and abs(.40625 - .4) < .4 - .375; says('so $$k = 0.40625$$', 'becomes 1.625, and three')
f = lambda t, d: ' | '.join((f'{a:.{d}f}' if d else f'{a:g}').replace('-', '−') for a in t); q = e2m1(x / k)
says('| ' + f((x / k).tolist(), 2) + ' |', '| ' + f(q.tolist(), 0).replace('−0 ', '0 ') + ' |', '| ' + f((q * k).tolist(), 2).replace('| 0.00 |', '| 0 |') + ' |')
assert 512 * 4 // 8 == 256 and 512 // 16 == 32 and 256 + 32 == 288 and 448 + 64 * 2 + 8 == 584 and 288 + 68 == 356; says('256 + 32 = 288', '448 + 128 + 8 = 584', '356 bytes')
assert 8 / 16 == .5 and 8 / 64 == .125; says('8 / 16 = 0.5', 'only 0.125')
assert f'{512 ** .5:.1f}' == '22.6' and 448 * 6 == 2688 and 2688 / 512 ** .5 > 100; says(r'\sqrt{512} \approx 22.6', '2{,}688', 'more than 100 times')
g = torch.Generator().manual_seed(0); z = torch.randn(1000, 512, generator=g); z = z / z.pow(2).mean(-1, keepdim=True).sqrt(); assert z.abs().max() <= 512 ** .5 and abs(z.pow(2).sum(-1) - 512).max() < .01
assert 1024 ** .5 == 32 and 512 + 64 == 576; says('Together 576'); assert e2m1(torch.tensor(.3 / 2)).item() == 0; says('0.3 becomes 0.15')
d = load('v41_part6_fp4'); b = d['full']['loss']; n = [k for k in d if k != 'full']; ex = [d[k]['loss'] - b for k in n]
assert ex[0] < ex[1] < ex[2] < ex[3]; says(f'full precision, it is {b:.3f}', f'only {ex[0]:.3f} higher', f'it is {ex[1]:.3f} higher', f"The {100 * d[n[1]]['err']:.1f}%", f'larger, {ex[2]:.3f}', f'costs {ex[3]:.3f}, eight times'); assert 7.5 < ex[3] / ex[1] < 8.5
says('has 1,024 normalized')
assert e4m3(torch.tensor(.003 / 6)).item() == 0 and fp4(torch.full((16,), .003)).isfinite().all() and e4m3(torch.tensor(2. ** -9)).item() == 2 ** -9 and round(2 ** -9, 3) == .002; says(r'k = \max\!\Big(2^{-9}', r'$$2^{-9} \approx 0.002$$')
p.done()
