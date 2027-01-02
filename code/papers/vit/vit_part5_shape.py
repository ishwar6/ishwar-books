"""Part 5.2, shape, speed and axial attention (Appendix D.2, D.5 and D.6).
1. The cost of growing each dimension of the base model of Figure 8 (8 layers, D = 1024, MLP 2048, patch 32).
2. Row attention and column attention written out, and checked against full attention with a mask.
3. The cost of an axial block pair against one plain block.
4. Real time of one picture on this computer at five picture sizes: ViT-B/32, ViT-B/16 and a ResNet-50, random weights.
Writes results/part5_shape.json."""
import time
import torch
from transformers import ResNetConfig, ResNetModel, ViTConfig, ViTModel
from common import Log, save

torch.manual_seed(0)
log = Log('part5_shape')
R = {}


def cost(L, D, M, P, size=224):
    """(parameters, multiply-adds) of a ViT body with L layers, width D, MLP width M and patch P."""
    N = (size // P) ** 2 + 1
    params = P * P * 3 * D + D + N * D + D + L * (4 * D * D + 4 * D + 2 * D * M + M + D + 4 * D) + 2 * D
    macs = L * (4 * N * D * D + 2 * N * N * D + 2 * N * D * M) + (N - 1) * P * P * 3 * D
    return params, macs


log('== 1. grow one dimension of the base model of Figure 8 ==')
p0, m0 = cost(8, 1024, 2048, 32)
with torch.device('meta'):
    real = sum(p.numel() for p in ViTModel(ViTConfig(hidden_size=1024, num_hidden_layers=8, num_attention_heads=16, intermediate_size=2048, patch_size=32), add_pooling_layer=False).parameters())
log(f'  base: {p0:,} parameters by formula, {real:,} in the library')
R['base'] = [p0, real]; R['grow'] = []
for name, c in [('depth 8 -> 16', (16, 1024, 2048, 32)), ('depth 8 -> 64', (64, 1024, 2048, 32)), ('width 1024 -> 2048', (8, 2048, 2048, 32)),
                ('MLP 2048 -> 4096', (8, 1024, 4096, 32)), ('patch 32 -> 16', (8, 1024, 2048, 16))]:
    p, m = cost(*c)
    log(f'  {name:<20} parameters x {p / p0:5.2f}   compute x {m / m0:5.2f}')
    R['grow'].append([name, p / p0, m / m0])

log('')
log('== 2. axial attention on a 4 x 4 grid, 8 numbers a patch ==')


def attend(x, mask=None):
    """Plain self-attention with q = k = v = x. x: (batch, tokens, D)"""
    s = x @ x.transpose(1, 2) / x.shape[-1] ** 0.5
    if mask is not None: s = s.masked_fill(~mask, float('-inf'))
    return s.softmax(-1) @ x


def row_attention(g):                            # g: (H, W, D). Every row is its own short sequence
    return attend(g)


def column_attention(g):                         # the same, after a turn of the grid
    return attend(g.transpose(0, 1)).transpose(0, 1)


H = W = 4
g = torch.randn(H, W, 8)
r, c = torch.arange(16) // 4, torch.arange(16) % 4
full = lambda same: attend(g.reshape(1, 16, 8), same).reshape(H, W, 8)
dr = (row_attention(g) - full(r[:, None] == r[None])).abs().max().item()
dc = (column_attention(g) - full(c[:, None] == c[None])).abs().max().item()
log(f'  row attention = full attention where only the own row is open: largest difference {dr:.1e}')
log(f'  column attention, the same check: {dc:.1e}')
g2 = g.clone(); g2[3, 3] += 1
ch = lambda f: int(((f(g2) - f(g)).abs().amax(-1) > 1e-6).sum())
one, two = ch(row_attention), ch(lambda a: column_attention(row_attention(a)))
log(f'  change one corner patch: after the row step {one} of 16 outputs change, after row and column {two} of 16')
R['axial'] = dict(row=dr, col=dc, reach=[one, two])

log('')
log('== 3. one plain block against a row block and a column block ==')
R['blocks'] = []
for name, n in [('B/32', 7), ('B/16', 14)]:
    N, D = n * n, 768
    plain = 12 * N * D * D + 2 * N * N * D
    axial = 2 * 12 * N * D * D + 2 * N * (n + n) * D
    log(f'  {name}: {n} x {n} patches. pairs: {N * N:,} in full, {N * 2 * n:,} along rows and columns. compute of the two axial blocks: x {axial / plain:.2f}')
    R['blocks'].append([name, N * N, N * 2 * n, axial / plain])

log('')
log('== 4. time for one picture on this computer ==')
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
sizes = [64, 128, 224, 384, 512]
nets = {'ViT-B/32': lambda s: ViTModel(ViTConfig(image_size=s, patch_size=32), add_pooling_layer=False), 'ViT-B/16': lambda s: ViTModel(ViTConfig(image_size=s, patch_size=16), add_pooling_layer=False),
        'ResNet-50': lambda s: ResNetModel(ResNetConfig())}
R['sizes'] = sizes; R['ms'] = {}; R['macs'] = {}
sync = torch.mps.synchronize if dev == 'mps' else (lambda: None)
for name, make in nets.items():
    out = []
    for s in sizes:
        m = make(s).eval().to(dev); x = torch.randn(16, 3, s, s, device=dev); best = 1e9
        with torch.no_grad():
            for k in range(12):
                sync(); t = time.perf_counter(); m(pixel_values=x); sync(); best = min(best, time.perf_counter() - t) if k > 1 else best
        out.append(best / 16 * 1000)
    R['ms'][name] = out
    log(f'  {name:<10}' + '  '.join(f'{s}px: {v:6.2f} ms' for s, v in zip(sizes, out)))
for name, P in [('ViT-B/16', 16)]:
    mac = [cost(12, 768, 3072, P, s)[1] / 1e9 for s in sizes]; R['macs'][name] = mac
    log('  ViT-B/16 by the formula, billion multiply-adds: ' + ', '.join(f'{v:.1f}' for v in mac))
b = R['ms']['ViT-B/16']
log(f'  ViT-B/16 from 224 to 512 pixels: patches x {(32 / 14) ** 2:.2f}, pairs x {(32 / 14) ** 4:.1f}, formula x {R["macs"]["ViT-B/16"][4] / R["macs"]["ViT-B/16"][2]:.1f}, time x {b[4] / b[2]:.1f}')
log(f'  the pairs cost as much as all the rest at N = 6D = {6 * 768:,} tokens: a picture of about {16 * (6 * 768) ** 0.5:.0f} pixels for ViT-B/16')
log(f'  {dev}, 32-bit numbers, 16 pictures at once, the fastest of 10 runs. Random weights: the speed does not depend on them.')
save('part5_shape', R)
