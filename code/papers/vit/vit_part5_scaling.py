"""Part 5.1, the scaling study (Section 4.4, Table 6): where the exaFLOPs come from and what they buy.
1. Counts the work of one forward pass of a ViT from its shape, and checks the count with PyTorch's own counter.
2. Turns it into the cost of a whole pre-training run (forward + backward, every picture, every epoch) and compares
   it with the exaFLOPs of Table 6. The paper does not give its formula: this one is our reconstruction.
3. Averages the five transfer tasks of Table 6, and asks how much compute a ResNet needs for the accuracy of each ViT.
Writes results/part5_scaling.json. Runs in a few seconds on a CPU. Needs no weights."""
import math
import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import ViTConfig, ViTModel
from common import Log, save

log = Log('part5_scaling')
IMAGES = 303e6                                   # JFT-300M has 303M pictures (Section 4.1)


def forward_macs(N, D, L, patch):
    """Multiply-adds of one forward pass. N tokens with [class], width D, L layers, MLP width 4D."""
    attention = 4 * N * D * D                    # q, k, v and the output projection
    pairs = 2 * N * N * D                        # all scores q.k, then the weighted sum of the values
    mlp = 8 * N * D * D                          # D -> 4D -> D
    embed = (N - 1) * patch * patch * 3 * D      # the patch projection
    return L * (attention + pairs + mlp) + embed


SHAPES = {'ViT-B/32': (768, 12, 32), 'ViT-B/16': (768, 12, 16), 'ViT-L/32': (1024, 24, 32), 'ViT-L/16': (1024, 24, 16), 'ViT-H/14': (1280, 32, 14)}
# name, epochs, ImageNet, ReaL, CIFAR-10, CIFAR-100, Pets, Flowers, exaFLOPs: Table 6 of the paper
T6 = [('ViT-B/32', 7, 80.73, 86.27, 98.61, 90.49, 93.40, 99.27, 55), ('ViT-B/16', 7, 84.15, 88.85, 99.00, 91.87, 95.80, 99.56, 224),
      ('ViT-L/32', 7, 84.37, 88.28, 99.19, 92.52, 95.83, 99.45, 196), ('ViT-L/16', 7, 86.30, 89.43, 99.38, 93.46, 96.81, 99.66, 783),
      ('ViT-L/16', 14, 87.12, 89.99, 99.38, 94.04, 97.11, 99.56, 1567), ('ViT-H/14', 14, 88.08, 90.36, 99.50, 94.71, 97.11, 99.71, 4262),
      ('ResNet50x1', 7, 77.54, 84.56, 97.67, 86.07, 91.11, 94.26, 50), ('ResNet50x2', 7, 82.12, 87.94, 98.29, 89.20, 93.43, 97.02, 199),
      ('ResNet101x1', 7, 80.67, 87.07, 98.48, 89.17, 94.08, 95.95, 96), ('ResNet152x1', 7, 81.88, 87.96, 98.82, 90.22, 94.17, 96.94, 141),
      ('ResNet152x2', 7, 84.97, 89.69, 99.06, 92.05, 95.37, 98.62, 563), ('ResNet152x2', 14, 85.56, 89.89, 99.24, 91.92, 95.75, 98.75, 1126),
      ('ResNet200x3', 14, 87.22, 90.15, 99.34, 93.53, 96.32, 99.04, 3306),
      ('R50x1+ViT-B/32', 7, 84.90, 89.15, 99.01, 92.24, 95.75, 99.46, 106), ('R50x1+ViT-B/16', 7, 85.58, 89.65, 99.14, 92.63, 96.65, 99.40, 274),
      ('R50x1+ViT-L/32', 7, 85.68, 89.04, 99.24, 92.93, 96.97, 99.43, 246), ('R50x1+ViT-L/16', 7, 86.60, 89.72, 99.18, 93.64, 97.03, 99.40, 859),
      ('R50x1+ViT-L/16', 14, 87.12, 89.76, 99.31, 93.89, 97.36, 99.11, 1668)]
R = {}

if __name__ == '__main__':
    log('== 1. one forward pass of ViT-B/16 at 224 pixels ==')
    N, (D, L, P) = 197, SHAPES['ViT-B/16']
    parts = dict(attention=4 * N * D * D * L, pairs=2 * N * N * D * L, mlp=8 * N * D * D * L, embed=(N - 1) * P * P * 3 * D)
    for k, v in parts.items():
        log(f'  {k:<10} {v / 1e9:6.3f} billion multiply-adds')
    ours = forward_macs(N, D, L, P)
    log(f'  together   {ours / 1e9:6.3f} billion multiply-adds = {2 * ours / 1e9:.2f} billion FLOPs (one multiply + one add)')
    with torch.device('meta'):
        m = ViTModel(ViTConfig(), add_pooling_layer=False).eval(); m.set_attn_implementation('eager'); x = torch.zeros(1, 3, 224, 224)
    with FlopCounterMode(display=False) as c, torch.no_grad():
        m(pixel_values=x)
    log(f'  PyTorch counts {c.get_total_flops() / 1e9:.2f} billion FLOPs; difference {c.get_total_flops() - 2 * ours:.0f}')
    R['parts'] = {k: v / 1e9 for k, v in parts.items()}; R['forward_gflops'] = 2 * ours / 1e9; R['torch_gflops'] = c.get_total_flops() / 1e9
    log('')
    log('== 2. a whole pre-training run: FLOPs x 3 x 303 million pictures x epochs ==')
    log('  model       epochs   ours   Table 6')
    R['runs'] = []
    for name, ep, *_, paper in T6[:6]:
        D, L, P = SHAPES[name]; N = (224 // P) ** 2 + 1
        exa = 2 * forward_macs(N, D, L, P) * 3 * IMAGES * ep / 1e18
        log(f'  {name:<10} {ep:>5} {exa:8.0f} {paper:8}')
        R['runs'].append([name, ep, exa, paper])
    log('')
    log('== 3. the mean of the five tasks: ImageNet, CIFAR-10, CIFAR-100, Pets, Flowers ==')
    rows = [dict(name=r[0], epochs=r[1], imagenet=r[2], avg5=(r[2] + sum(r[4:8])) / 5, exa=r[8],
                 family='ViT' if r[0].startswith('ViT') else 'ResNet' if r[0].startswith('Res') else 'hybrid') for r in T6]
    for r in rows:
        log(f"  {r['name']:<15} {r['epochs']:>2} epochs  {r['exa']:>5} exaFLOPs  mean of five {r['avg5']:.2f}")
    R['rows'] = rows
    # the best ResNets: cheapest first, keep one only if it beats every cheaper one
    best, top = [], 0
    for r in sorted((r for r in rows if r['family'] == 'ResNet'), key=lambda r: r['exa']):
        if r['avg5'] > top: best.append(r); top = r['avg5']
    log('')
    log('  the best ResNets for their cost: ' + ', '.join(f"{r['exa']}" for r in best))
    log('  how much compute does a ResNet need for the same mean? (straight line between two best ResNets, log scale for compute)')
    R['ratio'] = []
    for v in rows[:6]:
        pair = next(((a, b) for a, b in zip(best, best[1:]) if a['avg5'] <= v['avg5'] <= b['avg5']), None)
        if not pair:
            log(f"  {v['name']:<10} {v['epochs']:>2} epochs: no ResNet in the table reaches {v['avg5']:.2f}"); R['ratio'].append([v['name'], v['epochs'], None, None]); continue
        a, b = pair; t = (v['avg5'] - a['avg5']) / (b['avg5'] - a['avg5'])
        need = math.exp(math.log(a['exa']) * (1 - t) + math.log(b['exa']) * t)
        log(f"  {v['name']:<10} {v['epochs']:>2} epochs: {v['exa']:>4} exaFLOPs; a ResNet needs about {need:.0f}: {need / v['exa']:.1f} times more")
        R['ratio'].append([v['name'], v['epochs'], need, need / v['exa']])
    log('')
    log('  hybrid against the plain ViT of the same name')
    R['hybrid'] = []
    for h in rows[13:]:
        v = next(r for r in rows[:6] if r['name'] == h['name'][6:] and r['epochs'] == h['epochs'])
        log(f"  {v['name']:<9} {v['epochs']:>2} epochs: {v['avg5']:.2f} -> {h['avg5']:.2f} ({h['avg5'] - v['avg5']:+.2f}), compute x {h['exa'] / v['exa']:.1f}")
        R['hybrid'].append([v['name'], v['epochs'], h['avg5'] - v['avg5'], h['exa'] / v['exa']])
    save('part5_scaling', R)
