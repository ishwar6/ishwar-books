"""The masks of V-JEPA, counted.

1. Why a hole must be a tube: hide 90% of 8 x 14 x 14 tokens one by one, or as tubes through time, and count the hidden
   tokens whose own place is visible in another frame.
2. How far is a hidden place from the nearest visible one, for random tubes and for the two block masks of the paper?
3. The sampler of the official code (facebookresearch/jepa, src/masks/multiblock3d.py), written again here:
   how much is hidden before and after the batch is cut to one length, and which time steps are left.

Run: python g5_masks.py   ->  results/g5_masks.json, results/g5_masks_stdout.txt
"""
import math
import torch
from common import Log, save

torch.set_num_threads(3)
T, H, W = 8, 14, 14
log = Log('g5_masks')


def independent(n, ratio):                      # every token is hidden or not by itself: True = hidden
    k = round(ratio * T * H * W)
    order = torch.rand(n, T * H * W).argsort(1)
    return (order < k).view(n, T, H, W)


def tubes(n, ratio):                            # a place is hidden in all frames, or in none
    k = round(ratio * H * W)
    order = torch.rand(n, H * W).argsort(1)
    return (order < k).view(n, 1, H, W).expand(n, T, H, W)


def seen_elsewhere(hidden):                     # share of hidden tokens whose place is visible at another time
    visible_somewhere = (~hidden).any(1, keepdim=True).expand_as(hidden)
    return (hidden & visible_somewhere).sum().item() / hidden.sum().item()


def block(scale, aspect):
    n = int(H * W * scale)
    return min(H, round(math.sqrt(n * aspect))), min(W, round(math.sqrt(n / aspect)))


def blocks(batch, count, scale):                # the union of `count` blocks, one block size for the whole batch
    h, w = block(scale, 0.75 + 0.75 * torch.rand(1).item())
    out = []
    while len(out) < batch:
        m = torch.zeros(H, W, dtype=torch.bool)
        for _ in range(count):
            a, b = torch.randint(0, H - h + 1, (1,)).item(), torch.randint(0, W - w + 1, (1,)).item()
            m[a:a + h, b:b + w] = True
        if not m.all():                         # the official code draws again when nothing is left to see
            out.append(m)
    return torch.stack(out)


def nearest(m):                                 # mean distance, in patches, from a hidden place to the nearest visible one
    yx = torch.stack(torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij'), -1).float()
    return [torch.cdist(yx[k], yx[~k]).min(1).values.mean().item() for k in m]


torch.manual_seed(0)
N, res = 2000, {'grid': [T, H, W]}
log(f'1. Grid {T} x {H} x {W} = {T * H * W} tokens, {N} random clips, share of hidden tokens that another frame shows')
for r in (0.75, 0.9):
    a, b = seen_elsewhere(independent(N, r)), seen_elsewhere(tubes(N, r))
    res[f'seen_{int(r * 100)}'] = {'independent': a, 'tubes': b, 'formula': 1 - r ** (T - 1)}
    log(f'   hide {r:.0%}:  one by one {a:.1%}   (formula 1 - {r}^{T - 1} = {1 - r ** (T - 1):.1%})   tubes {b:.1%}')

log('2. Mean distance from a hidden place to the nearest visible place, in patches')
dist = {'random tubes, 90%': nearest(tubes(N, 0.9)[:, 0])}
for name, count, scale in (('short-range', 8, 0.15), ('long-range', 2, 0.7)):
    dist[name] = [d for _ in range(N // 24) for d in nearest(blocks(24, count, scale))]
for k, v in dist.items():
    res.setdefault('distance', {})[k] = sum(v) / len(v)
    log(f'   {k:<18} {sum(v) / len(v):.2f}')

def sampler(batch, tag=''):                     # the released rules: a batch is cut to its shortest list of visible tokens
    for name, count, scale in (('short-range', 8, 0.15), ('long-range', 2, 0.7)):
        before, after, steps, last, later = [], [], [], [], []
        for _ in range(1000):
            m = blocks(batch, count, scale)
            vis = (~m).flatten(1).sum(1)            # visible places in a frame
            keep = vis.min().item() * T             # the batch is cut to the shortest context; the list starts with the first frame
            before.append(vis.float().mean().item() / (H * W))
            after.append(keep / (T * H * W))
            used = torch.ceil(keep / vis.float())   # time steps that still have a token
            goal = ((H * W - vis) * T).min().item()     # the list of hidden tokens is cut in the same way
            hid = H * W - vis
            past = torch.minimum(hid * used, torch.tensor(float(goal)))   # targets in time steps where the context sees something
            later.append((1 - past / goal).mean().item())
            steps.append(used.mean().item()); last.append((used == T).float().mean().item())
        mean = lambda v: sum(v) / len(v)
        res[name + tag] = {'visible_before': mean(before), 'visible_after': mean(after), 'time_steps': mean(steps), 'sees_last_step': mean(last), 'targets_later': mean(later)}
        log(f'   {name:<12} visible before the cut {mean(before):.1%}, after it {mean(after):.1%}; time steps left {mean(steps):.1f} of {T}; clips that still see the last step {mean(last):.0%}; targets later than all that is seen {mean(later):.0%}')


log('3. The sampler of the released code: 24 clips in a batch, 1,000 batches')
sampler(24)
h = [block(s, a) for s, a in ((0.15, 1.0), (0.7, 1.0))]
res['blocks_at_aspect_1'] = h
log(f'   block size at aspect ratio 1: short-range {h[0][0]} x {h[0][1]}, long-range {h[1][0]} x {h[1][1]} patches')
log('4. The same for the model with 384 pixels: 24 x 24 places, 10 clips in a batch (configs/pretrain/vith16_384.yaml)')
H = W = 24
sampler(10, ' 384')
save('g5_masks', res)
