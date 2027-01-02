"""Part 5.4, where the model looks (Section 4.5, Figures 6, 7 right, 11 and 14, Appendix D.7 and D.8), on ViT-L/16.
1. Attention distance and attention rollout on examples small enough for paper.
2. Attention distance of all 24 x 16 heads of google/vit-large-patch16-224-in21k (pre-trained only) on 128 pictures.
3. Attention rollout on real pictures with google/vit-large-patch16-224 (fine-tuned, so that it names a class).
4. Does the map point at what matters? Paint over the 20% of patches with the most rollout, the least, or random ones.
Writes results/part5_attention.json and the picture p5-run-rollout.png."""
import glob, os
import numpy as np
import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTModel
from common import Log, save
from tint import put, tiles

torch.manual_seed(0)
log = Log('part5_attention')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
R = {}
VAL = os.path.expanduser('~/.cache/papers/imagenette/imagenette2-160/val')
IDX = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]                   # the ImageNet class of each folder
folders = sorted(w for w in os.listdir(VAL) if w[0] == 'n')


def pixels(f):
    im = Image.open(f).convert('RGB'); s = min(im.size); l, t = (im.width - s) // 2, (im.height - s) // 2
    return torch.from_numpy(np.asarray(im.crop((l, t, l + s, t + s)).resize((224, 224), Image.BICUBIC)).copy()).float().permute(2, 0, 1) / 127.5 - 1


def load(n):
    fs = [(f, IDX[k]) for k, w in enumerate(folders) for f in sorted(glob.glob(f'{VAL}/{w}/*.JPEG'))[:n]]
    return torch.stack([pixels(f) for f, _ in fs]), torch.tensor([y for _, y in fs])


def distance(A, D):
    """Mean attention distance. A: (..., N, N), every row sums to 1. D: (N, N), pixels between patch centres."""
    return (A * D).sum(-1).mean(-1)


def rollout(layers):
    """layers: one (T, T) attention matrix for each layer, the mean over its heads"""
    out = torch.eye(layers[0].shape[-1], dtype=layers[0].dtype, device=layers[0].device)
    for A in layers:
        A = 0.5 * A + 0.5 * torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)     # the residual path keeps half
        out = A @ out
    return out


log('== 1. by hand ==')
xy = torch.tensor([[0., 0.], [0., 16.], [0., 32.]]); D3 = torch.cdist(xy, xy)
a = torch.tensor([.5, .3, .2]); R['hand_distance'] = (a * D3[0]).sum().item()
log(f'  three patches in a row, weights 0.5, 0.3, 0.2 from the first: 0.5 x 0 + 0.3 x 16 + 0.2 x 32 = {R["hand_distance"]:.1f} pixels')
A1 = torch.tensor([[.2, .6, .2], [0., 1., 0.], [0., 0., 1.]]); A2 = torch.tensor([[.2, .2, .6], [.0, 1., 0.], [0., .8, .2]])
ro = rollout([A1, A2]); R['hand_rollout'] = ro.tolist()
log(f'  rollout of two layers, row of [class]: {[round(v, 2) for v in ro[0].tolist()]}; the last layer alone: {[round(v, 2) for v in A2[0].tolist()]}')

log('')
log('== 2. attention distance of ViT-L/16 (google/vit-large-patch16-224-in21k) ==')
X, _ = load(13); X = X[:128]
g = torch.stack(torch.meshgrid(torch.arange(14.), torch.arange(14.), indexing='ij'), -1).reshape(196, 2) * 16
D = torch.cdist(g, g).to(DEV)
m = ViTModel.from_pretrained('google/vit-large-patch16-224-in21k', attn_implementation='eager').eval().to(DEV)
tot = torch.zeros(24, 16); own = torch.zeros(24)
with torch.no_grad():
    for b in X.split(8):
        out = m(pixel_values=b.to(DEV), output_attentions=True)
        for l, A in enumerate(out.attentions):
            own[l] += A[:, :, 1:, 0].mean().item() * len(b)
            A = A[:, :, 1:, 1:]; A = A / A.sum(-1, keepdim=True)          # patches only, every row sums to 1 again
            tot[l] += distance(A, D).sum(0).cpu()
dist = tot / len(X); own /= len(X)
R['distance'] = [[round(v, 2) for v in r] for r in dist.tolist()]; R['even'] = D.mean().item(); R['max'] = D.max().item(); R['cls'] = own.tolist()
log(f'  {len(X)} pictures. Two patches are at most {D.max():.0f} pixels apart. A head that looks everywhere evenly would have {D.mean():.0f}.')
log('  layer   shortest   mean   longest   (pixels, over the 16 heads)')
for l in (0, 1, 2, 3, 5, 7, 11, 15, 19, 23):
    log(f'  {l + 1:>4}   {dist[l].min():8.1f} {dist[l].mean():7.1f} {dist[l].max():8.1f}')
R['near'] = [int((dist[l] < 40).sum()) for l in range(24)]
log(f"  heads below 40 pixels: {sum(R['near'][:6])} of 96 in layers 1 to 6, {sum(R['near'][12:])} of 192 in layers 13 to 24")
del m

log('')
log('== 3 and 4. rollout of ViT-L/16 (google/vit-large-patch16-224), and a test of the map ==')
m = ViTForImageClassification.from_pretrained('google/vit-large-patch16-224', attn_implementation='eager').eval().to(DEV)
X, y = load(20)
roll, base = [], []
with torch.no_grad():
    for b in X.split(8):
        out = m(pixel_values=b.to(DEV), output_attentions=True); base.append(out.logits.cpu())
        L = [A.mean(1) for A in out.attentions]
        roll.append(rollout(L)[:, 0, 1:].cpu())
roll, base = torch.cat(roll), torch.cat(base)
pics = []
for k in (20, 43, 84, 125, 162, 184):
    im = ((X[k].permute(1, 2, 0) + 1) / 2).numpy(); h = roll[k].reshape(1, 1, 14, 14); h = (h - h.min()) / (h.max() - h.min())
    h = torch.nn.functional.interpolate(h, (224, 224), mode='bilinear')[0, 0].numpy()[..., None]
    pics.append((np.concatenate([im, np.ones((6, 224, 3)), im * h]) * 255).astype(np.uint8))
log('  picture: ' + put(tiles(pics, 6, 8), 'p5-run-rollout.png'))
top = roll.topk(39).values.sum(1) / roll.sum(1); R['top20'] = top.mean().item()
log(f'  the 39 patches (20%) with the most rollout hold {top.mean():.0%} of it: the map is soft')
right = lambda lo: (lo.argmax(1) == y).float().mean().item()


def hide(pick):
    Z = X.clone().unfold(2, 16, 16).unfold(3, 16, 16).reshape(len(X), 3, 196, 16, 16)
    Z = Z.masked_fill(pick[:, None, :, None, None], 0.)                   # mid grey
    Z = Z.reshape(len(X), 3, 14, 14, 16, 16).permute(0, 1, 2, 4, 3, 5).reshape(len(X), 3, 224, 224)
    with torch.no_grad(): return right(torch.cat([m(pixel_values=b.to(DEV)).logits.cpu() for b in Z.split(25)]))


order = lambda s, k: torch.zeros(len(X), 196, dtype=bool).scatter_(1, s.topk(k, 1).indices, True)
R['hide'] = {'nothing': right(base)}
for share in (0.2, 0.5):
    k = round(196 * share)
    for name, s in [('most rollout', roll), ('least rollout', -roll), ('random', torch.rand_like(roll))]:
        R['hide'][f'{name} {share:.0%}'] = hide(order(s, k))
R['n'] = len(X)
log(f"  right answers on {len(X)} pictures, top class out of 1,000: nothing hidden {R['hide']['nothing']:.1%}")
for k, v in list(R['hide'].items())[1:]: log(f'    grey over {k:<18} {v:.1%}')
save('part5_attention', R)
