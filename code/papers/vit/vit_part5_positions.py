"""Part 5.3, filters and positions (Section 4.5, Figure 7 left and centre, Appendix D.4), on the released models.
1. The 28 main directions of the 1,024 embedding filters of ViT-L/32, as in Figure 7 (left). Then a test: how much of
   the variance of real patches do these 28 directions keep, against 28 random ones and the best 28 possible?
2. Cosine similarity of the position embeddings of ViT-L/32 (7 x 7), ViT-L/16 and ViT-B/16 (14 x 14).
3. The 'bag of patches': shuffle the patches of a picture, with and without position embeddings.
Models: the ImageNet-21k checkpoints of google/vit-*-in21k (the paper used JFT-300M models, which are not public), and
google/vit-base-patch16-224 for test 3. Writes results/part5_positions.json and two pictures."""
import glob, os
import numpy as np
import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTModel
from common import Log, save
from tint import colour, put, tiles

torch.manual_seed(0)
log = Log('part5_positions')
R = {}
VAL = os.path.expanduser('~/.cache/papers/imagenette/imagenette2-160/val')
files = [f for w in sorted(os.listdir(VAL)) if w[0] == 'n' for f in sorted(glob.glob(f'{VAL}/{w}/*.JPEG'))[:20]]


def pixels(f):
    im = Image.open(f).convert('RGB'); s = min(im.size); l, t = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((l, t, l + s, t + s)).resize((224, 224), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).float().permute(2, 0, 1) / 127.5 - 1


X = torch.stack([pixels(f) for f in files])
log(f'== 1. the filters of ViT-L/32 (google/vit-large-patch32-224-in21k) ==')
l32 = ViTModel.from_pretrained('google/vit-large-patch32-224-in21k').eval()
W = l32.embeddings.patch_embeddings.projection.weight.detach().reshape(1024, -1).double()      # one filter per row, 3 x 32 x 32 = 3,072 numbers
U, S, V = torch.linalg.svd(W - W.mean(0), full_matrices=False)
share = (S ** 2 / (S ** 2).sum())
log(f'  1,024 filters of {W.shape[1]:,} numbers. The first 28 directions hold {share[:28].sum():.1%} of the variance between the filters, the first 100 hold {share[:100].sum():.1%}')
pics = []
for v in V[:28]:
    v = v.reshape(3, 32, 32).permute(1, 2, 0).numpy(); v = (v - v.min()) / (v.max() - v.min())
    pics.append(np.asarray(Image.fromarray((v * 255).astype(np.uint8)).resize((96, 96), Image.NEAREST)))
log('  picture: ' + put(tiles(pics, 7, 6), 'p5-run-filters.png'))
P = X.unfold(2, 32, 32).unfold(3, 32, 32).permute(0, 2, 3, 1, 4, 5).reshape(-1, 3072).double()
P = P - P.mean(0)
keep = lambda B: ((P @ B.T) ** 2).sum().item() / (P ** 2).sum().item()
best = torch.linalg.eigh(P.T @ P)[1].flip(1).T[:28]
rand = torch.linalg.qr(torch.randn(3072, 28, dtype=torch.double))[0].T
R['filters'] = dict(share28=share[:28].sum().item(), share100=share[:100].sum().item(), patches=len(P), keep28=keep(V[:28]), best28=keep(best), rand28=keep(rand))
f = R['filters']
log(f"  {len(P):,} real patches from {len(files)} pictures: 28 directions of the filters keep {f['keep28']:.1%} of their variance, 28 random directions {f['rand28']:.1%}, the best possible 28 {f['best28']:.1%}")
log('')
log('== 2. cosine similarity of the position embeddings ==')
R['pos'] = {}


def similarity(name, repo, model=None):
    m = model or ViTModel.from_pretrained(repo)
    p = m.embeddings.position_embeddings.detach()[0, 1:].double(); n = int(len(p) ** 0.5)
    u = p / p.norm(dim=1, keepdim=True); C = u @ u.T
    r, c = torch.arange(n * n) // n, torch.arange(n * n) % n
    off = ~torch.eye(n * n, dtype=bool); row, col = r[:, None] == r[None], c[:, None] == c[None]
    near = ((r[:, None] - r[None]).abs() + (c[:, None] - c[None]).abs()) == 1
    d = dict(grid=n, near=C[near].mean().item(), row=C[row & off].mean().item(), col=C[col & off].mean().item(), other=C[~row & ~col].mean().item(), low=C.min().item())
    log(f"  {name:<9} {n:>2} x {n:<2}  next to it {d['near']:+.2f}   same row {d['row']:+.2f}   same column {d['col']:+.2f}   other row and column {d['other']:+.2f}")
    R['pos'][name] = d
    return C, n


C, n = similarity('ViT-L/32', '', l32)
R['C32'] = [[round(v, 3) for v in r] for r in C.tolist()]
shots = [np.asarray(Image.fromarray(colour((C[k].reshape(n, n) + 1).numpy() / 2)).resize((84, 84), Image.NEAREST)) for k in range(n * n)]
log('  picture: ' + put(tiles(shots, n, 6), 'p5-run-positions.png'))
similarity('ViT-L/16', 'google/vit-large-patch16-224-in21k')
similarity('ViT-B/16', 'google/vit-base-patch16-224-in21k')
log('')
log('== 3. shuffle the 196 patches of each picture (google/vit-base-patch16-224) ==')
m = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224').eval()
perm = torch.randperm(196)
g = X[::4]
t = g.unfold(2, 16, 16).unfold(3, 16, 16).reshape(len(g), 3, 196, 16, 16)[:, :, perm].reshape(len(g), 3, 14, 14, 16, 16).permute(0, 1, 2, 4, 3, 5).reshape(len(g), 3, 224, 224)
ids = torch.tensor([[0, 217, 482, 491, 497, 566, 569, 571, 574, 701][sorted(w for w in os.listdir(VAL) if w[0] == 'n').index(f.split('/')[-2])] for f in files])[::4]
run = lambda x: torch.cat([m(pixel_values=b).logits for b in x.split(25)])
R['shuffle'] = {}
with torch.no_grad():
    for name in ('with positions', 'without positions'):
        if name.startswith('without'): m.vit.embeddings.position_embeddings[:, 1:] = 0
        a, b = run(g), run(t)
        d = dict(n=len(g), change=(a - b).abs().max().item(), plain=(a.argmax(1) == ids).float().mean().item(), shuffled=(b.argmax(1) == ids).float().mean().item())
        R['shuffle'][name] = d
        log(f"  {name:<18} largest change of a score {d['change']:.1e}   right answers {d['plain']:.0%} in order, {d['shuffled']:.0%} shuffled")
log(f'  {len(g)} pictures of ten ImageNet classes; the top class out of all 1,000 must be right')
save('part5_positions', R)
