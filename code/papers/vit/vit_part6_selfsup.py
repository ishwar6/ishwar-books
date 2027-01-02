"""Part 6.2, learning without class labels: MAE, DINO and CLIP on real models.
1. MAE: how much work the encoder saves when it reads only the 25% of patches that stay visible.
2. DINO: the attention of the [class] token in the last layer of DINO ViT-S/16 (no labels) and of ViT-B/16 (labels). How
   compact is the attended region?  Two models of different size and training, so this is a look and not a fair race.
3. CLIP: the contrastive loss by hand on three pairs, then ViT-B/32 names pictures from ten sentences.
Models: facebook/dino-vits16, google/vit-base-patch16-224, openai/clip-vit-base-patch32.
Writes results/part6_selfsup.json and p6-run-dino.png."""
import glob, os
import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, CLIPModel, ViTModel
from common import Log, save
from tint import colour, put, tiles
from vit_part5_scaling import forward_macs

torch.manual_seed(0)
log = Log('part6_selfsup')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
R = {}
VAL = os.path.expanduser('~/.cache/papers/imagenette/imagenette2-160/val')
NAMES = ['tench', 'English springer', 'cassette player', 'chain saw', 'church', 'French horn', 'garbage truck', 'gas pump', 'golf ball', 'parachute']
folders = sorted(w for w in os.listdir(VAL) if w[0] == 'n')
log('== 1. MAE: the encoder reads only what it can see ==')
a, b = forward_macs(197, 1024, 24, 16), forward_macs(50, 1024, 24, 16)
R['mae'] = [a / 1e9, b / 1e9, a / b]
log(f'  ViT-L/16: 196 patches {a / 1e9:.1f} billion multiply-adds, 49 visible patches {b / 1e9:.1f} billion: {a / b:.1f} times less')


def crop(f):
    im = Image.open(f).convert('RGB'); s = min(im.size); l, t = (im.width - s) // 2, (im.height - s) // 2
    return torch.from_numpy(np.asarray(im.crop((l, t, l + s, t + s)).resize((224, 224), Image.BICUBIC)).copy()).float().permute(2, 0, 1) / 255


fs = [(f, k) for k, w in enumerate(folders) for f in sorted(glob.glob(f'{VAL}/{w}/*.JPEG'))[:20]]
X, y = torch.stack([crop(f) for f, _ in fs]), torch.tensor([k for _, k in fs])
std = lambda m, s: (X - torch.tensor(m)[:, None, None]) / torch.tensor(s)[:, None, None]
log('')
log(f'== 2. where the [class] token looks in the last layer, {len(X)} pictures ==')
g = torch.stack(torch.meshgrid(torch.arange(14.), torch.arange(14.), indexing='ij'), -1).reshape(196, 2)
maps = {}
for name, repo, m, s in [('DINO ViT-S/16', 'facebook/dino-vits16', [.485, .456, .406], [.229, .224, .225]), ('ViT-B/16 with labels', 'google/vit-base-patch16-224', [.5] * 3, [.5] * 3)]:
    net = ViTModel.from_pretrained(repo, attn_implementation='eager', add_pooling_layer=False).eval().to(DEV)
    with torch.no_grad(): A = torch.cat([net(pixel_values=b.to(DEV), output_attentions=True).attentions[-1][:, :, 0, 1:].mean(1).cpu() for b in std(m, s).split(20)])
    A = A / A.sum(1, keepdim=True); c = A @ g                       # the centre of the attention, in patches
    wide = (A * torch.cdist(c, g)).sum(1); maps[name] = (A, wide)
    R[name] = dict(spread=wide.mean().item(), top20=A.topk(20).values.sum(1).mean().item())
    log(f"  {name:<21} mean distance from the centre of the map {wide.mean():.2f} patches; the 20 strongest patches hold {A.topk(20).values.sum(1).mean():.0%}")
d, v = maps['DINO ViT-S/16'], maps['ViT-B/16 with labels']
even = torch.cdist(g.mean(0, keepdim=True), g).mean().item(); R['even'] = even; R['tighter'] = int((d[1] < v[1]).sum()); R['n'] = len(X)
log(f'  an even map would have {even:.2f}. DINO has the more compact map on {R["tighter"]} of {len(X)} pictures')
big = lambda t: np.asarray(Image.fromarray(t).resize((192, 192), Image.BILINEAR))
pics = []
for k in (23, 84, 125, 165, 186):
    col = [(X[k].permute(1, 2, 0).numpy() * 255).astype(np.uint8)]
    for A, _ in (d, v):
        h = A[k].reshape(14, 14); col.append(colour(((h - h.min()) / (h.max() - h.min())).numpy()))
    pics.append(np.concatenate([np.concatenate([big(c), np.full((5, 192, 3), 255, np.uint8)]) for c in col])[:-5])
log('  picture: ' + put(tiles(pics, 5, 6), 'p6-run-dino.png'))
log('')
log('== 3. CLIP ==')
S = torch.tensor([[4., 1., 0.], [2., 3., 1.], [0., 1., 2.]])        # row = picture, column = sentence, already times the temperature
rows, cols = -S.log_softmax(1).diagonal(), -S.log_softmax(0).diagonal(); loss = (rows.mean() + cols.mean()) / 2
R['clip_hand'] = dict(rows=rows.tolist(), cols=cols.tolist(), loss=loss.item())
log(f'  three pairs by hand: pictures {[round(v, 3) for v in rows.tolist()]}, sentences {[round(v, 3) for v in cols.tolist()]}, loss {loss:.3f}')
clip = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').eval().to(DEV); tok = AutoTokenizer.from_pretrained('openai/clip-vit-base-patch32')
x = std([.48145466, .4578275, .40821073], [.26862954, .26130258, .27577711])
unit = lambda t: t / t.norm(dim=-1, keepdim=True)


def vec(o): return o if torch.is_tensor(o) else o.pooler_output


with torch.no_grad():
    I = unit(torch.cat([vec(clip.get_image_features(pixel_values=b.to(DEV))) for b in x.split(20)]))
    for kind, texts in [('the right names', [f'a photo of a {n}.' for n in NAMES]), ('ten made-up words', [f'a photo of a {n}.' for n in ['blick', 'dax', 'wug', 'toma', 'fep', 'zorp', 'lirn', 'gazzer', 'modi', 'kiki']])]:
        T = unit(vec(clip.get_text_features(**tok(texts, return_tensors='pt', padding=True).to(DEV)))); pred = (I @ T.T).argmax(1).cpu()
        R['clip ' + kind] = (pred == y).float().mean().item()
        log(f"  ViT-B/32 with {kind}: {R['clip ' + kind]:.1%} of {len(X)} pictures right, from {len(texts)} sentences and no training")
R['scale'] = clip.logit_scale.exp().item(); log(f"  the cosine is multiplied by {R['scale']:.0f} before the softmax")
save('part6_selfsup', R)
