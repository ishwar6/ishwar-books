"""Part 6.3, what ViT cannot do well. Two tests on released models, both trained to name 1,000 classes.
1. Small things: the same picture, smaller and smaller in the middle of a grey 224-pixel frame. ViT-B/16 and ResNet-50.
2. A picture of nothing: plain noise still gets a class, because the softmax must give 100% to the list.
Models: google/vit-base-patch16-224 and microsoft/resnet-50. Writes results/part6_limits.json and p6-run-small.png."""
import glob, os
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageClassification
from common import Log, save
from tint import put

torch.manual_seed(0)
log = Log('part6_limits')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
R = {}
VAL = os.path.expanduser('~/.cache/papers/imagenette/imagenette2-160/val')
IDX = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]
folders = sorted(w for w in os.listdir(VAL) if w[0] == 'n')
fs = [(f, IDX[k]) for k, w in enumerate(folders) for f in sorted(glob.glob(f'{VAL}/{w}/*.JPEG'))[:40]]
y = torch.tensor([k for _, k in fs])


def framed(f, size):
    im = Image.open(f).convert('RGB'); s = min(im.size); l, t = (im.width - s) // 2, (im.height - s) // 2
    out = Image.new('RGB', (224, 224), (128, 128, 128)); out.paste(im.crop((l, t, l + s, t + s)).resize((size, size), Image.BICUBIC), ((224 - size) // 2,) * 2)
    return np.asarray(out).copy()


nets = {n: AutoModelForImageClassification.from_pretrained(r).eval().to(DEV) for n, r in [('ViT-B/16', 'google/vit-base-patch16-224'), ('ResNet-50', 'microsoft/resnet-50')]}
NORM = {'ViT-B/16': ([.5] * 3, [.5] * 3), 'ResNet-50': ([.485, .456, .406], [.229, .224, .225])}


def scores(name, x):
    """x: bytes (B, 224, 224, 3)"""
    m, s = (torch.tensor(v)[:, None, None] for v in NORM[name]); out = []
    with torch.no_grad():
        for b in x.split(40): out.append(nets[name](pixel_values=((b.permute(0, 3, 1, 2).float() / 255 - m) / s).to(DEV)).logits.float().cpu())
    return torch.cat(out)


log(f'== 1. the same {len(fs)} pictures, smaller and smaller on grey ==')
sizes = [224, 160, 112, 80, 56, 40, 28]; R['sizes'] = sizes; R['small'] = {n: [] for n in nets}; show = []
for s in sizes:
    x = torch.stack([torch.from_numpy(framed(f, s)) for f, _ in fs]); show.append(x[84].numpy())
    for n in nets: R['small'][n].append((scores(n, x).argmax(1) == y).float().mean().item())
    log(f'  {s:>3} pixels wide = {(s / 16) ** 2:6.1f} patches   ' + '   '.join(f"{n} {R['small'][n][-1]:.1%}" for n in nets))
gap = np.full((224, 8, 3), 255, np.uint8)
log('  picture: ' + put(np.concatenate([p for s in show[:-1:1] for p in (s, gap)][:-1], 1), 'p6-run-small.png'))
log('')
log('== 2. 200 pictures of pure noise ==')
x = torch.randint(0, 256, (200, 224, 224, 3), dtype=torch.uint8); R['noise'] = {}
for n in nets:
    p = scores(n, x).softmax(1); R['noise'][n] = dict(sum=p.sum(1).mean().item(), top=p.max(1).values.mean().item(), name=nets[n].config.id2label[int(p.argmax(1).mode().values)], classes=len(p.argmax(1).unique()))
    r = R['noise'][n]; log(f"  {n:<9} most common answer \"{r['name'].split(',')[0]}\", mean top probability {r['top']:.1%}; all 1,000 add up to {r['sum']:.0%}")
R['n'] = len(fs)
save('part6_limits', R)
