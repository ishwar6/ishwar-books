"""Page 3: CLIP ViT-B/32 (OpenAI, 2021), real weights. Four photos of this history against five captions. CLIP was never trained on this choice."""
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from h3_common import Log, ROOT, heavy, save

PICS = [('img-atari.jpg', 'a photo of a video game console'), ('img-gtx580.jpg', 'a photo of a computer chip'),
        ('img-shadowhand.jpg', 'a photo of a robot hand'), ('img-menace.jpg', 'a photo of many small boxes')]
CAPS = [c for _, c in PICS] + ['a photo of a cat']

if __name__ == '__main__':
    log = Log('h3_clip')
    with heavy('h3_clip'), torch.no_grad():
        n = 'openai/clip-vit-base-patch32'; m, p = CLIPModel.from_pretrained(n).eval(), CLIPProcessor.from_pretrained(n)
        ims = [Image.open(ROOT / 'public/img/writings/history' / f).convert('RGB') for f, _ in PICS]
        o = m(**p(text=CAPS, images=ims, return_tensors='pt', padding=True))
        sim = (o.logits_per_image / m.logit_scale.exp()); pr = o.logits_per_image.softmax(-1)
    log('the captions: ' + '; '.join(f'{i + 1} "{c}"' for i, c in enumerate(CAPS))); log()
    log(f'{"match score and share":22s}' + ''.join(f'{i + 1:>16d}' for i in range(len(CAPS))))
    for (f, _), s, q in zip(PICS, sim.tolist(), pr.tolist()):
        log(f'{f:22s}' + ''.join(f'{a:8.3f} {b:7.1%}' for a, b in zip(s, q)))
    log('score: cosine; share: softmax of 100 times the score')
    save('h3_clip', {'caps': CAPS, 'pics': [f for f, _ in PICS], 'sim': sim.tolist(), 'prob': pr.tolist()})
