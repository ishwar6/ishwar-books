"""Part 1: reads two curves of Figure 2 from the picture in the PDF. The picture is made of dots, so these are readings with a small error, not the
paper's own numbers. The marks at 10 and 3,000 (GFLOPs) and at 4K and 1,024K (tokens) give the scale. Both axes are logarithmic."""
import io, math
import numpy as np
from PIL import Image
from common import Log, save
from paper_shots import SAM, pdf

COLOR = {'V4-Flash': (125, 164, 252), 'V4.1-Flash': (84, 106, 245)}

if __name__ == '__main__':
    log, doc = Log('v41_part1_flops'), pdf(SAM)
    im = np.asarray(Image.open(io.BytesIO(doc.extract_image(doc[4].get_images()[0][0])['image'])).convert('RGB')).astype(int)
    grey = lambda v: (abs(v - v.mean(-1, keepdims=True)).max(-1) < 12) & (v.mean(-1) < 190)
    runs = lambda v: [float(g.mean()) for g in np.split(np.where(v)[0], np.where(np.diff(np.where(v)[0]) > 3)[0] + 1) if len(g)]
    ys, xs = runs(grey(im[60:1310, 452])), runs(grey(im[1334, 480:2880]))
    ys, xs = [y + 60 for y in ys], [x + 480 for x in xs]; assert len(ys) == 6 and len(xs) == 5, (ys, xs)
    top, low = ys[0], ys[-1]; gflops = lambda y: 10 ** (math.log10(10) + (low - y) / (low - top) * math.log10(300))
    place = lambda k: xs[0] + (xs[-1] - xs[0]) * math.log(k / 4, 256)
    res, K = {}, [4, 16, 64, 128, 256, 512, 1024]
    for n, c in COLOR.items():
        hit = abs(im - np.array(c)).max(-1) < 26
        res[n] = [gflops(600 + np.median(np.where(hit[600:1250, int(round(min(place(k), xs[-1] - 1)))])[0])) for k in K]
    log('check of the scale, marks at 30, 100, 300 and 1,000:', *[f'{gflops(y):,.0f}' for y in ys[1:-1][::-1]])
    log(f'{"tokens in the context":24}' + ''.join(f'{k:>7}K' for k in K))
    for n, v in res.items(): log(f'{n + ", GFLOPs":24}' + ''.join(f'{x:>8.1f}' for x in v) + f'   from 4K to 1,024K: {v[-1] / v[0]:.2f} times')
    save('v41_part1_flops', {'K': K, **res})
