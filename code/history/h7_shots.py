"""Highlighted paper excerpts that are new in source 7. The first list uses the shared cutter; the second cuts two scans by position.
Run: ~/.venvs/attn/bin/python h7_shots.py   (the two scans come from h7/web and h7/pdf of the download folder)"""
import os, sys
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'papers', 'bert'))
import paper_shots
import pymupdf
OUT = paper_shots.OUT = os.path.join(HERE, '..', '..', 'public', 'img', 'writings', 'history')
DL = __import__('os').path.join(__import__('tempfile').gettempdir(), 'history_dl/h7')
paper_shots.run([
    dict(name='h7-tpu', arxiv_id='1704.04760', anchor='The conversation changed in 2013', highlight=['people use voice search for 3 minutes a day', 'would require our datacenters to double'], above=4, end='datacenters in just 15 months.'),
    dict(name='h7-threes', arxiv_id='1503.02531', anchor='We then tried omitting all examples of the digit 3', highlight=['3 is a mythical digit that it has never seen', 'the distilled model makes 109 errors of which 14 are on 3s'], above=4, end='having seen a 3 during training.'),
    dict(name='h7-mistral', arxiv_id='mistral-large-4', anchor='Pretraining took 45 days', highlight=['Pretraining took 45 days', 'a goodput of 94.1%'], above=22, below=40),
    dict(name='h7-k3moe', arxiv_id='2607.24653', anchor='This enables Kimi K3 to scale channel mixing', highlight=['896 routed experts with 16 active experts per token'], above=1, end='corresponding to a sparsity of 56.'),
    dict(name='h7-lee', arxiv_id='2107.06499', page=0, anchor='We find that existing language modeling datasets', highlight=['a single 61 word English sentence that is repeated over 60,000 times'], above=4, below=110),
])

for n, top, bottom in (('h7-threes', 0, 18), ('h7-k3moe', 14, 0)):      # remove the half line that the cutter leaves
    im = Image.open(os.path.join(OUT, n + '.png')); im.crop((0, top, im.width, im.height - bottom)).save(os.path.join(OUT, n + '.png'), optimize=True)


def scan(path, page, box, name, w, marks=()):
    im = pymupdf.open(path)[page].get_pixmap(dpi=300).pil_image().convert('RGB')
    im = im.crop([int(f * s) for f, s in zip(box, (*im.size, *im.size))])
    if marks:
        top = Image.new('RGB', im.size, 'white'); d = ImageDraw.Draw(top)
        for m in marks: d.rectangle([int(f * s) for f, s in zip(m, (*im.size, *im.size))], fill=(255, 226, 110))
        from PIL import ImageChops
        im = ImageChops.multiply(im, top)
    im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS); im.save(os.path.join(OUT, name + '.png'), optimize=True); print(name, im.size)


scan(f'{DL}/pdf/shannon1951.pdf', 7, (0.07, 0.29, 0.93, 0.702), 'h7-shannon-table', 1000, [(0.02, 0.135, 0.98, 0.165)])
scan(f'{DL}/web/jacobs91.pdf', 1, (0.21, 0.31, 0.77, 0.578), 'h7-jacobs', 1000, [(0.30, 0.245, 0.97, 0.296), (0.03, 0.296, 0.97, 0.346), (0.03, 0.346, 0.42, 0.396), (0.66, 0.445, 0.97, 0.495), (0.03, 0.495, 0.97, 0.545), (0.03, 0.545, 0.47, 0.593)])
