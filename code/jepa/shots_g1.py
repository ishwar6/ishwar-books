"""Paper excerpts of page group 1. Run: ~/.venvs/attn/bin/python code/jepa/shots_g1.py   (or ONLY=name1,name2 ...)
The two papers of 1992 are a scan and an old PostScript file, so their crops are given in points, not by words."""
import os, urllib.request
import pymupdf as fitz
from PIL import Image
from paper_shots import CACHE, OUT, YELLOW, shot

IJEPA, NOTES, MATHIEU, RECON, PITFALLS, CRITIQUE = '2301.08243', '2306.02572', '1511.05440', '2402.11337', '2403.06963', '2507.05169'
JOBS = [
    dict(name='g1-three-architectures', arxiv_id=IJEPA, page=1, anchor='Figure 2. Common architectures for self-supervised learning', figure=True,
         highlight=['learn to predict the embeddings of a signal y from a compatible signal x'], below=0, column='full'),
    dict(name='g1-pixels-or-embeddings', arxiv_id=IJEPA, page=7, anchor='Table 7. Ablating targets', highlight=['degrades significantly when the loss is applied in pixel space'], above=66, below=62),
    dict(name='g1-two-modes', arxiv_id=MATHIEU, page=2, anchor='loss, and to a lesser extent', highlight=['even if vavg has very low probability'], above=4, below=58),
    dict(name='g1-top-and-bottom', arxiv_id=RECON, page=0, anchor='For example, the supervised TinyImagenet task',
         highlight=['top subspace explaining 90% of the pixel variance can be solved with 45% test accuracy', 'accounting for only 20% of the pixel variance, reaches 55% test accuracy'], above=52, below=64),
    dict(name='g1-six-modules', arxiv_id=NOTES, page=5, anchor='Figure 1: The modular structure of an autonomous AI', figure=True, highlight=['modular structure of an autonomous AI proposed by LeCun'], below=12),
    dict(name='g1-hjepa', arxiv_id=NOTES, page=21, anchor='Figure 11: Hierarchical joint embedding predictive architecture', figure=True,
         highlight=['short-time predictions', 'predictions for the longer'], below=6),
    dict(name='g1-assumes', arxiv_id=PITFALLS, page=0, anchor='The popular criticism that errors can compound',
         highlight=['crucially assumes that teacher-forcing has learned an accurate next-token predictor', 'can simply fail to learn an accurate next-token predictor in the first place'], above=76, below=84),
    dict(name='g1-well-founded', arxiv_id=CRITIQUE, page=17, anchor='The emphasis on learning abstract, predictable structure', highlight=['is well-founded', 'generative objectives provide a natural safeguard'], above=30, below=64),
]


def scan(name, file, url, page, clip, marks=(), dpi=190):
    path = os.path.join(CACHE, file)
    if not os.path.exists(path):
        open(path, 'wb').write(urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})).read())
    pg = fitz.open(path)[page]
    for m in marks:
        pg.add_highlight_annot(fitz.Rect(m)).set_colors(stroke=YELLOW)
    pg.get_pixmap(clip=fitz.Rect(clip), dpi=dpi).save(os.path.join(OUT, name + '.png'))
    print(name, pg.rect)


SCANS = [
    dict(name='g1-becker-hinton', file='becker1992.pdf', url='https://www.cs.toronto.edu/~hinton/absps/naturebecker.pdf', page=0, clip=(296, 54, 560, 272), marks=[(299, 97, 549, 107), (299, 107.5, 491, 117)]),
    dict(name='g1-pmax', file='pmax1992.pdf', url='https://people.idsia.ch/~juergen/predmax1992.pdf', page=1, clip=(60, 419, 545, 640), marks=[(392, 478, 533, 489.5), (71, 490.5, 335, 501.5)]),
]

if __name__ == '__main__':
    only = os.environ.get('ONLY')
    for job in JOBS:
        if not only or job['name'] in only.split(','):
            shot(**job)
            if not job.get('figure'):            # the last points above and below show pieces of the next lines
                f = os.path.join(OUT, job['name'] + '.png'); im = Image.open(f); im.crop((0, 9, im.width, im.height - 9)).save(f)
    for job in SCANS:
        if not only or job['name'] in only.split(','):
            scan(**job)
