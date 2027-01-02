"""Paper crops for page group 3 (LeJEPA and its critics). Run: python code/jepa/shots_g3.py   (ONLY=name1,name2 for some)
These papers set figures, boxes and text side by side, so each crop has its own rectangle, in points on the page."""
import os
import pymupdf as fitz
from paper_shots import OUT, YELLOW, find, pdf

LE, POLAR, OPT, EB = '2511.08544', '2611.31216', '2612.26987', '2602.03604'
# name, paper, page (from 0), rectangle, phrases to mark
JOBS = [
    ('g3-lemmas', LE, 4, (310, 184, 566, 304), ['there always exists a downstream task', 'is minimized for']),
    ('g3-theorem1', LE, 5, (46, 364, 300, 506), ['the isotropic Gaussian is the unique minimizer']),
    ('g3-figure3', LE, 5, (44, 66, 300, 272), ['lead to higher variance estimator']),
    ('g3-overview', LE, 2, (40, 62, 572, 297), ['projecting the embeddings']),
    ('g3-xshape', LE, 7, (40, 64, 572, 234), ['whose marginals are standard Gaussian and whose covariance is identity']),
    ('g3-ep', LE, 8, (310, 416, 570, 612), ['compares in weighted', 'simple average of complex']),
    ('g3-abstract', LE, 0, (56, 290, 556, 352), ['reaches 79% with a ViT-H/14']),
    ('g3-sec64', LE, 16, (310, 371, 570, 453), ['77.1% and 78.5% respectively']),
    ('g3-lostrank', POLAR, 2, (50, 66, 304, 391), ['SIGReg cannot sufficiently distinguish between']),
    ('g3-optimum', OPT, 3, (70, 74, 526, 270), ['every minimizer', 'gives a nonconstant code depending only on']),
    ('g3-ebjepa', EB, 1, (100, 64, 512, 272), ['self-contained implementations']),
]


def crop(name, paper, page, rect, marks):
    pg = pdf(paper)[page]
    for m in marks:
        hits = [r for n in range(6) for r in find(pg, m, n) if fitz.Rect(rect).contains(r)]
        assert hits, f'{name}: not found: {m}'
        for r in hits[:3]:
            pg.add_highlight_annot(r).set_colors(stroke=YELLOW)
    os.makedirs(OUT, exist_ok=True)
    pix = pg.get_pixmap(clip=fitz.Rect(rect), dpi=210, annots=True)
    pix.save(os.path.join(OUT, name + '.png'))
    print(f'{name}: page {page + 1}, {pix.width} x {pix.height}')


if __name__ == '__main__':
    only = os.environ.get('ONLY')
    for job in JOBS:
        if not only or job[0] in only.split(','):
            crop(*job)
