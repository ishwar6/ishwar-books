"""Highlighted excerpts of the papers for part1.md and part2.md (cutter: code/papers/bert/paper_shots.py).
Run: ~/.venvs/attn/bin/python o1_shots.py      The PDFs come from arXiv, or from the download folder for the older ones."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'papers', 'bert'))
import paper_shots, pymupdf as fitz
OUT = paper_shots.OUT = os.path.join(HERE, '..', '..', 'public', 'img', 'writings', 'optimizers')
# not on arXiv: put these four PDFs into ~/.cache/papers first, under the names opt-sutskever, opt-adagrad, opt-hinton6 and opt-nadam2
paper_shots.run([
    dict(name='o1-noise', arxiv_id='1812.06162', page=4, anchor='Its variance scales inversely with the batch size', highlight=['Its variance scales inversely with the batch size'], above=92, below=64),
    dict(name='o1-momentum', arxiv_id='opt-sutskever', page=1, anchor='The momentum method', highlight=['accumulates a velocity vector in directions of persistent reduction'], above=4, below=112),
    dict(name='o1-polyak', arxiv_id='opt-sutskever', page=1, anchor='showed that CM can considerably', highlight=['times fewer iterations than steepest descent'], above=14, below=66),
    dict(name='o1-nag', arxiv_id='opt-sutskever', page=2, anchor='NAG first performs a partial update', highlight=['in a quicker and more responsive way'], above=52, below=66),
    dict(name='o1-goyal-nag', arxiv_id='1706.02677', page=5, anchor='We use Nesterov momentum', highlight=['standard momentum as was used in', 'is equally effective'], above=14, below=40),
    dict(name='o2-adagrad', arxiv_id='opt-adagrad', page=1, anchor='Informally, our procedures give frequently', highlight=['infrequent features high learning rates', 'the learner should take notice'], above=14, below=42),
    dict(name='o2-zeiler', arxiv_id='1212.5701', page=2, anchor='the two main draw', highlight=['the continual decay of learning rates throughout training'], above=26, below=86),
    dict(name='o2-adam-alg', arxiv_id='1412.6980', page=1, anchor='Good default settings', highlight=['Good default settings for the tested machine learning problems are'], above=34, end='Resulting parameters'),
    dict(name='o2-adam-bound', arxiv_id='1412.6980', page=2, anchor='The effective magnitude of the steps', highlight=['approximately bounded by the stepsize setting'], above=14, below=34),
    dict(name='o2-adamw-claim', arxiv_id='1711.05101', page=2, anchor='weights x with large typical gradient magnitude', highlight=['regularized by a smaller relative amount than other weights', 'regularizes all weights with the same rate'], above=26, below=42),
    dict(name='o2-amsgrad', arxiv_id='1904.09237', page=3, anchor='The algorithm obtains the large gradient', highlight=['moves the algorithm in the wrong direction'], above=100, below=46),
    dict(name='o2-valley15', arxiv_id='2007.01547', page=0, anchor='remains a strong contender', highlight=['failing to significantly and consistently outperform it'], above=62, below=34),
])
# the slides and the two-column algorithm box have no usable text lines: cut by position
def cut(name, pid, page, box, marks=(), dpi=190):
    pg = paper_shots.pdf(pid)[page]; W, H = pg.rect.width, pg.rect.height
    R = lambda b: fitz.Rect(b[0] * W, b[1] * H, b[2] * W, b[3] * H)
    for m in marks: pg.draw_rect(R(m), color=None, fill=paper_shots.YELLOW, fill_opacity=.36, overlay=True)
    px = pg.get_pixmap(clip=R(box), dpi=dpi); px.save(os.path.join(OUT, name + '.png')); print(name, px.width, px.height)
pg = paper_shots.pdf('1706.02677')[1]; W, H = pg.rect.width, pg.rect.height; hit = paper_shots.find(pg, 'When the minibatch size is multiplied by k, multiply the learning rate by k.')
x0 = .07 if hit[0].x0 < W / 2 else .5; y = hit[0].y0 / H
cut('o1-goyal', '1706.02677', 1, (x0, y - .053, x0 + .43, y + .036), [(r.x0 / W, r.y0 / H, r.x1 / W, r.y1 / H) for r in hit])
cut('o2-rmsprop', 'opt-hinton6', 28, (0, 0, 1, 1), dpi=110)
cut('o2-adamw-alg', '1711.05101', 2, (.16, .33, .84, .595))
from PIL import Image
for n, top, bottom in (('o2-adagrad', 12, 0), ('o2-adam-bound', 12, 12)):      # half lines that the cutter leaves
    im = Image.open(os.path.join(OUT, n + '.png')); im.crop((0, top, im.width, im.height - bottom)).save(os.path.join(OUT, n + '.png'), optimize=True)
