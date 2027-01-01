"""Highlighted excerpts of the old papers for the pages of part1.md (cutter: code/papers/bert/paper_shots.py). The PDFs are in ~/.cache/papers."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'papers', 'bert'))
import paper_shots, pymupdf as fitz
paper_shots.OUT = os.path.join(HERE, '..', '..', 'public', 'img', 'writings', 'history')
# name, pdf, page (from 0), crop in points, phrases or rectangles to mark
JOBS = [
    ('h1-mcculloch', 'mcculloch1943', 0, (58, 104, 436, 312), ['all-or-none', 'can be treated by means of propositional logic']),
    ('h1-hopfield', 'hopfield1982', 0, (60, 196, 318, 368), ['correctly yields an entire', 'memory from any subpart of sufficient size']),
    ('h1-backprop', 'rumelhart1986', 0, (28, 370, 290, 622), [(222, 552.5, 286, 562.5), (36, 562.5, 286, 572.5), (36, 572.5, 284, 582.5)]),
    ('h1-family', 'rumelhart1986', 1, (300, 54, 556, 258), []),
    ('h1-lstm-table', 'lstm1997neco', 21, (118, 148, 462, 372), [(132, 248.5, 440, 258)]),
]
for name, pid, page, crop, marks in JOBS:
    pg = paper_shots.pdf(pid)[page]
    for m in marks:
        rs = paper_shots.find(pg, m) if isinstance(m, str) else [fitz.Rect(m)]
        if not rs: print('  not found:', m)
        for r in rs: pg.draw_rect(r, color=None, fill=paper_shots.YELLOW, fill_opacity=0.38, overlay=True)
    px = pg.get_pixmap(clip=fitz.Rect(crop), dpi=190); px.save(os.path.join(paper_shots.OUT, name + '.png')); print(name, pg.rect, px.width, px.height)
