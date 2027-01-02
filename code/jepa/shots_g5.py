"""Paper crops of page group 5: V-JEPA, V-JEPA 2, V-JEPA 2.1, intuitive physics.
Run: python shots_g5.py   (or ONLY=name1,name2 python shots_g5.py)   ->  public/img/jepa/papers/g5-*.png"""
import os
import pymupdf as fitz
from paper_shots import OUT, YELLOW, find, pdf, shot

VJ, V2, V21, PHYS, AV, D3 = '2404.08471', '2506.09985', '2603.14482', '2502.11831', '2611.37579', '2508.10104'


def cut(name, arxiv_id, page, rect, highlight=(), dpi=190, nth=None):
    """A crop by page coordinates (points; the pages are 612 x 792), for a part of a figure or a table."""
    pg = pdf(arxiv_id)[page]
    for h in highlight:
        rects = find(pg, h, (nth or {}).get(h, 0))
        assert rects, f'{name}: {h!r} not found'
        for r in rects:
            a = pg.add_highlight_annot(r); a.set_colors(stroke=YELLOW); a.update()
    pix = pg.get_pixmap(clip=fitz.Rect(*rect), dpi=dpi, annots=True)
    pix.save(os.path.join(OUT, name + '.png')); print(f'{name}: page {page + 1}, {pix.width}x{pix.height}')


JOBS = [
    (shot, dict(name='g5-vjepa-architecture', arxiv_id=VJ, page=3, anchor='Figure 3 V-JEPA. Training operates', figure=True,
                highlight=['We first obtain the input of the x-encoder by dropping tokens from the video clip', 'regressed to the prediction targets using an L1 loss'], below=0)),
    (cut, dict(name='g5-vjepa-masks', arxiv_id=VJ, page=3, rect=(50, 394.5, 302, 582),
               highlight=['covers the full temporal dimension limits informa-', 'tion leakage', '8 randomly sampled target', '2 randomly sampled target'])),
    (cut, dict(name='g5-vjepa-hypothesis', arxiv_id=VJ, page=2, rect=(310, 629, 561, 740),
               highlight=['hypothesis is that incorporating an exponential moving', 'the predictor evolves faster than the encoder'])),
    (cut, dict(name='g5-vjepa2-pretraining', arxiv_id=V2, page=3, rect=(66, 60, 546, 336))),
    (cut, dict(name='g5-vjepa2-data', arxiv_id=V2, page=5, rect=(66, 58, 546, 186), highlight=['0.318', '0.250'])),
    (cut, dict(name='g5-dinov3-video', arxiv_id=D3, page=22, rect=(66, 76, 546, 312), highlight=['73.8', '67.4'])),
    (cut, dict(name='g5-vjepa21-pca', arxiv_id=V21, page=3, rect=(304, 368, 546, 663))),
    (cut, dict(name='g5-vjepa21-architecture', arxiv_id=V21, page=4, rect=(66, 58, 546, 387))),
    (cut, dict(name='g5-vjepa21-tables', arxiv_id=V21, page=6, rect=(66, 168, 308, 264))),
    (cut, dict(name='g5-physics-figure1', arxiv_id=PHYS, page=1, rect=(66, 62, 546, 377))),
    (cut, dict(name='g5-physics-context', arxiv_id=PHYS, page=3, rect=(66, 444.5, 546, 494), highlight=['the context size is chosen as the one maximizing performance', 'the best performance achievable by the model'])),
    (cut, dict(name='g5-splice-figure', arxiv_id=AV, page=30, rect=(50, 60, 562, 425))),
]

if __name__ == '__main__':
    only = os.environ.get('ONLY')
    for f, job in JOBS:
        if not only or job['name'] in only.split(','):
            f(**job)
