"""Paper crops of page group 2.  run: ~/.venvs/attn/bin/python code/jepa/shots_g2.py   (or ONLY=name1,name2)"""
import os
from PIL import Image
from paper_shots import OUT, shot
NOTES, EBM, JING, SIMS, SIMCLR, DINO, BARLOW, VIC, BYOL, TIAN = '2306.02572', 'lecun-ebm-2006', '2110.09348', '2011.10566', '2002.05709', '2104.14294', '2103.03230', '2105.04906', '2006.07733', '2102.06810'
JOBS = [
    dict(name='g2-energy-surface', arxiv_id=NOTES, page=8, anchor='Figure 3: Towards energy-based models', figure=True, highlight=['a set of constraints'], below=0),
    dict(name='g2-not-the-loss', arxiv_id=NOTES, page=8, anchor='Therefore, the energy function is not the objective function', highlight=['The energy is used only for inference'], above=62, below=16),
    dict(name='g2-ellipse', arxiv_id=NOTES, page=11, anchor='Figure 4: Latent variable energy-based models', figure=True, highlight=['minimization (or marginalization)'], below=0),
    dict(name='g2-nll', arxiv_id=NOTES, page=14, anchor='It means that the minimization of', highlight=['Negative log-', 'likelihood is then a contrastive method'], above=150, below=34),
    dict(name='g2-two-families', arxiv_id=NOTES, page=13, anchor='Figure 6: Training of an energy-based model', figure=True, highlight=['limit the volume of space'], below=0),
    dict(name='g2-two-collapses', arxiv_id=JING, page=2, anchor='Figure 1: Illustration of the collapsing problem', figure=True, highlight=['only span a lower dimensional space'], below=0),
    dict(name='g2-flat-2006', arxiv_id=EBM, page=24, anchor='Figure 11: The shape of the energy surface', figure=True, highlight=['collapsing to a'], below=0),
    dict(name='g2-simsiam-fig2', arxiv_id=SIMS, page=2, anchor='Figure 2. SimSiam with vs. without stop-gradient', figure=True, column='full', highlight=['Without stop-gradient it degenerates immediately'], below=0, fig_top=92),
    dict(name='g2-simclr', arxiv_id=SIMCLR, page=1, anchor='Figure 2. A simple framework for contrastive learning', figure=True, highlight=['we throw away the projection head'], below=78),
    dict(name='g2-dino-fig7', arxiv_id=DINO, page=8, anchor='Figure 7: Collapse study', figure=True, highlight=['entropy along training epochs'], below=0),
    dict(name='g2-barlow', arxiv_id=BARLOW, page=0, anchor='objective function measures the cross', figure=True, highlight=['make this matrix close to the identity'], below=82, x0_min=302),
    dict(name='g2-vicreg', arxiv_id=VIC, page=1, anchor='Figure 1: VICReg', figure=True, highlight=['variance'], below=0),
    dict(name='g2-vicreg-table7', arxiv_id=VIC, page=18, anchor='Table 7: Impact of variance-covariance regu', highlight=['collapse'], above=2, below=190),
    dict(name='g2-byol', arxiv_id=BYOL, page=3, anchor='architecture. BYOL minimizes a similarity loss', figure=True, highlight=['sg means stop-gradient'], below=26, fig_top=170),
    dict(name='g2-tian', arxiv_id=TIAN, page=5, anchor='Figure 4. Fixed point of', figure=True, highlight=['the trivial solution becomes', 'stable near to the origin'], below=54, column='full', x0_min=300, fig_top=58),
]
TRIM = {'g2-vicreg-table7': (0, 0, .5, 1), 'g2-flat-2006': (0, 0, 1, 1)}   # parts of the width and height to keep

if __name__ == '__main__':
    only = os.environ.get('ONLY')
    for j in JOBS:
        if not only or j['name'] in only.split(','):
            shot(**j)
            if j['name'] in TRIM:
                f = os.path.join(OUT, j['name'] + '.png'); im = Image.open(f); a, b, c, d = TRIM[j['name']]
                im.crop((int(a * im.width), int(b * im.height), int(c * im.width), int(d * im.height))).save(f)
