"""The highlighted paper excerpts of JEPA page group 8. Every name starts with g8-.  Usage: python shots_g8.py"""
from paper_shots import shot

# 29 VL-JEPA
shot('g8-vl-jepa-architecture', '2512.10942', anchor='Figure 2. Left: VL-JEPA Architecture', page=2, figure=True, column='full', fig_top=133, below=0,
     highlight=['learns to predict the target embedding', 'instead of reconstructing the raw target'])
shot('g8-vl-jepa-selective', '2512.10942', anchor='Figure 4. Evaluation of selective decoding', page=7, figure=True, column='full', fig_top=112, below=0,
     highlight=['uniform sampling of decoding points at fixed intervals'])
# 30 text
shot('g8-text-paradox', '2607.23531', anchor='Figure 1: Conditional concentration', page=1, figure=True, column='full', below=0, highlight=['image-text divide in JEPA'])
shot('g8-seed-zero', '2605.15394', anchor='L5 VICReg-VC at', page=9, highlight=['+2.73 pp on seed 0', 'n = 3 mean of', 'single-sample artefact'], above=4, below=62)
# 31 other data
shot('g8-time-series-table', '2609.31680', anchor='Table 2. Spatio-temporal forecasting performance', page=3, column='full', above=14, below=160, highlight=['with and without JEPA pretraining'])
shot('g8-ct-predictability', '2610.13237', page=0, highlight=['from 0.388 to 0.271 for pathology', 'from 0.921 to 0.873 for anatomy', 'predictability bias'], above=67, below=40, column='full', x0_min=95)
# 32 good
shot('g8-robust-table', '2605.15618', anchor='Table 2: Corruption robustness on EGTEA', page=20, column='full', above=8, below=104, highlight=['V-JEPA 2.1 79.19 0.872 0.972 0.944'])
shot('g8-planning-speed', '2506.09985', anchor='Table 3 Planning Performance', page=14, column='full', above=8, below=158, highlight=['4 min', '16 sec'])
# 33 bad
shot('g8-planning-limit', '2609.39235', anchor='Figure 1: Planning fails when the target', page=1, figure=True, column='full', below=0, highlight=['even with a perfect predictor'])
shot('g8-dense-table', '2603.14482', anchor='Table 8 Performance on dense visual tasks', page=14, column='full', above=8, below=268, highlight=['DINOv3 ViT-H+', 'V-JEPA 2.1 ViT-G 2B/16'])
# 34 missing
shot('g8-what-if', '2611.24778', anchor='Figure 1: One observed outcome', page=0, figure=True, column='full', below=68, fig_top=250, x0_min=75, highlight=['predicts the average future and cannot tell which current occurred'])
shot('g8-hierarchy', '2610.06805', anchor='Figure 1: Hierarchical abstractions', page=0, figure=True, column='full', below=0, x0_min=95, highlight=['Its first predicted state becomes a subgoal'])

# A cut through the middle of a line of text looks careless: trim to the nearest white row.
from pathlib import Path
import numpy as np
from PIL import Image
for name, side in (('g8-seed-zero', 'bottom'), ('g8-ct-predictability', 'top')):
    f = Path(__file__).resolve().parents[2] / 'public/img/jepa/papers' / f'{name}.png'
    im = Image.open(f); white = (np.asarray(im.convert('L')) > 235).all(1)
    rows = np.flatnonzero(~white)
    if side == 'bottom':
        y = rows[-1]
        while not white[y]: y -= 1
        im = im.crop((0, 0, im.width, y + 1))
    else:
        y = rows[0]
        while not white[y]: y += 1
        im = im.crop((0, y, im.width, im.height))
    im.save(f)
