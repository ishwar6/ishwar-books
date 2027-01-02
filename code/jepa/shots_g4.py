"""Paper crops of group 4 (I-JEPA).  Run: python code/jepa/shots_g4.py   (ONLY=name1,name2 for some)"""
import os
from paper_shots import shot

I, CJ = '2301.08243', '2410.19560'
JOBS = [
    dict(name='g4-architecture', arxiv_id=I, page=2, anchor='Figure 3. I-JEPA.', figure=True, highlight=['only processes the visible context patches', 'exponential moving average of the context encoder weights'], below=0, fig_top=240),
    dict(name='g4-masks', arxiv_id=I, page=3, anchor='Figure 4. Examples of our context', figure=True, highlight=['remove any overlapping target blocks'], below=0, fig_top=184),
    dict(name='g4-output', arxiv_id=I, page=3, anchor='Note that the target blocks are obtained by masking', highlight=['masking the out-', 'put of the target-encoder, not the input'], above=24, below=22),
    dict(name='g4-table1', arxiv_id=I, page=4, anchor='Table 1. ImageNet.', highlight=['Linear-evaluation on ImageNet-1k'], above=228, below=92),
    dict(name='g4-mask-table', arxiv_id=I, page=7, anchor='Table 6. Ablating masking strategy.', highlight=['only 1% of the available labels'], above=112, below=55, column='full'),
    dict(name='g4-predictor', arxiv_id=I, page=7, anchor='Figure 6. Visualization of I-JEPA predictor', figure=True, highlight=['correctly capturing positional uncertainty'], below=0, column='full'),
    dict(name='g4-recipe', arxiv_id=I, page=11, anchor='Optimization. We use AdamW', highlight=['We use a momentum value of 0.996', 'linearly increase this value to 1.0 throughout pretraining'], above=2, below=66),
    dict(name='g4-small-vit', arxiv_id=CJ, page=18, anchor='ViT-S/16 100 24.36', highlight=['24.36', '29.61'], above=34, below=32, column='full'),
]
only = os.environ.get('ONLY')
for j in JOBS:
    if not only or j['name'] in only.split(','): shot(**j)
