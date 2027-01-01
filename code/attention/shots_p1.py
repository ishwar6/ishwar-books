"""Highlighted passages for the pages of part1.md that came after the first version. Usage: python shots_p1.py   (ONLY=name,name for some)"""
import os
from paper_shots import shot

JOBS = [
    dict(name='p1-t5-masks', arxiv_id='1910.10683', anchor='Matrices representing different attention mask patterns', highlight=['Matrices representing different attention mask patterns'], figure=True, below=116),
    dict(name='p1-vit22b-qknorm', arxiv_id='2302.05442', anchor='In scaling ViT beyond prior works', highlight=['we observed divergent training loss after a few thousand steps', 'extremely large values in attention logits', 'to the queries and keys before the dot-product attention computation'], above=6, below=140),
    dict(name='p1-olsson-definition', arxiv_id='2209.11895', anchor='The head attends back to previous tokens that were followed by the current', highlight=['The head attends back to previous tokens that were followed by the current and/or recent tokens', 'increases the logit corresponding to the attended-to token'], above=40, below=70),
    dict(name='p1-wu-figure1', arxiv_id='2404.15574', anchor='Retrieval heads are the heads that redirect information from the input to the output', highlight=['Retrieval heads are the heads that redirect information from the input to the output'], figure=True, below=0, fig_top=150),
    dict(name='p1-voita-abstract', arxiv_id='1905.09418', page=0, anchor='pruning 38 out of 48 encoder heads results', highlight=['pruning 38 out of 48 encoder heads results in'], above=46, below=20),
    dict(name='p1-jain-figure1', arxiv_id='1902.10186', page=0, anchor='Heatmap of attention weights induced over', highlight=['Despite being quite dissimilar, these both yield effectively the same prediction'], figure=True, below=0, fig_top=104),
    dict(name='p1-diff-equation', arxiv_id='2410.05258', anchor='the differential attention operator', highlight=['the differential attention operator'], above=14, below=70),
    dict(name='p1-flash-theorem2', arxiv_id='2205.14135', anchor='Standard attention (Algorithm 0) requires', page=5, highlight=['Standard attention (Algorithm 0) requires'], above=14, below=36),
    dict(name='p1-flash-figure2', arxiv_id='2205.14135', anchor='Left: Forward + backward runtime of standard attention and FlashAttention for GPT-2 medium', highlight=['HBM access is the primary factor affecting runtime'], figure=True, below=36, fig_top=92),
    dict(name='p1-luong-scores', arxiv_id='1508.04025', anchor='is referred as a content-based function', highlight=['is referred as a content-based function', 'we consider three different alternatives'], above=14, below=82),
    dict(name='p1-ldm-cross', arxiv_id='2112.10752', anchor='by augmenting their underlying UNet backbone with the', highlight=['by augmenting their underlying UNet backbone with the cross-attention mechanism'], above=10, below=126),
]
if __name__ == '__main__':
    only = os.environ.get('ONLY')
    for j in JOBS:
        if not only or j['name'] in only.split(','):
            try: shot(**j)
            except SystemExit as e: print('FAIL', e)
