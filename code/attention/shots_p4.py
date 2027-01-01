"""Highlighted passages for the pages of part4.md that came after the split. Usage: python shots_p4.py   (ONLY=name,name for some)"""
import os
from paper_shots import shot

JOBS = [
    dict(name='p4-performer-lemma1', arxiv_id='2009.14794', anchor='Lemma 1 (Positive Random Features (PRFs) for Softmax)', highlight=['Lemma 1 (Positive Random Features (PRFs) for Softmax)'], above=10, below=60),
    dict(name='p4-linformer-k', arxiv_id='2006.04768', anchor='However, even at k = 128 for n = 512 and k = 256 for', highlight=['However, even at k = 128 for n = 512 and k = 256 for', 'is already nearly on par with the original Transformer'], above=80, below=30),
    dict(name='p4-schlag-abstract', arxiv_id='2102.11174', page=0, anchor='We show the formal equivalence of linearised self-', highlight=['We show the formal equivalence of linearised self-'], above=20, below=110),
    dict(name='p4-deltanet-householder', arxiv_id='2406.06484', anchor='RNN whose recurrence is given by a generalized Householder transformation', highlight=['RNN whose recurrence is given by a generalized Householder transformation', 'parallelizes the for-'], above=30, below=40),
    dict(name='p4-s4-kernel', arxiv_id='2111.00396', anchor='This can be vectorized into a convolution (4) with an explicit formula', highlight=['This can be vectorized into a convolution (4) with an explicit formula for the convolution kernel (5).'], above=90, below=70),
    dict(name='p4-mamba-delta', arxiv_id='2312.00752', anchor='a large Δ resets the state', highlight=['a large Δ resets the state', 'while a small Δ persists the state and ignores the current input'], above=30, below=20),
    dict(name='p4-mamba3-results', arxiv_id='2603.15569', anchor='At 1.5B scale, Mamba-3 (MIMO) improves downstream language modeling accuracy', highlight=['At 1.5B scale, Mamba-3 (MIMO) improves downstream language modeling accuracy by +2.2 over', 'that Mamba-2 cannot'], above=10, below=60),
    dict(name='p4-rwkv7-table1', arxiv_id='2503.14456', anchor='Table 1: Recent RNN architectures used for language modeling.', highlight=['Table 1: Recent RNN architectures used for language modeling.'], above=330, below=10),
    dict(name='p4-ttt-theorem1', arxiv_id='2407.04620', anchor='Consider the TTT layer with f (x) = W x as the inner-loop model', highlight=['Consider the TTT layer with f (x) = W x as the inner-loop model, batch gradient descent with', 'produces the same output sequence z1,...,zT as linear attention'], above=10, below=40),
    dict(name='p4-titans-surprise', arxiv_id='2501.00663', anchor='surprise metric into (1) past surprise', highlight=['past surprise, which measures the', 'momentary surprise, which measures the surprise of incoming data'], above=40, below=80),
    dict(name='p4-jamba-cache', arxiv_id='2403.19887', anchor='KV cache (256K context, 16bit)', highlight=['KV cache (256K context, 16bit)', '128GB', '4GB'], above=20, below=110),
    dict(name='p4-minimax01-retrieval', arxiv_id='2501.08313', anchor='that linear attention exhibits similar language modeling capabilities', highlight=['falls', 'short in retrieval tasks, rendering it unsuitable for LLMs'], above=30, below=30),
    dict(name='p4-k3-hybrid', arxiv_id='2607.24653', anchor='Kimi K3 uses a layerwise hybrid of linear and global attention', highlight=['Each block', 'contains 3 KDA layers followed by 1 Gated MLA layer, giving a 3:1 mixing ratio'], above=10, below=40),
    dict(name='p4-attnres-idea', arxiv_id='2603.15031', anchor='we propose Attention Residuals (AttnRes), which replaces the fixed accumulation', highlight=['we propose Attention Residuals (AttnRes), which replaces the fixed accumulation', 'wl ∈Rd per layer'], above=10, below=60),
]
if __name__ == '__main__':
    only = os.environ.get('ONLY')
    for j in JOBS:
        if not only or j['name'] in only.split(','):
            try: shot(**j)
            except SystemExit as e: print('FAIL', j['name'], e)
