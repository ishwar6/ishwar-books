"""Highlighted paper excerpts that are new in source 6. Uses the shared cutter in code/papers/bert/paper_shots.py.
Run: ~/.venvs/attn/bin/python h6_shots.py   (Strathern 1997 was downloaded from gwern.net to ~/.cache/papers/strathern1997.pdf)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'papers', 'bert'))
import paper_shots
paper_shots.OUT = os.path.join(HERE, '..', '..', 'public', 'img', 'writings', 'history')
paper_shots.run([
    dict(name='h6-strathern', arxiv_id='strathern1997', page=3, anchor='When a measure becomes a target, it ceases to be a good measure.',
         highlight=['When a measure becomes a target, it ceases to be a good measure.', "Goodhart's law"], above=14, end='having to be invented.'),
    dict(name='h6-m4', arxiv_id='2612.11484', page=29, anchor='of this trajectory. Across all 28 expert tracks',
         highlight=['consumed only 21% of the pre-training compute budget', 'without clear signs of saturation'], above=4, end='without clear signs of saturation.'),
    dict(name='h6-k3', arxiv_id='2607.24653', page=11, anchor='Our post-training pipeline follows a three-stage paradigm',
         highlight=['three-stage paradigm', 'Multi-Teacher On-Policy Distillation (MOPD)'], above=4, end='Multi-Teacher On-Policy Distillation (MOPD).'),
])
