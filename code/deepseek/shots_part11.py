"""Highlighted paper crops for Part 11 (the late-2026 releases). Run: python shots_part11.py  (or ONLY=name1,name2)."""
import os
from paper_shots import shot

DSEC, LINEAR = '2609.22978', '2612.38694'

JOBS = [
    dict(name='p11-dsec-scale', arxiv_id=DSEC, page=0, anchor='This report presents DeepSeek Elastic Compute',
         highlight=['FnCall, container, microVM, and full-VM sandbox backends', 'around 160 nodes',
                    'about 3 million sand', 'over 380,000 concurrent sandboxes',
                    '5,000 sandbox creations per second'],
         above=4, below=250, snap=False),
    dict(name='p11-dsec-density', arxiv_id=DSEC, page=1, anchor='(2) Sandboxes must run at high density',
         highlight=['waits', 'for the LLM to generate the next action', 'up to 800 microVMs',
                    '3,200 containers'],
         above=4, below=62, snap=False),
    dict(name='p11-linear-fold', arxiv_id=LINEAR, page=2, anchor='query-dependent head weight',
         highlight=['with H = 64 and d = 128 in DSA and CSA'], band=(12, 52),
         above=22, below=92, snap=False),
    dict(name='p11-linear-recall', arxiv_id=LINEAR, page=1, anchor='As shown in Fig 1(b)',
         highlight=['removing the head-wise ReLUs makes the score linear in the key',
                    'to a single dot product', 'training-free'],
         hl_nth={'removing the head-wise ReLUs makes the score linear in the key': 1},
         above=4, below=104, snap=False),
]

if __name__ == '__main__':
    only = os.environ.get('ONLY')
    for job in JOBS:
        if not only or job['name'] in only.split(','):
            shot(**job)
