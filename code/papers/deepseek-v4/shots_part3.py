"""Highlighted excerpts for Part 3: §2.2 and §3.4.2. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p3-idea', page=6, anchor='As shown in Figure 2, DeepSeek-V4 series incorporate Manifold', highlight=['constrain the residual mapping onto a specific manifold', 'stability of signal propagation across layers'],
         above=4, end='how we design mHC for stable training.'),
    dict(name='p3-hc', page=6, anchor='The standard HC expands the width', highlight=['expands the width of the residual stream', 'three linear mappings'], above=6, end='Note that the actual layer input'),
    dict(name='p3-unstable', page=7, anchor='width does not influence the design', highlight=['frequently exhibit numerical instability when stacking multiple layers'], above=4, end='hinders the scaling', below=18),
    dict(name='p3-manifold', page=7, anchor='The core innovation of', highlight=['doubly stochastic matrices', 'is bounded by 1', 'closed under multiplication', 'non-negative and bounded'],
         above=6, end='signal cancellation.'),
    dict(name='p3-dynamic', page=7, anchor='The parameters of three linear mappings', highlight=['a dynamic (input-dependent) component and a static'], above=6, end='initialized to small values.'),
    dict(name='p3-sinkhorn', page=7, anchor='After obtaining the unconstrained raw parameters', highlight=['Sinkhorn-Knopp algorithm', 'column and row', '= 20 as a practical value'], above=6, end='as a practical value.'),
    dict(name='p3-cost', page=19, anchor='The introduction of', highlight=['increases both activation memory consumption and communication', 'only 6.7%'], above=4, end='of the overlapped 1F1B pipeline stage'),
]

if __name__ == '__main__':
    run(JOBS)
