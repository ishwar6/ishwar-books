"""Highlighted excerpts for Part 11: §5.1.2 and §5.2.2. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p11-idea', page=31, anchor='After training multiple domain-specific experts', highlight=['merging expert capabilities into the final model', 'on its own generated trajectories'], above=18, end='In this formulation', below=-12),
    dict(name='p11-context', page=32, anchor='ing logic ensures that', highlight=['selectively learns from the specialized expert relevant', 'more than ten teacher models'], above=18, end='distill a single student model.'),
    dict(name='p11-full', page=32, anchor='In handling the above OPD objective', highlight=['high variance in gradient estimation', 'full-vocabulary logit distillation'], above=6, end='feasible at scale.'),
    dict(name='p11-states', page=33, anchor='I/O and DRAM pressure', highlight=['caching only the last-layer teacher hidden states', 'reconstruct the full logits on the fly'], above=4, end='explicit logits materialization.'),
    dict(name='p11-order', page=33, anchor='head, we order training samples', highlight=['order training samples by teacher index', 'one teacher head resides in device memory'], above=16, end='without blocking', below=12),
]

if __name__ == '__main__':
    run(JOBS)
