"""Highlighted excerpts for Part 11: §5.1, §5.1.1 to §5.1.3, Figures 7 and 8. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p11-data', page=24, anchor='In this release, we refrain from introducing', highlight=['refrain from introducing novel post-training algorithms', 'rather than how it is optimized', 'account for essentially', 'all of the observed gains'], above=6, end='all of the observed gains.'),
    dict(name='p11-triplet', page=24, anchor='We formalize each task as a triplet', highlight=['(problem, environment, verification system)', 'difficulty', 'as reward signals'], above=6, end='We also monitor', below=24),
    dict(name='p11-coding', page=25, anchor='out collaboratively by multiple specialized agents', highlight=['whether it can be automatically verified', 'fail-to-pass', 'that could leak the task solution', 'quality-inspection agent', 'the task re-enters verification'], above=6, end='the task re-enters verification.'),
    dict(name='p11-figure7', page=26, anchor='Figure 7 |', figure=True, highlight=['improves on various code agent benchmarks as RL training scales', 'continues to improve performance'], below=2),
    dict(name='p11-figure8', page=27, anchor='Figure 8 |', figure=True, highlight=['improves with cumulative RL steps', 'heterogeneous scaffolds'], below=2),
    dict(name='p11-split', page=26, anchor='provides a scaffold-agnostic control layer', highlight=['orchestrates the rollout', 'separating long-lived rollouts', 'releasing CPU'], above=18, end='without modifying the underlying algorithms.'),
    dict(name='p11-merge', page=26, anchor='To extend effective RL compute beyond', highlight=['model merging', 'combining improvements acquired along different optimization'], above=6, end='across successive runs.'),
    dict(name='p11-place', page=27, anchor='Instead of using off-the-shelf orchestrators', highlight=['trading strong global consistency', 'without synchronized', 'recent measurements', 'enforcing a hard admission constraint'], above=6, end='on central coordination.'),
    dict(name='p11-dense', page=27, anchor='At the node level, we use hardware-supported', highlight=['bind each worker VM to an individual NUMA domain', 'roughly 1,000 to', 'more than 2,500'], above=6, end='degradation appears.'),
    dict(name='p11-cheat', page=28, anchor='During RL training, we frequently observe agents', highlight=['reward hacking', 'leaking answers', 'treat the crash as a failed trajectory'], above=6, end='RL framework.'),
]

if __name__ == '__main__':
    run(JOBS)
