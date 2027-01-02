"""Highlighted excerpts for Part 13: §5.2 to §5.2.4. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p13-tail', page=29, anchor='The long-tail problem during the rollout', highlight=['long-tail problem', 'asynchronous generation of samples', 'sufficiently high'], above=6, end='has improved substantially.'),
    dict(name='p13-share', page=29, anchor='We colocate rollout and training', highlight=['on the same physical devices', 'an upper bound on the number of in-flight samples'], above=6, end='throughout the rollout phase.'),
    dict(name='p13-dispatch', page=29, anchor='We evaluated three dispatch granularities', highlight=['sample-level dispatch', 'regardless', 'batch-level granularity was too coarse', 'stalled easily on long-tail samples'], above=6, end='making it difficult to smoothly maintain'),
    dict(name='p13-bias', page=30, anchor='Asynchronous generation, while effectively', highlight=['length-distribution bias', 'shorter sequences tend to complete first', 'off-policy samples'], above=6, end='different handling strategies.'),
    dict(name='p13-fix', page=30, anchor='To address the length bias', highlight=['limit', 'concurrency on a per-dataset basis', 'discarding early-returned short samples', 'the maximum off-policy ratio', 'eliminates the'], above=6, end='samples on gradient updates.'),
    dict(name='p13-stop', page=30, anchor='To stop rollouts promptly', highlight=['token-level interruption', 'are persisted at token granularity', 'exactly where they left off'], above=6, end='as soon as it completes.'),
    dict(name='p13-replay', page=30, anchor='we use concatenated routing-replay', highlight=['concatenated routing-replay', 'rather than discarding and'], above=6, end='with new checkpoints.'),
    dict(name='p13-opd', page=30, anchor='As the last stage of post-training', highlight=['over 40 teacher models'], above=6, below=40),
    dict(name='p13-opd2', page=31, anchor='rollout efficiency. Due to differences', highlight=['may differ architecturally', 'effectively unbounded number', 'at negligible cost'], above=6, end='among them at negligible cost'),
]

if __name__ == '__main__':
    run(JOBS)
