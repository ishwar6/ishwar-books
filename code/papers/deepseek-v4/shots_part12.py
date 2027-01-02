"""Highlighted excerpts for Part 12: §5.2.1, §5.2.3, §5.2.4 and §5.2.5. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p12-fp4', page=32, anchor='To achieve inference acceleration and reducing', highlight=['to adapt to the precision degradation', 'MoE expert weights, which are a major source', 'a 99.7% recall rate'], above=6, end='recall rate of KV entries.'),
    dict(name='p12-lossless', page=32, anchor='For MoE expert weights, following', highlight=['our FP4-to-FP8 dequantization is lossless', 'does not exceed'], above=6, end='satisfy this condition.'),
    dict(name='p12-native', page=33, anchor='During the inference and rollout phases', highlight=['native FP4 quantized weights', 'fully consistent with online deployment'], above=6, end='of CSA similarly.'),
    dict(name='p12-log', page=33, anchor='Specifically, we implement a token-granular', highlight=['token-granular Write-Ahead Log', 'we immediately append it'], above=6, end='reconstruct the KV cache.'),
    dict(name='p12-bias', page=33, anchor='Importantly, it is mathematically incorrect', highlight=['mathematically incorrect to regenerate unfinished requests from scratch', 'shorter responses are more likely to survive'], above=6, end='producing shorter sequences'),
    dict(name='p12-million', page=34, anchor='For the inference and training phase, we decompose', highlight=['lightweight metadata and heavy per-token fields'], above=16, end='throughput and I/O overlap.'),
    dict(name='p12-four', page=34, anchor='Four Execution Substrates', highlight=['four execution substrates', 'requires only a parameter change'], above=6, end='only a parameter change.'),
    dict(name='p12-replay', page=35, anchor='Trajectory Logging and Preemption-Safe', highlight=['globally ordered', 'replays cached'], above=6, end='reproduced from its trajectory.'),
]

if __name__ == '__main__':
    run(JOBS)
