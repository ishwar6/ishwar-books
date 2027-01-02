"""Highlighted excerpts for Part 7: §2.4, Algorithm 1 and §3.4.1. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p7-why', page=13, anchor='We employ the Muon', highlight=['faster convergence and improved training stability'], above=6, end='summarized in Algorithm 1.'),
    dict(name='p7-algorithm', page=13, anchor='Algorithm 1 Muon Optimizer', highlight=['Muon Optimizer for DeepSeek-V4'], above=6, end='9: end for'),
    dict(name='p7-who', page=13, anchor='We maintain the AdamW', highlight=['All other modules are updated with', 'hybrid Newton-Schulz iterations for orthogonalization'], above=6, end='iterations for orthogonalization.'),
    dict(name='p7-schulz', page=13, anchor='For a given matrix', highlight=['approximately orthogonalize', 'drive rapid convergence', 'precisely at 1'], above=6, end='precisely at 1.'),
    dict(name='p7-clip', page=13, anchor='The attention architecture of DeepSeek-V4 series', highlight=['directly apply RMSNorm', 'do not employ the QK-Clip'], above=6, end='in our Muon optimizer.'),
    dict(name='p7-zero', page=18, anchor='The Muon optimizer requires the full gradient matrix', highlight=['requires the full gradient matrix', 'knapsack algorithm', 'less than 10% memory overhead'], above=6, end='manages no more than five parameter'),
    dict(name='p7-zero2', page=19, anchor='matrices. When the overall size of data parallelism', highlight=['compute the Muon update redundantly'], above=4, end='reduced total bucket memory.'),
    dict(name='p7-bf16', page=19, anchor='Additionally, on each rank', highlight=['remain stable when', 'stochastic', 'halving the communication volume'], above=6, end='maintains numerical robustness.'),
]

if __name__ == '__main__':
    run(JOBS)
