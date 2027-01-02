"""Highlighted excerpts for Part 10: §3.1.1 and the start of §3.2. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p10-overlap', page=15, anchor='The vision encoder is first', highlight=['all-gathered across data-parallel ranks', 'the gathered visual features', 'instead of stalling the pipeline'], above=6, below=172),
    dict(name='p10-phases', page=16, anchor='To handle the model and data heterogeneity', highlight=['three phases', 'prevents interference', 'free of vision computation'], above=6, end='text-only training.'),
    dict(name='p10-rule', page=16, anchor='Balanced image sharding. During pre-training', highlight=['load balancing, and each image is loaded', 'the criterion involves only per-', 'independent of sequence length and cluster size', 'only for small models with low per-token'], above=6, end='remain compute-bound.'),
    dict(name='p10-kernels', page=17, anchor='DeepSeek-V4.1-Flash is designed with inference', highlight=['first-class concern', 'remarkably concise', 'small number of fused kernels'], above=6, end='As a result, the vast majority of'),
    dict(name='p10-epd', page=18, anchor='Transformer layers', highlight=['only 15 kernels', '11 during decode', 'vision encoding, prefill, and decoding to scale independently'], above=6, end='overlap in execution.'),
]

if __name__ == '__main__':
    run(JOBS)
