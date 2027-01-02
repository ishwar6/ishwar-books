"""Highlighted excerpts for Part 7: §2.4.1, Equations 2 to 6. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p7-eq2', page=11, anchor='In DeepSeek-V4, we introduced mHC', highlight=['between adjacent Transformer blocks', 'token-wise coefficients predicted from', 'normalization and projection'], above=6, end='normalization and projection.'),
    dict(name='p7-ideal', page=11, anchor='Ideally, the residual transformation', highlight=['a single map', 'lower bound of'], above=6, end='due to data dependencies:'),
    dict(name='p7-three', page=11, anchor='with three kernels that execute sequentially', highlight=['three kernels', 'twice the lower'], above=6, below=142),
    dict(name='p7-two', page=11, anchor='In H, the normalization weights are folded', highlight=['are folded into the projection weights offline', 'after the projection', 'share one traversal'], above=6, end='to accumulate the projection outputs'),
    dict(name='p7-wait', page=12, anchor='and the sum of squares needed', highlight=['cannot be fused into this', 'not available until the reduction', 'a second read', 'one additional'], above=6, end='with the lower bound.'),
    dict(name='p7-eq6', page=12, anchor='We therefore introduce Single-Pass mHC', highlight=['shifts the input-mixing coefficients by one', 'produced by the previous one', 'without waiting for the full reduction', 'negligible performance degradation'], above=6, end='negligible performance degradation.'),
    dict(name='p7-mega', page=12, anchor='For pre-training, we keep the existing', highlight=['keep the existing multi-kernel implementation', 'into a single kernel, Mega-mHC', 'read once and written once', 'halving the activation memory traffic'], above=6, end='of our original implementation.'),
]

if __name__ == '__main__':
    run(JOBS)
