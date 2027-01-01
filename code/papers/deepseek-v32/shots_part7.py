"""Highlighted excerpts for Part 7 (§3.1, Equations 8 and 9, Keep Routing, Keep Sampling Mask). Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p7-two-causes', page=6, anchor='Off-Policy Sequence Masking To improve', highlight=['split into multiple mini-batches for several', 'inherently introduces off-policy behavior', 'training-inference inconsistency'], above=2, below=62),
    dict(name='p7-mask-idea', page=7, anchor='further exacerbates the degree of off-policyness', highlight=['mask negative sequences that introduce significant policy divergence'], above=2, below=50),
    dict(name='p7-equation8', page=7, anchor='More specifically, we introduce a binary mask', highlight=['introduce a binary mask'], above=2, below=100, band=(10, 88)),
    dict(name='p7-equation9', page=7, anchor='is a hyper-parameter that controls the threshold', highlight=['sampling probability directly returned by the inference framework', 'both sources of off-policyness'], above=66, below=46),
    dict(name='p7-only-negative', page=7, anchor='Intuitively, the model benefits the most', highlight=['learning from its own mistakes', 'off-policy negative samples can be detrimental', 'certain training scenarios'], above=18, end='otherwise exhibit instability.'),
    dict(name='p7-routing', page=7, anchor='Keep Routing Mixture', highlight=['inconsistent expert', 'abrupt shifts in the active parameter subspace'], above=2, end='exacerbates off-policy issues.'),
    dict(name='p7-routing-fix', page=7, anchor='off-policy issues. To mitigate this', highlight=['preserve the expert routing paths used during sampling', 'enforce the same routing paths during training', 'DeepSeek-V3-0324'], above=2, end='DeepSeek-V3-0324.'),
    dict(name='p7-sampling', page=7, anchor='Keep Sampling Mask Top-p', highlight=['avoids sampling extremely low-probability tokens', 'mismatch between the action spaces of', 'violates the principles of importance'], above=2, end='destabilizes training.'),
    dict(name='p7-sampling-fix', page=7, anchor='sampling and destabilizes training. To address this', highlight=['preserve the truncation masks during', 'preserves language consistency during RL training'], above=2, end='during RL training.'),
    dict(name='p7-r3-figure', arxiv_id='2510.11370', page=4, anchor='Figure 3 Illustration of how the router amplifies', highlight=['this tiny difference is enough to flip which of the two is activated'], figure=True, below=0),
    dict(name='p7-r3-numbers', arxiv_id='2510.11370', page=5, anchor='Router-level Comparison', highlight=['approximately 10% of the routers', '94% of tokens select a different expert'], above=2, end='during the forward pass.'),
]

if __name__ == '__main__':
    run(JOBS)
