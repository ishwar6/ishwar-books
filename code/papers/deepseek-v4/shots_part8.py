"""Highlighted excerpts for Part 8: §3.1, §3.2, §3.3 and §3.4.4. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p8-hidden', page=14, anchor='The key insight of our EP scheme', highlight=['communication latency can be effectively hidden', 'the total time of', 'communication is less than that of the computation'], above=6, end='computation remains the dominant bottleneck'),
    dict(name='p8-figure5', page=14, anchor='Figure 5 | Illustration of our EP scheme', figure=True, highlight=['Illustration of our EP scheme', 'splitting and scheduling experts into waves'], fig_top=193, below=36),
    dict(name='p8-speed', page=15, anchor='We validated the fine-grained EP scheme', highlight=['speedup for general inference workloads', 'for latency-sensitive scenarios'], above=6, end='component of DeepGEMM.'),
    dict(name='p8-ratio', page=15, anchor='Full communication-computation overlap hinges', highlight=['computation-communication ratio', 'FLOPs/Byte', 'suffices to hide the communication'], above=6, end='bandwidth unconditionally.'),
    dict(name='p8-tilelang', page=16, anchor='to replace the vast majority of them', highlight=['replace the vast majority', 'development productivity with runtime efficiency'], above=4, end='kernel'),
    dict(name='p8-codegen', page=16, anchor='We mitigate this overhead with Host Codegen', highlight=['Host Codegen', 'to less than one microsecond'], above=6, end='microsecond per invocation.'),
    dict(name='p8-batch', page=17, anchor='Batch invariance ensures that', highlight=['remains bitwise', 'regardless of its position within a batch'], above=6, end='challenges are listed as follows'),
    dict(name='p8-determinism', page=18, anchor='Deterministic training is highly beneficial', highlight=['highly beneficial for debugging', 'non-deterministic accumulation order'], above=6, end='notably at the following parts'),
    dict(name='p8-checkpoint', page=20, anchor='To achieve fine-grained control without sacrificing', highlight=['tensor-level activation checkpointing', 'only need to implement the forward pass'], above=4, end='corresponding gradient computation.'),
]

if __name__ == '__main__':
    run(JOBS)
