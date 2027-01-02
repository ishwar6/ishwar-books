"""Highlighted excerpts for Part 1: title, abstract, Figures 1 and 2, §1. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p1-title', page=0, anchor='DeepSeek-V4.1-Flash:', highlight=['Pushing the Limits of KV Cache Compression'], above=10, end='Pushing the Limits of KV Cache Compression', column='full'),
    dict(name='p1-problem', page=0, anchor='The widespread adoption of long-horizon agents', highlight=['increasingly input', 'prefill remains computationally expensive', 'large KV caches continue to strain HBM and'], above=6, end='lowering deployment costs.'),
    dict(name='p1-model', page=0, anchor='this challenge, we introduce', highlight=['552B backbone parameters', 'up to one million tokens', '16B parameters', 'only 8B parameters during prefill'], above=4, end='for agentic workloads.'),
    dict(name='p1-bytes', page=0, anchor='for agentic workloads. To push the limits', highlight=['cross-layer KV cache reuse', 'KV caching', '890 bytes', 'roughly 1/4', 'SWA Bounded Replay', 'roughly 1/8'], above=2, end='than the baseline.'),
    dict(name='p1-figure1', page=0, anchor='Figure 1 |', figure=True, highlight=['4-fold and 437-fold reductions'], below=2),
    dict(name='p1-figure2', page=4, anchor='Figure 2 |', figure=True, highlight=['nearly constant Decode FLOPs', 'by 1, 0.5'], below=2),
    dict(name='p1-quarter', page=4, anchor='the architectural improvements combined', highlight=['256-fold, from 4K to 1M', 'by only 1/4'], above=4, end='observed for DeepSeek-V4-Flash.'),
    dict(name='p1-levers', page=3, anchor='This level of KV cache compression is achieved', highlight=['model archi', 'cache precision, and deployment strategy', 'simplifying the global branch'], above=6, end='the local attention design.'),
]

if __name__ == '__main__':
    run(JOBS)
