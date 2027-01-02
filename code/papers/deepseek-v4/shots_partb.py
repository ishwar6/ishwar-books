"""Highlighted excerpts for the background page. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='pb-barrier', page=3, anchor='However, this scaling paradigm is fundamentally constrained',
         highlight=['fundamentally constrained by the quadratic', 'prohibitive bottleneck for ultra-long contexts'], above=4, end='critical for future progress.'),
    dict(name='pb-preview', page=3, anchor='In order to break the efficiency barrier', highlight=['break the efficiency barrier in ultra-long contexts', 'preview versions'],
         above=4, end='context length of one million tokens'),
    dict(name='pb-changes', page=3, anchor='Compared with the DeepSeek-V3 architecture',
         highlight=['retain the DeepSeekMoE framework', 'hybrid attention mechanism', 'Hyper-Connections (mHC)', 'Muon'], above=4, end='improved training stability.'),
    dict(name='pb-estimated', page=4, anchor='right part of Figure 1 demonstrates the estimated', highlight=['estimated single-token inference FLOPs', 'only 27%', 'equivalent FP8 FLOPs', '10% of the KV cache'],
         above=18, end='relative to DeepSeek-V3.2.'),
    dict(name='pb-v41', arxiv_id='2609.19969', page=0, anchor='890 bytes', highlight=['global KV cache footprint', '890 bytes'], above=60, below=30),
]

if __name__ == '__main__':
    run(JOBS)
