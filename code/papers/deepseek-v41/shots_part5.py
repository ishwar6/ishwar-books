"""Highlighted excerpts for Part 5: §3.2.1 and §3.2.2. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p5-eighth', page=18, anchor='Under identical workloads, V4.1 reduces', highlight=['footprint to 1/8', 'no longer stores', 'almost halves its size', 'footprint through architectural and precision optimizations'], above=6, end='precision optimizations.'),
    dict(name='p5-half', page=18, anchor='In the V4 deployment, SWA KV accounts for nearly half', highlight=['nearly half of the persistent KV cache capacity', 'at two specific points', 'the end of the prompt and the end of', 'conversations with short turns'], above=6, end='conversations with short turns.'),
    dict(name='p5-dead', page=18, anchor='Persistently storing SWA KV is both costly', highlight=['both costly and ineffective', 'long-tail reuse', 'minute-scale window', 'becomes dead', 'proved prohibitive'], above=6, end='prohibitive in production deployments.'),
    dict(name='p5-pool', page=18, anchor='1. SWA KV is no longer cached', highlight=['10% of the host DRAM', 'its short TTL (only minutes)', 'at least 72 hours'], above=6, end='at least 72 hours.'),
    dict(name='p5-formula', page=19, anchor='Since SWA dependencies accumulate', highlight=['accumulate across layers', 'replays only the most', 'truncates SWA to the replay segment'], above=6, below=62),
    dict(name='p5-encoder', page=19, anchor='When the encoder SWA KV is missing', highlight=['replay the last', 'regenerate only SWA', 'without recomputation or overwriting', 'not mathematically identical', 'barely compromises response quality'], above=6, end='compromises response quality.'),
    dict(name='p5-decoder', page=19, anchor='Under CED, decoder global KV is projected', highlight=['The only', 'obstacle to ending prefill at the encoder is decoder SWA KV', 'at every prefill, we', 'not', 'for prefix caching'], above=6, end='for prefix caching.'),
    dict(name='p5-trained', page=19, anchor='By design, the reconstructed decoder', highlight=['not mathematically equivalent', 'negligible impact', 'simulate the same replay during post-'], above=6, end='train-aware adaptation.'),
]

if __name__ == '__main__':
    run(JOBS)
