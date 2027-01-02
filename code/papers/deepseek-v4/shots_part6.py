"""Highlighted excerpts for Part 6: §2.3.4, Figure 1 (right) and §3.5. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p6-format', page=12, anchor='Due to the employment of hybrid CSA and HCA', highlight=['BF16 precision is used for the rotary positional embedding', 'nearly half', 'FP4 precision', 'smaller attention top-k'], above=6, end='computational FLOPs.'),
    dict(name='p6-gqa', page=12, anchor='Taking BF16 GQA8', highlight=['BF16 GQA8', 'approximately 2%'], above=6, end='1M-context setting.'),
    dict(name='p6-figure6', page=21, anchor='Figure 6 | Illustration', figure=True, highlight=['a classical KV cache for CSA/HCA', 'state cache for SWA', 'fixed-size cache block'], below=16),
    dict(name='p6-disk', page=22, anchor='When serving DeepSeek-V4, we leverage', highlight=['on-disk KV cache storage', 'eliminate', 'we still need to recompute them'], above=6, end='entries in CSA and HCA are not stored.'),
    dict(name='p6-three', page=22, anchor='For the SWA KV entries, since they', highlight=['approximately 8 times larger', 'three distinct strategies', 'Full SWA Caching', 'Periodic Checkpointing', 'Zero SWA Caching'], above=6, end='entries for an', below=10),
]

if __name__ == '__main__':
    run(JOBS)
