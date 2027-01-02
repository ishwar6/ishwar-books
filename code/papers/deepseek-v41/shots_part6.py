"""Highlighted excerpts for Part 6: §2.4.4. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p6-why', page=13, anchor='Long-context agent workloads require large', highlight=['quantization-aware training', 'extend QAT to the main KV cache', 'reduces storage rather than accelerates', 'use a more accurate'], above=6, end='compatibility across hardware platforms.'),
    dict(name='p6-format', page=13, anchor='Among the approximately four-bit formats evaluated', highlight=['E2M1 with one E4M3 scale', 'per 16 channels', 'omitting its second-level global', 'ample dynamic range'], above=6, end='magnitude bound.'),
    dict(name='p6-bound', page=13, anchor='In DeepSeek-V4.1-Flash, the largest trained RMSNorm', highlight=['L2 norm of the 512-channel KV latent', 'RoPE preserves this norm', 'magnitude observed during training is around 10', 'no measurable decrease'], above=6, end='simplifies the cache layout.'),
    dict(name='p6-train', page=13, anchor='To enable FP4 main KV cache storage', highlight=['during post-', 'the cache after RoPE', 'only a marginal accuracy improvement', 'for the SWA KV cache', 'nearly halves the storage footprint'], above=6, end='offloaded to SSD.'),
]

if __name__ == '__main__':
    run(JOBS)
