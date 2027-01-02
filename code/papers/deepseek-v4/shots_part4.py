"""Highlighted excerpts for Part 4: §2.3 and §2.3.1. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p4-figure3', page=8, anchor='Figure 3 | Core architectures of CSA', figure=True, highlight=['compresses the number of KV entries', 'sliding window KV entries is combined'], below=36),
    dict(name='p4-two-steps', page=8, anchor='As the context length reaches extreme scales', highlight=['dominant', 'compresses the Key-Value (KV) cache of every', 'attends to only'], above=4, end='into a single entry.'),
    dict(name='p4-eq9', page=9, anchor='trainable parameters. Next, each', highlight=['trainable parameters'], above=62, below=36),
    dict(name='p4-eq12', page=9, anchor='the Hadamard product', highlight=['performs normalization across the total of', 'overlapped. Therefore, CSA in fact compresses'], above=92, end='overlapped. Therefore, CSA in fact compresses'),
    dict(name='p4-scorer', page=9, anchor='After obtaining the compressed KV entries', highlight=['select top-k compressed KV entries', 'in a low-rank manner'], above=6, end='latent vector for queries'),
    dict(name='p4-topk', page=9, anchor='the weight of the', highlight=['the weight of the', 'top-k selector to selectively retain a subset'], above=62, below=62),
    dict(name='p4-mqa', page=10, anchor='After selecting the sparse KV entries', highlight=['serves as both attention key and value'], above=6, end='number of query heads'),
    dict(name='p4-grouped', page=10, anchor='In the configuration of DeepSeek-V4', highlight=['quite large', 'grouped output projection strategy'], above=6, end='the final attention output'),
]

if __name__ == '__main__':
    run(JOBS)
