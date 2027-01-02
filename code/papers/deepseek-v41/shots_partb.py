"""Highlighted excerpts for the Background page: §1 and two earlier papers. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='pb-agents', page=3, anchor='Applications of long-horizon agents', highlight=['long-horizon agents', 'persistent storage, reuse', 'large KV caches', 'persistent storage and data movement'], above=6, end='increasingly prominent bottlenecks.'),
    dict(name='pb-places', page=3, anchor='Specifically, DeepSeek-V4', highlight=['global KV therefore dominates the runtime KV footprint', 'constrained by HBM capacity', 'persisted for prefix reuse', 'constrained by SSD and host memory capacity'], above=6, end='across broader application scenarios.'),
    dict(name='pb-yoco', arxiv_id='2405.05254', page=0, anchor='We introduce a decoder-decoder architecture', highlight=['only caches key-value pairs once', 'early exit without changing the final output'], above=6, end='speeding up the prefill stage.'),
    dict(name='pb-cla', arxiv_id='2405.12981', page=0, anchor='In this paper, we show that it is possible', highlight=['sharing key and value heads between adjacent layers', 'reduce the size of the KV cache by another', 'nearly the same accuracy'], above=6, end='nearly the same accuracy as unmodified MQA.'),
]

if __name__ == '__main__':
    run(JOBS)
