"""Highlighted excerpts for Part 8: §2.4.2, §2.4.3 and §3.1.3. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p8-engram', page=12, anchor='module introduced in our previous work', highlight=['to decouple memorization from computation', 'multi-head hashing', 'omit the short causal', 'momentum-based update followed by'], above=18, end='as detailed in Section 2.5.'),
    dict(name='p8-tables', page=12, anchor='We allocate 196B Engram parameters evenly', highlight=['196B Engram parameters', '8 hash heads', 'approximately 16M entries', 'distinct primes', 'layers 1 and 14', 'prefetched from host'], above=6, end='discussed in Section 3.1.3.'),
    dict(name='p8-rows', page=17, anchor='Engram embedding tables are partitioned by row', highlight=['partitioned by row', 'depend solely on the input token', 'before each pipeline', 'returned to their'], above=6, end='after the backbone backward pass.'),
    dict(name='p8-draft', page=13, anchor='The drafter comprises three Transformer blocks', highlight=['five draft positions in', 'lightweight Markov head', 'confidence head predicts per-position conditional acceptance', 'dynamically select the verification length'], above=6, end='under the current system load.'),
    dict(name='p8-frozen', page=13, anchor='Unlike the MTP module in DeepSeek-V3', highlight=['train only DSpark while keeping the backbone frozen', 'without propagating gradients', 'rollout generation for RL and OPD'], above=6, end='rollout generation for RL and OPD.'),
]

if __name__ == '__main__':
    run(JOBS)
