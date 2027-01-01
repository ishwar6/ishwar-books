"""Highlighted excerpts of the DeepSeek-V3.2 paper for Part 5 (§2.2 parity, §2.3 costs, Figure 3). Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p5-benchmarks', page=4, anchor='In September 2025, we evaluate', highlight=['we do not observe substantial performance degradation'],
         above=14, end='long-context tasks.'),
    dict(name='p5-human', page=4, anchor='Given that direct human preference', highlight=['their Elo scores', 'are closely matched', 'on par with the previous iteration'],
         above=4, end='a sparse attention mechanism.'),
    dict(name='p5-long', page=4, anchor='Following the release of DeepSeek-V3.2-Exp', highlight=['scores four points higher', 'consistently outperforms', 'does not regress on long context tasks'],
         above=4, below=72),
    dict(name='p5-work', page=4, anchor='DSA reduces the core attention complexity', highlight=['reduces the core attention complexity', 'it requires much less computation', 'significant end-to-end speedup'],
         above=4, below=46),
    dict(name='p5-figure3', page=5, anchor='Figure 3 | Inference costs', highlight=['Figure 3'], figure=True, below=2),
    dict(name='p5-rent', page=4, anchor='These costs are estimated from', highlight=['benchmarking the actual service deployed on H800 GPUs', 'a rental price of 2 USD per GPU hour'],
         above=4, end='per GPU hour.'),
    dict(name='p5-masked', page=4, anchor='Note that for short-sequence prefilling', highlight=['masked MHA mode to simulate DSA', 'higher efficiency under short-context conditions'],
         above=4, end='short-context conditions.'),
]

if __name__ == '__main__':
    run(JOBS)
