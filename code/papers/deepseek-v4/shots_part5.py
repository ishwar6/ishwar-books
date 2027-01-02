"""Highlighted excerpts for Part 5: §2.3.2, §2.3.3 and §3.4.3. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p5-figure4', page=10, anchor='Figure 4 | Core architectures of HCA', figure=True, highlight=['performs heavier compression', 'sliding window KV entries to enhance local'], below=4),
    dict(name='p5-eq20', page=11, anchor='HCA first computes the', highlight=['original KV entries', 'according to the compression weights'], above=14, end='Through this compression operation'),
    dict(name='p5-read', page=11, anchor='HCA also employs the shared KV', highlight=['shared KV', 'as CSA does'], above=6, end='core attention output of the'),
    dict(name='p5-norm', page=11, anchor='For both CSA and HCA, we perform an addi', highlight=['avoids exploding attention'], above=6, end='may improve training stability.'),
    dict(name='p5-rope', page=12, anchor='For both CSA and HCA, we partially employ', highlight=['last 64 dimensions. Since', 'will carry absolute position embeddings', 'will also carry relative position embeddings'], above=6, end='between the query and the KV entry.'),
    dict(name='p5-window', page=12, anchor='In order to strictly preserve causality', highlight=['cannot access information from other tokens within its own compressed block', 'recent tokens usually possess greater relevance'], above=6, end='along with the compressed KV entries.'),
    dict(name='p5-sink', page=12, anchor='In the core attention of CSA and HCA, we employ the trick', highlight=['learnable sink logits', 'total attention scores to be not equal to 1'], above=6, end='near 0.'),
    dict(name='p5-parallel', page=19, anchor='Conventional Context Parallelism', highlight=['may straddle the boundary between two neighboring CP ranks', 'a two-stage communication approach'], above=6, end='entries together with its local'),
]

if __name__ == '__main__':
    run(JOBS)
