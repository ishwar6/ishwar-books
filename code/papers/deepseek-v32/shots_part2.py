"""Highlighted excerpts of the DeepSeek-V3.2 paper for Part 2 (the lightning indexer, Equation 1). Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p2-only-change', page=2, anchor='DeepSeek-V3.2 uses exactly the same architecture',
         highlight=['the only architectural modification', 'through continued'], above=4, end='training.'),
    dict(name='p2-two-parts', page=2, anchor='The prototype of DSA primarily consists', highlight=['two components: a lightning', 'indexer and a fine-grained token selection mechanism'],
         above=4, end='selection mechanism.'),
    dict(name='p2-equation1', page=2, anchor='The lightning indexer computes the index score', highlight=['determining which tokens to be selected by the query token'],
         above=4, end='(1)', below=12),
    dict(name='p2-relu-fp8', page=2, anchor='We choose ReLU as the', highlight=['We choose ReLU', 'small', 'number of heads and can be implemented in FP8'],
         above=32, end='efficiency is remarkable.'),
    dict(name='p2-still-square', page=4, anchor='DSA reduces the core attention complexity', highlight=['Although the lightning indexer still has a complexity', 'it requires much less computation'],
         above=4, below=44),
]

if __name__ == '__main__':
    run(JOBS)
