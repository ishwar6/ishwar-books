"""Highlighted excerpts for Part 2: Figure 2, §2, §2.1 and §4.2.1. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p2-figure2', page=5, anchor='Figure 2 | Overall architecture', figure=True, highlight=['Overall architecture of DeepSeek-V4 series'], below=2),
    dict(name='p2-moe-score', page=6, anchor='As previous DeepSeek-series models', highlight=['we change the activation function that computes the affinity scores', 'Sqrt(Softplus'],
         above=4, end='individual sequences.'),
    dict(name='p2-moe-nodes', page=6, anchor='we remove', highlight=['remove', 'the constraint on the number of routing target nodes', 'Hash routing', 'predefined hash function with regard to the input token ID'],
         above=4, end='the input token ID.'),
    dict(name='p2-mtp', page=6, anchor='As DeepSeek-V3, DeepSeek-V4 series also set MTP', highlight=['without modification'], above=4, end='without modification.'),
    dict(name='p2-flash', page=23, anchor='We set the number of Transformer layers to 43', highlight=['Transformer layers to 43', 'pure sliding window attention', '284B total'], above=4, end='of which 13B are activated for each token.'),
    dict(name='p2-pro', page=24, anchor='We set the number of Transformer layers to 61', highlight=['Transformer layers to 61', 'For the first two layers, we use HCA', '1.6T total parameters'], above=4, end='of which 49B are activated for each token.'),
]

if __name__ == '__main__':
    run(JOBS)
