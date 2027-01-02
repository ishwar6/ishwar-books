"""Highlighted excerpts for Part 2: §2.1, §2.1.1 and Figure 3. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p2-figure3', page=6, anchor='Figure 3 |', figure=True, highlight=['a causal encoder and a decoder, each with 20 layers', 'The first two encoder layers'], below=2),
    dict(name='p2-overview', page=6, anchor='DeepSeek-V4.1-Flash is a multimodal', highlight=['20-layer causal encoder followed by a 20-layer decoder', 'both global attention and sliding window attention', '552B backbone parameters', '196B Engram parameters', 'activating 8B parameters per'], above=6, end='token during prefill and 16B during decode.'),
    dict(name='p2-counts', page=21, anchor='Each MoE layer consists', highlight=['1 shared expert and 384 routed experts', 'is 2304', '6 experts'], above=6, end='will be activated for each token.'),
    dict(name='p2-pair', page=7, anchor='address complementary costs', highlight=['allowing most prompt tokens to bypass', 'nearly halves prefill', 'shares global KV across layers'], above=6, end='entries scored per query.'),
    dict(name='p2-parts', page=7, anchor='We retain the shared and fine-grained', highlight=['shared and fine-grained routed experts', 'Single-', 'sparsely accessed conditional memory', 'for speculative', 'main KV cache to FP4'], above=6, end='corresponding optimization changes.'),
    dict(name='p2-pixels', page=7, anchor='The multimodal input pathway', highlight=['spatial grid of visual features', 'pixel-', 'corresponding', 'image-token positions'], above=6, end='by the language backbone.'),
    dict(name='p2-vit', page=7, anchor='We train a vision encoder named', highlight=['at varying resolutions', 'linear projection', 'by a factor of nine', '1344'], above=6, end='pixels.'),
    dict(name='p2-balance', page=7, anchor='Image and text tokens exhibit', highlight=['obscure modality-specific imbalance', 'separate expert-wise correction biases for text and image tokens', 'the original routing scores are retained'], above=6, end='efficient multimodal training.'),
]

if __name__ == '__main__':
    run(JOBS)
