"""Highlighted excerpts for Part 1: title, abstract, Figure 1 and §1. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p1-title', page=0, anchor='Towards Highly Efficient Million-Token Context Intelligence', highlight=['Towards Highly Efficient Million-Token Context Intelligence'],
         column='full', above=24, below=40),
    dict(name='p1-two-models', page=0, anchor='We present a preview version', highlight=['1.6T parameters (49B activated)', '284B parameters (13B activated)', 'one million tokens'], above=4, end='architecture and op'),
    dict(name='p1-three-upgrades', page=0, anchor='DeepSeek-V4 series incorporate several key upgrades', highlight=['hybrid attention architecture', 'enhance conventional residual connections', 'Muon optimizer'],
         above=4, end='greater training stability.'),
    dict(name='p1-efficient', page=0, anchor='In the one-million-token context setting', highlight=['only 27% of single-token inference FLOPs', '10% of KV cache', 'routinely support one-million-token contexts'],
         above=4, end='more feasible.'),
    dict(name='p1-figure1', page=0, anchor='Figure 1 | Left: benchmark performance', figure=True, highlight=['benchmark performance of DeepSeek-V4-Pro-Max', 'inference FLOPs and KV cache size'],
         column='full', fig_top=254, below=2),
    dict(name='p1-infra', page=3, anchor='To enable efficient training and inference', highlight=['several infrastructure optimizations', 'bitwise reproducibility', 'on-disk storage strategies', 'FP4 quantization-aware training'],
         above=4, end='memory and computation.'),
    dict(name='p1-post', page=4, anchor='The post-training pipeline of DeepSeek-V4', highlight=['two-stage paradigm', 'a separate expert model is trained', 'single unified', 'the unified model acts as the student'],
         above=4, end='KL loss with teacher models.'),
    dict(name='p1-knowledge', page=4, anchor='Knowledge: In assessments', highlight=['significantly outperforms leading open', 'still trailing it in these knowledge'], above=4, end='knowledge-based evaluations.'),
    dict(name='p1-reasoning', page=4, anchor='Reasoning: Through the expansion', highlight=['falls marginally short of GPT-5.4', 'approximately 3 to 6 months'], above=4, end='3 to 6 months.'),
    dict(name='p1-agent', page=5, anchor='Agent: On public benchmarks', highlight=['on par with leading open-source', 'slightly worse than frontier closed models', 'achieves comparable results on reasoning tasks'],
         above=4, end='high-difficulty tasks.'),
]

if __name__ == '__main__':
    run(JOBS)
