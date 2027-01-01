"""Highlighted excerpts of the DeepSeek-V3.2 paper for Part 1: title, abstract, Figure 1 and §1. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p1-title', page=0, anchor='DeepSeek-V3.2: Pushing the Frontier of Open', highlight=['Pushing the Frontier of Open', 'Large Language Models'],
         column='full', above=8, below=44),
    dict(name='p1-abstract-dsa', page=0, anchor='We introduce DeepSeek-V3.2, a model that',
         highlight=['high computational efficiency', 'DeepSeek Sparse Attention (DSA)', 'substantially reduces computational complexity'],
         above=4, end='long-context scenarios.'),
    dict(name='p1-abstract-rl', page=0, anchor='Scalable Reinforcement Learning Framework',
         highlight=['scaling post-training compute', 'comparably to GPT-5', 'DeepSeek-V3.2-Speciale'], above=4, end='Informatics (IOI).'),
    dict(name='p1-abstract-agents', page=0, anchor='Large-Scale Agentic Task Synthesis Pipeline',
         highlight=['integrate reasoning into tool-use scenarios', 'systematically generates training data at scale'], above=4, end='interactive environments.'),
    dict(name='p1-figure1', page=0, anchor='Figure 1 | Benchmark of DeepSeek-V3.2', figure=True, highlight=['Benchmark of DeepSeek-V3.2 and its counterparts'],
         column='full', fig_top=262, below=2),
    dict(name='p1-gap', page=1, anchor='However, a distinct divergence has emerged', highlight=['rather than converging', 'appears to be widening'],
         above=4, end='capabilities in complex tasks.'),
    dict(name='p1-three-problems', page=1, anchor='Through our analysis, we identify three critical deficiencies',
         highlight=['severely constrains efficiency for long sequences', 'insufficient', 'computational investment during the post-training phase',
                    'generalization and instruction-following capabilities'], above=4, end='effectiveness in real deployment.'),
    dict(name='p1-three-answers', page=1, anchor='To address these critical limitations, we first introduce DSA',
         highlight=['we first introduce DSA', 'stable and scalable RL protocol', 'exceeding 10% of the pre-training cost',
                    'over 1,800 distinct environments', '85,000 complex prompts'], above=4, end='in the agent context.'),
    dict(name='p1-speciale', page=1, anchor='Notably, with the aim of pushing the boundaries',
         highlight=['relaxed the length constraints'], above=4, end='IMO 2025, and CMO 2025.'),
]

if __name__ == '__main__':
    run(JOBS)
