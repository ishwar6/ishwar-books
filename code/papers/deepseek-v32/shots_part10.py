"""Highlighted excerpts of the DeepSeek-V3.2 paper for Part 10 (Figure 1, §4.1, Table 2, Appendix C with Table 9). Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p10-figure1', page=0, anchor='Figure 1 | Benchmark of DeepSeek', highlight=['we report the February competition'], figure=True, column='full', below=2, fig_top=262),
    dict(name='p10-setup', page=12, anchor='Tool-use benchmarks are evaluated using', highlight=['we evaluate all models with our internal environment', 'temperature to 1.0', 'context window to 128K tokens'],
         above=4, end='128K tokens.'),
    dict(name='p10-template', page=12, anchor='For math-related tasks such as', highlight=['the following template', 'using the official template, resulting in a score of 23.9'],
         above=4, end='score of 23.9.'),
    dict(name='p10-table2', page=12, anchor='Table 2 | Comparison between', highlight=['computed by the average of each category', 'context management technique is noted with'],
         above=4, end='16.0'),
    dict(name='p10-reasoning', page=12, anchor='DeepSeek-V3.2 achieves similar performance with GPT-5-high', highlight=['similar performance with GPT-5-high on reasoning tasks', 'slightly worse than Gemini-3.0-Pro', 'substantially fewer output tokens'],
         above=4, end='10% of the pre-training cost.'),
    dict(name='p10-code', page=13, anchor='In code agent evaluations', highlight=['score of 46.4 was achieved', 'yielding a score of 39.3', 'using our internal framework', 'ranging from 72 to 74'],
         above=4, end='ranging from 72 to 74.'),
    dict(name='p10-search', page=13, anchor='For the search agent evaluation', highlight=['20% of the test cases exceed this limit', 'the score is 51.4 without context management'],
         above=4, end='51.4 without context management.'),
    dict(name='p10-tools', page=13, anchor='On tool-use benchmarks', highlight=['it remains below frontier models', 'the model itself as the user agent', '63.8', '81.1', '96.2', 'redundant self-verification'],
         above=4, end='generating excessively long trajectories.'),
    dict(name='p10-general', page=13, anchor='Even if DeepSeek-V3.2 suffers from the issue', highlight=['not encountered during RL training'],
         above=32, end='out-of-domain agentic scenarios.'),
    dict(name='p10-table9', page=21, anchor='C. Non-thinking DeepSeek-V3.2 Agentic Evaluation', highlight=['Non-thinking score of Terminal Bench 2.0 with Terminus framework is 39.3', 'slightly worse than the thinking mode, but still competitive'],
         above=4, end='competitive.'),
]

if __name__ == '__main__':
    run(JOBS)
