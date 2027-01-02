"""Highlighted excerpts for Part 14: §5.4, §6 and Appendix B, with Tables 8 to 14 and Figures 11 to 15. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p14-writing', page=40, anchor='One of the primary use cases', highlight=['overall win rate of 62.7% versus 34.1%'], above=6, end='in Chinese writing scenarios.'),
    dict(name='p14-table12', page=56, anchor='Table 12 | Comparative', column='full', figure=True, highlight=['DeepSeek-V4-Pro and Gemini-3.1-Pro in Chinese Functional'], below=640),
    dict(name='p14-table13', page=57, anchor='Table 13 | Comparative', column='full', highlight=['DeepSeek-V4-Pro and Gemini-3.1-Pro in Chinese Creative'], above=4, end='Table 14 |', below=-14),
    dict(name='p14-table14', page=57, anchor='Table 14 | DeepSeek', column='full', highlight=['Complex Instruction Following and Multi-'], above=4, below=150),
    dict(name='p14-search', page=41, anchor='We conducted a pairwise evaluation comparing', highlight=['outperforms DeepSeek-V3.2 by a substantial margin', 'remains relatively competitive'], above=16, end='over search results.'),
    dict(name='p14-table11', page=54, anchor='Table 11 | Comparative', column='full', highlight=['Comparative Evaluation of DeepSeek-V4-Pro and DeepSeek-V3.2'], above=4, below=330),
    dict(name='p14-table9', page=54, anchor='Table 9 | Agentic', column='full', highlight=['Agentic Search vs. Retrieval Augmented Search'], above=4, end='Table 10 |', below=-14),
    dict(name='p14-table10', page=54, anchor='Table 10 | Cost', column='full', highlight=['Most of the tool calls are parallel'], above=4, end='Table 11 |', below=-14),
    dict(name='p14-office', page=41, anchor='comprehensive suite of 30 advanced', highlight=['30 advanced Chinese professional tasks', 'human evaluations'], above=30, end='Opus-4.6-Max. Annotators'),
    dict(name='p14-figure11', page=42, anchor='Figure 11 | Win-rate', column='full', figure=True, highlight=['Win-rate comparison', 'Detailed dimension scores'], below=8),
    dict(name='p14-figure13', page=42, anchor='Figure 13 | Example', column='full', figure=True, highlight=['drafting a joint marketing proposal'], fig_top=330, below=16),
    dict(name='p14-figure14', page=55, anchor='Figure 14 | Example', column='full', figure=True, highlight=['comparing two regular investment strategies'], below=16),
    dict(name='p14-figure15', page=55, anchor='Figure 15 | Example', column='full', figure=True, highlight=['researching 2020-2025 Nobel Science Prizes'], below=16),
    dict(name='p14-table8', page=43, anchor='We collect', column='full', highlight=['30 tasks are retained as the evaluation set', 'Comparison on R&D Coding Benchmark'], above=6, end='In a survey asking', below=-14),
    dict(name='p14-limits', page=43, anchor='In pursuit of extreme long-context efficiency', highlight=['made the architecture relatively complex', 'remain insufficiently understood'], above=6, end='stable large-scale training.'),
    dict(name='p14-next', page=44, anchor='In addition, beyond the MoE', highlight=['more sparse embedding modules', 'low-latency architectures', 'multimodal capabilities'], above=6, end='range of scenarios and tasks.'),
]

if __name__ == '__main__':
    run(JOBS)
