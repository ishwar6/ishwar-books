"""Highlighted excerpts for Part 10: §5.1.1 with Tables 2 to 5 and Figure 7. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p10-table2', page=28, anchor='Table 2 | Comparison', highlight=['Comparison of three reasoning modes', 'Non-think', 'Think High', 'Think Max'], above=4, end='Table 3 | Instruction', below=-14),
    dict(name='p10-table3', page=28, anchor='Table 3 | Instruction', highlight=['Absolute maximum with no shortcuts permitted'], above=4, end='is left unchecked.', below=8),
    dict(name='p10-effort', page=28, anchor='distinct length penalties and context windows', highlight=['distinct length penalties and context windows', 'varying'], above=18, end='as shown in Table 3.'),
    dict(name='p10-judge', page=29, anchor='however, we dispense with', highlight=['Generative Reward Model', 'the actor network natively functions as the GRM'], above=4, end='across complex tasks.'),
    dict(name='p10-table4', page=29, anchor='Table 4 | Tool-call schema', highlight=['Tool-call schema for DeepSeek-V4 series'], above=4, end='invoke tool calls.', below=8),
    dict(name='p10-xml', page=29, anchor='Consistent with our previous version', highlight=['mitigates escaping failures and reduces tool-call errors'], above=6, end='model-tool interactions.'),
    dict(name='p10-figure7', page=30, anchor='Figure 7 | Thinking management', figure=True, highlight=['Thinking management of DeepSeek-V4 series'], below=8),
    dict(name='p10-keep', page=30, anchor='Tool-Calling Scenarios', highlight=['all reasoning content is fully', 'the original strategy is'], above=6, end='limited benefit.'),
    dict(name='p10-table5', page=31, column='full', anchor='Table 5 | Quick Instruction', highlight=['Quick Instruction special tokens for auxiliary tasks'], above=4, end='should be fetched and read.', below=8),
    dict(name='p10-quick', page=31, anchor='Conventionally, these tasks are handled', highlight=['separate small model', 'completely avoids redundant prefilling'], above=16, end='summarized in Table 5.'),
]

if __name__ == '__main__':
    run(JOBS)
