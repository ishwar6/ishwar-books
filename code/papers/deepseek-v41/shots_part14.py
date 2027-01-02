"""Highlighted excerpts for Part 14: §1 (Figure 2 is in Part 1), §4.3, Table 1, Figure 6, §5.3.1, §5.3.2, Table 3, §5.3.4, Tables 4 and 5. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p14-table1', page=23, anchor='Table 1 |', highlight=['our internal framework', 'not exceeding 0.3 are considered'], above=6, below=392),
    dict(name='p14-base', page=23, anchor='perform perplexity tests on dedicated', highlight=['dedicated internal corpora', 'proprietary code repositories', 'lower values indicating better'], above=6, end='lower values indicating better', ),
    dict(name='p14-figure6', page=24, anchor='Figure 6 |', figure=True, highlight=['lowest BPB on all tasks'], below=2),
    dict(name='p14-setup', page=31, anchor='To mitigate reward hacking in coding', highlight=['restrict internet access', 'strip Git histories', 'we still observe instances of exploit-seeking'], above=6, end='standard evaluation infrastructure'),
    dict(name='p14-table3', page=32, anchor='Table 3 |', highlight=['the second-best results are'], above=6, below=312),
    dict(name='p14-gain', page=32, anchor='The performance gains are even more pronounced', highlight=['reaches 74.2% pass rate', 'substantially closing the gap'], above=6, end='clear advantages among open-source'),
    dict(name='p14-table4', page=34, anchor='Table 4 |', highlight=['across agent scaffolds'], above=6, below=150),
    dict(name='p14-robust', page=33, anchor='In practice, a model is rarely deployed', highlight=['may degrade substantially', 'only the surrounding harness'], above=6, end='is changed.'),
    dict(name='p14-table5', page=47, anchor='Table 5 |', highlight=['the unrounded Pass@1 scores'], above=6, below=105),
]

if __name__ == '__main__':
    run(JOBS)
