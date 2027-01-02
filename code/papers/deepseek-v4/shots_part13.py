"""Highlighted excerpts for Part 13: §5.3 with Tables 6 and 7 and Figures 8, 9 and 10. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p13-table6', page=37, anchor='Table 6 | Comparison', column='full', highlight=['closed/open source models'], above=4, end='In the evaluation of general world knowledge', below=-18),
    dict(name='p13-knowledge', page=37, anchor='In the evaluation of general world knowledge', highlight=['significantly outperforms all existing open-source baselines', 'currently trails the leading proprietary model', 'marginally outperforms Kimi and GLM'], above=6, end='knowledge capabilities of open-source models.'),
    dict(name='p13-elo', page=35, anchor='For Codeforces, we collect', highlight=['14 Codeforces Division 1 contests comprising 114', '32 candidate solutions', '10 of these solutions without replacement', 'median score of human participants'], above=18, end='across all 14 contests.'),
    dict(name='p13-table7', page=38, anchor='Table 7 | Comparison', column='full', highlight=['different sizes and modes of DeepSeek-V4 series'], above=4, end='ing competitions', below=-16),
    dict(name='p13-figure10', page=40, anchor='Figure 10 | HLE', figure=True, highlight=['performance by reasoning effort'], below=14),
    dict(name='p13-figure9', page=39, anchor='Figure 9 | DeepSeek-V4 series', figure=True, highlight=['performance on the MRCR task'], below=8),
    dict(name='p13-context', page=38, anchor='1M-Token Context', highlight=['remains highly stable within a 128K context window', 'remains behind'], above=6, end='retrieval performance remains', below=10),
    dict(name='p13-figure8', page=39, anchor='Figure 8 | Formal reasoning', figure=True, highlight=['Formal reasoning under practical and frontier regimes', 'proof-perfect 120/120'], below=-6),
]

if __name__ == '__main__':
    run(JOBS)
