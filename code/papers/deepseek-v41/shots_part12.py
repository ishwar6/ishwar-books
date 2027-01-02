"""Highlighted excerpts for Part 12: §5.1.4, Table 2, §5.3.3, Figures 9, 11 and 12, Appendices B.2, B.3 and C. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p12-effort', page=28, anchor='Alongside advances in model architecture', highlight=['scalar effort level', 'explicit conditioning signal', 'higher values request more'], above=6, end='denotes the requested effort level.'),
    dict(name='p12-groups', page=28, anchor='For each training prompt', highlight=['form', 'a subgroup', 'are not directly compared'], above=6, end='depend on'),
    dict(name='p12-penalty', page=28, anchor='depend on', highlight=['is a reference length', 'decreases exponentially', 'overall pressure toward shorter reasoning'], above=4, end='provides a marginal-utility motivation'),
    dict(name='p12-table2', page=29, anchor='Table 2 |', highlight=['underlying scalar effort'], above=6, below=145),
    dict(name='p12-tiers', page=29, anchor='At deployment time, the scalar', highlight=['a single model checkpoint', 'intermediate values can be used'], above=6, end='test-time resource allocation.'),
    dict(name='p12-figure9', page=34, anchor='Figure 9 |', figure=True, highlight=['Figure 9'], below=2),
    dict(name='p12-claim', page=33, anchor='Figure 9 reports performance', highlight=['accuracy improves monotonically', 'low-to-mid budget range'], above=6, end='continuum:'),
    dict(name='p12-appc1', page=48, anchor='For a trajectory with', highlight=['the length deduction is', 'the rate of penalty'], above=6, end='define the preferred reasoning length'),
    dict(name='p12-appc2', page=49, anchor='For an interior optimum', highlight=['marginal improvement in solve probability', 'decays approximately exponentially', 'a simple first-order affine trend', 'a local reward-level approximation, not a claim'], above=52, end='lengths must be linear'),
    dict(name='p12-figure11', page=48, anchor='Figure 11 |', figure=True, highlight=['correlates only weakly with'], below=2),
    dict(name='p12-figure12', page=49, anchor='Figure 12 |', figure=True, highlight=['eight reasoning-'], below=2),
]

if __name__ == '__main__':
    run(JOBS)
