"""Highlighted excerpts for Part 11 (Speciale, long searches, limits). Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p11-recipe', page=5, anchor='human alignment data distilled from specialists', highlight=['trained exclusively', 'on reasoning data with a reduced length penalty during RL'],
         above=16, end='mathematical proofs.'),
    dict(name='p11-more-tokens', page=13, anchor='Table 3 demonstrates that', highlight=['achieves superior performance by leveraging', 'increased reasoning tokens', 'without targeted training'], above=4, end='Appendix D.'),
    dict(name='p11-table3', page=14, anchor='Table 3 | Benchmark performance and efficiency', highlight=['cells', 'show accuracy and output token count (in thousands)'], above=4, end='30.6 (35k)', below=6),
    dict(name='p11-penalty-v41', arxiv_id='2609.19969', page=28, anchor='we add the length-penalty term', highlight=['we add the length-penalty term', 'number of reasoning tokens'], above=4, end='deduction applied to a trajectory.'),
    dict(name='p11-table4', page=14, anchor='Table 4 | Performance of DeepSeek', highlight=['the number of submissions for each successfully solved', 'ranked 2nd in ICPC WF 2025 and 10th in IOI 2025'], above=4, below=182),
    dict(name='p11-ioi-method', page=21, anchor='For all competitions', highlight=['No tools or internet', 'access are used', 'we first sampled 500', 'we selected the 50 samples with the', 'longest thinking traces'],
         above=4, end='final submission.'),
    dict(name='p11-proof-loop', page=21, anchor='For the ICPC evaluation', highlight=['We generated 32 candidate solutions per problem', 'generate-verify-refine loop', 'until it achieves a perfect self-evaluation'],
         above=4, end='Shao et al. (2025).', below=4),
    dict(name='p11-efficiency', page=13, anchor='However, the token efficiency of', highlight=['remains significantly inferior to', 'we imposed stricter token'], above=4, below=100),
    dict(name='p11-strategies', page=15, anchor='Even with extended context windows', highlight=['token usage exceeds 80% of the context window length', '(1) Summary', '(2) Discard-75%', '(3) Discard-all', 'Parallel-fewest-step'],
         above=4, end='samples N independent trajectories and'),
    dict(name='p11-figure6', page=16, anchor='Figure 6 | Accuracy of Browsecomp', figure=True, below=2),
    dict(name='p11-figure6-text', page=16, anchor='We evaluate these strategies', highlight=['Summary extends the average steps to 364', 'a score of 67.6', 'while using significantly fewer steps'], above=4, end='fewer steps.'),
    dict(name='p11-compute-costs', page=16, anchor='In summary, test-time compute', highlight=['it is crucial to account for', 'actual compute costs when benchmarking model performance'], above=4, end='future work.'),
    dict(name='p11-limits-1', page=16, anchor='Despite these achievements', highlight=['First, due to fewer total training FLOPs', 'breadth of world knowledge'], above=4, below=42),
    dict(name='p11-limits-2', page=17, anchor='models. We plan to address', highlight=['Second, token efficiency remains a challenge', 'Third, solving complex tasks is still inferior'], above=4, end='post-training recipe.'),
    dict(name='p11-v4-figure10', arxiv_id='2606.19348', page=40, anchor='Figure 10 | HLE and Terminal Bench', figure=True, below=2),
]

if __name__ == '__main__':
    run(JOBS)
