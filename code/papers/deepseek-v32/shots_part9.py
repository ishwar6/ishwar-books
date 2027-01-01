"""Highlighted excerpts of the DeepSeek-V3.2 paper for Part 9 (§3.2.3, Table 1, the trip example, §4.3, Table 5, Figure 5). Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p9-real-and-made', page=9, anchor='A diverse set of RL tasks is crucial', highlight=['we employ real-world tools', 'extracted from Internet sources or synthetically generated'], above=4, end='described in Table 1.'),
    dict(name='p9-table1', page=9, anchor='Table 1 | The description', highlight=['including the number of tasks'], above=4, end='5908', below=6),
    dict(name='p9-search', page=9, anchor='We employ a multi-agent pipeline', highlight=['long-tail entities', 'retaining only samples where the ground-truth is correct', 'and all candidates are verifiably incorrect'], above=4, end='difficulty levels.'),
    dict(name='p9-rubrics', page=9, anchor='To complement these verifiable samples', highlight=['filtered instances from our existing helpful RL datasets', 'employ a generative reward model to score responses'], above=4, end='practical helpfulness.'),
    dict(name='p9-code', page=10, anchor='We constructed large-scale, executable environments', highlight=['mining millions of issue-Pull Request', 'a correlated gold patch, and a test patch'], above=4, end='test execution.'),
    dict(name='p9-f2p', page=10, anchor='Test results are output in the standard JUnit', highlight=['standard JUnit format', 'of false-to-positive (F2P) test cases', 'zero count of pass-to-fail'], above=4, end='Go, and PHP.'),
    dict(name='p9-jupyter', page=10, anchor='We utilize Jupyter Notebook as a code interpreter', highlight=['mathematics', 'each requiring the model to leverage code execution capabilities'], above=4, end='at a solution.'),
    dict(name='p9-general', page=10, anchor='To scale up agent environments and tasks', highlight=['1,827 task-oriented environments', 'hard to solve but easy to verify'], above=4, end='as follows.'),
    dict(name='p9-steps', page=10, anchor='Given a task category', highlight=['store them in the sandbox database', 'synthesizes a set of task-specific tools', 'cannot call other functions or directly', 'iteratively', 'increases the difficulty of the task'], above=4, end='augment the toolset.'),
    dict(name='p9-pass100', page=10, anchor='Following this workflow, we obtain', highlight=['retain only instances with non-zero', 'pass@100'], above=4, end='relatively straightforward.'),
    dict(name='p9-trip', page=11, anchor='An Example of Synthesized Task', highlight=['repeat', 'luxury hotel that costs 800 CNY or more', 'mid-to-high range (500-800 CNY)', 'more affordable hotels (200-500 CNY range)'], above=8, below=556),
    dict(name='p9-two-questions', page=14, anchor='In this section, we perform ablation experiments', highlight=['sufficiently challenging for reinforcement', 'how well do these synthetic tasks generalize'], above=4, end='real-world environments?'),
    dict(name='p9-table5', page=15, anchor='Table 5 | Accuracy', highlight=['general synthesized tasks'], above=4, end='26%', below=6),
    dict(name='p9-only-synthetic', page=14, anchor='To investigate whether RL on synthetic data', highlight=['we conduct RL only on synthetic', 'agentic tasks in non-thinking mode', 'trained with RL only in search and code'], above=4, below=90),
    dict(name='p9-figure5', page=15, anchor='Figure 5 | RL training', figure=True, below=2),
    dict(name='p9-no-transfer', page=15, anchor='ments over DeepSeek-V3.2-SFT on Tau2Bench', highlight=['restricting RL to code and search scenarios does not improve performance'], above=4, end='synthetic data.'),
]

if __name__ == '__main__':
    run(JOBS)
