"""Highlighted excerpts for Part 15: §5.3.5, Figure 10 and §6. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p15-team', page=34, anchor='We use DeepSeek Harness in Agent Team mode', highlight=['a lead agent', 'fresh mode without lead history', 'immediately visible to one another', 'a shared task board'], above=6, end='team_task_*'),
    dict(name='p15-reward', page=35, anchor='We train Agent Team mode with an RL reward', highlight=['collaboration bonus', 'derived-', 'the length of the critical path'], above=6, end='batching and queuing delays.'),
    dict(name='p15-figure10', page=35, anchor='Figure 10 |', figure=True, highlight=['single-agent and multi-agent configurations'], below=2),
    dict(name='p15-perf', page=35, anchor='The results reported here are preliminary', highlight=['are preliminary', 'strongest observed multi-agent', 'up to three rollouts per task'], above=6, end='We report Almost@1'),
    dict(name='p15-limits', page=36, anchor='Although DeepSeek-V4.1-Flash substantially simplifies', highlight=['robustness boundaries', 'no finite test suite can cover', 'Potential selection errors in CSA2', 'approximate state reconstruction'], above=6, end='untested boundary cases.'),
    dict(name='p15-gap', page=36, anchor='As AI models achieve remarkable', highlight=['a performance gap remains on the most challenging', 'this parity does not imply'], above=6, end='difficulty reasoning and edge cases'),
    dict(name='p15-next', page=36, anchor='further advances in model intelligence', highlight=['data, model capacity, and RL', 'co-design'], above=18, end='co-design, enabling the joint system'),
]

if __name__ == '__main__':
    run(JOBS)
