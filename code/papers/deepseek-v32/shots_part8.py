"""Highlighted excerpts of the DeepSeek-V3.2 paper for Part 8 (§3.2.1, Figure 4, §3.2.2, Tables 6 to 8). Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p8-aim', page=8, anchor='DeepSeek-R1 has demonstrated that incorporating', highlight=['integrate', 'thinking capabilities into tool-calling scenarios'], above=4, end='tool-calling scenarios.'),
    dict(name='p8-r1-rule', page=8, anchor='We observed that replicating', highlight=['discarding reasoning content upon the', 'arrival of the second round of messages', 'redundantly re-reason through the entire problem'], above=4, end='tool call.'),
    dict(name='p8-two-rules', page=8, anchor='Historical reasoning content is discarded', highlight=['discarded only when a new user message', 'the history of tool calls and their results remains'], above=4, end='preserved in the context.'),
    dict(name='p8-figure4', page=8, anchor='Figure 4 | Thinking retention', figure=True, below=2),
    dict(name='p8-frameworks', page=8, anchor='Notably, certain agent frameworks', highlight=['simulate tool interactions', 'via user messages', 'utilizing non-thinking models'], above=4, end='such architectures.'),
    dict(name='p8-cold-start', page=8, anchor='Given the availability of reasoning data', highlight=['reasoning data (non-agentic) and non-reasoning agentic data', 'carefully designed prompting'], above=4, end='reasoning process.'),
    dict(name='p8-table6', page=20, anchor='Table 6 |', highlight=['Please first reason before giving the final answer'], above=4, below=150),
    dict(name='p8-table7', page=20, anchor='Table 7 |', highlight=['ALWAYS adhere to this exact format for tool use'], above=4, below=197),
    dict(name='p8-table8', page=20, anchor='Table 8 |', highlight=['during your reasoning', 'with a maximum of 20 code executions'], above=4, below=270),
    dict(name='p8-occasionally', page=9, anchor='In this manner, although the reasoning', highlight=['may lack robustness', 'occasionally able to generate the desired trajectories'], above=4, end='reinforcement learning stages.'),
]

if __name__ == '__main__':
    run(JOBS)
