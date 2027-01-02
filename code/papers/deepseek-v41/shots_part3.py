"""Highlighted excerpts for Part 3: §2.2. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p3-why', page=8, anchor='In agentic workflows, frequent tool calls', highlight=['frequent tool calls generate extensive prefill', 'allowing the upper half of the layers to directly share', 'nearly half of the prefill'], above=6, end='comparable to the baseline.'),
    dict(name='p3-eq1', page=8, anchor='For global attention, CED treats', highlight=['are not derived from', 'projected directly from the hidden state', 'layer-dependent projection weights', 'compute only the first half of the layers'], above=6, end='minimal computational cost.'),
    dict(name='p3-swa', page=8, anchor='For sliding window attention (SWA), CED maintains', highlight=['conventional layer-wise computa', 'additional', 'becomes non-negligible', 'only prefills the last'], above=6, end='Section 3.2.2.'),
    dict(name='p3-half', page=8, anchor='Overall, for a sequence length', highlight=['effectively halving the overall computation'], above=6, end='halving the overall computation.'),
]

if __name__ == '__main__':
    run(JOBS)
