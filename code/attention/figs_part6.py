"""The chart of part6.md. Usage: python figs_part6.py   (reads results/part6_lowrank.json, writes results/figs_part6.json)"""
import json
from figlib import lines_chart
R = json.load(open('results/part6_lowrank.json'))
xs, ys = zip(*sorted(zip(R['ranks'], R['ppl'])))
F = {'p6_lowrank': lines_chart(760, 340, 'Perplexity of GPT-2 small when the 1,536 numbers of keys and values of each word pass through a note of 64 to 768 numbers. It falls from 100.7 at 64 numbers to 40.0 at 768 numbers, the value of the untouched model.',
    xs, [('with notes', ys, 'l2', 's2'), ('untouched model', [R['full']] * len(xs), 'l1', 's1')], 'numbers in the note of one word, per layer (a doubling is one step)', 'perplexity', 30, 110, (40, 60, 80, 100), xlog=True, fmt=lambda v: f'{v:.1f}' if v % 1 else f'{v:.0f}', right=200)}
json.dump(F, open('results/figs_part6.json', 'w'))
print(len(F), 'figures:', list(F))
