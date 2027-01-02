"""Numbers of the three pages of Part 2. Run: python test_part2.py"""
import json, pathlib
from math import log10
from testlib import Page, load
R = load('part2')
H = pathlib.Path(__file__).parent
p = Page('2', 1); p.outputs()
E = lambda w, a, b: round(w * a + (1 - w) * b, 2)
assert (E(.5, .9, .5), E(.5, .7, .8), E(.9, .9, .5), E(.9, .7, .8)) == (.70, .75, .86, .71)
p.says('0.5 \\times 0.9 + 0.5 \\times 0.5 = 0.70', '0.5 \\times 0.7 + 0.5 \\times 0.8 = 0.75', '0.9 \\times 0.9 + 0.1 \\times 0.5 = 0.86', '0.9 \\times 0.7 + 0.1 \\times 0.8 = 0.71')
assert round((.708 + .458 + .583) / 3, 3) == .583 and round(.708 - .458, 2) == .25
p.says('0.708, 0.458 and 0.583', 'moves by 0.25', '0.583 against 0.181', '40.8% at 12.3K', '48.6% at 11.4K', '40.9% at 50.8K', '24 reviews', 'it is 0.0014', 'With 100,000 draws')
T = {'zero': (27.4, 0), 'f8': (34.9, 2), 'ace': (40.9, 50.8), 'all': (40.8, 12.3), 'mh': (48.6, 11.4)}
assert all(T['mh'][0] > T[k][0] and T['mh'][1] < T[k][1] for k in ('ace', 'all'))
p.explained('Table 2: 40.8 12.3 48.6 11.4 40.9 50.8; Opus 4.6; twelve 12 and 12; top_k 20; 89 tasks; step 50; 0.70', .71, .75, .86, 50, 70, 80, 90, .1, .25, .001, 100000); p.done()

p = Page('2', 2); p.outputs()
TR = {n: [json.loads(l) for l in open(H / f'results/part2_fs/{n}/traces.jsonl')] for n in ('001_few_shot_4', '003_retrieve_4', '004_retrieve_balanced')}
assert [(sum(t['pred'] is None for t in v), sum(t['correct'] for t in v)) for v in TR.values()] == [(12, 4), (8, 8), (8, 7)]
assert round(45 / 48 - 44 / 48, 3) == .021 and R['reads'] and 41 + 40 + 6 + 13 == 100 and 10_000_000 // 25303 == 395
p.says('24 search reviews and on the 48 test', '(0.917 and 0.938)', 'ahead by 0.021', '12 unclear answers out of 24', '8 unclear answers each', 'Of the 12 clear answers, 8 are wrong', 'of the 16 clear ones only 8 and 7 were right', '7 files in iteration 1 and 10 in iteration 2', '0.500 and 0.167', '395 times', 'About 41% were harness source code, 40% execution traces, 6% score summaries and 13%', 'range 69 to 99', '120 model calls and took 315 seconds', 'gives 25,561', 'gives 25,303', '(26,000' if '(26,000' in p.s else '26,000 tokens')
p.explained('Table 8: 82, 69 to 99, 41%, 40%; Appendix D: 50 to 100 examples, 88 problems, 50 evaluations; 95% to 99; Opus 4.6; about 60 harnesses; 64 memory reviews; 48 test reviews; 80 files; JSON example 0.75; 26,000 tokens; 0.5B; above 0.9; max 20 new tokens, repetition penalty 1.1; 16 clear answers', .021); p.done()

p = Page('2', 3); p.outputs()
r = 10 / .026; assert round(r) == 385 and round(log10(r), 2) == 2.59 and round(log10(r), 3) == 2.585 and round(60 / 20) == 3
p.says('OPRO 0.002, TextGrad 0.015, AlphaEvolve 0.022, GEPA 0.008, Feedback Descent 0.012', '0.026. Meta-Harness', 'scores, 10.0', 'about 385 times', '2.59 steps', '2,000 and 26,000', '4K to 22K', '2K to 8K', 'about three per iteration')
p.explained('a page has 500 to 700 tokens; Table 1: 2,000 26,000, 22K; 60 harnesses, 20 iterations; step 40; Opus 4.6; arXiv 2603.28052', 385, 2.59, 2.585); p.done()
