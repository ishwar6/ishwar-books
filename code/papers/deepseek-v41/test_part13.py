"""Checks each number of Part 13. Usage: python test_part13.py"""
import numpy as np
from testlib import Page, config, load
from v41_part13_wait import BATCH, GROUP, SLOTS, length, run
p = Page('13'); says = p.says; d = load('v41_part13_wait'); r = d['rules']; T = round(d['true'])
v = [1, 1, 1, 2, 2, 3, 4, 18]; assert sum(v) == 32 and 8 * max(v) == 144 and round(100 * 32 / 144) == 22; says('= 22\\%', '78% of the time of all places')
assert (SLOTS, GROUP, BATCH) == (256, 8, 128) and T == 3663; l = length(np.random.default_rng(3), 10 ** 5); assert .49 < (l < 2000).mean() < .51 and 0 < (l > 20000).mean() < .03; says('half are under 2,000', 'average is 3,663')
for k, n in (('wait for all', 'wait for all'), ('full batch', 'a full batch after each step'), ('whole group', 'a new question for each complete group'), ('any 8 answers', 'a new question for any 8 answers')): says(f"| {n} | {100 * r[k]['busy']:.0f}% | {r[k]['ticks']:,.0f} |")
assert round(r['wait for all']['ticks'] / r['any 8 answers']['ticks']) == 21 and 128 * T == 468864 and round(468864 / 256) == 1832 and run('any 8 answers')['busy'] > .98; says('21 times shorter', '468,864 tokens', r'256 \approx 1{,}832'); says(f"average is {r['any 8 answers']['late']:,.0f}.")
a = r['any 8 answers']; says(f"have {a['early']:,.0f} tokens on average", f"{a['age']:.1f} steps before"); assert r['wait for all']['age'] == 0 and abs(a['late'] - T) < 60; assert round(a['open'] / 1e6, 1) == 1.5 and round(a['open'] / (128 * d['true']), 1) == 3.2; says('about 1.5 million', '3.2 times as many')
assert 5 * 6 == 30 and 30 // 8 == 3 and 30 - 24 == 6; says('Only 6 places stay empty, until 2 more'); assert '384' in str(config('V4.1-Flash')); says('6 of 384 experts')
says('simulated 256 places', 'of the 256 places', 'If 256 places each', 'up to 256 are in flight', 'about 250')
says('has 3,000 tokens that are 6 steps old', 'the first 3,000 are left out', 'the other 3,000 are used')
says('The average is 3,663, from', 'is about 3,663')
p.done()
