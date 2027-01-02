"""Numbers of the three pages of Part 6. Run: python test_part6.py"""
import json, os
from math import log, sqrt
from testlib import H, Page
run = lambda n: json.load(open(os.path.join(H, 'scratch', 'runs', n, 'summary.json')))
acc = lambda r, c: json.load(open(os.path.join(H, 'scratch', 'runs', r, 'candidates', c, 'scores.json')))
p = Page('6', 1); p.outputs('runs/scripted-1/', 'scores.json accuracy', 'traces.jsonl 50 lines')
s = acc('scripted-1', '006_8_tfidf_examples_verify'); a = s['accuracy']; assert round(a if a > 1 else 100 * a, 1) == 56.0
assert 37 / .0023 > 10_000 and 10 * 60 == 600 and 3 + 5 * 2 == 13 and 60 // 13 == 4
p.says('32.0% on the search set, against 10%', 'from 37 to 157 seconds', 'took 2.3 milliseconds or less', 'made 40 new ones', 'ten thousand times', '$$10 \\times 60 = 600$$', 'makes 10, plus 3 to start from', 'reached 41.3%', 'reached 56.7%', '60 labeled messages', 'about 25 lines', '77 intents')
p.explained('77 intents; 40 new harnesses; §3: 60 harnesses, 20 iterations; Table 3: 41.3 56.7; Opus 4.6; 50 files; example 98%; 0.5B; 37 to 157 seconds; 25 lines; 30 proposals', 32.0, 600); p.done()

p = Page('6', 2); p.outputs('Parent: 003', 'Diagnosis from')
assert round(log(2) + 1, 2) == 1.69 and round(sqrt(1.69 ** 2 + 1), 2) == 1.96 and round(1 / 1.96, 2) == .51 and round(sqrt(.58 * .42 / 50 + .5 * .5 / 100), 4) == .0859 and 100 / 50 == 2
p.says('One gets 58% on the practice exam, another gets 56%', 'the first gets 50% and the second 55%', '`shots` | 0, 4, 8, 16, 60', '= 1.69$$', 'it is 0.0859, or 8.6 points', '\\times 0.42 / 50 + 0.50 \\times 0.50 / 100', '= 1.96$$ and 1', '$$1 / 1.96 = 0.51$$', 'repaired 5 wrong drafts and spoiled 4', '006 uses 2,318 characters and 010 uses 2,480', 'from 42.0% to 54.0%', 'reaches 58.0%', 'drops from 58.0% to 50.0%, a gap of 8', '56.0% on search, 55.0% on test', 'only 26.0%', '5,803-character', 'from 1,177 characters at 54.0% to 6,956 characters at 58.0%', 'stops at 48.0%', 'the same 1,177 characters', '$$1.7 \\times 10^{-16}$$', '7 of its 9')
p.explained('32 examples; the opening 58 56 50 55; 48.0 for the local model', 1.69, 1.96, .51, .0859, 8.6, .58, .42, '0.50', .5); p.done()

p = Page('6', 3); p.outputs('return [self.nearest', "'log' from 'hlib'")
assert 2 + 3 + 5 == 10 and 48 - 42 == 6 and 58 - 48 == 10 and 82 // 3 > 20 and 3 + 5 == 8
p.says('2 crashed validation, 3 were exact copies of earlier code, and 5 ran', '48.0%, 6 points above', '10 points below', 'drops to 36.0%', '13 and 8 candidates', '48.0%** on the search set and 46.0%', '58.0% and 50.0%', '| 58.0% (012) | 50.0% |', '| 48.0% (004) | 46.0% |', '| 56.0% | 55.0% |', '111 to 413', 'range 69 to 99', 'median of 82')
p.explained('1.5B; 10,000,000; 120B; Opus 4.6; early 2026; about 60 harnesses; Table 8: 82 69 99 41 40; Banking77 77; scripted run: 58.0 50.0 56.0 55.0 13; arXiv 2603.28052', 20); p.done()
