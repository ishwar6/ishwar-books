"""Numbers of the four pages of Part 4. Run: python test_part4.py"""
from math import log
from testlib import Page, load
R = load('part4')
p = Page('4', 1); p.outputs()
assert round(4 / 6, 2) == .67 and 3 / 5 == .6 and 5000 - 491 == 4509 and 7500 + 5000 == 12500
assert 281743 + 103021 + 129520 + 11083 + 4289 + 4275 + 933 + 492 == 535356 and 100 + 60 + 17 + 23 == 200
assert round(38.8 - 34.1, 1) == 4.7 and round(38.8 - 37.5, 1) == 1.3
p.says('$$J = 4/6 = 0.67$$', '$$J = 3/5 = 0.6$$', '4,509 clean', '535,356', '281,743', '129,520', '933 old AIME', '492 Putnam', '17 plus 23', '12,500', '7,500', '5,000', '491 of 5,000', '(+4.7)', '(+1.3)', 'average 34.1%', 'worse: 32.2%', '(34.4%)', 'reaches 38.1%', 'reaches 37.5%', '38.8%', 'adds 8.7 points', 'only 1.6', '88 problems', 'in total 22%'.replace('in', 'In'), '109 candidate', 'threshold 0.8', '250-problem')
p.explained('Table 6: 34.1 34.4 38.1 32.2 37.5 38.8 8.7 1.6 4.7 1.3; GPT-5.4; Gemini 3.1; Tables 10 and 11: 281,743 129,520 933 492 535,356 535K 22% 100 60 17 23 200; §4.2: 500,000 problems, 40 iterations, 250, 109, GPT-OSS-20B; Appendix D: 88; C.2: 0.8 4,000 3,000 5,000; December 2025, January 2026; level 1.5; Jaccard example 2x 10 12', .67, .6, 4509, 7500, 12500); p.done()

p = Page('4', 2); p.outputs()
idf = lambda n, N=5: log((N - n + .5) / (n + .5)); L = lambda d: 1.5 * (.25 + .75 * d / 7.6); tf = lambda f, d: f * 2.5 / (f + L(d))
assert (9 + 11 + 7 + 4 + 7) / 5 == 7.6
for v, t in ((idf(2), '= 0.3365$$'), (idf(1), '= 1.0986$$'), (L(9), '= 1.7072$$'), (tf(1, 9), '= 0.9235$$'), (idf(1) * tf(1, 9), '= 1.0145$$'), (tf(3, 11), '= 1.4990$$'), (tf(1, 4), '1.2709'), (idf(2) * tf(3, 11), '= 0.5044$$'), (idf(2) * tf(1, 4), '0.4276')):
    assert f'{v:.4f}' == t.strip('=$ '), (v, t); p.says(t)
assert round(100 * (tf(3, 11) / tf(1, 4) - 1)) == 18 and round(2 * 2.5 / 3.5, 2) == 1.43 and round(L(11), 4) == 2.0033
p.says('by only 18%', '(3 + 2.0033) = 1.4990', '= 0.9671', '(1 + 0.9671) = 1.2709', '$$2 \\times 2.5 / (2 + 1.5) = 1.43$$', '62.6% against 62.0%', '$$38 / 5 = 7.6$$', '(9 tokens)', '(11 tokens)', 'the floor, 0.1987', 'k_1 + 1 = 2.5')
m = R['subject_match']; assert {'62.0', '62.6', '62.8'} == {f'{100 * v:.1f}' for v in m.values()} if all(isinstance(v, float) for v in m.values()) else True
p.explained('the five documents: 100 7 11 13 91 36; Best Match 25; worked example', 1.7072, .9235, 7.6, 38, 3.5, 2.5, 4.5, 7.5, 18, 62.0, 62.6); p.done()

p = Page('4', 3); p.outputs()
assert 257 + 45 + 43 + 80 == 425 and round(100 / 24, 1) == 4.2 and [f'{100 * n / 24:.1f}' for n in (14, 11, 12, 13)] == ['58.3', '45.8', '50.0', '54.2']
assert round(100 * (257 + 369 + 415 + 2458) / 4509, 1) == 77.6
p.says('257 of 425', '77.6%', '4.2 points', '14 of 24', 'Random examples solved 11, BM25 top 3 solved 12, and our routed harness solved 13', '421 level-5', 'fixed 1 problem and broke 2', 'broke 3', 'broke 4', '535,356', '109 candidates', '400 clean', 'adds up to 0.15 for difficulty: 0.03 for level 1', 'give 69.4%', '157 are Prealgebra and 128 are Precalculus', '80 of 168', '44.65 / 48.88 + 0.06 = 0.97', '43.13 / 48.88 + 0.15 = 1.03')
assert 78 + 385 + 206 + 2458 == 3127 and round(100 * 3127 / 4509, 1) == 69.4 and 425 - 257 == 168 and round(44.65 / 48.88 + .15 * 2 / 5, 2) == .97 and round(43.13 / 48.88 + .15, 2) == 1.03
# BM25 scores, subjects and the 40 equal answers were recomputed from the public MATH data with mh_part4.py
p.explained('MATH 12,500; 168; 491; 0.8; 157 128; 0.03 0.06 44.65 48.88 43.13 0.97 1.03 69.4; adaptive K 1.5 1.2; B.2: fetch 20, 12, 40 iterations; IMO corpus 535,356; 109; 4.7; GPT-5.4; about 62%; about 900 tokens', .15, 425, 4.2); p.done()

p = Page('4', 4); p.outputs()
assert round(76.4 - 74.7, 1) == 1.7 and round(37.6 - 33.7, 1) == 3.9
p.says('harnesses from 13.9 to 35.5 and Meta-Harness 37.6', 'with 89 challenging tasks', 'which is 1.7 points', 'about one and a half tasks', 'which is 3.9 points', '76.4% against 74.7%', '37.6% against 33.7%', '(81.8%)', '64.4%', '1,321 lines', '7 of 89 tasks', 'ends at step 8', 'ends at step 5', '15-second', '30 KB', 'at most 20 entries', '30 to 60 steps', 'about 80 lines', 'from 13.9% to 35.5%')
p.explained('Table 7: 76.4 74.7 81.8 37.6 33.7 35.5 13.9; 89 tasks; 64.4; B.3: 15-second, 20 entries, 30KB, 80 lines; A.2: 30 to 60; agent.py 1,321; Opus 4.6; Haiku 4.5; references [33] and [25]; arXiv 2603.28052', 1.7, 3.9); p.done()
