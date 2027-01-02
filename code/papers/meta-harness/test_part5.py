"""Numbers of the three pages of Part 5. Run: python test_part5.py"""
from math import comb, sqrt
from testlib import Page, best, load
R = load('part5')

p = Page('5', 1); p.outputs()
assert [round(best(40, n), 1) for n in (50, 88, 100, 250)] == [15.1, 11.4, 10.7, 6.7] and round(best(109, 100), 1) == 12.6
assert 1 - .5 ** 2 == .75 and 1 - .5 ** 3 == .875 and round(.644 * .356, 3) == .229 and round(.229 / 89, 5) in (.00257, .00258) and round(.644 * .356 / 89, 5) == .00258 and round(sqrt(.644 * .356 / 89), 4) == .0508
pm = lambda q: [comb(100, k) * q ** k * (1 - q) ** (100 - k) for k in range(101)]
a, b = pm(.5), pm(.4)                                    # one candidate at 50%, 39 at 40%, ties broken by chance
assert round(100 * sum(a[k] * sum(comb(39, j) * b[k] ** j * sum(b[:k]) ** (39 - j) / (j + 1) for j in range(40)) for k in range(101))) == 46
assert round(1.414 * 5.08, 2) == 7.18 and 60 + 60 + 300 == 420 and round(.933 * 60) == 56 and round(.917 * 60) == 55 and round(93.3 - 90.0, 1) == 3.3 and round(100 / 89, 2) == 1.12
p.says('10.7 points better', 'from 10.7 to 12.6', '$$1 - 0.5^2 = 0.75$$', '$$1 - 0.5^3 = 0.875$$', '= 0.229$$, divided by 89 is 0.00258, and the square root is 0.0508, or 5.08', '420 reviews', '60 for search, 60 held out, and 300', '56 right answers and the next one 55', 'scored 3.3 points lower on the test', 'only about 46% of the time', '50% and the other 39 in 40%', '1.414 \\times 5.08 = 7.18$$', 'falls from 58% to 50%', '0.912', '1.12 points', '1.96 standard errors', '48.6 percent', '56.7 (Table 4)', '76.4 percent with Opus 4.6, 37.6 with Haiku 4.5', 'drops of 5.6 and 6.7', '§4.2 says 250 and Appendix D says 88')
p.explained('Figure 7 by eye: 85 to 90, 30, 16 to 19, 17; Table 2: 48.6; Table 4: 56.7; Table 7: 76.4 37.6; 95 percent range 1.96; 2,000 trials; 120B; question 17; about 33 to 34 tasks; Opus 4.6 Haiku 4.5; near 64%', .229, .356, .00258, .0508, .75, .875, .25, .5, .1, 420, 300, 1.7, 46, 39, 56, 55, 58, 50, 1.414, 7.18, 3.5); p.done()

p = Page('5', 2); p.outputs()
assert round(5.08 / 2, 2) == 2.54 and (60 * 50, 60 * 100) == (3000, 6000) and round(64.4 - 63.3, 1) == 1.1 and round(64.4 - 58.9, 1) == 5.5 and round(89 * 1.1 / 100) == 1
p.says('about 7 points, if the runs', '63.3%, -1.1pp', '= 2.54$$', '3,000 to 6,000', '(58.9 and 57.8 percent)', 'from 64.4% to 58.9%', 'score is 57.8%', '63.3 percent', '5.08', '+18pp', '60 harnesses over 20 iterations', '82 files', 'one task is 1.12 points', '76.4 percent')
p.explained('§3: 60 harnesses, 20 iterations, 50 to 100 examples; 10,000,000; 82 files; A.2: 64.4 58.9 57.8 63.3 18pp; 76.4; 89 tasks; near 64; Opus 4.6; early 2026', 1.12, 5.08, 2.54, 3000, 6000, 1.1); p.done()

p = Page('5', 3); p.outputs()
assert comb(40, 2) == 780 and comb(109, 2) == 5886 and 45 + 10 + 34 == 89 and 2 / 10 == .2 and round(100 * 2 / 18) == 11
p.says('has 780 pairs', '5,886 judgments', '45 for search, 10 for choosing, and 34 for the test', '2 / 10 = 20 percent', '2 / 18 = 11 percent', '69.7% to 77.0%', '40.5 to 61.9', '23.8 to 38.1', '42.9 to 57.1', 'Of its predicted fixes, 33.7% came true', 'only 11.1% of the tasks', 'comes out as 63.3', '6.5 percent', '5.6 and 5.4', '11.8%', '11.1%', '23.3% to 44.3%', '41.7%', '(30.0 percent)', '(38.0)', 'gains 1.2 points', 'loses 1.4', '63.2 percent', 'up to 60%', '91.3 percent', '87.3', '(90.0 percent)', '64-task')
p.explained('arXiv 2604.25850 2606.09498 2607.15524 2607.12227 2609.24974 2603.28052, 2026; AHE: 69.7 77.0 11.8 11.1 5.6 5.4 33.7 6.5 GPT-5.4; Self-Harness: 40.5 61.9 23.8 38.1 42.9 57.1, 64 tasks, M2.5 Qwen3.5-35B 3.5; RHI: 30 tasks, 60%, Opus 4.8; Rethinking: 2.1 63.2 1.2 1.4 34 45 89; Harness-Zero: 23.3 44.3 41.7 30.0 38.0; Opus 4.6; 12 harnesses', 20, 18, 90.0, .5, 780, 63.3, 109); p.done()
