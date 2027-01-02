"""Numbers of the four pages of Part 3. Run: python test_part3.py"""
from math import comb, log, sqrt
from testlib import Page, load
R, P = load('part3'), load('part3_preds')
p = Page('3', 1); p.outputs()
for v, t in ((45.0 / 7.0, '$$45.0 / 7.0 = 6.4$$'), (45.5 / 11.4, '$$45.5 / 11.4 = 3.99$$'), (48.6 - 40.9, '7.7 points'), (48.6 - 40.0, '8.6 points'), (73.1 - 70.2, '2.9 points')):
    assert any(f'{v:.{d}f}' in t for d in (1, 2)), (v, t); p.says(t)
assert round((14.0 + 86.8 + 45.0) / 3, 1) == 48.6 and 20 * 2 == 40
pts = dict(A=(0, 30), B=(2000, 35), C=(3000, 33), D=(5000, 45), E=(4000, 45))
front = lambda q: [k for k, (c, a) in q.items() if not any(c2 <= c and a2 >= a and (c2, a2) != (c, a) for c2, a2 in q.values())]
assert front({k: v for k, v in pts.items() if k != 'E'}) == ['A', 'B', 'D'] and front(pts) == ['A', 'B', 'E']
p.says('Label-Primed Query at 45.5 thousand characters', 'producing 40 candidate', 'A = (0, 30%), B = (2,000, 35%), C = (3,000, 33%), D = (5,000, 45%)', 'E = (4,000, 45%)', 'the frontier is A, B and D', 'A, B and E', '14.0 on USPTO, 86.8 on S2D, 45.0 on Law, 48.6 on average', '(14.0 against 16.0)', 'from 63.2% (zero-shot) to 86.8%', 'from 7.0% to 45.0%', 'gets 27.4%', 'gets 40.8%, at 12.3', 'gets 40.9%, but needs 50.8', '69.6%, and Few-shot (all) drops to 68.2%', '(74.0% against 67.0%)', 'from 40.7% (ACE) to 53.3%', '7.3 thousand extra tokens, less than ACE\'s 11.7', '40.1% on average with 5.4', '48.6% with 45.5', '28.5K for MCE')
p.explained('Table 2 Table 5 Table 9: 27.4 40.8 12.3 40.9 50.8 48.6 11.4 14.0 86.8 45.0 63.2 7.0 16.0 28.5 73.1 70.2 69.6 68.2 40.7 53.3 74.0 67.0 96.7 94.0 86.0 82.7 91.3 7.3 11.7 5.4 40.1 45.5 2.9 7.7 8.6; classes 215 22 180; 120B; 20 iterations, 40 candidates; few-shot 32; Figure 3 about 115 and 200 thousand; 2025; 2,000 3,000 4,000 5,000 30 33 35 45 50', 6.4, 3.99)
p.done()

p = Page('3', 2); p.outputs()
assert round(50.0 - 34.6, 1) == 15.4 == round(56.7 - 41.3, 1) and 4 / 40 == .1 and sorted([30, 34, 50, 52, 57])[2] == 50
p.says('The gain is 15.4 points', 'both are 15.4', '$$4 / 40 = 0.1$$', '34.6 and a best of 41.3', '34.9 and 38.7', '50.0 and 56.7', 'ends at 45.6%', 'ends at 44.2%, above OpenEvolve (43.3%) and GEPA (40.2%)', '26, 23 and 39', '39 runs beat zero-shot', 'only 26 and 23', '30, 34, 50, 52 and 57')
p.explained('Tables 3 and 4: 34.6 41.3 34.9 38.7 50.0 56.7 45.6 44.2 43.3 40.2 50 26 23 39; Figure 4: 0 to 40, 33%; §1: 60 proposals; Figure 7 by eye: 75 85 90; median example 30 34 50 52 57; 100 and 212 examples', 15.4, .1, 39.1, 34.0, 48.6, 15, 19, 20); p.done()

p = Page('3', 3); p.outputs('more cases', 'more examples', 'more pairs')
idf = lambda d, n=751: log((1 + n) / (1 + d)) + 1
assert round(idf(1), 2) == 6.93 and idf(751) == 1 and [round(idf(d), 3) for d in (728, 69, 25, 20)] == [1.031, 3.374, 4.365, 4.578]
assert round(.561 + .505 + .498, 3) == 1.564 and round(.673 + .566, 3) == 1.239
p.says('\\ln(752 / 2) + 1 = 6.93', 'in 728 texts and gets a weight of 1.031', 'in 20 texts and gets 4.578', '1.564 to 1.239', '0.673, 0.566, 0.561, 0.505 and 0.498', '5.4 thousand characters', '45.5 thousand characters', 'the 48.6% row', '$$n = 751$$', 'The two matrices agree to $$10^{-16}$$')
p.explained('Table 9: 5.4 45.5; 48.6; 22 labels; 80 times smaller', 6.93, 752, 1.239, 1.564); p.done()

p = Page('3', 4); p.outputs()
se = sqrt(.8 * .2 / 212); assert round(se, 4) == .0275 and 4 * 212 == 848 and round(86.8 - 79.7, 1) == 7.1 and round(40.6 - 40.1, 1) == .5 and round(120 / 1.5) == 80
for n, t in ((86, '40.6%'), (85, '40.1%'), (184, '86.8%'), (169, '79.7%'), (190, '89.6%'), (186, '87.7%')):
    assert f'{100 * n / 212:.1f}%' == t; p.says(t)
p.says('= 0.0275$$', '848', '7.1-point gap', '0.5-point gap', '210 times of 212', '(86.8 against 85.4)', '20 of its 212', 'about 2.8 points', '751 solved cases', 'from 90% to 70%', 'repetition_penalty` to 1.1')
P = {k[:-5]: [r['pred'] == r['true'] for r in v] for k, v in P.items() if k.endswith('|test')}
def pair(a, b):
    """Cases only a gets right, cases only b gets right, and the two-sided sign test."""
    x = sum(i and not j for i, j in zip(P[a], P[b])); y = sum(j and not i for i, j in zip(P[a], P[b])); n = x + y
    return x, y, round(100 * min(1, 2 * sum(comb(n, i) for i in range(max(x, y), n + 1)) / 2 ** n), 1)
V, D, L = 'TF-IDF 5-NN vote (no model)', 'draft-verification', 'label-primed query'
assert pair(D, L) == (25, 10, 1.7) and pair(V, L)[:2] == (29, 8) and pair(V, D) == (13, 7, 26.3)
p.says('wrong on 25 cases; the reverse happens on 10', 'about 1.7% of the time', '29 cases against 8', '13 cases against 7, which chance gives about 26%')
p.explained('120B; classes 180 to 215; paired: 25 29 13 26 1.7; Table 9: 85.4; arXiv 2603.28052', .0275, .2, .8, .5, 7.1, 848); p.done()
