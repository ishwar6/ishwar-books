"""Checks the equations and numbers of the one-page summary. Usage: python test_summary.py"""
from math import exp, log
from testlib import Page
p = Page('s', 'summary.md'); says = p.says; r = lambda x, d=3: round(x, d)
says('a chance of 0.033', 'a chance of 0.901', 'it is 0.033', '"bank" gets 0.901')
says('(1, 0) + (0, 1) + (1, 1) = (2, 2)', '768 numbers')
a = exp(1) / (exp(1) + 1); assert (r(exp(1)), r(exp(1) + 1), r(a), r(1 - a)) == (2.718, 3.718, .731, .269) and (r(2 * .731), r(4 * .269)) == (1.462, 1.076); says('2.718 / 3.718 = 0.731', '= (1.462, 1.076)', r'0.731 \times (2, 0) + 0.269 \times (0, 4)', '$$0.731$$ and $$0.269$$')
assert r(-log(.9)) == .105 and r(-log(.5)) == .693 and r((-log(.9) - log(.5)) / 2) == .399 and r((-log(.9) - log(.8)) / 2) == .164; says('chances 0.9 and 0.5', '$$0.105$$', '$$0.399$$', 'rises to 0.8', '$$0.164$$')
e = exp(2); assert (r(e), r(e + 1), r(e / (e + 1)), r(-log(e / (e + 1))), r(.399 + .127)) == (7.389, 8.389, .881, .127, .526); says('7.389 / 8.389 = 0.881', r'-\ln 0.881 = 0.127', '$$0.526$$', 'word loss of $$0.399$$')
says('chooses 15% of the tokens', '85% of the tokens give no lesson', '- 80% become', '- 10% become', '- 10% stay', '80% are hidden, 10% replaced and 10% kept', 'the chosen 15%', '15% are chosen')
says('97% to 98%', '(3.5 points)', 'by 0.6 points or less', '(800 million words)', '(2,500 million words)', '256 text pairs', '1,000,000 steps', '4 days, on 16 special chips', 'on 64 for the large', '512^2 / 128^2 = 16', '90% of the steps use 128', 'last 10% use 512')
says('12 layers and 110 million', '24 layers, vectors of 1,024 numbers, and 340 million', '1,538 numbers on the small BERT', r'2 \times 768 = 1{,}536', 'which makes 1,538', 'from 0 to 100'); assert 2 * 768 + 2 == 1538
C, rows = (1, 2), ((1, 1), (0, 1)); assert [sum(x * y for x, y in zip(C, w)) for w in rows] == [3, 2]; says('scores are $$3$$ and $$2$$')
S, E = (1, 4, 0), (5, 2, 3); legal = max((S[i] + E[j], i + 1, j + 1) for i in range(3) for j in range(i, 3)); assert max(S) + max(E) == 9 and legal == (7, 2, 3); says('$$1, 4, 0$$', '$$5, 2, 3$$', '4 + 5 = 9', '4 + 3 = 7', 'starts at token 2 and ends at token 3')
assert r(88.5 - 87.9, 1) == .6 and r(87.9 - 77.8, 1) == 10.1; says('full model has 88.5', '88.5 - 87.9 = 0.6', '87.9 - 77.8 = 10.1', 'it has 87.9', 'it has 77.8', 'still loses 10.1 points', 'worth 10.1 points on SQuAD, and the second exercise 0.6', 'loses 10.1 points on SQuAD')
says('with 3,600 examples', 'From 3 to 24 layers', 'just 0.3 points, from 96.4 to 96.1', 'Steps 500,000 to 1,000,000', 'almost 1.0 point'); assert r(96.4 - 96.1, 1) == .3
for name, old, new, gain in (('GLUE', 72.8, 80.5, 7.7), ('MultiNLI', 82.1, 86.7, 4.6), ('SQuAD v1.1', 91.7, 93.2, 1.5), ('SQuAD v2.0', 78.0, 83.1, 5.1), ('SWAG', 78.0, 86.3, 8.3)):
    assert r(new - old, 1) == gain; row = [l for l in p.s.split('\n') if l.startswith(f'| {name} |')][0]; assert row.endswith(f'| {old} | **{new}** |'), row
says('93.2 is not one model', 'One such model has 91.8', 'seven BERT models', '81.9% and 83.3%', 'nine tasks with', '512 places')
says('chances 0.5 and 0.25'); assert r((log(2) + log(4)) / 2) == 1.040; says('$$1.386$$', '$$1.040$$', '$$0.693$$')
says('3.5 points for the second task, and 0.6 for the direction', 'four of five tasks', 'four of the five tasks')
T5 = ((84.4, 83.9, 82.1), (88.4, 84.9, 84.3), (86.7, 86.5, 77.5), (92.7, 92.6, 92.1), (88.5, 87.9, 77.8))   # Table 5: full, no NSP, left to right & no NSP
assert sum(b - c > a - b for a, b, c in T5) == 4 and (r(88.4 - 84.9, 1), r(84.9 - 84.3, 1)) == (3.5, .6)
p.origin(['part1', 'part6', 'part4_heads'])
p.done()
