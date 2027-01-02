"""Checks the equations and numbers of Part 4. Usage: python test_part4.py"""
from math import exp, log
from testlib import Page, load
p = Page('4'); says = p.says; r = lambda x, d=3: round(x, d)
assert 9 * 768 + 9 == 6921 and r(100 * 6921 / 109.5e6, 4) == .0063; says('= 6{,}921$$', '/ 109{,}500{,}000', r'0.0063\%')
assert 3 * 768 == 2304 and 2 * 768 + 2 == 1538; says('= 2{,}304$$', '1,538 for a two-label', '2,307 for MNLI', '769 for SWAG', '109.5 million')
s = exp(2) + 1 + exp(-1); assert (r(exp(2)), r(exp(-1)), r(s), r(1 / s), r(log(s))) == (7.389, .368, 8.757, .114, 2.170); says('$$7.389$$', '1 / 8.757 = 0.114', r'-\ln 0.114 = 2.170', '$$0.368$$')
T = dict(large=[86.7, 85.9, 72.1, 92.7, 94.9, 60.5, 86.5, 89.3, 70.1], gpt=[82.1, 81.4, 70.3, 87.4, 91.3, 45.4, 80.0, 82.3, 56.0], base=[84.6, 83.4, 71.2, 90.5, 93.5, 52.1, 85.8, 88.9, 66.4])   # Table 1
assert r(sum(T['large']), 1) == 738.7 and [r(sum(T[k]) / 9, 1) for k in T] == [82.1, 75.1, 79.6]; says('738.7', '= 82.1$$', '79.6 for BERT-base and 75.1 for GPT')
g = T['gpt']; once = [sum(g[:2]) / 2] + g[2:]; assert r(sum(g), 1) == 676.2 and r(once[0], 2) == 81.75 and r(sum(once), 2) == 594.45 and r(sum(once) / 8, 1) == 74.3; says('676.2', '81.75', '594.45', '$$74.3$$', '0.8 points')
sst = load('part4_sst2'); assert r(100 * 807 / 872, 2) == 92.55; says('**SST-2: 92.55% dev accuracy** (807 of 872', 'lands at 92.55', '6,315 steps', '**92.55%** on SST-2')
for lr, ok in (('5e-5', 355), ('3e-5', 340), ('2e-5', 340)): assert f'{100 * ok / 408:.1f}' in ('87.0', '83.3'); says(f'| {lr} | {100 * ok / 408:.1f}% ({ok}/408) |')
assert r(100 * 334 / 408, 1) == 81.9 and r(100 / 408, 2) == .25; says('(334/408)', '0.25 points', '81.9% and 83.3%')
says('68% of its pairs', '31.6%', '49.1%', '85.4% after the first 210 steps', '88.6', '90.9', '88.5')
assert 2 * 768 == 1536; says('1,536 new weights')
assert r(-log(.782), 2) == .25 and r(-log(.181)) == 1.709; says('= 0.245 + 1.709 = 1.954')
assert r(2 * .333 / 1.333, 1) == .5 and r(2 * .6 / 1.6, 2) == .75; says('1.333 = 0.5', '= 0.75$$')
says('80.91', '88.23', '78.62')         # the evaluation numbers on the two checkpoints' model pages
says('1937 treaty')                      # SQuAD 2.0 paper, Figure 1
says('**EM 80.79** and **F1 88.08**', '10,570', '11,873', '5,945', '**F1 78.98** (EM 76.22)', '52.1% of the questions', '8.45 and 7.38')
says('on 16 to 64 TPU chips', '3.3 billion words', 'around 30 minutes', r'(0.5)(1) + (-1)(0) + (2)(0.5) + (0.1)(0) = 1.50', '82.1, 81.4, 70.3, 87.4, 91.3, 45.4, 80.0, 82.3, 56.0', 'averages **79.6** and BERT-large **82.1**', r'S \cdot T = (0.5,\ 1.0,\ 3.0,\ 0.2)', r'(2)(0.9) + (-1)(0.2) + (0.5)(-0.1) + (1)(0.4')
says('takes about 30 minutes', 'reads Section 3.2 of the paper', 'Section 3.2 also makes', 'the loss is about 4.6', r'(0.867,\ 0.032,\ 0.101)', 'batch 16 or 32', 'reports **86.7** dev accuracy', 'RTE (2.5k)', '+1.5 F1 in ensembling and +1.3 F1', r'P^{\text{end}}_3 = 0.181', 'only 0.1 to 0.4 F1', '$$9.0 > 8.0$$', r'(0.596,\ 0.015,\ 0.327,\ 0.063)')
assert r(-log(.01), 1) == 4.6
says('Parikh et al. (2016)', '"in around 30 minutes on', '3 epoch counts = 18 runs', r'C = (0.5,\ -1,\ 2,\ 0.1)', '(82.1 + 81.4)/2', '"we only lose 0.1-0.4 F1"', 'The paper has 80.8 and 88.5', 'The famous **93.2**', 'w = (2, -1, 0.5, 1)', 'has the score $$9.0$$')
import glob, os
p.origin(['part4_heads', 'part4_math', 'part4_squad', 'part4_sst2'] + [os.path.basename(f)[:-11] for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'part4_mrpc*_stdout.txt'))])
p.says('k at question words, in all 12 layers.', 'od values: batch size 16 or 32; learning rate 5e-5, ', ' from growing without need. 0.01 is also the value fro', '.9, 72.1, 92.7, 94.9, 60.5, 86.5, 89.3 and 70.1. They ', '><summary>In the toy table, 5.8 is the largest number', ', \\qquad E \\cdot T = (2.8,\\ 0.1,\\ 1.0,\\ 1.5)', '> The headline is 93.2 test F1, the abstract', 'stem on the leaderboard had 78.0 test F1.')
p.says('> [!PAPER] Seo et al. (2017), Bidirectional Atten', 'h weight update (here 16 or 32). The **learning rate', 'st and a little strange. In 2018, no submitted system ', 'has 392k examples, RTE only 2.5k. Keep these in mind:', 'of five gold words gives F1 0.75; one shared word out ', 'ing, BERT loses only 0.1 to 0.4 F1.', 'arithmetic: $$83.1 - 78.0 = 5.1$$, the "+5.1 F1" in t', 'rning rate 5e-5, batch size 48, no TriviaQA. Result:', 'rg/abs/1810.04805) · [SQuAD 2.0](https://arxiv.org/ab')
p.says('o achieve a Dev F1 score of 91.0%".', 'side any name). Task: CoNLL-2003 NER, which comes with', 'rix} 1 & 0 & 0.5 & 0 \\\\ 0 & 1 & -0.5 &', 'BERT fine-tuning results on 11 NLP tasks". The first', ' & 0 & 0.5 & 0 \\\\ 0 & 1 & -0.5 &', 'ining, dev accuracy touched 93.5% at step 2,520. We re', ' BERT added uses "the first 400 tokens in documents, ', 'give $$P^{\\text{start}}_2 = 0.782$$ and $$P^{\\text{end}', 'script tries only the 20 best starts and the 2', ' top leaderboard ensemble\'s 91.7 gives the "+1.5". And', '{{FIG:p4_tau|SQuAD 2.0 dev F1 as the thresho', ' - 78.0 = 8.3$$. These are the "+27', 'ly BERT-large on SQuAD 2.0 (81.9 dev F1 in Table 3), s', 'rning rate 2e-5, batch size 16.')
p.says('gains only 0.4 points and STS-B (5.7k) only 0.7', 'CoLA (+8.4) and RTE (+3.7)', '2 to 5 times smaller than', 'above 0.9 by step 840', 'windows of 384 tokens', 'share 128 tokens')
assert [round(a - b, 1) for a, b in ((89.3, 88.9), (86.5, 85.8), (60.5, 52.1), (70.1, 66.4))] == [.4, .7, 8.4, 3.7]
p.says('$$C_1 = (0.9, 0.2, -0.1, 0.4)$$', '$$C_2 = (-0.3, 0.8, 0.5, -0.6)$$', '$$C_3 = (0.1, -0.7, 0.9, 0)$$', '$$C_4 = (0.4, 0.1, -0.2, -0.9)$$')
assert [round(sum(x * y for x, y in zip((2, -1, .5, 1), c)), 2) for c in ((.9, .2, -.1, .4), (-.3, .8, .5, -.6), (.1, -.7, .9, 0), (.4, .1, -.2, -.9))] == [1.95, -1.75, 1.35, -.3]
p.done()
