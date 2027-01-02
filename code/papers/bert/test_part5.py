"""Checks the equations and numbers of Part 5. Usage: python test_part5.py"""
from math import exp, log
from testlib import Page, load
p = Page('5'); says = p.says; r = lambda x, d=3: round(x, d)
T = {'base': [84.4, 88.4, 86.7, 92.7, 88.5], 'nonsp': [83.9, 84.9, 86.5, 92.6, 87.9], 'ltr': [82.1, 84.3, 77.5, 92.1, 77.8], 'lstm': [82.1, 84.1, 75.7, 91.6, 84.9]}   # Table 5
d = lambda a, b: [r(x - y, 1) for x, y in zip(T[a], T[b])]
assert d('base', 'nonsp') == [.5, 3.5, .2, .1, .6] and d('nonsp', 'ltr')[2::2] == [9.0, 10.1] and d('base', 'ltr')[2::2] == [9.2, 10.7] and d('lstm', 'ltr')[4] == 7.1 and d('base', 'lstm')[4] == 3.6 and round(100 * 10.1 / 10.7) == 94
says('88.5 - 77.8 = 10.7', '94%', '**9.0** points on MRPC and **10.1**', '**7.1** points (77.8 to 84.9)', '9.2 points on MRPC (77.5 versus 86.7) and 10.7 on SQuAD', '3.5 points on QNLI')
assert 2 * 335141888 == 670283776 and r(261 / 133, 2) == 1.96 and r(2 * 109.48, 1) == 219.0; says('670{,}283{,}776', '2,048', '1.96 times', '219.0M parameters and 261 ms', '109.5M and 133 ms')
assert r((0.0423 + 2.0222 + 1.7022) / 3, 4) == 1.2556 and r((0.8666 + 7.3912 + 2.8526) / 3, 4) in (3.7035, 3.7034); says('1.2556 nats', '3.7035 -> perplexity 40.59', "GPT-2's 40.59")
assert .25 * 2 == .5 and .75 * 2 * 2 == 3; says('(0.5, 3)')
n = lambda L, H: 30522 * H + 516 * H + L * (12 * H * H + 13 * H) + H * H + H
assert r(n(3, 768) / 1e6, 1) == 45.7 and r(n(24, 1024) / 1e6, 1) == 335.1 and n(6, 768) == 66955008 and 12 * 768 ** 2 == 7077888 and 13 * 768 == 9984; says('45.7 to 335.1 million', '7{,}077{,}888 + 9{,}984 = 7{,}087{,}872', '(66,955,008)')
L = [-log(x) for x in (.5, .25, .125)]; assert [r(x) for x in L] == [.693, 1.386, 2.079] and r(exp(sum(L) / 3), 6) == 4; says('$$0.125$$', '$$0.693$$', '$$2.079$$', '= 4$$')
says('**213 million**', '1.13 bits', '**235M**', '219M at inference', '37,000')   # Vaswani et al., Table 3 and §5.1; Al-Rfou et al., Table 1
says('14.93%', '80.2%, 10.1% and 9.6%', '7.36', '3.99')
assert round(37000 * 1024 / 1e6) == 38 and 9 * 4096 + 9 == 36873; says('38M', '= 36{,}873$$')
paper, ours = [91.0, 95.6, 94.9, 95.9, 96.1, 95.5], load('part5_ner')
says('about 5 to 8.3 points lower', '82.66', '91.17', '(90.49)', '(90.37)', '89.60 to 91.28', '14,041')
assert r(90.49 - 90.37, 2) == .12; says('0.12 points')
assert .15 * 1_000_000 == 150000 and r(1 / .15, 2) == 6.67 and 256 * 512 == 131072; says('150{,}000', '6.67 times fewer', 'From 500,000 to 1,000,000', '131,072')
assert r(84.4 - 83.6, 1) == .8 and r(95.4 - 94.8, 1) == .6 and r(94.9 - 94.0, 1) == .9; says('**0.8** points (83.6 to 84.4)', '**0.6** (94.8 to 95.4)', '**0.9** (94.0 to 94.9)')
says('Section 5.1 is the evidence', '(12, 768, 12) is BERT-base', '**BERT-base is 109.5M**', 'follows the paper: 15% of the tokens', 'CoNLL-2003 named entity', '14.17M weights', 'predicts 15% of tokens (19,661 per batch)', 'only 15% of the words get a prediction, so 85%')
assert round(.15 * 131072) == 19661
says('really drops (**3.5** points), but MNLI drops **0.5**', '(0.2 and 0.1)', r'(0.25 \times (1, 0) + 0.75 \times (0, 2))', '(77.8 versus 88.5)', '3 heads have 256 each and 12 heads have 64', 'in Section 5.3 does not use one')
says('80/10/10')
p.origin(['part5', 'part5_math', 'part5_ner'])
p.says('I drops **0.5** and SQuAD **0.6**, and MRPC and SST-2', 'ning. The result is still **3.6** points below BERT-b', 't reads both ways wins back 7.1 points on SQuAD. It s', 'This is the "L=6, H=1024, A=16" in the BERT paper. T', 't they found anywhere is (L=64, H=512, A=2) with 235', 'per direction (768 in total, our reading', 'only 0.12 points, and the three', '- The second-to-last layer (95.6) beats the last one (', 'orst: 94.0 against 94.9 for 80/10/10.', 're-training? "Yes": "almost 1.0% additional accuracy ')
p.says('sentence prediction takes $$0.6$$ of it and the direc', '** Without them, MRPC loses 9.0 points and SQuAD 10.1', 'ts on QNLI, but only 0.1 to 0.6 on the other four tas', 'What it says:** the Section 5.1 ablations show "that ', ' tasks presented in Section 3.1 account for the major', 'r** of them and still loses 9.2 points on MRPC and 10', 'ou Need* is (L=6, H=1024, A=16) with "100M parameter', '0.2%, 10.1% and 9.6%. And a pe', '{{FIG:p5_bio|A real CoNLL-2003 dev sentence (#99), "', 'rg/abs/1810.04805) · [CoNLL-2003](https://arxiv.org/ab', 'he tags come from the CoNLL-2003 data format, describe', 'r and one after each of its 12 layers. This page rea', ' them **96.1**. Summing all 12 layers (95.5) is wors', '3. **80 / 0 / 20:** 84.1, 95.2, 94.6. Random replace')
p.says('ly on QNLI, MNLI, and SQuAD 1.1." And comparing No NS', 'e cannot tell how much of a 0.5-point gap is noise. L', 'ERT mixes both sides in all 12 layers during pre-tra', ', the others down by 0.2 to 1.8 points). A possible r', '8M of its 45.7M parameters (52%) are embeddings: the', 'word gives O O I-PER (score 6.7), which breaks the ru', 'rd here: another system had 93.1 on the test set, and ', '- **96.1 versus 96.4:** the best frozen ch', "RT's recipe):** 84.2, 95.4, 94.9. The best NER scores ", 'ASK]`):** MNLI is fine with 84.3. But feature-based NE', "84.4. BERT's own recipe has 84.2. The gap is too small", '80% become `[MASK]`, 10% a random token, and ', "K]` and 20% unchanged, with 84.4. BERT's own recipe ha", 'BERT chooses 15% of the tokens. Of th')
p.says('bring 3.9 to 5.1 points more', 'rises from 77.9 to 84.4', 'to 86.6 for BERT-large', 'before step 100,000', '90% of the steps used 128 tokens')
assert round(94.9 - 91.0, 1) == 3.9 and round(96.1 - 91.0, 1) == 5.1
p.done()
