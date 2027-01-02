"""Checks the equations and numbers of Part 1. Usage: python test_part1.py"""
from math import exp, log
from testlib import Page, load
p = Page('1'); says = p.says; m = load('part1_math')
sig = lambda z: 1 / (1 + exp(-z)); r = lambda x, d=3: round(x, d)
assert 768 * 3 + 3 == 2307 and r(100 * 2307 / 110e6, 4) == .0021; says('= 2{,}307$$', '/ 110{,}000{,}000', r'0.0021\%')
assert r(80.5 - 72.8, 1) == 7.7 and r(770 / 72.8, 1) == 10.6; says(r'10.6\%')
L = [-log(x) for x in (.5, .1, .2)]; assert [r(x) for x in L] == [.693, 2.303, 1.609] and r(sum(L)) == 4.605 and r(sum(L) / 3) == 1.535 and r(exp(1.535), 2) == 4.64
says('-0.693 - 2.303 - 1.609 = -4.605', '4.605 / 3 = 1.535', 'e^{1.535} = 4.64')
a, b = exp(.770), exp(-.374); assert (r(a), r(b), r(a / (a + b)), r(b / (a + b)), r(a + b)) == (2.160, .688, .758, .242, 2.848); says(r'\frac{2.160}{2.160 + 0.688} = 0.758', r'\frac{0.688}{2.848} = 0.242')
assert 128 * 129 // 2 == 8256 and 128 ** 2 == 16384 and 16384 - 8256 == 8128 and r(100 * 8128 / 16384, 1) == 49.6; says(r'128 \times 129 / 2', '= 8{,}256', '= 16{,}384', '8{,}128', '49.6%')
assert r(-log(.901)) == .104 and r(-log(.0008), 2) == 7.13; says(r'-\ln 0.901 = 0.104', r'-\ln 0.0008 = 7.13')
L = [-log(x) for x in (.5, .25, .01)]; assert [r(x) for x in L] == [.693, 1.386, 4.605] and r(sum(L)) == 6.685 and r(sum(L) / 3) == 2.228 and round(100 * L[2] / sum(L)) == 69; says('6.684 / 3 = 2.228', '69% of the sum', '$$1.386$$')
assert (r(sig(2)), r(sig(1)), r(log(sig(2))), r(log(sig(1)))) == (.881, .731, -.127, -.313) and r(log(sig(2)) + log(sig(1)), 2) == -.44 and r(2 * log(sig(2)), 2) == -.25; says(r'\log 0.881 + \log 0.731 = -0.127 - 0.313 = -0.440', '$$-0.254$$')
assert r(sig(-1)) == .269 and r(log(sig(-1))) == -1.313; says(r'\log 0.269 = -1.313')
assert r(8 / 9) == .889; says('8 / 9 = 0.889')
c = load('part2')  # the similarities of "bank" were measured with the scripts of Part 2
says('0.747', '0.786', '0.432 to 0.479')
import os
t = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'part2_stdout.txt')).read()
for n in ('0.747', '0.786', '0.432', '0.479', '0.477', '0.458'): assert n in t, n
says('GLUE', '80.5', '86.7', '93.2', '83.1', 'from zero' if 'from zero' in p.s else 'BERT')
says('NAACL 2019', '86.7% accuracy | +4.6 points', 'probability of only 0.033', 'chance of 0.033', '"kid" got only 0.00004', '(difference 0.0)', '0 gives 0.5', 'Then 12 layers', '1.2 million labelled photos', '3.3 billion words')
says('posted to arXiv in October 2018', '(12 or 24 of them)', '"7.7% point absolute', r'2.2 \times 10^{-15}', 'left side only: 0.5, 0.1 and 0.2', '1706.03762) | 2017 |', '1511.01432) | 2015 |', '1801.06146) | 2018 |', '1802.05365) | 2018 |', '1310.4546) | 2013 |', '1506.06726) | 2015 |', '1708.00107) | 2017 |', 'text as 3.3 billion words')
says('averaged | 80.5 | +7.7 points', 'D14-1162/) | 2014 |', 'feature-based model of 2018', 'Deng et al., 2009')
p.origin(['part1', 'part1_math'], others={440, 550,   # the sizes of the two downloads, in MB
                                          2.718})
p.says('**, with GLUE at **80.5** (+7.7 points) and SQuAD v1.', 'the right words the chances 0.5, 0.25 and 0.01. What ', 'amous methods are word2vec (2013) and GloVe (2014).', 'ally the same vector. After 12 layers of looking at ', '3 and 6, so the cosine is $$18/18 = 1$$. The vectors')
p.says('ment": the score went up by 7.7 **points**, here from', '> A 2018 model by Radford et a', 'lity of the whole sentence, 2.2 × 10⁻¹⁵.}}', 'as 128 tokens. How many squa', 'text has 128 tokens. How many squa', 'the dog.", it gave "smiles" 0.0008, so the loss is $$-\\l', ' $$0.693$$, $$1.386$$ and $$4.605$$. Their average is $', 'small experiment. Then [the 80/10/10 rule](bert-the-', '"left and right context" in 2013: a small window on bo', 'directional". Fedus et al. (2018) used the Cloze task ', '. Howard and Ruder (ULMFiT, 2018) showed this for text')
p.says('a question in a paragraph | 93.2 Test F1 | +1.5 points', 'tests separately in Section 5.3 ([frozen features](be', 'It is 7.7 **points** better. In', ' BERT is a model with about 110 million weights in it', ' layer 1, averaged over its 12 heads, on "[CLS] the ', '_understanding_paper.pdf) | 2018 | a left-to-right Tra', 'the whole sentence (Section 3.1 says so explicitly).', "ion labelled photos; BERT's 3.3 billion words of unla")
p.done()
