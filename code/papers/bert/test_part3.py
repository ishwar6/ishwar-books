"""Checks the equations and numbers of Part 3. Usage: python test_part3.py"""
from math import exp, log
from testlib import Page
p = Page('3'); says = p.says; r = lambda x, d=3: round(x, d)
s = exp(2) + exp(1) + 1; assert (r(exp(2)), r(exp(1)), r(s), r(exp(2) / s), r(-log(.665)), r(log(3))) == (7.389, 2.718, 11.107, .665, .408, 1.099); says('7.389 / 11.107 = 0.665', r'-\ln 0.665 = 0.408', r'\ln 3 = 1.099', '$$2.718$$')
assert 200 * .85 == 170 and 200 * .15 * .8 == 24 and 85 + 1.5 == 86.5; says('170 untouched', '24 [MASK]', '86.5%')
assert r(.15 * 126, 1) == 18.9 and r(19 * .8, 1) == 15.2; says(r'0.15 \times 126', '= 18.9$$', '19 \\times 0.8 = 15.2')
assert r(5.111 + 4.188) == 9.299 and r(exp(-9.299), 6) == 9.2e-5 and r(1 / (1 + exp(-9.299)), 6) in (.999908, .999909); says('= 9.299$$', '1 + 0.000092', '0.999908', '0.99885')
q = 1 / (1 + exp(-2)); assert (r(1 + exp(-2)), r(q), r(1 - q), r(-log(1 - q))) == (1.135, .881, .119, 2.127); says('1 / 1.135 = 0.881', r'-\ln 0.119 = 2.127')
step = 9.9e-5 * (0.03 / .0004 ** .5 + .01 * .5); assert r(step, 6) == .000149 and r(.5 - step, 6) == .499851; says('1.505 = 0.000149', '0.499851')
assert 1_000_000 * .9 == 900000 and abs(1e-4 * .99 - 9.9e-5) < 1e-12; says('0 to 900,000', '0 to 127', '128 to 511')
says('11,038 books', '985 million')   # Kiros et al. (2015), Table 2
says('is 0.90 (perplexity 2.5)', '(p = 0.003, loss 5.76)', '(p = 0.9986', 'probability 0.8, replaced with 0.1, or kept with 0.1', '80% [MASK], 10% random and 10% unchanged', '1.5% unchanged with a loss, and 85% untouched', r'(1 - 0.5) = 5 \times 10^{-5}')
p.every(r'(?:choose|only|chosen:?) (\d+)% of', '15', '10', '80', '85')
says('with 128 numbers per token can', "paper's 97% to 98%", '(labeled as IsNext), and 50% of the time', '(Zhu et al., 2015)', '2.16' if '2.16' in p.s else '0.90')
says('(p = 0.9986, loss 0.0014)', '10% "my dog is apple", 10% "my dog is hairy"', 'only "1.5% of all tokens (i.e., 10% of 15%)', '(20 in the README', 'The paper says 97% to 98%', 'the last 10% used 512')
p.origin(['part3_math', 'part3_mlm', 'part3_nsp', 'part3_schedule', 'part3_seeitself'])
p.says('meets real text? Next: [the 80/10/10 rule](bert-the-', '" at the output. This saves 23 million parameters an', 'ed-but-predicted. A loss on 12 + 1.5 + 1.5 = 15%; 85', '.8 predictions: 61.4 masks, 7.7 random and 7.7 unchan', 'ot in the paper, and "about 40 epochs" is its own ro')
p.says('heated its way to a loss of 0.90 on new text. The hone', ' A uniform guess (p = 3.3 × 10⁻⁵) costs 10.33; real ', 'ns give a lesson. The other 85% of tokens are only c', '<details><summary>Why keep 10% of the chosen words ', 'become `[MASK]`, $$1.9$$ become random and $', 'ontext. The unchanged word (10%) teaches that a visi', ': "The final model achieves 97%-98% accuracy on NSP.', 'he final model achieves 97%-98% accuracy on NSP." Fo', 'c{m}{\\sqrt{v} + \\epsilon} + 0.01\\, w \\right)', ' attention scores. The last 10% of steps is still ne', 'training signal in the last 10%.}}')
p.says('amaged positions. The other 85% of positions produce', 'ted. So in a typical batch, 12% of tokens are `[MASK', 'oth sides. The random word (10%) teaches that a visi', '10% of the time (3) the ', ' easy for the model: 97% to 98% right. An easy game ', 'task is easy for the model: 97% to 98% right. An eas', 'rst A.1 example and NotNext 0.99885 for the second, exact', 'Every pair scores above 0.76, and the two sentence', '(the $$n^2$$ part does grow 16-fold), but at $$n \\le', 'ying on a few huge weights. 0.01 sets how strong the p', 'p 5,000 is in the warmup: $$10^{-4} \\times 5{,}000 /', ' that is 4 times longer has 16 times as many attenti', 'Take $$m = 0.03$$ and $$v = 0.0004$$ after the averaging')
p.says('Only the chosen 15% of the tokens', '0.0001 for the next sentence and 2.1302', 'makes 3.6% mistakes', 'above 0.90 against about 0.8'); assert round(100 - 96.4, 1) == 3.6
p.done()
