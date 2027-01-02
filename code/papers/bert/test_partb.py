"""Checks the equations and numbers of the Background pages. Usage: python test_partb.py"""
from math import exp, log
import math
from testlib import Page
p = Page('b'); says = p.says; r = lambda x, d=3: round(x, d); sig = lambda z: 1 / (1 + exp(-z))
assert (r(sig(2), 2), r(-log(sig(2)), 2), r(sig(-2), 2), r(-log(sig(-2)), 2)) == (.88, .13, .12, 2.13); says(r'-\log 0.88 = 0.13', '-\\log 0.12 = 2.13')
says('2,079 to 1,059', '8,342', '36.3%', '445th')
assert r(3.04e0 / 4.59e-5, -3) == 66000 and r(.5 ** 10) == .001; says('66,000 times weaker', '100 to 300')
e = exp(2); assert r(e, 2) == 7.39 and (r(e / (e + 2), 2), r(1 / (e + 2), 2)) == (.79, .11); says('7.39 / 9.39 = 0.79')
s = 2 * exp(1) + 1; assert (r(exp(1)), r(s), r(exp(1) / s), r(1 / s)) == (2.718, 6.437, .422, .155); says('$$6.437$$', '$$0.422$$', '$$0.155$$', 'e^1 = 2.718')
assert r(80.5 - 72.8, 1) == 7.7 and (80.5 - 72.8) / (87.1 - 72.8) > .5; says('72.8', '80.5, a gain of 7.7 points', '87.1', '89.8', '(89.9 vs. 89.8)', '69.0', '70.0 to 90.3')
says('0.899', '0.787', '0.400 and 0.487')
assert 17000 / 100 == 170 and 175e9 / .1e9 == 1750 and r(10 ** -.076) == .839 and r(100 ** -.076) == .705 and round(100 * (1 - .839)) == 16; says('170 times', '1,750 times', '0.839^2 = 0.705', 'about 30%', 'about 16%', r'= 0.839 \, L(N)', '2.83 to 1.60')
says('to 300 million parameters')                                     # GPT-3 paper, §1
says('BERT-base scores 84.7 and ModernBERT-base scores 88.4', 'BERT gets 85.2 and ModernBERT gets 90.4', '(91.4)')   # ModernBERT, Table 1
assert 8192 / 128 == 64 and round(8192 ** 2 / 1e6) == 67 and r(100 * (8 * 8192 + 14 * 128) / (22 * 8192), 1) == 37.4; says('\\approx 67$$', '64 times fewer', '37.4% of the work', '8 of 22' if '8 of 22' in p.s else 'Eight of the 22')
says('over 1800 languages', '30% first, then 15%, then 5%')           # mmBERT, abstract and §3.3
says('4,096 tokens', '250M parameter footprint', '110 million downloads')   # NeoBERT, abstract and §1
says('a 400M encoder outperforms a 1B decoder', '17 million to 1 billion')   # Ettin, abstract and Table 1
assert r((3 + 9 / 32) / 12) == .273; says('(3 + 9/32)/12 = 0.273')
assert r(-log(.5)) == .693 and r(5 * .6931, 2) == 3.47 and r(10 * .6931, 2) == 6.93; says(r'-\log 0.5 = 0.693', '= 3.47$$', '6.93')
assert r(-log(.8)) == .223 and r(-5 * log(.8)) == 1.116 and r(-20 * log(.8), 2) == 4.46; says('= 0.223$$', '$$1.116$$', '$$4.46$$')
says('91.0 on GLUE and 47.7 on BEIR', '8.8 trillion', '150 million and 380 million', '4 to 1', '1.3-billion')   # UltraBERT, abstract, §1, §3
says('0.209', '6.069', '0.98', '0.15', '0.92 against 0.42', '30,522 to 50,368')
says('1948 on', '| 1997 to 2014 |', 'published in 1997')               # the years of Shannon's paper and of the LSTM paper
says('model of 2003', 'drops to 0.40 to 0.49', 'first, in 2018', 'climbed from 70.0 to 90.3', 'human performance to 1.0', 'A 2023 study', 'full stop first, at 0.98', 'trained only at 15%', '| ELMo, ULMFiT, GPT | 2018 |', '50% help search', '| Transformer | 2017 |', '| word2vec | 2013 |', '| **BERT** | **2018** |', '| LLaDA | 2025 |', '| UltraBERT | 2026 |', '| GPT-3 | 2020 |', '| T5 | 2019 |')
assert .5 ** 20 < 1e-6
says('After 20 steps it is about one millionth', 'arrives (2018)', 'In 2014 the LSTM', r'N_c \sim 8.8 \times 10^{13}', '22 layers against 12', 'A sentence has 20 tokens', 'BERT and RoBERTa used 15%')
says('"the" 1.2% of the time', 'hides 15% of the tokens', 'original rate of 15 percent', '$$t = 0.25$$', '| seq2seq + attention | 2014 |', 'mixes 5% and 50% masking', 'a sentence of 10 tokens')
p.says('With 50,000 unlabelled reviews added', 'on 10 times more data', 'the same 8,000 numbers', 'e^{-0.209} = 0.81', '6.069 means about 0.002')   # ULMFiT section 5 (50k for IMDb); seq2seq section 3.4 (8000 real numbers)
assert round(math.exp(-.209), 2) == .81 and round(math.exp(-6.069), 3) == .002
p.origin(['partb', 'partb_after'])
p.says('ep multiplies the signal by 0.5, then after 10 steps ', '. We built a plain RNN with 32 numbers in its hidden', 'ch or from word vectors. In 2018, three papers showed ', 'w on up to $$k$$ of them. A 12-layer Transformer rep', 'Two steps of ten: $$100^{-0.076} = 0.839^2 = 0.705$$.', ' loss is $$(N_c / 10N)^{0.076} = L(N) \\tim', 'step cuts the loss by about 16%, whatever the starti', 'ed that much of the gain of 2019 was better **training', 'It starts with 30%, goes to 15%, and ends with 5%.')
p.says('Wikipedia articles of about 1.7 million words. We cou', 'he real word probability 1/50 has perplexity 50.', 'st text never appear in the 1.7 million training word', 'k and a money bank 0.400 to 0.487.', '.39 / 9.39 = 0.79$$, then $$0.11$$ and $$0.11$$. The c', 'he human baseline (89.9 vs. 89.8) for the first time".', 'a single DeBERTa model with 1.5 billion parameters sc', 'UE against 89.3 for T5 with 11 billion, and "surpass', ' [!PAPER] Le Breton et al. (2025), NeoBERT: A Next-Gen', 'ayer does $$128/4{,}096 = 1/32$$ of the work of a gl', 'er. A 2023 study found that 15% is not the best rate', ' also visible: "a" got only 0.15, a guess made with al')
p.says('t{first} \\mid \\text{the}) = 0.012$$.', 's near 0, and $$\\sigma(0) = 0.5$$.', "11$$. The context vector is 79% the first word's sta", 'f 5 words and a sentence of 50 words must both be sq', ' loss is $$(N_c / 10N)^{0.076} = L(N) \\tim', 'lion parameters" (BERT), to 1.5 billion, 8 billion, 1', '> Many papers in 2019 proposed a new object', 'on, 11 billion "and finally 17 billion parameters". ', '> [!PAPER] Warner et al. (2024), ModernBERT · §2.2.2', 'true token a probability of 0.5, each term is $$-\\log', '> With $$t = 0.1$$, about one token is', 'ence; UltraBERT uses 5% and 50% together.}}', '$1.116$$. The weight is $$1/0.25 = 4$$, so the loss is')
p.done()
