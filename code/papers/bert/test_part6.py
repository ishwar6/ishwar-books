"""Checks the equations and numbers of Part 6. Usage: python test_part6.py"""
from math import ceil, log
from testlib import Page
p = Page('6'); says = p.says; r = lambda x, d=3: round(x, d)
t, s = (.7, .2, .1), (.5, .3, .2); parts = [-a * log(b) for a, b in zip(t, s)]; H = -sum(a * log(a) for a in t)
assert r(-log(.5)) == .693 and [r(x) for x in parts] == [.485, .241, .161] and r(sum(parts)) == .887 and r(H) == .802 and r(.887 - .802) == .085; says('= 0.693$$', '= 0.485 + 0.241 + 0.161 = 0.887', '$$0.802$$', '= 0.085$$')
assert 30000 * 1024 == 30720000 and 30000 * 128 + 128 * 1024 == 3971072 and r(30720000 / 3971072, 1) == 7.7; says('30{,}720{,}000', '3{,}971{,}072', '7.7 times fewer')
assert 10000 * 9999 // 2 == 49995000 and 2000 * 500 == 1000000 and 8192 // 512 == 16; says(r'10{,}000 \times 9{,}999 / 2', '1{,}000{,}000', '2{,}500', '16 times more')
says('94.6 F1 on SQuAD 1.1 and 88.7 on SQuAD 2.0')            # SpanBERT, abstract
says('18M versus 334M', '18x fewer')                             # ALBERT, §4.2
says('by 40%, while retaining 97%', '60% faster')                # DistilBERT, abstract
says('160GB', '16GB')                                            # RoBERTa, §3.2 and §5
says('native 8192 sequence length', '8,192 tokens')              # ModernBERT, abstract
k = lambda N: 1 + ceil((N - 510) / 382); assert k(720) == 2 and k(1274) == 3 and 722 - 512 == 210 == 720 - 510; says('= 1 + \\lceil 210 / 382 \\rceil = 2', '(1{,}274 - 510) / 382', '= 3$$', 'last 210 tokens')
a, b = 1e6 * 256 * (.9 * 128 + .1 * 512), 1e6 * 131072; assert r(a / 1e9, 1) == 42.6 and round(b / 1e9) == 131 and round(a / 3.3e9) == 13 and round(b / 3.3e9) == 40; says('42.6 billion tokens, roughly 13 passes', '131 billion tokens', '≈ 40')
assert 16 * 4 == 64 and 64 * 4 == 256; says('64 chip-days', '256 chip-days')
says('marks only up to 511', 'more than 0.9995', '0.979', '0.873', '0.851', '90.3' if '90.3' in p.s else '0.609')
assert r(88.5 - 77.8, 1) == 10.7 and 2 * 1024 == 2048; says('2,048 in total', '88.4 to 84.9', 'instead of 500,000', '82.1 for BERT-large, 79.6 for BERT-base and 75.1 for GPT')
says('GLUE: 80.5 (+7.7 points)', '86.7% (+4.6)', 'F1 93.2 (+1.5)', 'F1 83.1 (+5.1)', '86.3, which is 27.1 points over ESIM+ELMo and 8.3 over GPT')
says('BERT model by 40%', 'August 2019', 'not only 15%', 'about 50 million', '16 chips for 4 days is 64', '64 chips for 4 days is 256', 'choose 15% of the tokens')
says('s = (0.5, 0.3, 0.2)', r'0.1 \ln 0.2)', '40% smaller, 60% faster, and 97%', 'being 60% faster', 'Where do the 50 million', '128-token sequences for 90%')
says(r'-(0.7 \ln 0.5 + 0.2 \ln 0.3', 'only at the chosen 15%', '(0.776 to 0.951)', 'June 2020', 'for the last 10%', 'batch size 16 or 32')
p.every(r'(\d+)% faster', '60')
p.says('the direction costs 9.0 and 10.1 points', '(86.5 and 87.9)', 'MRPC has 77.5 and SQuAD 77.8', 'scores 10.1 points less', '510 - 128 = 382', 'lowest related pair has 0.672, and the highest unrelated pair 0.598')
assert round(86.5 - 77.5, 1) == 9.0 and round(87.9 - 77.8, 1) == 10.1 and 510 - 128 == 382
p.origin(['part6', 'part6_math'])
p.says(' BERT\'s data was duplicated 10 times "so that each s', 'ne-tuning is cheap. Section 3.2 says every result in ', 'ration (16 TPU chips total)", BE', 'SEP] and a [MASK]. 2: three 768-number vectors per to')
p.says('del by 40%, while retaining 97% of its language unde', 'del by 40%, while retaining 97% of its language unde', 'on inference computations (~65 hours)". SBERT produc', ' (3, 4) and (4, 3) have cos 0.96. Real, in 768-D: the ', 'rs score between -0.064 and 0.013, related pairs betwee', 'aining signal, not only the 15% that were masked. EL', '2% of positions (80% of the 15% chosen). In real use', 'han 0.9995, not exactly 1; "0.000" means less than 0.00', 'The final model is right in 97% to 98% of the cases ', '- **80/10/10**: [The rule](bert', '. So random tokens are only 1.5% of all tokens (A.1).')
p.says('r: 40% smaller, 60% faster, 97% of the language unde', 'ds. The teacher says $$t = (0.7, 0.2, 0.1)$$ and the ', 'del by 40%, while retaining 97% of its language unde', '> Where does 50 million come from? It', 'match: XLNet, ELECTRA. Only 15% of tokens teach: ELE', 'RT-large on "16 Cloud TPUs (64 TPU chips total)", an', 'has 512 rows, and a text of 722 tokens gives an error', 'encoder. BERT-base has L=12 layers, H=768, A=12 h', 'tead of 500,000 add "almost 1.0%" on MNLI (C.1).')
p.done()
