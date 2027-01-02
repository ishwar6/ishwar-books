"""Checks the equations and numbers of Part 2. Usage: python test_part2.py"""
from math import erf, exp, sqrt, tanh, pi
from testlib import Page
p = Page('2'); says = p.says; r = lambda x, d=3: round(x, d)
s = 1 + exp(1.5) + exp(1); assert (r(exp(1.5)), r(exp(1)), f'{s:.3f}', r(1 / s), r(exp(1.5) / s), r(exp(1) / s)) == (4.482, 2.718, '8.200', .122, .547, .331); says(r'\frac{1}{1 + 4.482 + 2.718} = \frac{1}{8.200} = 0.122', '= 0.547', '= 0.331')
phi = lambda x: (1 + erf(x / sqrt(2))) / 2; g = lambda x: x / 2 * (1 + tanh(sqrt(2 / pi) * (x + .044715 * x ** 3)))
assert (r(phi(-.5), 4), r(phi(.5), 4), r(-.5 * phi(-.5), 4), r(.5 * phi(.5))) == (.3085, .6915, -.1543, .346) and abs(g(.5) - .5 * phi(.5)) < 2e-4
says(r'-0.5 \times 0.3085 = -0.1543', r'0.5 \times 0.6915 = 0.346', '0.044715')
def count(L, H, V=30522): return V * H + 512 * H + 2 * H + 2 * H + L * (12 * H * H + 13 * H) + H * H + H
assert count(12, 768) == 109482240 and count(24, 1024) == 335141888; says('109,482,240', '335,141,888', '109.5 → 110, 335.1 → 340')
ffn, att, emb = 12 * (8 * 768 ** 2 + 5 * 768), 12 * (4 * 768 ** 2 + 4 * 768), (30522 + 512 + 2 + 2) * 768
assert (r(ffn / 1e6, 2), r(att / 1e6, 2), r(emb / 1e6, 2)) == (56.67, 28.35, 23.84); says('56.67 million', '28.35 million', '23.84 million')
assert 12 * 1024 ** 2 == 12582912 and 13 * 1024 == 13312 and 12582912 + 13312 == 12596224; says('12{,}582{,}912 + 13{,}312 = 12{,}596{,}224')
assert r(30522 * 768 / 1e6, 1) == 23.4; says('23.4 million')
assert r((.021 + .0185) / .0517) == .764; says('0.0517 = 0.764')
v = [2, 2, 0]; mu = sum(v) / 3; sd = sqrt(sum((x - mu) ** 2 for x in v) / 3); assert [r(x) for x in (mu, 2 - mu, -mu, (2 - mu) ** 2, mu ** 2, sd)] == [1.333, .667, -1.333, .444, 1.778, .943] and [r((x - mu) / sd) for x in v] == [.707, .707, -1.414]
says(r'(0.444 + 0.444 + 1.778)/3} = 0.943', '(0.707, 0.707, -1.414)', '$$1.333$$', '$$0.667$$')
V, H, P, L = 40478, 768, 512, 12; gpt = V * H + P * H + L * (12 * H * H + 13 * H); assert r(gpt / 1e6, 1) == 116.5; says('116.5 million', '40,478')
says('0 to 511', '512 to 599', 'token 513')
says('| BERT-large | 24 | 1,024 | 16 | 64 | 4,096 | 340M |', '| 12 | 64 | 3,072 | 110M |', '$$A = 12$$. **BERT-large**: $$L = 24$$, $$H = 1{,}024$$, $$A = 16$$' if '$$H = 1{,}024$$, $$A = 16$$' in p.s else '$$A = 12$$. **BERT-large**: $$L = 24$$', '512 / 8 = 64', 'turns −0.5 into 0', '10 tokens, not the 11 drawn')
says('| BERT-base | 12 | 768 | 12 |', 'one key takes 0.53', 'the last 10% of pre-training used length 512')
says('(L=24, H=1024, A=16, 340M', '(Wu et al., 2016')
p.every(r'\$\$A = (\d+)\$\$', '12', '16')
p.origin(['part2', 'part2_math'])
p.says(' 6 layers, a hidden size of 512 and 8 heads, and you ', '=101, `[SEP]`=102, `[MASK]`=103.', 's}$$ is the position table, 512 rows of 768 numbers;')
p.says('> - **BERT-base**: $$L = 12$$, $$H = 768$$, $$A =', 'Two sizes: **BERT-base** (L=12, H=768, A=12, 110M pa', " the model's own layer is $$8.34 \\times 10^{-7}$$, the", ' W^K, W^V$$ of $$768 \\times 64$$, and joins their ou', ' (n × 768) times W_Q (768 × 64) gives Q (n × 64); th', 'The paper cites Wu et al. (2016) for WordPiece. Their', 'stances from the mean are $$0.667$$, $$0.667$$ and $$-1', 'd the green one is the sum, 1.522 long. Press "LayerNor')
p.says('go up through 12 identical layers (eac', 'ext{head}_i$$ is $$n \\times 64$$, the concatenation ', 'APER] Hendrycks and Gimpel (2016), Gaussian Error Line', 'welve heads, each producing 64 numbers per token, ar', '| `##` + one character | 997 | `##s` `##a` `##e` …', 'tting some numbers to zero (10% of them in BERT) so ')
p.says('(0.453, 0.878)'); assert [round(.122 + .331, 3), round(.547 + .331, 3)] == [.453, .878]
p.done()
