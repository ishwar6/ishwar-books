"""Checks each equation and number of Part 8 from scratch. Usage: python test_part8.py"""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part8.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
load = lambda n: json.load(open(os.path.join(H, 'results', f'v4_part8_{n}.json')))
up = lambda comp, comm: (comp + comm) / max(comp, comm)
assert up(1, 1) == 2 and up(1, .5) == 1.5 and max(up(1, x / 100) for x in range(1, 400)) <= 2; says('= 1.5$$')
# the bars of Figure 5: both printed speedups, and the waves are never faster than the limit
import v4_part8_waves as v
assert f'{v.NAIVE / v.COMET:.2f}' == '1.42' and f'{v.NAIVE / v.OURS:.2f}' == '1.92' and f'{100 * v.COMP / v.NAIVE:.1f}' == '48.3' and f'{100 * v.COMM / v.NAIVE:.1f}' == '51.7'; says('computing takes 48.3 and travel 51.7')
assert f'{100 / 51.7:.2f}' == '1.93' == f'{up(v.COMP, v.COMM):.2f}'; says('= 1.93$$'); assert abs(v.waves(1) - v.NAIVE) < 1e-9 and all(v.waves(k) >= v.COMM - 1e-9 for k in (2, 7, 50, 400))
assert (f'{v.NAIVE / v.waves(4):.2f}', f'{v.NAIVE / v.waves(32):.2f}') == ('1.63', '1.92'); assert f'{v.NAIVE / v.waves(3):.2f}' == '1.53'; says('With 3 waves we get 1.53 times', 'with 32 it is 1.92')
# the old script used one gap twice and gave 70.5 for plan (b); the drawing ends 280.91 points after its start
assert abs(v.COMET - 280.91) < .02 and abs(v.OURS - 208.47) < .02 and (f'{100 * v.COMET / v.NAIVE:.1f}', f'{100 * v.OURS / v.NAIVE:.1f}') == ('70.3', '52.2') and f'{100 / 52.2:.2f}' == '1.92'; says('end at 70.3', 'at 52.2')
# the balance: count every multiplication and addition of one expert, and every byte
def volumes(h, d): return sum(2 * h * d for _ in ('gate', 'up', 'down')), h * 1 + h * 2
for h, d, want in ((7168, 3072, 6144), (4096, 2048, 4096)): a, b = volumes(h, d); assert a / b == want == 2 * d
says('= 6{,}144', '= 4{,}096$$'); assert round(1000 / 6.144) == 163 and 6144 / 4096 == 1.5; says(r'\approx 163$$', '1.5 times as fast')
assert (.1 + .2) + .3 == 0.6000000000000001 and .1 + (.2 + .3) == .6
import numpy as np; x, y, z = np.float32([.1, .2, .3]); assert (x + y) + z == x + (y + z); says('both orders of this one give the same result')
import torch; from v4_part8_batch import same; assert same(torch.tensor([0., 1., 2.]), torch.tensor([-0., 1., 2.])) == 2 / 3   # == in the old script gave 1
assert (2 + 4) * 4 == 24 == 4 + 4 + 16; says('only 24 results')
b = load('batch'); w = b['GPU, 32 bits, 1 token']
assert all(r[0] == r[5] == 1 for r in b.values()) and b['GPU, 32 bits, 127 at once'][1] == b['GPU, 16 bits, 127 at once'][1] == 1 and f'{w[1]:.1%}' == '2.1%' and b['CPU, 32 bits, 127 at once'][1] < .5 and f"{b['GPU, 16 bits, 1 token'][1]:.1%}" == '54.1%' and f'{w[2]:.5f}' == '0.00009'; says('only 2.1%', '54.1% with 16-bit', 'about 0.00009 with 32 bits')
assert 16 * 151936 == 2430976 and abs(w[1] * 2430976 - 50598) < 1e-6; says('2{,}430{,}976', 'raw **score**')   # the share counts scores, not answers
g = max(r[2] for r in b.values()); assert f'{g:.3f}' == '0.027' and g == b['GPU, 16 bits, 1 token'][2] and sum(r[3] for r in b.values()) == 0; says('about 0.027 with 16 bits')
assert 151643 + 22 == 151665 < 151936; says('151,665 tokens', 'cuts each gate value off at 10')     # words and added tokens in Qwen's tokenizer.json
print('part 8: all equations and numbers hold')
