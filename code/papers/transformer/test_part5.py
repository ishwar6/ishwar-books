"""Part 5: batches, Adam, the warm-up, dropout, label smoothing. Usage: python test_part5.py"""
import math
from testlib import Page, rate
p = Page('5'); F = lambda x: f'{x:.6f}'
p.says('each GPU gets about 3,125', 'reads 2.5 billion', 'reads 7.5 billion'); assert 25000 / 8 == 3125 and 25000 * 100000 == 2.5e9 and 25000 * 300000 == 7.5e9
p.says(r'\times 30 = 135$$', 'about 18 to 19 passes'); assert 18 < 2500 / 135 < 19
p.says(rf'= {F(rate(4000))}$$', rf'the rate is $${F(rate(1000))}$$', f'the rate is {F(rate(100000))}', f'peaks at {F(rate(4000, 1024))}', f'the peak: {F(rate(2000))}', f'= 4$$, to {F(rate(64000))}', f'the peak is {F(rate(4000))}', rf'$$1024^{{-0.5}} = {1024 ** -.5:.5f}$$')
L = lambda q, t: -sum(a * math.log(b) for a, b in zip(t, q)); t = [.92] + [.02] * 4
p.near(L([.999] + [.00025] * 4, t), .6644, 1e-4); p.near(L(t, t), .3897, 1e-4); p.near(L([.6] + [.1] * 4, t), .6542, 1e-4)
e, V = .1, 58101; spread = -(V - 1) * e / V * math.log(e / V); floor = spread - (1 - e + e / V) * math.log(1 - e + e / V)
p.says(f'cannot go below {floor:.3f}', f'costs about {spread:.2f} alone', f'0.1/58,101 = {e / V:.7f}')
s = -(.9 + .1 / 13) * math.log(.9 + .1 / 13) - 12 * .1 / 13 * math.log(.1 / 13); p.says(f'the floor is {s:.3f}')
p.says(r'0.8 + 0.2/10 = 0.82', r'0.82 + 9 \times 0.02 = 1', f'1.0 / 2.24 = {1 / 2.24:.3f}', '1.56', '2.76', '1.07 by step 300', '1.34 at step 400', 'the losses are 0.395 and 0.474', '491')
p.says('300,000 × 1.0 seconds = 300,000 seconds = 3.47 days', r'$$\sqrt{d_{\text{model}}}$$, here 8', 'one is unsure (0.6)')
import json
C = json.load(open(__file__.replace('test_part5.py', 'results/part5_checks.json')))
p.says(f"true peaks are {C['peak_0.999'][0]:.3f} at step {C['peak_0.999'][1]}, and {C['peak_0.98'][0]:.3f} at step {C['peak_0.98'][1]}", f"four batches with {sum(C['pack'][0])} padding", 'sorting alone saves 14 of them', 'needs 176 places')
assert sum(C['pack'][0]) - sum(C['pack'][1]) == 14 and 8 * 22 == 176 and 3.5 * 24 == 84
p.says(f'0.00025 is −{-math.log(.00025):.3f}', f'= {-.08 * math.log(.00025):.4f}$$', f'= {-.92 * math.log(.999):.4f}$$', f'is {12 * 3600 / 100000:.3f} seconds per step', f'e^{{0.184}} = {math.exp(.184):.2f}')
s, b = C['small start'], C['the same start, embeddings x 8']
p.says(f'{s[2]} of the 500 had also', f'Of the {500 - s[2]} that had not', f'got {s[1] - s[3]} right, or {100 * (s[1] - s[3]) / (500 - s[2]):.1f}%', f'just {b[1]} of 500 right'); assert s[1] == 491
p.near(math.sqrt(160), 12.65, 5e-3); assert (512 / 64) * (4000 / 200) == 160
assert 25000 * 100000 == 2.5e9; p.says('the base model reads 2.5 billion source tokens', 'a sudden jump to 10.0', 'correct prediction is 0.0010, and the smoothed loss is 0.6644')
p.done(160, '12.65', 154, 346, 338, '97.7', '48', 212, 213, f"{C['peak_0.999'][0]:.3f}", f"{C['peak_0.98'][0]:.3f}", '8.294', '0.6635', '0.0009', '0.432', 176, 84, '7.5', 135, '1.07', '1.34', *(F(rate(*a)) for a in [(4000,), (1000,), (2000,), (64000,), (100000,), (4000, 1024)]), '0.03125', 2020, 64000, f'{spread:.2f}', V - 1, f'{e / V:.7f}', '0.474', '0.395', '0.8', '0.446')
