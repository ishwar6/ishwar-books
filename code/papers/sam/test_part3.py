"""Checks the pages of Part 3. Usage: python test_part3.py"""
from math import cos, e, exp, log, pi, sin, sqrt
import numpy as np, os
from testlib import H, Page
p = Page('part3'); says = p.says; sg = lambda x: 1 / (1 + exp(-x))
assert round(sqrt(2), 3) == 1.414 and round(exp(sqrt(2)) / (exp(sqrt(2)) + 1), 3) == .804; says('= 0.804', '= 0.196', '(8.04, 1.96)')
assert 984320 + 5242880 + 28 * 19681760 + 4 * 19697760 + 918528 == 637026048
assert 4096 ** 2 == 16777216 and 25 * 196 ** 2 == 960400 and round(16777216 / 960400, 1) == 17.5 and 16 * 256 ** 2 == 1048576; says('16,777,216', '960,400, 17.5 times fewer', r'16 \times 256^2 = 1{,}048{,}576')
a = 2 * pi * 3 * .25; assert round(a, 3) == 4.712 and round(sin(a)) == -1 and abs(cos(a)) < 1e-9; says('= 4.712$$, so the pair is $$(-1, 0)$$')
a = 2 * pi * 3 * .12; assert round(a, 3) == 2.262 and (round(sin(a), 3), round(cos(a), 3)) == (.771, -.637); says('| 0.12 | 2.262 | (+0.771, −0.637) |')
assert (round((275 * 1.6 + .5) / 1024, 4), round((62 * 1.6 + .5) / 1024, 4)) == (.4302, .0974); says('(0.4302, 0.0974)')
c, g0 = np.array([-.1396484375, -.8052734375]), np.array([-.48265618, 1.11969697])   # the click and column 0 of G, results/part3.json
assert round(c @ g0, 4) == -.8343 and round(-.13965 * -.48266 - .80527 * 1.1197, 4) == -.8343 and round(sin(2 * pi * (c @ g0)), 3) == .863 and round(np.hypot(*g0), 4) == 1.2193 and round(512 / np.hypot(*g0)) == 420
says('(-0.13965)(-0.48266) + (-0.80527)(1.11970) = -0.8343', '= 1.2193$$, and the wave is about 420 pixels')
assert np.allclose(np.array([.8630992, .8814449, .0953121]) + [-.2001459, -.1183731, -.2014523], [.6630, .7631, -.1061], atol=6e-5); says('(0.8631, 0.8814, 0.0953)', '(-0.2001, -0.1184, -0.2015)', '(0.6630, 0.7631, -0.1061)')
assert 6476 - 256 == 6220 and 2 * (4 + 16) == 40 and round(278.54401 * .1090312 - 194.53011 * -.1453969 + 191.3317 * .1392012) == 85
assert 256 + 1024 + 256 + 256 + 4684 == 6476
w, f, g = np.array([2, -1, .5]), np.array([.3, .2, .4]), np.array([-.1, .5, 0]); assert round(w @ f, 3) == .6 and round(sg(.6), 3) == .646; says('0.6 - 0.2 + 0.2 = 0.6', '0.646')
assert round(np.array([-2, 1, .5]) @ f, 3) == -.2 and round(np.array([-2, 1, .5]) @ g, 3) == .7 and round(sg(.5), 3) == .622; says('-0.6 + 0.2 + 0.2 = -0.2', '0.2 + 0.5 + 0 = 0.7', '0.622')
A = np.load(os.path.join(H, 'results', 'part3_attention.npy')).max(1); assert round(float(A[3]), 3) == .217 and round(float(A[4]), 3) == .023; says('up to 0.217', 'only 0.023')
fl = lambda al, pt: al * (1 - pt) ** 2 * -log(pt)
assert [round(x, 5) for x in (fl(.25, .9), fl(.25, .3), fl(.75, .4))] == [.00026, .14749, .2474]; says('= 0.00026', '= 0.14749', '= 0.24740')
assert round(fl(.25, .3) / fl(.25, .9), -1) == 560 and round(log(.3) / log(.9)) == 11 and round(fl(.75, .9), 4) == .0008; says('11 times the easy one', 'about 560 times', '= 0.0008$$')
assert round(4 / 5.1, 4) == .7843 and round(1 - 5.2 / 5.7, 4) == .0877 and round(848 / 897, 3) == .945; says('= 0.7843', '0.2157', '0.0877', '= 0.945')
assert round(5960 / 3.62, -1) == 1650 and round(100 * 3.62 / 5960, 2) == .06; says('1,650', '0.06%')
assert round(11e6 / 256) == 42969 and round(90000 / 42969, 2) == 2.09 and round(.8 ** -32, -1) == 1260; says(r'\approx 42{,}969', '2.09 passes', 'about 1,260 times')
assert round(100 / 150, 3) == .667; says(r'2 \times 50 / (50 + 100) = 0.667')
assert round((.980 - .009) ** 2, 2) == .94; says('with "the ear" is only 0.009', 'sizes behind these counts: width 256')
says('DETR [14] and MaskFormer [20]', 'a pixel is (0.5, 0.5, 0)')
p.done(4.712, .0004, 4.06, 19.7, 139.5, 194.5, .217, .023, .105, .59, 10.8, 20.64, 2.6, .0877, 1650, 8e-5, 8e-6, 1260, 11e6, 42969, 1.07, 2026, .13965, .48266, .80527, 1.1197, 512, 1.2193, 420, .8631, .8814, .0953, .2001, .1184, .2015, .7631, .1061, .663, 6220, .667)
