"""Recomputes every worked number of part1.md and looks it up in the text. usage: python test_h1.py [other copy of part1.md]"""
import itertools, json, math, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
T = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'part1.md')).read()
J = lambda n: json.load(open(os.path.join(HERE, f'results/h1_{n}.json')))
bad = []


def need(s, n=1):
    if T.count(s) < n: bad.append(f'not in the text: {s}')


def is_(a, b, what):
    if abs(a - b) > 1e-9 * max(1, abs(b)): bad.append(f'{what}: {a} is not {b}')


f = lambda w, b, x: sum(p * q for p, q in zip(w, x)) + b
# page 1: AND, the first update, OR, the forecast
need(f'$$1 + 1 - 1.5 = {f((1, 1), -1.5, (1, 1))}$$'); need(f'$$1 - 1.5 = {f((1, 1), -1.5, (1, 0))}$$')
w, b = [0, 0], 0; y = int(f(w, b, (1, 1)) > 0); e = 1 - y; w = [e, e]; b = e; need(f'the total is {f(w, b, (1, 1))}, and the answer is right'); is_(e, 1, 'error')
P = J('perceptron'); rd = P['and_rounds']; need(f'makes {rd[0][1]} mistake, then {rd[1][1]}, then {rd[2][1]} again, and in round {rd[-1][0]} it makes none'); need(f'the weights {rd[-1][2]} and {rd[-1][3]} and the bias $${rd[-1][4]}$$')
need(f"from {P['acc'][0]:.1%} to {P['acc'][100]:.1%}".replace('%', '') + ' percent'); need(f"After 50 cards it is right {P['acc'][50]:.0%} of the time")
need(f'For (0, 0) the total is −{abs(f((1, 1), -.5, (0, 0)))}'); need(f'it is {f((1, 1), -.5, (1, 0))}, and for (1, 1) it is {f((1, 1), -.5, (1, 1))}'); need(f'{10**9 // 8 // 10**6} MB')
# page 2
need('the totals are $$-0.5$$, $$0.5$$ and $$0.5$$'); need(f'gives $${f((1, 1), -.5, (1, 1))}$$, and the neuron says yes')
X = J('xor'); need(f"{X['OR_rounds']} rounds"); is_(X['XOR_rounds'], 1000, 'xor rounds'); is_(X['count'][1][1], 14, '2 inputs'); need(f"{X['count'][3][1] / X['count'][3][2]:.1%} of all tables")
grid = [v / 4 for v in range(-12, 13)]; tabs = {tuple(f((p, q), r, x) > 0 for x in itertools.product((0, 1), repeat=2)) for p in grid for q in grid for r in grid}; is_(len(tabs), 14, 'tables found on a grid')
need(f'= {20**3:,}'); is_(20 ** 6, 64_000_000, '20^6'); need('= 100$$ ways'); need(f'it fell by {1 - 55.6 / 101.6:.0%}'); need(f'got 52, or {52 / 80:.0%}')
# page 3
W = {(0, 1): 1, (0, 2): -1, (1, 2): -1}; E = lambda s: -sum(v * s[i] * s[j] for (i, j), v in W.items()); need(f'so $$E = {E((1, -1, -1))}$$'); need(f'$$E = {E((1, 1, -1))}$$'); s2 = W[0, 1] * 1 + W[1, 2] * -1; need(f'= {s2}$$, so it turns to')
p = math.exp(-1); need(f'\\approx {p:.2f}'); need(f'1 / 1.37 \\approx {1 / (1 + p):.2f}'); need(f'has $${p / (1 + p):.2f}$$')
H = J('hopfield'); is_(H['wrong'], 0, 'dots left'); is_(len(H['track']) - 1, 25, 'flips'); need('needed 25 flips'); need(f'0.15 × 1,000 = {150}'); need(f'For 100 neurons that is {15}'); is_(30 * 29 / 2, 435, 'pairs'); need('435 connections')
need('= 1.7$$'); B = J('backprop'); h, y, L, g1, g2, n1, n2, y2, L2 = B['hand']; is_(h, 2, 'h'); is_(y, 6, 'y'); is_(L, 1, 'L'); is_(2 * (y - 5) * 3, g1, 'g1'); is_(2 * (y - 5) * h, g2, 'g2')
need(f'$$2 \\cdot 3 \\cdot 1 = {g1}$$'); need(f'= 2 \\cdot 2 = {g2}$$'); need(f'= {3 - .1 * -2}. A neg'); need(f'= −{abs(.1 * (.5 - .8)):.2f}.'); w = [-1, 0, 1]
for q, o in (((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)):
    z = int(w[0] * q[0] + w[1] * q[1] + w[2] > 0); w = [w[0] + (o - z) * q[0], w[1] + (o - z) * q[1], w[2] + o - z]; need(f'| {q} | {z} | {o} | ' + ', '.join(str(v).replace('-', '−') for v in w) + ' |'); need(f'{n1} \\times {n2} = {y2}'); need(f'about {L2:.2f}'); need(f'Only {B["solved"]} of our 100'); need(f'= {2 * (12 - 5) * 3 * 2}.')
sg = lambda z: 1 / (1 + math.exp(-z)); hh = sg(0); need(f'0.25 \\cdot 1 = {2 * (3 * hh - 1) * 3 * hh * (1 - hh)}$$'); need(f'grows by {.1 * (.7 - .4):.2f}'); need('65{,}536')
need(f'{2 * (10 - 4 + 1) * (20 - 4 + 1)} different cards'); need(f'= {2 * -1 * 2}$$'); need(f'\\approx {.5 * (1 - math.tanh(1) ** 2):.2f}$$'); is_(round(.5 * (1 - .76 ** 2), 2), .21, 'factor'); is_(round(1 / (1 + math.exp(1)), 2), .27, 'on')
# page 4
need(f'\\approx {sg(2):.2f}$$'); need(f'only {.99**100:.0%} is left')
need(f'\\approx {math.tanh(.5 * .8 + .6):.2f}$$'); need(f'{1.1**100:,.0f} times'); need(f'about {.5**10:.3f}'); need(f'about {.5**20:.6f}'); need(f'about {.9**100:.5f}'); need(f'0.3 = {.5 * .8 + .3:.1f}$$'); need(f'= {.25 * 2 + .5 * .4}.'); is_(.25 * 4, 1, 'slope')
need(f'grew {1000 // 50} times')
if os.path.exists(os.path.join(HERE, 'results/h1_vanish.json')):
    V = J('vanish'); import numpy as np
    for k, T_ in (('RNN', 50), ('LSTM', 50), ('RNN', 100), ('LSTM', 100)): need(f"{np.mean(V['acc'][k][V['lags'].index(T_)]):.0%}")
    need(f"about {V['signal']['LSTM'][49]:.0%} is left"); is_(float(V['signal']['RNN'][49] < 1e-13), 1, 'one part in ten trillion')
print('\n'.join(bad) or 'all worked numbers agree with the text'); sys.exit(bool(bad))
