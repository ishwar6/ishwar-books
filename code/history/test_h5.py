"""Recomputes every worked number of source part 5 and checks that the text prints it. Usage: python test_h5.py [file]"""
import json, math, os, re, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); T = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, 'part5.md')).read()
res = lambda n: json.load(open(os.path.join(H, 'results', n + '.json'))); bad = []; n = 0
def has(*s):
    global n
    for x in s:
        n += 1
        if x not in T: bad.append(x)
f = lambda v, d=2: f'{v:.{d}f}'
# returns, corridor
has(f'0.81 \\times 1 = {.9 ** 2:.2f}$$', f'$$1 / (1 - 0.9) = {1 / (1 - .9):.0f}$$', '$$0.9 \\times 0.9 \\times 1 = 0.81$$')
A = np.eye(3); b = np.array([-.5, 0, .5])                             # random policy: V = b + 0.45 (left + right)
for i in range(3):
    for j in (i - 1, i + 1):
        if 0 <= j < 3: A[i, j] -= .45
V = np.linalg.solve(A, b); assert np.allclose(V, [-.5, 0, .5]); has('= 0.5$$. Our script solves all three cells: $$-0.5$$, 0 and 0.5')
v = np.zeros(5); seen = []
for _ in range(6):
    w = v.copy()
    for s in (1, 2, 3): w[s] = max((1 if s + d == 4 else -1 if s + d == 0 else 0) + .9 * (v[s + d] if 0 < s + d < 4 else 0) for d in (-1, 1))
    seen.append(w[1:4].round(4).tolist()); v = w
assert seen[0][2] == 1 and seen[1][1] == .9 and seen[2][0] == .81 and seen[2] == seen[3]
has('first sweep sets $$V(3) = 1$$', 'second sweep sets $$V(2) = 0.9$$', 'third sets $$V(1) = 0.81$$')
# matchboxes
m = res('h5_menace'); R, P = m['random'], m['perfect']; pc = lambda v: f'{100 * v:.1f}'
has(f"and ours give {m['boxes']}", f"{m['perfect_empty']} of 200 machines had no beads", f'from {pc(P[0][4])}% in the first {P[0][1]} games to {pc(P[-1][4])}% in the last {P[-1][1] - P[-1][0] + 1}'); assert all(r[2] == 0 for r in P)
# bandits
rng = np.random.default_rng(0)
ucb = lambda q, k, t=100: (q, math.sqrt(math.log(t) / k))
for q, k in ((.60, 90), (.40, 10)): has(f'$${q:.2f} + {f(ucb(q, k)[1], 4)} = {f(sum(ucb(q, k)), 4)}$$')
old = open(os.path.join(H, '../writings/history/results/rl_history_stdout.txt')).read()
for x in ('0.5155', '0.5815', '0.0078', '0.1140', '0.0711', '0.929', '0.934'): has(x); assert x in old, x
# pole
p = res('h5_pole'); C = p['actor + critic']; has(f"{C['still']} of the 20 runs, the program had not used up", f"both drop the pole after {f(C['curve'][0] * .02, 1)} seconds"); assert abs(500000 * .02 / 3600 - 2.8) < .03 and abs(C['curve'][99] * .02 / 60 - 29) < .5 and p['actor alone']['curve'][99] * .02 < .6 and p['actor alone']['still'] == 0
# TD, Q
V3 = .5 * (1 + .9 * 0 - 0); d2 = 0 + .9 * V3; has(f'$$V(3)$$ becomes {V3}', f'= {d2:.2f}$$, so $$V(2)$$ becomes {.5 * d2:.3f}', f'$$0 + 0.9 \\times 0.5 - 0.8 = {.9 * .5 - .8:.2f}$$', '$$Q(2, \\text{right})$$ to 0.225')
# REINFORCE
s = lambda a: math.exp(a) / (math.exp(a) + math.exp(-a)); has(f'from 0.5 to {f(s(.05), 3)}. Here', f'moves to {f(s(.025), 4)}', f'same {f(s(.025), 4)}'); has(f'$$0 + 0.9 \\times 0.81 - 0.5 = {.9 * .81 - .5:.3f}$$')
# DQN, PPO
y = .5 + .9 * 1.4; has(f'= {f(y)}$$. The loss is $$({f(y)} - 1.2)^2 = {f((y - 1.2) ** 2, 4)}$$', f'$$1 + 0.9 \\times 0.7 = {1 + .9 * .7:.2f}$$', f'$$0.30 / 0.20 = {.3 / .2:.1f}$$')
L = lambda r, a, e=.2: min(r * a, min(max(r, 1 - e), 1 + e) * a); assert L(1.5, 1) == 1.2 and L(.5, 1) == .5 and L(1.5, -1) == -1.5 and L(1.3, 1) == 1.2 and L(1.3, -1) == -1.3
has('| $$+1$$ | 1.5 | 1.5 | 1.2 | **1.2** |', '| $$+1$$ | 0.5 | 0.5 | 0.8 | **0.5** |', f'# {4/12:.2f}, the chance', f'# {7/15:.2f}, after a win', f'fall to {3/11:.2f}', f'= {s(.05):.3f}$$', 'The smaller of 1.3 and 1.2 is 1.2', 'the smaller one is $$-1.3$$'); assert abs(50e6 / 60 / 86400 * 4 - 38) < 1; has('50 million steps of four frames in each game, about 38 days', f'$$0.2 + 0.9 \\times 0.95 \\times 0.5 = {.2 + .9 * .95 * .5:.4f}$$', f'$$0.9 \\times 0.5 = {.9 * .5:.2f}$$', f'$$0.9 \\times 1 = {.9:.1f}$$', f'give {10/12:.2f}, {2/12:.2f} and 0')
# PUCT, loss
N = {'a': (.5, .6, 10), 'b': (.4, .3, 2), 'c': (0, .1, 0)}; tot = math.sqrt(12); u = {k: 1.5 * pr * tot / (1 + c) for k, (q, pr, c) in N.items()}
has(f"$$0.50 + {f(u['a'], 4)} = {f(.5 + u['a'], 4)}$$", f"$$0.40 + {f(u['b'], 4)} = {f(.4 + u['b'], 4)}$$", f"never been tried ($$Q = 0$$) and scores {f(u['c'], 4)}")
pol = -(.7 * math.log(.5) + .2 * math.log(.3) + .1 * math.log(.2)); has(f'= {f(pol, 4)}$$', f'is {f(.16 + pol, 4)}'); assert abs((1 - .6) ** 2 - .16) < 1e-12
assert 28 + 72 + 0 == 100 and 7 ** 2 == 49
# our two training runs
if os.path.exists(os.path.join(H, 'results/h5_dqn.json')):
    d = res('h5_dqn'); best = {k: np.array(x)[:, -1] for k, x in d.items() if k != 'random'}; has(f"catches {pc(d['random'])}%")
    for k, x in best.items(): has(f'{pc(x.mean())}%')
if os.path.exists(os.path.join(H, 'results/h5_selfplay.json')):
    d = res('h5_selfplay'); a, c = np.array(d['net']).mean(0), np.array(d['full']).mean(0); has(f"a search with {d['sims']} simulations", *[f'{100 * x:.1f}%' for x in (a[0], a[-1], c[0], c[-1])])
ALL = json.load(open(os.path.join(H, '../maps/history.json')))['pages']; M = {k: ALL['writings/' + k] for k in ['reinforcement-learning-history'] + [re.search(r'^slug: (\S+)', h, re.M)[1] for h in re.findall(r'<!--PAGE\n(.*?)-->', T, re.S)]}; num = lambda s: set(re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?', s)); PG = re.split(r'<!--PAGE\n', T)
for (k, m), page in zip(M.items(), PG, strict=True):
    for s in [m['centre'], m['say']] + [q for b in m['branches'] for q in [b['t']] + b['n']]:
        for v in num(s): n += 1; bad += [] if v in num(page) else [f'map {k}: {v} in "{s}"']
print(f'{n} printed values checked, {len(bad)} wrong'); [print('  MISSING:', q) for q in bad]; sys.exit(bool(bad))
