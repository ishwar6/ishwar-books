"""Background page: what a baseline does to the REINFORCE estimate, as a cloud of points for the 3D scene.

The game is the one of r1_partb_rl.py: one of 4 answers, only answer 2 is right. One dot is the mean of 100 single
estimates (r - b) * (one_hot(a) - pi). The four entries of an estimate add up to 0, so the estimates live in a space of
exactly three dimensions: the 3D picture loses nothing. Also: the exact variance, by adding up all four answers.
Output: results/r1_partb_cloud_stdout.txt, results/r1_partb_cloud.json and src/three/deepseek/r1_b.ts (the dots)."""
import os
import numpy as np
import common

log = common.Log('r1_partb_cloud')
theta = np.array([0.5, 0.0, -0.5, 0.0])
reward = np.array([0.0, 0.0, 1.0, 0.0])
pi = np.exp(theta) / np.exp(theta).sum()
J = pi @ reward
glp = np.eye(4) - pi                                   # row a: the gradient of log pi(a)
true = pi @ (reward[:, None] * glp)                    # the exact gradient of J
B = np.array([[1, 0, 0, -1] / np.sqrt(2), [-1, -1, 3, -1] / np.sqrt(12), [1, -2, 0, 1] / np.sqrt(6)])   # x, y (up: answer 2), z
assert np.allclose(B @ B.T, np.eye(3)) and np.allclose(B @ np.ones(4), 0)

DOTS, BATCH = 200, 100
rng = np.random.default_rng(0)
acts = rng.choice(4, size=(DOTS, BATCH), p=pi)          # the same samples in every mode: only the weights differ
log(f'== {DOTS} dots; one dot = the mean of {BATCH} REINFORCE estimates; the true gradient has length {np.linalg.norm(true):.3f}')
out, ts = {}, []
for key, shift, b in [('plain', 0, 0.0), ('shift', 5, 0.0), ('base', 5, 5 + J)]:
    w = reward + shift - b                              # the weight of each answer
    each = w[:, None] * glp                             # (4, 4): the only four estimates that exist
    var = pi @ ((each - true) ** 2).sum(1)              # exact variance, no sampling
    d = each[acts].mean(1)                              # (DOTS, 4)
    off = np.linalg.norm(d - true, axis=1).mean()
    wrong = int((d @ true < 0).sum())
    log(f'  rewards +{shift}, baseline {b:.4f}: exact mean {np.round(pi @ each, 4).tolist()}  exact variance {var:.4f}  '
        f'mean distance of a dot from the true gradient {off:.3f}  dots that point away from it {wrong}/{DOTS}')
    out[key] = dict(var=float(var), off=float(off), wrong=wrong, weights=w.tolist())
    ts.append(f"  {key}: {{ variance: {var:.4f}, off: {off:.3f}, wrong: {wrong}, dots: [{', '.join('%.3f' % v for v in (d @ B.T).ravel())}] }},")
opt = (pi * (glp ** 2).sum(1) * reward).sum() / (pi * (glp ** 2).sum(1)).sum()
w = reward - opt
var = pi @ ((w[:, None] * glp - true) ** 2).sum(1)
log(f'  the baseline with the lowest variance here: {opt:.4f} (the mean reward is {J:.4f}); its variance {var:.4f}')
out['best'] = dict(b=float(opt), var=float(var))
common.save('r1_partb_cloud', out)
g = ', '.join('%.4f' % v for v in B @ true)
open(os.path.join(common.HERE if hasattr(common, 'HERE') else os.path.dirname(os.path.abspath(__file__)), '../../../src/three/deepseek/r1_b.ts'), 'w').write(
    "/** Written by code/papers/deepseek-r1/r1_partb_cloud.py. One dot (x, y, z) is the mean of 100 REINFORCE estimates of the four-answer game. */\n"
    f"export const DOTS = {DOTS}, BATCH = {BATCH}\nexport const TRUE: [number, number, number] = [{g}]\n"
    "export type CloudMode = 'plain' | 'shift' | 'base'\n"
    "export const CLOUD: Record<CloudMode, { variance: number; off: number; wrong: number; dots: number[] }> = {\n" + '\n'.join(ts) + '\n}\n')
