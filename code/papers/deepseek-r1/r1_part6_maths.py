"""Part 6: the small worked examples of distillation, computed from the definitions. No model runs here.
1. A softmax with a temperature.  2. The slope of the soft-target loss, and why Hinton et al. multiply it by T squared.
3. Cross-entropy = entropy + KL.  4. Text sampled from the teacher: its mean loss goes to the cross-entropy.
5. What the filter "keep only the correct answers" copies.  6. The bytes of a probability list.  7. The cosine schedule."""
import numpy as np
from common import Log, save

log = Log('r1_part6_maths')
soft = lambda z, T=1.0: np.exp(np.asarray(z) / T) / np.exp(np.asarray(z) / T).sum()
out = {}
log('== 1. scores 5, 3, 1 (dog, wolf, cat) through a softmax with temperature T')
for T in (1, 2, 5):
    log(f'  T = {T}: ' + ', '.join(f'{v:.3f}' for v in soft([5, 3, 1], T)))

log('== 2. slope of the loss for each student score: (q - p) / T, teacher scores 2, 0, -2, student scores 1, 0, -1')
v, z = np.array([2., 0, -2]), np.array([1., 0, -1])
for T in (1, 2, 10, 20):
    g = (soft(z, T) - soft(v, T)) / T
    log(f'  T = {T:2d}: slope {g[0]:+.5f} {g[1]:+.5f} {g[2]:+.5f} | times T^2: {g[0] * T * T:+.3f} | (z - v) / (N T^2): {(z - v)[0] / 3 / T / T:+.5f}')

p, q = np.array([.7, .2, .1]), np.array([.5, .3, .2])
H, KL, CE = -(p * np.log(p)).sum(), (p * np.log(p / q)).sum(), -(p * np.log(q)).sum()
log(f'== 3. teacher 0.7 0.2 0.1, student 0.5 0.3 0.2: entropy {H:.4f} + KL {KL:.4f} = cross-entropy {CE:.4f}')

log('== 4. tokens sampled from the teacher (seed 1), and the mean of -ln(student) over them')
draws = np.random.default_rng(1).choice(3, size=1000, p=p)
for n in (10, 100, 1000):
    c = np.bincount(draws[:n], minlength=3); m = -(c * np.log(q)).sum() / n
    out[n] = dict(counts=c.tolist(), loss=m)
    log(f'  {n:4d} tokens: A {c[0]}, B {c[1]}, C {c[2]} | mean loss {m:.3f}')

keep = np.array([1, 0, 1]); a = np.array([.5, .3, .2]); f = a * keep / (a * keep).sum()
log(f'== 5. three answers with chances 0.5, 0.3, 0.2; the second is wrong: after the filter {f[0]:.3f}, {f[1]:.3f}, {f[2]:.3f}')

V, N = 129280, 872
log(f'== 6. one full list for V3\'s vocabulary at 2 bytes: {V * 2:,} bytes; for {N} tokens {V * 2 * N:,} bytes; the token ids at 4 bytes: {4 * N:,} bytes; {V * 2 // 4:,} times')

lr = lambda s, hi=1e-4, lo=1e-5: lo + .5 * (hi - lo) * (1 + np.cos(np.pi * s))
log('== 7. cosine schedule from 1e-4 to 1e-5: ' + ', '.join(f'{s:.2f} -> {lr(s):.2e}' for s in (0, .25, .5, .75, 1)))
save('r1_part6_maths', out)
