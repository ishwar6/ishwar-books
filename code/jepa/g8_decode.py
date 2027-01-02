"""Two small things for the page on VL-JEPA: the InfoNCE example by hand, and when to spend a decode.

The video is invented: 360 seconds, one embedding per second. The meaning stays the same inside a scene and jumps between scenes."""
import numpy as np
from common import Log, save

log = Log('g8_decode')

# 1. the loss by hand: 2 videos, 2 answers, similarities and temperature 0.5
S, tau = np.array([[0.9, 0.1], [0.2, 0.8]]), 0.5
p = np.exp(S / tau)
rows = -np.log(np.diag(p) / p.sum(1)); cols = -np.log(np.diag(p) / p.sum(0))
loss = float((rows.mean() + cols.mean()) / 2)
log('pick the answer for each video:', *np.round(rows, 3)); log('pick the video for each answer:', *np.round(cols, 3)); log('loss:', round(loss, 3))


# 2. selective decoding
def video(rng, scenes=40, seconds=360, d=16):
    """Scenes of very different length, each with its own meaning."""
    share = rng.dirichlet(np.full(scenes, 0.6))
    length = np.maximum(2, np.round(share * (seconds - 2 * scenes))).astype(int) + 1
    label = np.repeat(np.arange(scenes), length)[:seconds]
    label = np.r_[label, np.full(seconds - len(label), label[-1])]
    z = rng.normal(size=(scenes, d))[label] + 0.35 * rng.normal(size=(seconds, d))
    return label, z / np.linalg.norm(z, axis=1, keepdims=True)


def segments(z, k):
    """Join neighbours until k pieces are left. Always join the pair that adds the least variance (Ward)."""
    parts = [(i, i + 1, z[i], 1) for i in range(len(z))]
    cost = lambda a, b: a[3] * b[3] / (a[3] + b[3]) * ((a[2] - b[2]) ** 2).sum()
    while len(parts) > k:
        i = min(range(len(parts) - 1), key=lambda j: cost(parts[j], parts[j + 1]))
        a, b = parts[i], parts[i + 1]
        parts[i:i + 2] = [(a[0], b[1], (a[2] * a[3] + b[2] * b[3]) / (a[3] + b[3]), a[3] + b[3])]
    return parts


def found(label, moments):
    return len(set(label[list(moments)])) / len(set(label))


out = {'rows': [float(x) for x in rows], 'cols': [float(x) for x in cols], 'loss': loss, 'decode': []}
log('\ndecodes | scenes that got a caption: fixed clock | pick by meaning')
for k in (20, 40, 60, 90, 126, 180, 360):
    r = []
    for seed in range(20):
        label, z = video(np.random.default_rng(seed))
        clock = ((np.arange(k) + 0.5) * len(z) / k).astype(int)
        meaning = [(a + b) // 2 for a, b, _, _ in segments(z, k)]
        r.append([found(label, clock), found(label, meaning)])
    m, sd = np.mean(r, 0), np.std(r, 0)
    out['decode'].append({'k': k, 'clock': m[0], 'meaning': m[1], 'clock_sd': sd[0], 'meaning_sd': sd[1]})
    log(f'{k:7d} | {m[0]:38.0%} | {m[1]:15.0%}')
save('g8_decode', out)
