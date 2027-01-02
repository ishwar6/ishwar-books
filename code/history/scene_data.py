"""Writes src/three/history/data.json: the measured numbers that the 3D scenes of the history section draw.
They come from the same runs as the pages: the XOR network of h1_backprop.py (weights at a few moments),
the diffusion model of h3_diffusion.py and the ring of points of h4_kernel.py.   run: python code/history/scene_data.py"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
J = lambda n: json.loads((HERE / f'results/{n}.json').read_text())
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float); T = np.array([[0], [1], [1], [0]], float)
sig = lambda z: 1 / (1 + np.exp(-z))
ref = J('h1_backprop')
r = np.random.default_rng(ref['seed']); W, b, V, c = r.normal(0, 1, (2, 2)), r.normal(0, 1, 2), r.normal(0, 1, (2, 1)), r.normal(0, 1, 1)
xor = []
for n in range(5001):
    H = sig(X @ W + b); Y = sig(H @ V + c); L = ((Y - T) ** 2).mean()
    if n % 50 == 0: assert abs(L - ref['hist'][n // 50]) < 1e-12, n          # the same run as on the page
    if n in (0, 50, 100, 130, 150, 170, 200, 250, 500, 5000):
        xor.append(dict(n=n, loss=round(float(L), 4), W=W.round(4).tolist(), b=b.round(4).tolist(), V=V.ravel().round(4).tolist(), c=round(float(c[0]), 4)))
    dY = 2 * (Y - T) * Y * (1 - Y) / 4; dH = (dY @ V.T) * H * (1 - H)
    for a, g in zip((W, b, V, c), (X.T @ dH, dH.sum(0), H.T @ dY, dY.sum(0))): a -= 5 * g
roll = {k: [[round(x, 2), round(y, 2)] for x, y in v] for k, v in J('h3_diffusion')['frames'].items()}
ring = J('h4_kernel')
out = HERE.parents[1] / 'src/three/history/data.json'
out.write_text(json.dumps(dict(xor=xor, roll=roll, ring=dict(x=[[round(p, 3), round(q, 3)] for p, q in ring['X']], s=ring['s'], sv=ring['sv'], w=ring['w'], b=ring['b'])), separators=(',', ':')))
print('wrote', out, out.stat().st_size, 'bytes;', [(x['n'], x['loss']) for x in xor])
