"""Part 3: the shortcuts of the real V4-Flash. We download only the small mixing numbers of each layer (a few kilobytes), build each
4 x 4 matrix as DeepSeek's code does, and multiply them along the whole model. This uses the fixed part S only: the part that
depends on the text is left out, because it needs the running model. The layer outputs are left out too.
DeepSeek's code stores the matrix with the OLD copy first (hc_post sums over the first index). Equation 1 has the NEW copy first.
So the B of equation 1 is the stored matrix, turned (transposed)."""
import json, os, struct, urllib.request
import numpy as np
from common import Log, save
from v4_part2_hash import BASE, CACHE, part

DT = {'F32': np.float32, 'F16': np.float16, 'F64': np.float64}


def fetch():
    path = os.path.join(CACHE, 'hc.json')
    if not os.path.exists(path):
        where, out, heads = json.load(urllib.request.urlopen(BASE + 'model.safetensors.index.json'))['weight_map'], {}, {}
        for l in range(43):
            for k in ('hc_attn_base', 'hc_attn_scale', 'hc_ffn_base', 'hc_ffn_scale'):
                key = f'layers.{l}.{k}'; f = where[key]
                if f not in heads:
                    n = struct.unpack('<Q', part(f, 0, 7))[0]; heads[f] = (n, json.loads(part(f, 8, 7 + n)))
                n, h = heads[f]; a, b = h[key]['data_offsets']
                out[key] = np.frombuffer(part(f, 8 + n + a, 7 + n + b), DT[h[key]['dtype']]).astype(float).tolist()
        json.dump(out, open(path, 'w'))
    return json.load(open(path))


def sinkhorn(raw, steps=20):
    """Equation 8 of the paper: exp, then columns and rows in turn."""
    M = np.exp(raw - raw.max())
    for _ in range(steps):
        M = M / M.sum(0, keepdims=True)
        M = M / M.sum(1, keepdims=True)
    return M


def deepseek(stored, steps=20, eps=1e-6):
    """B of equation 1, from the stored numbers, as in kernel.py of DeepSeek's code. There the rows come first. After the turn, they are
    the columns of B, so the order is that of equation 8. The small eps keeps each division safe."""
    M = np.exp(stored - stored.max(1, keepdims=True))
    M = M / M.sum(1, keepdims=True) + eps
    M = M / (M.sum(0, keepdims=True) + eps)
    for _ in range(steps - 1):
        M = M / (M.sum(1, keepdims=True) + eps)
        M = M / (M.sum(0, keepdims=True) + eps)
    return M.T


if __name__ == '__main__':
    W, log = fetch(), Log('v4_part3_real')
    S = [np.array(W[f'layers.{l}.hc_{w}_base'])[8:].reshape(4, 4) for l in range(43) for w in ('attn', 'ffn')]
    B = [deepseek(s) for s in S]
    log(f'V4-Flash: {len(B)} mixing matrices, 2 for each of 43 blocks')
    log('block 20, attention. One row for each new copy. Left: the fixed part S. Right: B after 20 rounds.')
    for a, b in zip(S[40].T, B[40]):
        log('  ' + ''.join(f'{x:8.2f}' for x in a) + '     ' + ''.join(f'{x:8.3f}' for x in b))
    err = max(max(abs(b.sum(0) - 1).max(), abs(b.sum(1) - 1).max()) for b in B)
    norm = max(np.linalg.norm(b, 2) for b in B); own = [float(np.trace(b) / 4) for b in B]; stay = float(np.mean(own))
    log(f'largest error of a row or column sum: {err:.1e}. Largest spectral norm of one matrix: {norm:.4f}')
    log(f'average weight on the diagonal: {stay:.1%} (one matrix: {min(own):.1%} to {max(own):.1%})')
    P, rows = np.eye(4), []
    for i, b in enumerate(B, 1):
        P = b @ P; rows.append([i, np.linalg.norm(P, 2), float(P.max()), float(P.min())])
    log('all matrices up to this one, multiplied:')
    for i in (1, 4, 16, 43, 86):
        log(f'  {i:3} matrices: spectral norm {rows[i - 1][1]:.4f}, largest entry {rows[i - 1][2]:.3f}, smallest {rows[i - 1][3]:.3f}')
    save('v4_part3_real', {'S': S[40].tolist(), 'B': B[40].tolist(), 'err': err, 'norm': norm, 'stay': stay, 'own': own, 'rows': rows})
