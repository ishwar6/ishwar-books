"""Part 7: the walks over the streams of mHC. Counts the traffic for each way, compiles v41_part7_kernels.c, checks that the ways agree, and times them.
32-bit numbers, d = 5,120 as in V4.1, 4 streams, 1,024 tokens: the streams take 84 MB, more than the caches hold. Timed on a laptop with one thread, and with 12 at once."""
import ctypes, os, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import Log, heavy, save

H, N, D, T, OUT = os.path.dirname(os.path.abspath(__file__)), 4, 5120, 1024, 24


def traffic(n):
    """numbers read and written for one token and one block, in units of d"""
    many = [(n + 1, n), (n, 0), (n, 1), (1, 1)]                       # update, predict, mix, norm
    two = [(n + 1, n), (n, 1)]
    single = [(n + 1, n + 1)]
    return {k: (sum(r for r, _ in v), sum(w for _, w in v), len(v)) for k, v in (('many', many), ('two', two), ('single', single))}


if __name__ == '__main__':
    log, t = Log('v41_part7_passes'), traffic(N); so = os.path.join(tempfile.mkdtemp(), 'kernels.so')
    subprocess.run(['cc', '-O3', '-ffast-math', '-mcpu=native', '-shared', '-o', so, os.path.join(H, 'v41_part7_kernels.c')], check=True); lib = ctypes.CDLL(so)
    g = np.random.default_rng(0); f = lambda *s: g.normal(0, 1, s).astype(np.float32)
    X, Y, W, cin = f(T, N, D), f(T, D), f(OUT, N, D) / 100, np.tanh(f(T, OUT)) * .25; p = lambda a: a.ctypes.data_as(ctypes.c_void_p); out, ms = {}, {}
    CORES, pool = 12, ThreadPoolExecutor(12); part = lambda a, i, c: p(a[i * T // c:])
    with heavy('passes'):
        for r in range(23):
            for c in (1, CORES):
                for k in ('many', 'two', 'single'):
                    x, h, co = X.copy(), np.zeros((T, D), np.float32), np.zeros((T, OUT), np.float32); f = getattr(lib, k); s = time.perf_counter()
                    list(pool.map(lambda i: f(part(x, i, c), part(Y, i, c), p(W), part(cin, i, c), part(co, i, c), part(h, i, c), (i + 1) * T // c - i * T // c, D), range(c)))
                    ms.setdefault((k, c), []).append((time.perf_counter() - s) * 1e3); out[k] = (x, h, co)
    log(f'{"way":9}{"walks":>7}{"read":>7}{"written":>9}{"together":>10}{"numbers for d = 5,120":>23}{"time, 1 thread":>17}{"time, 12 threads":>18}'); res = {}
    for k, (r, w, n) in t.items():
        m, q = (float(np.median(ms[k, c][3:])) for c in (1, CORES)); res[k] = {'walks': n, 'read': r, 'write': w, 'ms': m, 'ms12': q}; log(f'{k:9}{n:>7}{f"{r}d":>7}{f"{w}d":>9}{f"{r + w}d":>10}{(r + w) * D:>23,}{m:>14.1f} ms{q:>15.2f} ms')
    d2 = max(abs(a - b).max() for a, b in zip(out['many'], out['two'])); d1 = max(abs(out['many'][i] - out['single'][i]).max() for i in (0, 2)); dh = abs(out['many'][1] - out['single'][1]).max()
    log(f'largest difference, many and two: {d2:.0e}. many and single: streams and new coefficients {d1:.0e}, input of the block {dh:.2f} (other coefficients, on purpose)')
    save('v41_part7_passes', {**res, 'same': float(max(d1, d2)), 'input': float(dh)})
