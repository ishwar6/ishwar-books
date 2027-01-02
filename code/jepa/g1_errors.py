"""The chance that a long answer is still right. An answer leaves the good path with chance e at every token.
  never repaired: once off, always off          repaired: an answer that is off comes back with chance r at every token
20,000 answers, 1,000 tokens, three seeds, beside the formulas.
Run: ~/.venvs/attn/bin/python code/jepa/g1_errors.py"""
import numpy as np
from common import Log, save

AT = [1, 10, 50, 69, 100, 200, 500, 1000]


def run(e, r, seed, answers=20000, n=1000):
    rng, good, out = np.random.default_rng(seed), np.ones(answers, bool), []
    for _ in range(n):
        u = rng.random(answers)
        good = np.where(good, u >= e, u < r)
        out.append(good.mean())
    return np.array(out)


def formula(e, r, n):
    rest = r / (r + e)
    return rest + (1 - rest) * (1 - e - r) ** n


if __name__ == '__main__':
    log, out = Log('g1_errors'), {}
    log(f'{"e":>6} {"r":>5} ' + ' '.join(f'{"n=" + str(n):>8}' for n in AT))
    for e, r in [(0.01, 0), (0.001, 0), (0.01, 0.01), (0.01, 0.2)]:
        m = np.mean([run(e, r, s) for s in range(3)], 0)
        f = [formula(e, r, n) for n in AT]
        log(f'{e:>6} {r:>5} ' + ' '.join(f'{m[n - 1]:>8.4f}' for n in AT) + '   counted')
        log(f'{"":>6} {"":>5} ' + ' '.join(f'{v:>8.4f}' for v in f) + '   formula')
        out[f'{e}_{r}'] = dict(e=e, r=r, n=AT, counted=[float(m[n - 1]) for n in AT], formula=f)
    save('g1_errors', out)
