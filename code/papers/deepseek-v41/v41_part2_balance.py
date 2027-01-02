"""Part 2: why text and pictures get separate corrections. 16 experts, each token picks 2. Text and picture tokens like different experts (we invented
the likes). 9 of 10 tokens are text. After each batch, an expert with too much work gets a lower correction, one with too little a higher one."""
import numpy as np
from common import Log, save

E, K, N, STEPS, RATE = 16, 2, 4000, 1500, .01


def run(separate, seed=0):
    g = np.random.default_rng(seed); like = g.normal(0, .8, (2, E)); b = np.zeros((2, E)); late = np.zeros((2, E))
    for s in range(STEPS):
        kind = (g.random(N) < .1).astype(int); score = 1 / (1 + np.exp(-(like[kind] + g.normal(0, 1, (N, E)))))
        pick = np.argpartition(-(score + b[kind]), K - 1, 1)[:, :K]
        load = np.stack([np.bincount(pick[kind == m].ravel(), minlength=E) for m in (0, 1)]).astype(float)
        seen = load if separate else np.tile(load.sum(0), (2, 1))
        b += RATE * np.sign(seen.mean(1, keepdims=True) - seen)
        if s >= STEPS - 300: late += load
    return late / late.mean(1, keepdims=True), late.sum(0) / late.sum(0).mean()


if __name__ == '__main__':
    log, out = Log('v41_part2_balance'), {}
    log('load of an expert, 1.00 = its fair share. Last 300 of 1,500 batches')
    log(f'{"corrections":24}{"all tokens: most, least":>26}{"text only":>18}{"pictures only":>18}')
    for name, sep in (('one set for everything', False), ('one set for each kind', True)):
        m, a = run(sep); out[name] = {'text': m[0].tolist(), 'image': m[1].tolist(), 'all': a.tolist()}
        f = lambda v: f'{v.max():.2f}, {v.min():.2f}'
        log(f'{name:24}{f(a):>26}{f(m[0]):>18}{f(m[1]):>18}')
    save('v41_part2_balance', out)
