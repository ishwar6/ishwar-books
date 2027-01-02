"""Part 12: somebody pulls the plug. 200,000 answers with lengths like those of a thinking model (our choice: median 1,000 tokens, at most 8,000).
Stops come at random, on average every 2,000 tokens. Three ways to go on: start again with a new answer, start again with the same dice, or read
the log and continue. We do not count the work of reading the log or of building a lost KV cache again."""
import numpy as np
from common import Log, save

rng = np.random.default_rng(0); N, H = 200_000, 1 / 2000; draw = lambda n: np.clip(np.exp(rng.normal(np.log(1000), .8, n)), 1, 8000).astype(int)
log, res, seen = Log('v4_part12_plug'), {}, {}; want = draw(N)


def run(new):
    L, work, todo = want.copy(), np.zeros(N), np.arange(N)
    while len(todo):
        stop = rng.exponential(1 / H, len(todo)); dead = stop < L[todo]; work[todo] += np.minimum(stop, L[todo]); todo = todo[dead]
        if new: L[todo] = draw(len(todo))                           # a new answer, with a new length
    return L, work


log(f'{"":30}{"mean length":>12}{"over 3,000 tokens":>19}{"mean tokens computed per answer":>33}')
for name, (L, w) in (('no stops', (want, want)), ('start again, new answer', run(True)), ('start again, same dice', run(False)), ('log: go on, recovery is free', (want, want))):
    seen[name] = L; res[name] = [L.mean(), (L > 3000).mean(), w.mean()]; log(f'{name:30}{L.mean():>12,.0f}{(L > 3000).mean():>19.1%}{w.mean():>33,.0f}')
bins = np.arange(0, 8001, 500) + .5                                # 1 to 500 tokens, 501 to 1,000, ... up to 8,000: no answer is left out
res['hist'] = {k: (np.histogram(seen[v], bins)[0] / N).tolist() for k, v in (('true', 'no stops'), ('new', 'start again, new answer'))}; save('v4_part12_plug', res)
