"""Part 8: how many guesses are worth checking? Each request has 5 guesses with a chance for each (our numbers). A guess counts only if all before it are right.
The time of one step of the large model grows with the number of checked tokens: step = base + cost x tokens. We pick, one by one, the guess with the best chance,
as long as the whole server gets more tokens for each second. This is the idea of the DSpark paper, simplified."""
import numpy as np
from common import Log, save

CHANCE = {'code': [.98, .96, .95, .93, .90], 'chat': [.85, .80, .75, .70, .65], 'poem': [.60, .50, .45, .40, .35]}
survive = lambda c: np.cumprod(c)


def plan(reqs, base, cost):
    """reqs: list of kinds. Returns the number of guesses to check for each request, and tokens per millisecond before and after."""
    s = [survive(CHANCE[k]) for k in reqs]; take = [0] * len(reqs); gain = float(len(reqs)); n = len(reqs); best = gain / (base + cost * n); first = best
    while True:
        open_ = [(s[i][take[i]], i) for i in range(len(reqs)) if take[i] < 5]
        if not open_: break
        v, i = max(open_); new = (gain + v) / (base + cost * (n + 1))
        if new <= best: break
        take[i] += 1; gain += v; n += 1; best = new
    return take, first, best


if __name__ == '__main__':
    log, out = Log('v41_part8_draft'), {}
    log('chance that guess 1 to 5 is still alive:'); [log(f'  {k:6}', *[f'{v:6.3f}' for v in survive(c)], f'   expected tokens if all 5 are checked: {1 + survive(c).sum():.2f}') for k, c in CHANCE.items()]
    log(f'{"load of the server":34}{"code":>6}{"chat":>6}{"poem":>6}{"tokens per ms, no guesses":>27}{"with the plan":>15}{"all 5 always":>14}')
    for name, m, base, cost in (('quiet: 3 requests', 1, 10, .01), ('busy: 300 requests', 100, 10, .03), ('very busy: 1,500 requests', 500, 10, .03)):
        req = list(CHANCE) * m; take, first, best = plan(req, base, cost); al = sum(1 + survive(CHANCE[k]).sum() for k in req) / (base + cost * 6 * len(req))
        out[name] = {'take': take[:3], 'none': first, 'plan': best, 'all': al}; log(f'{name:34}' + ''.join(f'{np.mean(take[i::3]):>6.1f}' for i in range(3)) + f'{first:>27.2f}{best:>15.2f}{al:>14.2f}'); out[name]['take'] = [float(np.mean(take[i::3])) for i in range(3)]
    save('v41_part8_draft', out)
