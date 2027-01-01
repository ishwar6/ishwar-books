"""When does a vote of k answers beat one answer? Exact numbers for Part 4 (no model, no sampling).
One question. An answer is right with probability p. Each wrong value j comes with its own probability w_j; they add up to 1 - p.
vote_right: the exact chance that the right value gets strictly more votes than every wrong value."""
import json, math
import common

log = common.Log('r1_part4_vote')


def vote_right(k, p, wrong):
    f = [math.factorial(i) for i in range(k + 1)]
    total = 0.0
    for a in range(1, k + 1):                        # the right value gets a votes, every wrong value at most a - 1
        poly = [1.0] + [0.0] * (k - a)
        for w in wrong:
            term = [w ** j / f[j] for j in range(min(a - 1, k - a) + 1)]
            poly = [sum(poly[n - j] * term[j] for j in range(min(n, len(term) - 1) + 1)) for n in range(k - a + 1)]
        total += p ** a / f[a] * f[k] * poly[k - a]
    return total


CASES = {'scatter': (0.40, [0.03] * 20), 'trap': (0.40, [0.45] + [0.03] * 5), 'weak': (0.20, [0.04] * 20)}
out = {}
for name, (p, wrong) in CASES.items():
    assert abs(p + sum(wrong) - 1) < 1e-9
    w = max(wrong)
    mean, sd = 64 * (p - w), math.sqrt(64 * (p + w - (p - w) ** 2))
    v = {k: vote_right(k, p, wrong) for k in (1, 4, 16, 64)}
    out[name] = dict(p=p, w=w, mean=mean, sd=sd, vote=v)
    log(f'{name:8s} p = {p:.2f}, strongest wrong value w = {w:.2f}: lead at k = 64 is {mean:+.2f} votes, spread {sd:.2f}; '
        + 'vote right: ' + ', '.join(f'k={k} {x:.4f}' for k, x in v.items()))
log('AIME 2024 has 30 problems: ' + ', '.join(f'{n}/30 = {100 * n / 30:.1f}%' for n in (24, 25, 26)))
log(f'noise of pass@1 on 30 problems with 64 answers each: at most {100 * math.sqrt(0.25 / (30 * 64)):.1f} points')

P = json.load(open(common.RESULTS + '/r1_part4_plots.json'))
mean = lambda v: sum(v) / len(v)
r0, r1 = mean([v for s, v in P['reflect'] if s < 1050]), mean([v for s, v in P['reflect'] if s > 8300])
l0, l1 = mean([v for s, v in P['length'] if s <= 1000]), mean([v for s, v in P['length'] if s > 8300])
log(f'reflection words: mean of steps 200 to 1,000 {r0:.0f}, mean after step 8,300 {r1:.0f}, times {r1 / r0:.1f}')
log(f'length: mean of steps 0, 500, 1,000 {l0:.0f} tokens, mean of steps 8,500 to 10,000 {l1:.0f} tokens, times {l1 / l0:.1f}')
common.save('r1_part4_vote', out)
