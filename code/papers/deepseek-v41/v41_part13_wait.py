"""Part 13: when to send out new questions. 256 answers may be written at once. 8 answers belong to one question. 128 answers (16 complete groups) make one training step.
Answers have very different lengths (half of them under 2,000 tokens, a few over 20,000). Time is counted in tokens: each answer in work gets one token for each tick.
Four rules: wait for all, a full batch after each training step, a new question when a whole group is done, a new question when any 8 answers are done."""
import numpy as np
from common import Log, save

SLOTS, GROUP, BATCH, STEPS = 256, 8, 128, 120
length = lambda g, n: np.maximum(50, g.lognormal(np.log(2000), 1.1, n)).astype(int)


def run(rule, seed=0):
    g = np.random.default_rng(seed); now, nid = 0, 0; live, groups, ready = [], {}, []; busy = span = 0; credit = 0; out = []; last = 0; trace = []; answers = []

    def send(version):
        nonlocal nid
        for l in length(g, GROUP): answers.append((now, now + int(l))); live.append((now + int(l), nid, int(l), version))   # when it ends, its question, its length, the training step at its start
        groups[nid] = []; nid += 1
    for _ in range((BATCH if rule == 'wait for all' else SLOTS) // GROUP): send(0)
    for step in range(STEPS):
        used = []
        while len(used) < BATCH:
            if ready: used += ready.pop(0); continue
            live.sort(); end, i, l, v = live[0]; d = end - now; busy += d * len(live); span += d; trace.append((now, len(live))); now = end; live.pop(0); groups[i].append((l, v)); credit += 1
            if len(groups[i]) == GROUP:
                ready.append(groups.pop(i))
                if rule == 'whole group': send(step)
            if rule == 'any 8 answers' and credit >= GROUP: credit -= GROUP; send(step)
        if rule in ('wait for all', 'full batch'): [send(step + 1) for _ in range(BATCH // GROUP)]
        out.append({'ticks': now - last, 'mean': float(np.mean([l for l, _ in used])), 'old': float(np.mean([v < step for _, v in used])), 'age': float(np.mean([step - v for _, v in used])), 'open': sum(l - (e - now) for e, _, l, _ in live)}); last = now
    return {'busy': busy / span / SLOTS, 'ticks': now / STEPS, 'steps': out, 'trace': trace, 'answers': answers}


if __name__ == '__main__':
    log, res = Log('v41_part13_wait'), {}; true = float(np.mean(length(np.random.default_rng(9), 10 ** 6))); log(f'average length of all answers: {true:,.0f} tokens. {SLOTS} places, {GROUP} answers for a question, {BATCH} answers for a training step')
    log(f'{"send new questions":22}{"places in use":>15}{"ticks for a step":>18}{"length, steps 1-3":>19}{"length, last 60":>17}{"steps old":>11}')
    for r in ('wait for all', 'full batch', 'whole group', 'any 8 answers'):
        z = [run(r, s) for s in range(10)]; f = lambda k, a, b: float(np.mean([q[k] for y in z for q in y['steps'][a:b]])); res[r] = {'busy': float(np.mean([y['busy'] for y in z])), 'ticks': f('ticks', 20, None), 'early': f('mean', 0, 3), 'late': f('mean', 60, None), 'old': f('old', 20, None), 'age': f('age', 20, None), 'open': f('open', 20, None), 'curve': [float(np.mean([y['steps'][i]['mean'] for y in z])) for i in range(30)]}
        v = res[r]; log(f'{r:22}{100 * v["busy"]:>14.0f}%{v["ticks"]:>18,.0f}{v["early"]:>19,.0f}{v["late"]:>17,.0f}{v["age"]:>11.1f}')
    for r in res: t = run(r)['trace']; at = np.arange(0, 60001, 250); res[r]['line'] = [int(t[i][1]) for i in np.searchsorted([a for a, _ in t], at, 'right') - 1]
    o = res['any 8 answers']['open']; log(f'last rule, tokens in unfinished answers when a training step starts: {o:,.0f}. All answers of that step together: {BATCH * true:,.0f}')
    save('v41_part13_wait', {'true': true, 'rules': res})
