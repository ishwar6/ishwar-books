"""Part 7 (and one number for Part 6): error bars for scores, how often a vote is right, and a small tree search.
No model runs here. It reads the saved answers of r1_part6_eval.py and does exact sums.

1. The standard error of a benchmark score, for the scores that the articles compare.
2. The error bar of our own 16-problem run of Part 6, computed from the 16 per-problem scores.
3. The chance that a majority vote over k samples is right, by exact sums over all vote counts.
4. A search over a small tree of 27 answers, with a good and with a blind value model.
5. The saved answers of r1_part7_gen.py, graded again with a looser rule."""
import itertools, json, math, os, re
from common import Log, save, RESULTS

log = Log('r1_part7_stats')


def se(p, n):
    """Estimated standard error of a mean score over n independent questions: sqrt(p (1 - p) / n), with p the measured score.
    With the true mean in place of p, it is the largest value the error can have."""
    return math.sqrt(p * (1 - p) / n)


def vote_right(p_right, wrongs, k):
    """Chance that the right answer wins a vote of k samples. wrongs: chance of each wrong answer.
    A tie between t answers counts 1/t. Exact: it builds the distribution one answer at a time.
    State: (samples used, best wrong count, how many wrong answers have it) -> weight / k!"""
    states = {(0, 0, 0): 1.0}
    for q in wrongs:
        new = {}
        for (used, best, ties), w in states.items():
            for c in range(k - used + 1):
                b, t = (c, 1) if c > best else (best, ties + 1) if c == best and c > 0 else (best, ties)
                key = (used + c, b, t)
                new[key] = new.get(key, 0) + w * q ** c / math.factorial(c)
        states = new
    total = 0.0
    for (used, best, ties), w in states.items():
        c = k - used                                    # the samples that are left are the right answer
        credit = 1.0 if c > best else 1 / (ties + 1) if c == best and c > 0 else 0.0
        total += credit * w * p_right ** c / math.factorial(c)
    return total * math.factorial(k)


# ---------------------------------------------------------------- the small search tree: 3 levels, 3 branches each
P = (0.5, 0.3, 0.2)                     # what the policy believes about the three next steps, at every node
RIGHT = (1, 2, 1)                       # the only right answer of the 27: branch 1, then 2, then 1
C_PUCT = 1.0


def value(path, judge):
    """The value model. It knows a finished answer (a rule checks it). For an unfinished one it must guess."""
    if len(path) == 3:
        return 1.0 if path == RIGHT else 0.0
    if judge == 'blind':
        return 0.5                      # half a solution always looks the same to it
    return 0.8 if path == RIGHT[:len(path)] else 0.2


def search(judge, rounds, width=3):
    """AlphaGo's four steps, for one player: select by Q + U, expand, evaluate, back up. width: children allowed."""
    N, W, first = {(): 0}, {(): 0.0}, None
    for r in range(1, rounds + 1):
        path = ()
        while True:                                                     # 1. select
            if len(path) == 3 or (path and N[path] == 0):
                break
            total = sum(N.get(path + (a,), 0) for a in range(width))
            def score(a):
                n = N.get(path + (a,), 0)
                q = W[path + (a,)] / n if n else 0.0
                return q + C_PUCT * P[a] * math.sqrt(max(total, 1)) / (1 + n)
            path += (max(range(width), key=score),)
            if path not in N:                                           # 2. expand
                N[path], W[path] = 0, 0.0
        v = value(path, judge)                                          # 3. evaluate
        if path == RIGHT and first is None:
            first = r
        for i in range(len(path) + 1):                                  # 4. back up
            N[path[:i]] += 1
            W[path[:i]] += v
    return N, W, first


if __name__ == '__main__':
    out = {}
    log('== 1. estimated standard error of a score, sqrt(p (1 - p) / n) with the measured score p, in points')
    for name, p, n in [('R1, AIME 2024', .798, 30), ('o1-1217, AIME 2024', .792, 30), ('V3, AIME 2024', .392, 30),
                       ('Distill-Qwen-32B, AIME', .726, 30), ('R1-Zero-Qwen-32B, AIME', .470, 30), ('QwQ-32B-Preview, AIME', .500, 30),
                       ('Distill-Qwen-14B, AIME', .697, 30), ('Distill-Qwen-32B, MATH-500', .943, 500), ('R1-Zero-Qwen-32B, MATH-500', .916, 500)]:
        out[name] = round(100 * se(p, n), 2)
        log(f'  {name:28s} {100 * p:5.1f}  n = {n:3d}  standard error about {100 * se(p, n):.1f}  1.96 x = {196 * se(p, n):.1f}')
    for a, pa, b, pb, n in [('R1', .798, 'o1-1217', .792, 30), ('R1', .798, 'V3', .392, 30), ('Distill-32B', .726, 'Zero-32B', .470, 30), ('QwQ', .5, 'Zero-32B', .470, 30),
                            ('Distill-32B', .726, 'Distill-14B', .697, 30), ('Distill-32B', .943, 'Zero-32B', .916, 500)]:
        d = math.hypot(se(pa, n), se(pb, n))
        log(f'  {a} - {b} (n = {n}): gap {100 * (pa - pb):.1f} points, standard error if independent about {100 * d:.1f}, gap / error = {(pa - pb) / d:.2f}')

    from r1_part6_regrade import grade_answer
    rows = [json.loads(l) for l in open(os.path.join(RESULTS, 'part6_eval_gen.jsonl'))]
    log('\n== 2. our 16-problem run of Part 6: the error bar from the 16 per-problem scores')
    per = {}
    for x in rows:
        per.setdefault(x['model'], {}).setdefault(x['uid'], []).append(grade_answer(x['model'], x['gold'], x['text'], x['ended']))
    mean = {}
    for m, qs in per.items():
        s = [sum(v) / len(v) for v in qs.values()]
        mu = sum(s) / len(s); e = math.sqrt(sum((v - mu) ** 2 for v in s) / (len(s) - 1) / len(s))
        mean[m] = dict(zip(qs, s)); out[m] = dict(mean=mu, se=e, right_of_4=[sum(v) for v in qs.values()])
        log(f'  {m:9s} pass@1 {mu:.3f}, standard error {e:.3f}, naive (64 independent answers) {se(mu, 64):.3f}; right of 4: {[sum(v) for v in qs.values()]}')
    d = [mean['distilled'][u] - mean['base'][u] for u in mean['base']]
    mu = sum(d) / 16; e = math.sqrt(sum((v - mu) ** 2 for v in d) / 15 / 16)
    out['paired'] = dict(diff=mu, se=e)
    log(f'  distilled - base, problem by problem: {mu:.3f}, standard error {e:.3f}, 1.96 x = {1.96 * e:.3f}')

    log('\n== 3. chance that a majority vote is right (a tie counts as a share)')
    out['vote'] = {}
    for name, p, w in [('right 0.4, wrong 0.2 0.2 0.2', .4, (.2, .2, .2)), ('right 0.4, wrong 0.6', .4, (.6,)), ('right 0.3, wrong ten of 0.07', .3, (.07,) * 10)]:
        r = {k: vote_right(p, w, k) for k in (1, 5, 8, 16, 64)}
        out['vote'][name] = r
        log(f'  {name:30s} ' + '  '.join(f'k={k}: {v:.3f}' for k, v in r.items()))

    log('\n== 4. tree search over 27 answers, one of them right; policy 0.5, 0.3, 0.2 at every node, c = 1')
    out['tree'] = {}
    for judge, width in [('good', 3), ('blind', 3), ('good', 2)]:
        N, W, first = search(judge, 60, width)
        root = [N.get((a,), 0) for a in range(3)]
        hit = N.get(RIGHT, 0)
        out['tree'][f'{judge}{width}'] = dict(first=first, root=root, right_visits=hit)
        log(f'  judge {judge:5s}, {width} children allowed: right answer first reached in round {first}, visits of it in 60 rounds {hit}, visits of the three first steps {root}')

    log('\n== 5. the saved answers of r1_part7_gen.py, graded again: a right box anywhere in the answer counts')
    from math_verify import parse, verify
    raw = json.load(open(os.path.join(RESULTS, 'r1_part7_gen_raw.json')))
    graded = json.load(open(os.path.join(RESULTS, 'r1_part7_gen.json')))
    out['boxes'] = {}

    def right_box(text, gold):
        """True if any closed \\boxed{...} in the text equals the gold answer."""
        boxes = re.findall(r'\\boxed\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}', text)
        return any(verify(gold, parse('$' + b + '$')) for b in boxes)

    for mode in ('greedy', 'sample', 'fewshot'):
        rows = [(parse('$' + r['problem']['answer'] + '$'), o) for r in raw[mode]['rows'] for o in r['outputs']]
        n, strict = len(rows), round(graded[mode]['accuracy'] * len(rows))
        loose = sum(right_box(o['text'], g) for g, o in rows)
        boxed = sum('</think>' in o['text'] and right_box(o['text'].split('</think>')[-1], g) for g, o in rows)
        cut = [(g, o) for g, o in rows if not o['finished']]
        early = sum(right_box(o['text'].split('</think>')[0], g) for g, o in cut)
        out['boxes'][mode] = dict(n=n, after_think=strict, after_think_boxed=boxed, anywhere=loose, cut=len(cut), cut_with_right_box=early)
        log(f'  {mode:8s}  accepted after </think> {strict}/{n} (with a right box there {boxed}/{n}), right box anywhere {loose}/{n};   cut answers {len(cut)}, with a right box in the thinking {early}')
    save('r1_part7_stats', out)
