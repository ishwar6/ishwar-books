"""Part 4: the covariance of advantage and length inside each group of our run (no model needed).
One GRPO group is one problem with its 8 answers, so the covariance must be taken inside a problem and not over all answers."""
import json, math, os
import numpy as np
import common
import r1_part4_analyze as an

log = common.Log('r1_part4_cov')
R = common.RESULTS
out = {}
for tag, name in (('base', 'Qwen2.5-Math-1.5B'), ('distill', 'DeepSeek-R1-Distill-Qwen-1.5B')):
    rows = [json.loads(l) for l in open(os.path.join(R, f'r1_part4_gen_{tag}.jsonl'))]
    covs, alone, strict = [], 0, []
    for idx in sorted({r['idx'] for r in rows}, key=int):
        g = [r for r in rows if r['idx'] == idx]
        gold = an.PROBLEMS[idx]['answer']
        pred = [None if r['truncated'] else an.extract(an.final_part(r['text'], tag)) for r in g]
        ok = np.array([float(an.correct_m2(p, gold)) for p in pred])
        L = np.array([float(r['n_tokens']) for r in g])
        if ok.any() and not any(p is not None and not o for p, o in zip(pred, ok)):
            alone += 1                                       # a right answer, and no other final answer to compete with it
        if ok.std() == 0:
            continue                                         # all rewards equal: this group gives no push
        has = np.array([p is not None for p in pred])          # only the answers that finished with a final answer
        if 0 < ok[has].sum() < has.sum():
            strict.append(float(L[has & (ok == 1)].mean() - L[has & (ok == 0)].mean()))
        A = (ok - ok.mean()) / ok.std()
        cov = float((A * L).mean() - A.mean() * L.mean())
        p = ok.mean()                                        # the same number by a second road
        assert abs(cov - math.sqrt(p * (1 - p)) * (L[ok == 1].mean() - L[ok == 0].mean())) < 1e-6
        covs.append((idx, int(ok.sum()), float(L[ok == 1].mean()), float(L[ok == 0].mean()), cov))
    c = [v[4] for v in covs]
    log(f'{name}: {len(covs)} problems with mixed results; right answers are longer in {sum(v > 0 for v in c)}, shorter in {sum(v < 0 for v in c)}; '
        f'mean covariance {np.mean(c):+.1f} tokens, median {np.median(c):+.1f}')
    for i, n, a, b, v in covs:
        log(f'  problem {i:>3}: {n} of 8 right, mean length right {a:.0f}, wrong {b:.0f}, covariance {v:+.1f}')
    log(f'  problems where a right answer has no finished wrong answer against it: {alone}')
    log(f'  only answers with a final answer: {len(strict)} mixed problems, right answers longer in {sum(v > 0 for v in strict)}')
    out[tag] = dict(strict=strict, groups=covs, mean=float(np.mean(c)), median=float(np.median(c)), positive=sum(v > 0 for v in c), unopposed=alone)
P = json.load(open(R + '/r1_part4_plots.json'))['cons16']
off = sum(abs(v * 0.3 - round(v * 0.3)) > 0.05 for _, v in P)
log(f'cons@16 curve: {off} of {len(P)} points are not a whole number of 30 problems; largest distance from a step of 1/150: {max(abs(v * 1.5 - round(v * 1.5)) for _, v in P) / 1.5:.3f} points')
common.save('r1_part4_cov', out)
