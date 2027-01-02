"""Part 13: reading Tables 6 and 7 with care. We count best scores, turn small gaps into numbers of questions, and compute what ten tries in a
random order mean in the coding contest. All scores come from the paper's text; the sizes of the tests come from their own papers.
HLE has 2,500 questions, 2,158 of them without a picture. K2.6's 36.4 is its score on those (its model card says so), so we use 2,158 for HLE."""
import math, os, random, re
from common import Log, save

HERE = os.path.dirname(os.path.abspath(__file__)); T = open(os.path.join(HERE, 'paper_v1.txt')).read()


def table(start, end, n):
    """Rows of n scores after each name with a (metric)."""
    t = T[T.index(start):]; t = t[:t.index(end)]; rows = {}
    for m in re.finditer(r'^([A-Z][^\n]*?) ?\((?:EM|Pass@1|Pass@1-COT|Rating|MMR|ACC|Acc|Resolved|Elo)\)\n((?:(?:[\d.]+|-)\n){%d})' % n, t, re.M): rows[m[1]] = [None if v == '-' else float(v) for v in m[2].split()]
    return rows


T6, T7 = table('Table 6 | Comparison', 'Knowledge.\n', 6), table('Table 7 | Comparison', 'ing competitions', 6); NAMES = ['Opus 4.6', 'GPT-5.4', 'Gemini 3.1 Pro', 'K2.6', 'GLM-5.1', 'V4-Pro']
margin = lambda p, n: 196 * math.sqrt(p / 100 * (1 - p / 100) / n)                                   # 95%, in points


def contest(right, tries=10, pool=32):
    """Chance to solve a problem, and mean number of failed tries before, if `right` of 32 answers are right and 10 are drawn in random order."""
    miss = [math.comb(pool - right, k) / math.comb(pool, k) for k in range(tries + 1)]; solved = 1 - miss[tries]
    return solved, sum(k * (miss[k] - miss[k + 1]) for k in range(tries)) / solved


if __name__ == '__main__':
    log, res = Log('v4_part13_read'), {}; best = [0] * 6; openbest = openrows = allbest = allrows = 0
    for r in T6.values():
        for i, v in enumerate(r): best[i] += v is not None and v == max(x for x in r if x is not None)
        o = [v for v in r[3:] if v is not None]
        if len(o) > 1: openrows += 1; openbest += r[5] == max(o)
        if len(o) == 3: allrows += 1; allbest += r[5] == max(o)
    log(f'Table 6: {len(T6)} tests. Best score: ' + ', '.join(f'{n} {b}' for n, b in zip(NAMES, best))); log(f'among the open models: V4-Pro is best in {openbest} of {openrows} tests with at least one rival, and in {allbest} of {allrows} with both'); res.update(best=best, n6=len(T6), open=[openbest, openrows], open3=[allbest, allrows])
    log('\nsmall gaps, as a number of questions (simple model: one right or wrong answer for each question)'); res['gap'] = {}
    for name, n, j, other in (('GPQA Diamond', 198, 3, 'K2.6'), ('SWE Verified', 500, 0, 'Opus 4.6'), ('HLE', 2158, 3, 'K2.6')):
        a, b = T6[name][5], T6[name][j]; res['gap'][name] = [a, b, n, abs(a - b) / 100 * n, margin(a, n)]; log(f'  {name:13} V4-Pro {a}, {other} {b}: {abs(a - b) / 100 * n:4.1f} of {n:,} questions; margin in this model: +-{margin(a, n):.1f} points')
    log('  (HLE: only if V4 also got just the 2,158 questions without a picture; the paper does not say)')
    log('\nTable 7, V4-Pro: no thinking, High, Max'); res['think'] = {k: T7[k][3:] for k in ('Apex Shortlist', 'HMMT 2026 Feb', 'GPQA Diamond', 'MMLU-Pro', 'SimpleQA-Verified', 'SWE Verified')}
    for k, (a, b, c) in res['think'].items(): log(f'  {k:17} {a:5} -> {b:5} -> {c:5}')
    log('\ncontest: 32 answers, 10 drawn in random order'); res['contest'] = {}
    for c in (1, 4, 16): s, f = contest(c); res['contest'][c] = [s, f]; log(f'  {c:>2} right: {s:{".1%" if s < .999 else ".3%"}} of the draws hold a right one; in those, failed tries before it: {f:.1f}')
    pro, fl = [.90, .85, .94, .90, .92, .82, .66, .59], [.91, .84, .87, .85, .87, .76, .60, .49]; res['mrcr'] = [sum(pro) / 8, sum(fl) / 8]; log(f'\nFigure 9, mean of the eight points: Pro {sum(pro) / 8:.4f}, Flash {sum(fl) / 8:.4f}; Table 6 and 7 say {T6["MRCR 1M"][5]} and {T7["MRCR 1M"][2]}'); save('v4_part13_read', res)
