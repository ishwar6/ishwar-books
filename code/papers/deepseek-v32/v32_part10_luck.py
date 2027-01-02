"""Part 10a: how much does a score on a small exam move by luck?
Part 1: a student who knows 93.1% of ALL possible questions sits an exam of 30 of them.
Part 2: error bars for DeepSeek-V3.2 and GPT-5 High from Table 2, using each benchmark's own number of tasks.
Part 3: which printed scores are possible after one run, and which need an average over several runs."""
import math, random, statistics
from common import Log, save

log = Log('v32_part10_luck')
random.seed(0)


def exam(p, n):
    """One exam: n questions, each right with chance p. Returns the score in percent."""
    return 100 * sum(random.random() < p for _ in range(n)) / n


log('-- one student, true level 93.1%: 20,000 exams of each size, and 400 of the longest')
spread = {}
for n in (30, 89, 500, 12032):
    s = sorted(exam(0.931, n) for _ in range(20000 if n < 1000 else 400))
    lo, hi = s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]
    log(f'{n:>6,} questions: the middle 95% of the scores goes from {lo:.1f} to {hi:.1f}')
    spread[n] = [lo, hi]
a = [exam(0.931, 30) for _ in range(20000)]; b = [exam(0.946, 30) for _ in range(20000)]
wins = sum(x > y for x, y in zip(a, b)) / 20000; ties = sum(x == y for x, y in zip(a, b)) / 20000
log(f'93.1% student against 94.6% student, 30 questions: the weaker one wins {wins:.0%}, ties {ties:.0%}')
hist = {k: sum(abs(x - 100 * k / 30) < 1e-6 for x in a) / 20000 for k in range(20, 31)}

log()
log('-- V3.2 minus GPT-5 High: is the gap bigger than luck? (rough margin: one run each, independent answers)')
T = [('MMLU-Pro', 12032, 85.0, 87.5), ('GPQA Diamond', 198, 82.4, 85.7), ('HLE, no tools', 2158, 25.1, 26.3),
     ('LiveCodeBench', 454, 83.3, 84.5), ('AIME 2025', 30, 93.1, 94.6), ('HMMT Feb', 30, 92.5, 88.3), ('HMMT Nov', 30, 90.2, 89.2),
     ('IMOAnswerBench', 400, 78.3, 76.0), ('Terminal Bench 2.0', 89, 46.4, 35.2), ('SWE Verified', 500, 73.1, 74.9),
     ('SWE Multilingual', 300, 70.2, 55.3), ('BrowseComp', 1266, 51.4, 54.9), ('BrowseCompZh', 289, 65.0, 63.0),
     ('HLE, search', 2158, 40.8, 35.2), ('tau2-Bench', 278, 80.3, 80.2), ('MCP-Universe', 231, 45.9, 47.9), ('MCP-Mark', 127, 38.0, 50.9), ('Tool-Decathlon', 108, 35.2, 29.0)]
se2 = lambda p, n: (p / 100) * (1 - p / 100) / n
TAU = (50, 114, 114), (63.8, 81.1, 96.2), (62.6, 81.1, 96.7)      # tasks, V3.2, GPT-5 (OpenAI's own page): every category counts the same
N_GPT5 = {'SWE Verified': 477, 'HLE, search': 2500}                  # OpenAI left out 23 of the 500 tasks; its HLE score is for all 2,500 questions
OTHER = ('SWE Verified', 'HLE, search')                               # so these two rows do not compare the same questions
rows = []
for name, n, x, y in T:
    m = 196 * math.sqrt(se2(x, n) + se2(y, N_GPT5.get(name, n)))
    if name == 'tau2-Bench':
        m = 196 / 3 * math.sqrt(sum(se2(p, k) for v in TAU[1:] for p, k in zip(v, TAU[0])))
    log(f'{name:<19}{n:>7,} tasks  {x:>5.1f} {y:>5.1f}  gap {x - y:>+6.1f}, margin {m:>4.1f}   {"maybe other questions" if name in OTHER else "could be luck" if abs(x - y) <= m else "bigger"}')
    rows.append([name, n, x, y, x - y, m])
log(f'bigger than the margin: {sum(abs(r[4]) > r[5] for r in rows if r[0] not in OTHER)} of {len(rows) - len(OTHER)}. Left out: HLE with search and SWE Verified, where the question sets probably differ')

log()
log('-- can one run give the printed score of V3.2?')
runs = {}
for name, n, x in (('AIME 2025', 30, 93.1), ('HMMT Feb', 30, 92.5), ('HMMT Nov', 30, 90.2), ('Terminal Bench 2.0', 89, 46.4), ('Tool-Decathlon', 108, 35.2)):
    r = next(r for r in range(1, 200) if any(abs(round(100 * k / (n * r), 1) - x) < 1e-9 for k in range(n * r + 1)))
    log(f'{name:<19}{x}: needs at least {r} run{"s" if r > 1 else ""} of the {n} tasks')
    runs[name] = r
save('v32_part10_luck', {'spread': spread, 'wins': wins, 'ties': ties, 'hist': hist, 'rows': rows, 'runs': runs})
