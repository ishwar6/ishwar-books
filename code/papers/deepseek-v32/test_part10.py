"""Every displayed equation and worked number of Part 10, computed again from scratch. python test_part10.py [file]"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
page = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'part10.md')).read()
D = json.load(open(os.path.join(HERE, 'results', 'v32_part10_luck.json')))
paper = open(os.path.join(HERE, 'paper_v1.txt')).read()
checks = 0


def says(*strings):
    global checks
    for s in strings:
        assert s in page, f'not on the page: {s!r}'; checks += 1


def near(a, b, tol):
    global checks
    assert abs(a - b) <= tol, (a, b); checks += 1


sys.path.insert(0, HERE)
from figs_part10 import T2, T9
# the typed table against the text of the paper: each row's numbers stand there in this order
body = paper[paper.index('Table 2 | Comparison'):paper.index('achieves similar performance with GPT-5-high')].split()
i = 0
for r in T2:
    for v in r[1:]:
        if v is not None:
            tok = next(k for k in range(i, len(body)) if body[k].split('/')[0] == f'{v:.1f}'); i = tok + 1; checks += 1
t9 = paper[paper.index('Table 9 | Comparison'):].split(); i = 0
for r in T9:
    for v in r[1:]:
        i = next(k for k in range(i, len(t9)) if t9[k] == f'{v:.1f}') + 1; checks += 1

pm_ = lambda p, n: [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
mx = lambda v: max(x for x in v if x is not None)
assert sum(r[6] > mx(r[4:6]) for r in T2) == 14 and sum(r[6] < mx(r[1:4]) for r in T2) == 16 and len(T2) == 18
assert [r[0] for r in T2 if r[6] < mx(r[4:6])] == ['GPQA Diamond', 'AIME 2025', 'IMOAnswerBench', 'HLE with search']
assert [r[0] for r in T2 if r[6] > mx(r[1:4])] == ['SWE Multilingual', 'BrowseCompZh']
says('has the best reported score in 14', 'In 11 of these', 'V3.2 is behind in 16', 'leads in SWE Multilingual and BrowseCompZh')
near(100 / (1 + 10 ** ((2537 - 2386) / 400)), 30, .6); says('The gap is 151 points', 'about 30 points from 100')
near(2800 / 30, 93.3, .05); near(2700 / 30, 90, .01); near(100 / 30, 3.3, .05); says('93.3% and his says 90.0%', '100/30 = 3.3')

m = lambda p, n: 1.96 * math.sqrt(p * (100 - p) / n)
near(m(93.1, 30), 9.1, .05); near(m(94.6, 30), 8.1, .05); near(math.hypot(9.1, 8.1), 12.2, .05)
says('0.931 \\times 0.069 / 30} = 0.091', 'For GPT-5 it is 8.1', '8.1^2} = 12.2', '| The gap between them | 1.5 | 12.2 points |', '| 93.1 | 9.1 points |', '| 94.6 | 8.1 points |', r'm_{\text{gap}} = \sqrt{m_A^2 + m_B^2}')
assert sum(r[6] > mx(r[4:6]) and None not in r[4:6] for r in T2) == 11
assert sum(pm_(.931, 30)[25:]) > .98
clear = [n for n, N, x, y, g, k in D['rows'] if n not in ('HLE, search', 'SWE Verified') and abs(x - y) > k]
assert clear == ['MMLU-Pro', 'SWE Multilingual', 'MCP-Mark'], clear
kept = {r[0]: r[5] for r in D['rows']}
n5 = {'SWE Verified': 477, 'HLE, search': 2500}
for n, N, x, y, g, k in D['rows']:
    if n != 'tau2-Bench': near(k, math.hypot(m(x, N), m(y, n5.get(n, N))), 1e-9)
near(kept['HLE, search'], 2.8, .05); near(kept['SWE Verified'], 5.5, .05)
near(kept['tau2-Bench'], math.sqrt(sum(m(p, q) ** 2 for v in ((63.8, 81.1, 96.2), (62.6, 81.1, 96.7)) for p, q in zip(v, (50, 114, 114)))) / 3, 1e-9)
says('So three of the other 16 gaps are bigger', 'only 3 of 16 gaps are larger', 'only 477 tasks', '18.90, 10.16 and 4.80', '4.80^2}/3 = 7.33')
parts = [math.hypot(m(p, k), m(q, k)) for p, q, k in zip((63.8, 81.1, 96.2), (62.6, 81.1, 96.7), (50, 114, 114))]
for v, w in zip(parts, (18.90, 10.16, 4.80)): near(v, w, .005)
near(math.sqrt(sum(v * v for v in parts)) / 3, 7.33, .005)
t2 = {r[0].replace(', plain', '').replace(' 2025', '') if 'HMMT' in r[0] else r[0].replace(', plain', ''): r for r in T2}
for n, N, x, y, g, k in D['rows']:
    r = t2[{'HLE, no tools': 'HLE', 'HLE, search': 'HLE with search', 'tau2-Bench': 'τ²-Bench'}.get(n, n)]
    assert (r[6], r[2]) == (x, y), n; checks += 1
# exact binomial: the middle 95% of a 93.1% student on 30 questions, and the weaker student winning
pm = lambda p, n: [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
a, b = pm(.931, 30), pm(.946, 30)
lo = next(k for k in range(31) if sum(a[:k + 1]) > .025); hi = next(k for k in range(31) if sum(a[:k + 1]) >= .975)
near(lo / .3, 83.3, .05); assert hi == 30
near(sum(a[i] * sum(b[:i]) for i in range(31)), .30, .015); near(D['wins'], .30, .01)
near(.931 * 30, 27.93, 1e-9)
assert not any(abs(round(100 * k / (30 * r), 1) - 93.1) < 1e-9 for r in range(1, 12) for k in range(30 * r + 1))
assert any(abs(round(100 * k / 360, 1) - 93.1) < 1e-9 for k in range(361))
says('between 83.3 and 100', 'import random', 'wins about 30 exams of 100', '27.93', 'it takes at least 12', '335 right of 360 is 93.1%'); near(100 * 335 / 360, 93.1, .05)

near((63.8 + 81.1 + 96.2), 241.1, 1e-9); near(241.1 / 3, 80.37, .005)
near((241.1 - .15) / 3, 80.32, .005); near((241.1 + .15) / 3, 80.42, .005)
near((50 * 63.8 + 114 * 81.1 + 114 * 96.2) / 278, 84.2, .05); assert 50 + 114 + 114 == 278
says('241.1/3 = 80.37', '80.32 to 80.42', '{278} = 84.2', '50 \\times 63.8 + 114 \\times 81.1 + 114 \\times 96.2')
near(67.6 - 51.4, 16.2, 1e-9); near(25.1 - 23.9, 1.2, 1e-9); near(39.3 - 37.1, 2.2, 1e-9); says('worth 16.2 points', 'lead of 1.2 points', 'framework changes: 2.2 points', 'thinking changes: 9.3 points')
near(74.9 * 477 / 500, 71.5, .05); says('it would be 71.5'); near(100 * (38.0 / 26.5 - 1), 43, .5); says('38.0 - 26.5 = 11.5', '11.5/26.5 = 43')
near(73.1 - 71.3, 1.8, 1e-9); near(math.hypot(m(73.1, 500), m(71.3, 500)), 5.6, .05); says('about 1.8 and 5.6')
near(m(60, 100), 9.6, .05); near(m(65, 100), 9.3, .05); near(math.hypot(m(60, 100), m(65, 100)), 13.4, .05)
d9 = [round(c - a, 1) for _, a, c in T9]; assert d9 == [9.3, 1.0, 1.3, 3.1, 7.3, 11.5, 9.6]
assert 2500 - 342 == 2158; says('2,158', '342 of them'); near(18 * .05, .9, 1e-9); near(math.hypot(m(25.1, 2158), m(23.9, 2158)), 2.6, .05); says('expect 0.9 false alarms', '41.7 for GPT-5')
S = json.load(open(os.path.join(HERE, 'results', 'v32_part10_template.json')))['scores']
mean = lambda v: sum(v) / len(v)
near(mean(S['boxed']), 87.5, .05); near(mean(S['official']), 62.2, .05); near(min(S['boxed']), 80, .05); near(max(S['boxed']), 97, .5)
says('mean is 87.5', 'it is 62.2', 'gap of 25 points', 'from 80 to 97')
print(f'Part 10: {checks} checks passed')
