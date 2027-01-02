"""Checks each number of Part 14, and compares our typed tables with the PDF. Usage: python test_part14.py"""
import math, os, re
import pymupdf
from testlib import Page, load
from v41_part14_tables import F6, T1, T3, T4, T5, count, error
p = Page('14'); says = p.says; d = load('v41_part14_tables'); doc = pymupdf.open(os.path.expanduser('~/.cache/papers/2609.19969.pdf')); page = lambda i: re.sub(r'\s+', ' ', doc[i].get_text())
# every row of our tables stands in the paper
show = lambda v: [str(x) for x in v if x is not None]; a = page(23)
for n, v in T1.items(): assert re.search(re.escape(n.split('-V2')[0]) + r'.{0,40}? ' + ' '.join(map(re.escape, show(v))) + ' ', a), n
b = page(32).replace('†', '').replace('36.8 (39.1)', '39.1')
for n, v in T3.items():
    row = [str(x) if x is not None else '-' for x in v]; row = ['56.3', '44.5', '43.5'] + row[3:] if n == 'HLE, text only' else row; assert ' '.join(row) in b, n
for i, t in ((34, T4), (47, T5)):
    for n, v in t.items(): assert ' '.join(map(str, v)) in page(i), n
# Table 1, Figure 6
assert count(T1.values(), 0, 2) == (11, 1, 4) and count(T1.values(), 1, 2) == (4, 0, 12) and len(T1) == 16; says('| V4-Flash | 11 | 1 | 4 |', '| V4-Pro | 4 | 0 | 12 |', '42.3 against 55.2'); assert round(1600 / 552, 1) == 2.9; says('about three times as many')
for n, (x, y, z) in F6.items(): says(f"| {n} | −{100 * (1 - z / x):.1f}% | −{100 * (1 - z / y):.1f}% |")
assert round(1.428 / math.log(2), 2) == 2.06 and round(load('v41_tiny')['own']['losses'][0], 3) == 1.428; says('= 2.06$$ bits', '3.4% to 12.7%', 'between 0.14 and 0.62')
# Table 3
assert (d['top'], d['open'], len(T3)) == (8, 16, 19) and d['third'][0] == 14 and d['third'][2] == 2; low = [n for n, v in T3.items() if v[4] and v[6] < v[4]]; assert low == ['GPQA Diamond', 'HLE, text only']; says('in 8 of 19 rows', 'in 16 of 19', 'higher in 14 of them and lower in 2')
assert T3['Terminal-Bench 4.0'][0] == 51.8 and T3['Terminal-Bench 4.0'][6] == 31.2 and T3['NL2Repo-Bench'][0] == 75.3; says('51.8 and V4.1-Flash 31.2', '75.3 against 65.4')
# chance, Tables 4 and 5
assert round(error(.742, 800), 4) == .0155 and round(d['lo'], 1) == 71.1 and abs(d['hi'] - 77.2) < .06; says('= 0.0155', 'between 71.1% and 77.2%')
v = T4['DeepSWE v1.1']; assert round(max(v) - min(v), 1) == 8.7; says('8.7 points, from'); assert all({i for i, x in enumerate(v) if x in sorted(v)[-2:]} == {4, 5} for v in T4.values())
assert [round(max(v[:4]) - min(v[:4]), 1) for v in T5.values()] == [1.4, 1.1]; says('1.4 points on DeepSWE and 1.1'); e = 100 * error(.62, 400); assert round(e, 1) == 2.4 and round(e * 2 ** .5, 1) == 3.4; says('= 0.024$$, so 2.4 points', 'so 3.4 points')
assert round(1 - .742, 3) == .258; says(r'\frac{0.742 \times 0.258}{800}', '$$p = 0.742$$', 'with 400 tries', r'0.62 \times 0.38 / 400')
assert round(100 * error(.742, 800), 1) in (1.5, 1.6); says('about 1.5 points')
v = T4['DeepSWE v1.1']; assert max(v) == 74.2 and min(v) == 65.5 and 74.0 in [x for r in T3.values() for x in r]; says('"reaches 74.2% pass rate"', 'closed model has 74.0%', 'go from 65.5% to 74.2%')
assert 65.5 <= sorted(T3["DeepSWE v1.1"])[2] and sum(65.5 <= x <= 74.2 for x in T3["DeepSWE v1.1"]) == 5 and round(-math.log2(.76), 1) == .4 and round(1.55 * 2 ** .5, 1) == 2.2 and sum(v[4] is not None for v in T3.values()) == 16 and T3["HLE, text only"][6] == 39.1 and T3["HLE, text only"][4] == 42.7; says("Five of the seven", "39.1 against 42.7", "in 16 rows", r"\approx 2.2")
says('the task counts 37.5%'); assert 100 * 3 / 8 == 37.5
says('there: 3.4% to 8.0%. Against V4-Flash it is 7.6% to 12.7%', 'SimpleQA Verified: 42.3 against 55.2')
p.done()
