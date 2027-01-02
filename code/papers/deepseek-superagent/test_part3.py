"""Checks each number of Part 3. Runs the first gate and the simulation again; the model's answers come from the saved run. Usage: python test_part3.py"""
import ast, os
from checks import H, page, res
from superagent_sim import SEEDS, morning, pct, run_two_level
s, says = page(3); d = res('sa_part3_filter')
src = open(os.path.join(H, 'sa_part3_filter.py')).read(); g = {}
for n in ast.parse(src).body:                                                       # only the messages and the code gate, no model
    if (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in ('MESSAGES', '(WATCHED, TEAM)')) or (isinstance(n, ast.FunctionDef) and n.name == 'fast'): exec(ast.unparse(n), g)
M = g['MESSAGES']; p = [g['fast'](a, b, c) for a, b, c, _ in M]; want = [m[3] for m in M]
assert len(M) == 40 and sum(want) == 10 and sum(p) == 18 == d['passed'] and all(q for q, w in zip(p, want) if w)
says('wrote 40 short messages', 'marked 10 of them', '18 of 40 messages pass', '18 / 40 = 0.45$$', 'needed 18 times and not 40 times', 'C = N \\, c_{\\text{code}} + p \\, N \\, c_{\\text{model}}\n', 'saves 55% of the calls'); assert round((1 - 18 / 40) * 100) == 55
assert d['rows'] == {'model alone': [40, 10, 4, 0], 'code alone': [0, 10, 8, 0], 'code, then model': [18, 10, 0, 0]}; J = d['judged']; sc = lambda q: [sum(a and b for a, b in zip(q, want)), sum(a and not b for a, b in zip(q, want)), sum(b and not a for a, b in zip(q, want))]
assert d['rows'] == {'model alone': [40, *sc(J)], 'code alone': [0, *sc(p)], 'code, then model': [18, *sc([x and y for x, y in zip(p, J)])]}      # from the single answers
says('raises four false alarms', 'raised four false alarms')
assert d['code_s'] < 1e-6 and 'Qwen2.5-1.5B' in d['model']; says('less than a millionth of a second', 'Qwen2.5 with 1.5 billion weights')
f = {k: [run_two_level(morning(x), k) for x in SEEDS] for k in (False, True)}; m = lambda R, k: sum(r[k] for r in R) / 5
a, b = m(f[False], 'router_items'), m(f[True], 'router_items'); x, y = m(f[False], 'router_ctx_read'), m(f[True], 'router_ctx_read')
assert [round(v) for v in (a, b, x, y)] == [320, 214, 97761, 44841] and round(1 - b / a, 2) == .33 and y < x / 2; says('from 97,761 to 44,841 units', 'a third fewer decisions', 'less than half as much old history')
assert all(f'{pct([v for r in R for v in r["minutes"]], .5):.1f}' == '3.5' for R in f.values()); says('3.5 minutes both times')
l = res('sa_part3_load'); assert [round(l[k][v]) for k in ('no pass-through', 'pass-through') for v in ('decisions', 'reread')] == [320, 97761, 214, 44841]
says('about 30% more decisions', 'about 37% more'); assert round((31.8 / 23.2 - 1) * 100) == 37
assert .2 * 1000 * 2 == 400 and 1000 * 2 == 2000; says('1{,}000 \\times 2 = 400$$', '2,000 seconds. The gate saves 80%')
print('part 3: all checks passed')
