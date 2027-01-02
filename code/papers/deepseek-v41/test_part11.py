"""Checks each number of Part 11. Usage: python test_part11.py"""
from testlib import Page, load
from v41_part11_place import LIVE, NODES, PLANNERS, ROOM, TASK, check_task, run
p = Page('11'); says = p.says; d = load('v41_part11_place'); r = d['runs']
assert check_task() == d['task'] and list(d['task'].values()) == ['fail-to-pass', 'fail-to-pass', 'pass-to-pass']; e = {}; exec(TASK, e); assert e['mean']([2, 4, 6]) == 6 and e['mean']([5, 5]) == 10; says('fails (6)', 'fails (10)')
assert (NODES, ROOM, PLANNERS, LIVE) == (200, 40, 16, 7000); says('16 planners and 200 machines with 40 places')
same = lambda a, b: all(a[k] == b[k] for k in ('over', 'worst', 'refused')); assert same(run(1, False), r['1 False']) and same(run(20, True), r['20 True']); says(f"{100 * r['1 False']['over']:.1f}% of the machines", f"reaches {r['20 False']['worst']} sandboxes", f"with fresh news {r['1 True']['refused']:.3f} times", f"very old news {r['20 True']['refused']:.1f} times")
assert all(v['worst'] == 40 and v['over'] == 0 for k, v in r.items() if 'True' in k) and [r[f'{k} False']['worst'] for k in (1, 5, 20)] == sorted(r[f'{k} False']['worst'] for k in (1, 5, 20)); says('nobody has more than 40')
says('7,000 sandboxes run', '320 of them end')
assert 0 / 2 == 0 / 3 == 0; says('because 0 divided by 2 and 0 divided by 3 are both 0')
p.done()
