"""Tests for Part 9: every displayed equation and worked number, computed from scratch, must be printed on the page."""
import itertools, json, os
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = open(os.environ.get('PAGE', os.path.join(HERE, 'part9.md'))).read()
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part9_{n}.json')))
tex = lambda v: f'{v:,}'.replace(',', '{,}')
n_ok = 0


def has(*texts):
    global n_ok
    for t in texts:
        assert t in PAGE, f'not on the page: {t!r}'
        n_ok += 1


# Table 1, read from the text of the paper
paper = ' '.join(open(os.path.join(HERE, 'paper_v1.txt')).read().split())
T1 = {'code agent': 24667, 'search agent': 50275, 'general agent': 4417, 'code interpreter': 5908}
for k, v in T1.items():
    assert f'{k} {v}' in paper
tot = sum(T1.values())
has(f'$${" + ".join(tex(v) for v in [24667, 50275, 4417, 5908])} = {tex(tot)}$$', f'{T1["search agent"] / tot:.1%} search, {T1["code agent"] / tot:.1%} code, {T1["code interpreter"] / tot:.1%} code interpreter and {T1["general agent"] / tot:.1%} general')
has(f'about {4417 / 1827:.1f} tasks for each')
# all m tries wrong
for p, lab in [(.5, '0.5'), (.1, '0.9'), (.01, '0.99')]:
    has(f'$${lab}^4 = {100 * (1 - p) ** 4 + 1e-9:.1f}\\%$$')
has(f'0.5 \\times 0.5 \\times 0.5 \\times 0.5 = {100 * .5 ** 4 + 1e-9:.1f}\\%')
has(f'The answer is {sum(n % 7 == 0 or n % 11 == 0 for n in range(1, 1_000_000)):,}')
# F2P and P2F
j = load('junit')['judge']; assert j['gold patch'] == [1, 0, True] and j['bad patch'] == [1, 1, False]
assert abs(3 - 5) == 2
from v32_part9_junit import read_junit, judge
x = '<testsuite><testcase name="a"><skipped/></testcase><testcase name="b"/></testsuite>'
assert read_junit(x) == {'a': 'skip', 'b': 'pass'} and judge({'a': 'fail', 'b': 'pass'}, read_junit(x))[2] is False

# the trip: brute count of one city's day, then the product
day = sum(1 for h in range(4) for a, b in itertools.permutations(range(6), 2) for s in range(4)); order = len(list(itertools.permutations(range(5), 3)))
has(f'4 \\times 6 \\times 5 \\times 4 = {day}', f'$$5 \\times 4 \\times 3 = {order}$$', f'60 \\times 480^3 = {tex(order * day ** 3)}')
from v32_part9_trip import build_db, counts, day2_ok
t = load('trip'); db = build_db(); n1, n2, n3, days = counts(db, 1900)
assert (n1, n2, n3) == (t['v1'], t['v2'], t['v3']) and n1 == order * day ** 3
# a second, slower way to count version 3: sort the costs and count pairs with a moving pointer
import bisect
slow = 0
for a, b, c in itertools.permutations(days, 3):
    good = sorted(x for x, ok in days[b] if ok); one = sorted(x for x, _ in days[a]); two = sorted(x for x, _ in days[c])
    for x in one:
        if x + good[0] + two[0] > 1900:
            break
        for y in two:
            if x + y + good[0] > 1900:
                break
            slow += bisect.bisect_right(good, 1900 - x - y)
assert slow == n3
forms = (5 * 20 * 30 * 30 * 20) ** 3
assert (t['cities'], *t['sizes'].values()) == (5, 20, 30, 20)
has(f'(5 \\times 20 \\times 30 \\times 30 \\times 20)^3 \\approx {forms / 1e18:.1f} \\times 10^{{18}}', f'leaves {n3:,} of {n1 / 1e9:.1f} billion', f'{n2 / n1:.0%} of tidy plans', f'one tidy plan in {n1 // n3:,}')
has(f'Only {counts(db, 1700)[2]} plans', f'took {t["mean3"]:,.0f} tidy guesses', f'careful solution use? | {t["tool_calls"]} |', f'{t["check_us"]:.0f} millionths', f'tries {t["tried1700"]} whole trips', f'cost {sum(t["costs"]):,} CNY')
se = (n1 / n3) / 40 ** .5; has(f'= {round(se, -1):,.0f}'.replace(',', '{,}'), f'{abs(t["mean3"] - n1 / n3) / se:.1f} such steps')
assert t['calls1700'] == 86
# the same solution, with only the first three cities: the same trip with fewer calls
from v32_part9_trip import Tools, run_solution, as_form, SOLUTION as SOL
class Three(Tools):
    def get_all_cities(self): return super().get_all_cities()[:3]
few = Three(db); trip3 = as_form(run_solution(SOL, few, 1900)[1]); assert trip3 == t['plan']
has(f'the same trip with {few.calls} calls')
# the solution's own copy of the rules agrees with the checker's on every day of every city
import builtins
from v32_part9_trip import SOLUTION, verify
box = {}; exec(SOLUTION, box)
for h in (150, 199, 200, 499, 500, 799, 800, 1200):
    for l, d_ in ((100, 100), (200, 149), (200, 150)):
        for tk in (0, 119, 120, 179, 180, 240):
            for r1 in (2.9, 3.1, 3.2, 3.9, 4.0, 4.8):
                for r2 in (2.9, 3.1, 3.2, 3.9, 4.0, 4.8):
                    assert box['rules'](h, l + d_, tk, min(r1, r2), max(r1, r2)) == day2_ok(h, l, d_, tk, r1, r2)
assert verify(db, t['plan']) == []
assert round(n3 / counts(db, 1700)[2], -1) == 180 and t['tried'] == 1 and t['tool_calls'] == 1 + 5 * 3 + 20 + 30 + 20
assert not day2_ok(900, 200, 150, 100, 4.5, 4.5)
assert abs(t['mean3'] - n1 / n3) < 2 * (n1 / n3) / 40 ** .5        # 40 runs of luck
assert sum(1 for v in t['verdict'].values() if v) == 6 and t['verdict']['a list in place of a city'] == ['format'] and not day2_ok(800, 200, 100, 120, 4.5, 4.5)

# pass@k
f = lambda p, k: 1 - (1 - p) ** k
has(f'$$0.99^{{100}} = {0.99 ** 100:.3f}$$', f'pass@100 is {f(.01, 100):.1%}', f'only {f(.001, 100):.1%} of them', f'0.999^100 = {f(.001, 100):.1%}')
T5 = {'V3.2-Exp': (12, 18, 26), 'Sonnet 4.5': (34, 47, 62), 'Gemini 3.0 Pro': (51, 65, 74), 'GPT-5-Thinking': (62, 75, 82)}
for i, k in enumerate((1, 2, 4)):
    assert f'{k} ' + ' '.join(f'{v[i]}%' for v in T5.values()) in paper
has(f'$$1 - 0.38^4 = {100 * f(.62, 4):.1f}\\%$$'); assert round(100 * f(.62, 4) - 82) == 16
err = 196 * (.62 * .38 / 50) ** .5; has(f'about {err:.0f} points')
# pass@2 and the variance, on random sets of tasks
import random
rng = random.Random(0)
for _ in range(50):
    p = [rng.random() for _ in range(20)]; m = sum(p) / 20; var = sum((x - m) ** 2 for x in p) / 20
    assert abs(sum(f(x, 2) for x in p) / 20 - (f(m, 2) - var)) < 1e-12
var = f(.62, 2) - .75; has(f'The formula gives {100 * f(.62, 2):.1f}%', f'variance of about {var:.3f}', '= 83.3\\%$$')
p = [1, .5, .5, 0]; has('pass@2 is 62.5%', 'which is exactly the gap'); assert sum(f(x, 2) for x in p) / 4 == .625 and f(.5, 2) - .625 == .125
mix2 = lambda k: 100 * (15 * f(.12, k) + 35 * f(.83, k)) / 50                # a mix without hopeless or certain tasks fits the GPT-5 column too
has('{:.0f}%, {:.0f}% and {:.0f}%. Tries on one task'.format(*map(mix2, (1, 2, 4)))); assert tuple(round(mix2(k)) for k in (1, 2, 4)) == T5['GPT-5-Thinking']
for m, v in T5.items():
    has(f'| {m} | {100 * f(v[0] / 100, 2):.1f}% | {v[1]}% | {100 * f(v[0] / 100, 4):.1f}% | {v[2]}% |')
# the picture: ten coin flips, or five easy and five hard
assert f(.5, 2) == .75 and round(f(.5, 4), 2) == .94
# mixes of 50 tasks, again with exact fractions and all 6 pairs of 4 tries
from fractions import Fraction as Q
half = Q(1, 2)
for m, (a, b, c) in T5.items():
    fit = []
    for n0 in range(51):
        if abs(Q(100 * (50 - n0), 50) - c) > half: continue
        for n1_ in range(51 - n0):
            for n2_ in range(51 - n0 - n1_):
                for n3_ in range(51 - n0 - n1_ - n2_):
                    n4 = 50 - n0 - n1_ - n2_ - n3_
                    p1 = Q(100 * (n1_ + 2 * n2_ + 3 * n3_ + 4 * n4), 200); p2 = Q(100, 50) * (n1_ * Q(3, 6) + n2_ * Q(5, 6) + n3_ + n4)
                    if abs(p1 - a) <= half and abs(p2 - b) <= half: fit.append((n0, n1_ + n2_ + n3_, n4))
    s = lambda i: f'{min(x[i] for x in fit)}' if len({x[i] for x in fit}) == 1 else f'{min(x[i] for x in fit)} to {max(x[i] for x in fit)}'
    has(f'| {m} | {s(0)} | {s(1)} | {s(2)} |')
assert round(50 * .38 ** 4) == 1 and [round(50 * v[2] / 100, 6) for v in T5.values()] == [13, 31, 37, 41]
print(f'part 9: all checks passed, {n_ok} printed numbers compared with the page')
