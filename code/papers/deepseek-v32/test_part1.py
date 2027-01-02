"""Checks each displayed equation and worked number of Part 1 from scratch. Usage: python test_part1.py"""
import json, math, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part1.md')).read()
def says(*words):
    for w in words: assert w in s, f'the page does not say: {w}'
full = lambda L: sum(range(1, L + 1))
few = lambda L, k: sum(min(t, k) for t in range(1, L + 1))
for L in range(1, 60):
    assert full(L) == L * (L + 1) // 2
    for k in range(1, L + 1): assert few(L, k) == k * L - k * (k - 1) // 2
assert (full(4), full(8), few(8, 2)) == (10, 36, 15); says('= 10$$', '9 / 2 = 36$$', '16 - 1 = 15$$')
L = 131072; assert round(full(L) / 1e9, 2) == 8.59 and round(few(L, 2048) / 1e9, 2) == 0.27 and round(full(L) / few(L, 2048)) == 32; says('8.59 billion', '0.27 billion, 32 times')
a, b = -math.log(1 / 2), -math.log(1 / 8); says(f'{a:.3f} and {b:.3f}', f'so the loss is {(a + b) / 2:.3f}')
d = json.load(open(os.path.join(H, 'results', 'v32_part1_cut.json'))); best, recent, first, rnd = d['cut']['64']
says(f"(nothing hidden) | {d['base']:.3f} |", f'| best | {best:.3f} |', f'| recent + first | {first:.3f} |', f'| recent | {recent:.3f} |', f'| random | {rnd:.3f} |')
assert 8 * 1023 == 8184; says('8{,}184'); share = sum(64 / t for t in range(1025, 2048)) / 1023; assert round(100 * share) == 4
avg = lambda L: full(L) / L; assert (avg(4), avg(8)) == (2.5, 4.5) and round(avg(2 * L) / avg(L), 3) == 2; says('on average each has about twice as many')
shares = [.4, .2]; assert abs(sum(x / sum(shares) for x in shares) - 1) < 1e-12; says('so they add up to 100%', 'w = scores.float().softmax(-1)')
print('part 1: all equations and numbers hold')
