"""Every displayed equation and worked number of Part 5, computed again from scratch. python test_part5.py [file]
The second half looks for the printed strings in the page, so a changed number in the text fails."""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
page = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'part5.md')).read()
R = lambda n: json.load(open(os.path.join(HERE, 'results', n)))
checks = 0


def says(*strings):
    global checks
    for s in strings:
        assert s in page, f'not on the page: {s!r}'; checks += 1


def near(a, b, tol):
    global checks
    assert abs(a - b) <= tol, (a, b); checks += 1


# --- the model card
sys.path.insert(0, HERE)
from figs_part5 import CARD
d = [round(b - a, 1) for _, a, b in CARD]
assert (sum(x > 0 for x in d), sum(x < 0 for x in d), sum(x == 0 for x in d)) == (6, 6, 1)
assert sum(x < 0 for x in d[:7]) == 5 and sum(x > 0 for x in d[:7]) == 1 and sum(x > 0 for x in d[7:]) == 5
near(sum(d) / 13, -0.1, 0.05); says('Six scores went up, six went down', '# 50.6', '$$-0.1$$', 'five went down and one went up', 'five went up')

near(sum(d[:7]) / 7, -1.0, .05); near(sum(d[7:]) / 6, .9, .05); says('$$-1.0$$', '$$+0.9$$')

# --- Elo
E = lambda a, b: 1 / (1 + 10 ** ((b - a) / 400))
odds = lambda a, b: 10 ** ((a - b) / 400)
for a, b in ((1600, 1400), (1500, 1500), (1421.6, 1417.3)):
    o = odds(a, b); near(o / (o + 1), E(a, b), 1e-12)
near(odds(400, 0), 10, 1e-12); near(10 ** -0.5, 0.316, 5e-4); near(1 / 1.316, 0.76, 5e-3)
e = round(E(1600, 1400), 2); near(32 * (1 - e), 7.7, 0.05); near(32 * e, 24.3, 0.05)
near(100 * E(200, 0), 76, .5); near(1 / 11, 0.09, .005)
says('10^{-0.5} = 0.316', 'E_A = 1/1.316 = 0.76', '(1 - 0.76) = 7.7', '0.76 = 24.3', '1/11 = 0.09', r'E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}', "R_A' = R_A + K\\,(S_A - E_A)")
A = R('v32_part5_elo.json')['arena']
x, y = A['V3.2-Exp thinking'], A['V3.1-Terminus thinking']
gap = x[0] - y[0]; half = math.hypot((x[2] - x[1]) / 2, (y[2] - y[1]) / 2)
near(gap, 4.3, .05); near(half, 11.9, .05); near(gap - half, -7.6, .05); near(gap + half, 16.2, .05)
near(100 * E(gap, 0), 50.6, .05); near(100 * E(gap - half, 0), 48.9, .05); near(100 * E(gap + half, 0), 52.3, .05)
says('leads by 4.3 points', '50.6 points from 100 votes', 'margin of that 4.3 is 11.9', '7.6 points worse to 16.2 points better', '48.9 to 52.3 points from 100 votes')

near(400 * math.log10(1770 / 1730), 4.0, .05); says(r'400 \log_{10}(\text{wins}/\text{losses})', 'bad end is $$-7.6$$', 'a loss of 9', '|400 ')

# --- the margin
m = lambda p, n: 196 * math.sqrt(p * (1 - p) / n)
near(m(.69, 100), 9.1, .05); near(m(.65, 100), 9.3, .05); near(math.hypot(9.1, 9.3), 13.0, .05)
says('0.69 \\times 0.31 / 100} = 0.091', '9.1 points. For 65% it is 9.3', '9.3^2} = 13.0', r'm = 1.96\,\sqrt{\frac{p\,(1-p)}{n}}')

# --- the work (sizes from DeepSeek's settings file)
H, CK, CV, HI, DI, K, L = 128, 576, 512, 64, 128, 2048, 131072
read, read_mha, look = H * (CK + CV), H * (128 + 64 + 128), HI * DI
assert read / look == 17 and read_mha / look == 5
full = lambda t: 17 * t
sparse = lambda t, k=K: t + 17 * min(t, k)
assert (full(10), sparse(10, 3), full(L), 17 * K, sparse(L)) == (170, 61, 2228224, 34816, 165888)
near(full(L) / sparse(L), 13.4, .05); assert full(2176) == sparse(2176) and full(2177) > sparse(2177)
near(17 * K / 5, 6963, .5)
says('17 \\times 10 = 170', '17 \\times 3 = 61', '2{,}228{,}224', '165{,}888', '13.4 times fewer', 't = 2{,}176', 't = 6{,}963', '5t = 34{,}816', 'at about 4,870')

whole_mha = lambda n: 5 * n * (n + 1) / 2
whole_sp = lambda n: 17 * (K * n - K * (K - 1) / 2)
root = next(n for n in range(K, L) if whole_mha(n) > whole_sp(n)); near(root, 12800, 50); says('about 12,800 tokens')

glances = lambda n, each: sum(each * min(t, K) for t in range(1, n + 1))
assert all(glances(n, 17) == whole_sp(n) for n in (K, K + 1, 5000)) and glances(1000, 17) == 17 * 1000 * 1001 // 2 == 8508500 and whole_mha(1000) < 8508500
says('Once $$t$$ reaches $$k$$', 'If $$n$$ is at least $$k$$', 'If we treat the two ratings as independent')

# --- Figure 3
F = R('v32_part5_fig3.json')
end = {p: (F[p]['V3.1-Terminus'][-1][1], F[p]['V3.2'][-1][1]) for p in ('prefill', 'decode')}
for p, a, b, r in (('prefill', .666, .187, 3.6), ('decode', 2.154, .249, 8.6)):
    near(end[p][0], a, 6e-4); near(end[p][1], b, 6e-4); near(end[p][0] / end[p][1], r, .05)
near(F['prefill']['V3.2'][1][0], 6747, .5); near(F['decode']['V3.2'][1][0], 2105, .5); near(F['prefill']['cross'], 10646, .5); near(F['decode']['cross'], 4871, .5)
old = json.load(open(os.path.join(HERE, '..', '..', 'deepseek', 'results', 'part5_fig3.json')))      # a second reading, with rounded grid lines
assert all(abs(a[0] - b[0]) < 5 and abs(a[1] - b[1]) < 3e-4 for p in old for m in ('V3.1-Terminus', 'V3.2') for a, b in zip(F[p][m], old[p][m]))
says('| Prefill | $0.666 | $0.187 | 3.6 times |', '| Decoding | $2.154 | $0.249 | 8.6 times |', 'bends at about 2,100', 'bends at about 6,750')

# --- rent to price
cost = lambda h, r: h / (3600 * r) * 1e6
near(2e6 / (3600 * 2.154), 258, .5); near(2e6 / (3600 * .249), 2231, .5); near(2e6 / 3600 / end['decode'][1], 2230, .6)
near(cost(2, 2230), .249, 5e-4); near(cost(3, 1000), 0.8333333333333334, 1e-12); near(cost(2, 500), 1.11, .005)
says('= 258$$', '= 2{,}231$$', '0.8333333333333334', '10^6 = 1.11', r'c = \frac{h}{3{,}600 \cdot r} \times 10^6')
mean = R('v32_part5_cost.json')['mean']['prefill'][str(L)]
c = F['prefill']['V3.2']; trap = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(c, c[1:])) / L
near(mean[1], trap, 1e-4); near(mean[0] / mean[1], 2.6, .05); near((.0529 + .6658) / 2, .3593, 1e-4); near((6747 * (.0611 + .0999) + 124325 * (.0999 + .1871)) / (2 * L), .140, 5e-4); near(.359 / .140, 2.6, .05); near(mean[0], .359, 5e-4)
says('2.6 times cheaper, not 3.6', '(0.0529 + 0.6658)/2 = 0.359', '6{,}747\\,(0.0611 + 0.0999) + 124{,}325\\,(0.0999 + 0.1871)', '128 \\times 320 = 40{,}960', '5n(n+1)/2', '17\\,(kn - k(k-1)/2)')

# --- prices
for a, b, cut in ((.07, .028, 60), (.56, .28, 50), (1.68, .42, 75)):
    near(100 * (1 - b / a), cut, .01); says(f'${a:g} | ${b:g} | {cut}%')
w = {r[0]: r for r in R('v32_part5_masked.json')['rows']}
assert all(1.8 <= round(w[n][2] / w[n][1], 1) <= 2.8 for n in (256, 512, 1024, 2048)) and abs(w[4096][2] / w[4096][1] - 1) < .05 and max(r[3] for r in w.values()) < 1e-5
near(w[8192][1], 72, .5); near(w[8192][2], 35, .5); says('35 ms against 72')
print(f'Part 5: {checks} checks passed')
