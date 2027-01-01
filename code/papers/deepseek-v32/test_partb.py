"""Check every equation and worked number that the background page prints. Usage: python test_partb.py [page.md]
Each number is worked out again here, without the page's own scripts, and must then stand in the text."""
import json, math, os, re, sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
MD = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'partb.md')).read()
n = 0


def has(s, ok=True):
    global n
    assert ok, f'the sum behind {s!r} is wrong'
    assert s in MD, f'not on the page: {s!r}'
    n += 1


# the bill
def bill(h, m, o, ph, pm, po):
    return h * Fr(ph) + m * Fr(pm) + o * Fr(po)


old, new = ('0.07', '0.56', '1.68'), ('0.028', '0.28', '0.42')
a, b = bill(18, 2, 1, *old), bill(18, 2, 1, *new)
has('18 × $0.07 = $1.26 | 18 × $0.028 = $0.504', a == Fr('4.06') and 18 * Fr('0.07') == Fr('1.26') and 2 * Fr('0.56') == Fr('1.12'))
has('| **$4.06** | **$1.484** |', b == Fr('1.484') and 18 * Fr('0.028') == Fr('0.504'))
has('Our example bill fell by 63%', round(100 * (1 - b / a)) == 63)
has('output token fell by 75%', 1 - Fr('0.42') / Fr('1.68') == Fr(3, 4))
has('2 × $0.56 = $1.12 | 2 × $0.28 = $0.56'); has('1 × $1.68 = $1.68 | 1 × $0.42 = $0.42'); has('90% of the input is cached', 18 / 20 == .9)
has('$2.24 before and $0.70 after', bill(0, 1, 1, *old) == Fr('2.24') and bill(0, 1, 1, *new) == Fr('0.70'))
has('from $4.06 to $1.48'); has('18 of the 20 million')
rows = json.load(open(os.path.join(HERE, 'results', 'v32_partb_prices.json')))['rows']
assert [round(r[5], 2) for r in rows] == [2.9, 4.06, 1.48, 1.06, 1.91] and all(abs(r[5] - (18 * r[2] + 2 * r[3] + r[4])) < 1e-9 for r in rows)

# the turn of a pair: the formula against complex numbers, and its derivation from the two unit points
for t in (0.3, 1.0, 2.5):
    for x, y in ((1, 0), (0, 1), (2, -3)):
        z = complex(x, y) * complex(math.cos(t), math.sin(t))
        assert abs(x * math.cos(t) - y * math.sin(t) - z.real) < 1e-12 and abs(x * math.sin(t) + y * math.cos(t) - z.imag) < 1e-12
        assert abs(math.hypot(x, y) - abs(z)) < 1e-12
has("a' = a\\cos\\theta - b\\sin\\theta, \\qquad b' = a\\sin\\theta + b\\cos\\theta")
has('$$(0, 1)$$ goes to $$(-\\sin\\theta, \\cos\\theta)$$')
has('\\cos 1 \\approx 0.54', round(math.cos(1), 2) == 0.54); has('\\sin 1 \\approx 0.84', round(math.sin(1), 2) == 0.84)


def rope(x, pos, pairs):
    y = list(x)
    for i, (p, q) in enumerate(pairs):
        t = pos * 10000 ** (-2 * i / len(x))
        y[p], y[q] = x[p] * math.cos(t) - x[q] * math.sin(t), x[p] * math.sin(t) + x[q] * math.cos(t)
    return [round(v, 2) for v in y]


has('(0.54, **0.84**, 0, 0)', rope([1, 0, 0, 0], 1, [(0, 1), (2, 3)]) == [.54, .84, 0, 0])
has('(0.54, 0, **0.84**, 0)', rope([1, 0, 0, 0], 1, [(0, 2), (1, 3)]) == [.54, 0, .84, 0])
r = json.load(open(os.path.join(HERE, 'results', 'v32_partb_rope.json')))
has('kept only 5.0% of the right picks', f"{r['same']:.1%}" == '5.0%'); has('128 / 4{,}096 \\approx 3.1\\%', f'{128 / 4096:.1%}' == '3.1%')

# other numbers
has('about 7.4 times faster', round(106.067 / 14.327, 1) == 7.4); has('14.3 millionths'); has('against 106.1')   # the report prints 7.411 from unrounded times
has('about an eighth of it', round(1_000_000 / 131_072) == 8)
has('about four times as many pairs', round((2 * 10**5) * (2 * 10**5 + 1) / (10**5 * (10**5 + 1)), 3) == 4); has('about 57 degrees', round(math.degrees(1)) == 57)
has('within about one point', max(abs(x - y) for x, y in ((94.17, 93.1), (92.5, 92.5), (90.0, 90.2))) < 1.1)
for s in ('| 94.17 | 93.1 |', '| 92.50 | 92.5 |', '| 90.00 | 90.2 |'): has(s)
print(f'{n} printed statements checked, all right')
