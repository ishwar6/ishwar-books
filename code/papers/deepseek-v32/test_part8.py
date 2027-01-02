"""Tests for Part 8: every displayed equation and worked number, computed from scratch, must be printed on the page."""
import json, math, os, random, re, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = open(os.environ.get('PAGE', os.path.join(HERE, 'part8.md'))).read()
load = lambda n: json.load(open(os.path.join(HERE, 'results', f'v32_part8_{n}.json')))
n_ok = 0


def has(*texts):
    global n_ok
    for t in texts:
        assert t in PAGE, f'not on the page: {t!r}'
        n_ok += 1


# the two sums, by adding step by step and by the formula
P, S = 600, 100
drop = lambda n: sum(P + i * S for i in range(1, n + 2))
keep = lambda n: P + (n + 1) * S
for n in range(0, 30):
    assert drop(n) == (n + 1) * P + (n + 1) * (n + 2) // 2 * S
has(f'$$4 \\times 600 + 10 \\times 100 = {drop(3):,}$$'.replace(',', '{,}'), f'$$600 + 4 \\times 100 = {keep(3):,}$$'.replace(',', '{,}'), f'takes {drop(3) / keep(3):.1f} times as many')
has(f'3 × 600 + 6 × 100 = {drop(2):,} tokens', f'600 + 3 × 100 = {keep(2)} tokens')
has(f'writes {keep(10):,} thinking tokens. The one that loses them writes {drop(10):,}')
rows = {r[0]: r for r in load('rules')['rows']}
for n in rows:                                          # the simulation agrees with both formulas, and one token saved = one more token read
    _, dw, dr, dl, kw, kr, kl = rows[n]
    assert dw == drop(n) and kw == keep(n) and kr - dr == dw - kw
assert round(0.42 / 0.028) == 15; has('cost 0.42 dollars', 'cost 0.28 dollars, or 0.028'); has('15 times cheaper', f'only {0.42 / 0.28:.1f} times cheaper')

# the encoder run
e = load('encode'); v = {r['name']: r for r in e['v32']}; u = {r['name']: r for r in e['user_messages']}; w = {r['name']: r for r in e['v4']}
assert v['1.3']['kept'] == ['1', '2'] and v['2.1']['kept'] == [] and v['2.1']['dropped'] == ['1', '2', '3'] and len(v['2.1']['calls']) == 2
assert u['1.2']['dropped'] == ['1'] and u['1.3']['dropped'] == ['1', '2'] and w['2.1']['kept'] == ['1', '2', '3']
has(f'from {v["1.3"]["tokens"]} to {v["2.1"]["tokens"]} tokens')

# the small real model
r = load('rethink'); k, d = r['kept'], r['dropped']
has(f'{st.median(k["tokens"]):.0f} tokens with the old thoughts', f'{st.median(d["tokens"]):.0f} without', f'in {r["more"]} of {r["pairs"]} pairs')
open_ = sum('</think>' not in x for x in k['texts']); open_d = sum('</think>' not in x for x in d['texts']); zero = sum(t == 0 for t in k['tokens']); assert zero == 5
has(f'{open_} of the {r["pairs"]} replies never closed', f'only {open_d} stayed open')
both = [i for i in range(r['pairs']) if '</think>' in k['texts'][i] and '</think>' in d['texts'][i]]
has(f'only {len(both)} pairs', f'medians are {st.median(k["tokens"][i] for i in both)} and {st.median(d["tokens"][i] for i in both)} tokens')
CALL = re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.S)
clean = lambda x: '</think>' in x and len(CALL.findall(x)) == 1 and bool(CALL.fullmatch(x.split('</think>', 1)[1].strip()))      # one call after closed thinking, nothing else
strict = [sum(g and clean(x) for g, x in zip(z['ok'], z['texts'])) for z in (k, d)]
has(f'{strict[0]} of 21 and {strict[1]} of 21')
assert all('</think>' not in x for x, good in zip(k['texts'], k['ok']) if good) and all(x.count('<tool_call>') >= 3 for x in r['first'])
has(f'{sum(k["ok"])} of {r["pairs"]} with the thoughts', f'{sum(d["ok"])} of {r["pairs"]} without')

# at least one good try
hit = lambda p, G: 1 - (1 - p) ** G
has(f'$$0.99^{{16}} = {0.99 ** 16:.3f}$$', f'$${hit(.01, 16):.3f}$$', f'{hit(.01, 16):.1%} of cases')
has(f'in {hit(.001, 4):.1%} of cases, and a group of 16 in {hit(.001, 16):.1%}', f'0.98^16 = {hit(.02, 16):.3f}')
assert round(1 / hit(.001, 4), -1) == 250 and round(1 / hit(.01, 16)) == 7

# the update rule: the sum equals mean x (1 - mean) for every p and every group; the slope by a numerical derivative
for G in (4, 16):
    for good in range(G + 1):
        for p in (0.01, 0.3, 0.9):
            x = [1] * good + [0] * (G - good); m = good / G
            assert abs(sum((a - m) * (a - p) for a in x) / G - m * (1 - m)) < 1e-12
sig = lambda x: 1 / (1 + math.exp(-x)); h = 1e-6
for x in (-4.6, 0.3, 2):
    assert abs((math.log(sig(x + h)) - math.log(sig(x - h))) / (2 * h) - (1 - sig(x))) < 1e-6
    assert abs((math.log(1 - sig(x + h)) - math.log(1 - sig(x - h))) / (2 * h) + sig(x)) < 1e-6
m = 1 / 16; dx = m * (1 - m); x0 = math.log(.01 / .99)
has(f'$$\\bar r = {m}$$', f'$$\\Delta x = {m} \\times {1 - m} = {dx:.4f}$$', f'turns it into {sig(x0 + dx):.2%}', f'a chance of 1% to {sig(x0 + dx):.2%}', f'= {x0:.4f}$$', f'= {x0 + dx:.4f}$$')

c = {row[0]: row for row in load('cold')['rows']}
has(f'within about {c[.01][2]:.0f} steps', f'At 0.1% it takes about {c[.001][2]:,.0f}'); assert c[0.0][3] == 0 and c[.0001][3] == 0
assert round(c[.001][2] / c[.01][2]) == 8
# groups of 16 and of 4 from a start at 0.1%: the steps and the tries
def steps(G, seed):
    rng, x = random.Random(seed), math.log(.001 / .999)
    for t in range(3001):
        p = 1 / (1 + math.exp(-x))
        if p >= .9: return t
        m = sum(rng.random() < p for _ in range(G)) / G; x += m * (1 - m)
    return 3001
g16, g4 = (st.median(steps(G, s) for s in range(200)) for G in (16, 4))
has(f'from {g16:,.0f} to {g4:,} steps', f'{g16:,.0f} × 16 = {16 * g16:,.0f}', f'{g4:,} × 4 = {4 * g4:,.0f}')
print(f'part 8: all checks passed, {n_ok} printed numbers compared with the page')
