"""Recomputes the numbers of the one-page summary and checks that the page prints them. Usage: python test_summary.py"""
import math, os, re
from testlib import H, config, load
from v41_part14_tables import T1, T3, T4, error
s = open(os.path.join(H, 'summary.md')).read()


def says(*words):
    for w in words: assert w in s, f'the summary does not say: {w}'


def only(pattern, *values):
    """Every number at this place of the page is the right one, also where it is said twice."""
    got = re.findall(pattern, s); assert got and set(got) <= set(values), f'{pattern}: {got} is not {values}'


# the problem: 100,000 old tokens, 1,000 new ones
room = load('v41_part1_room')['bytes']; old, new = int(room['V4-Flash']), int(room['V4.1-Flash']); assert (old, new) == (3514, 890)
assert round(old * 1e5 / 1e6) == 351 and round(new * 1e5 / 1e6) == 89 and 100000 + 1000 == 101000
says(r'100{,}000 \times 3{,}514 \approx 351', 'yes: 101,000 tokens', '89 million bytes in place of 351 million', 'V4-Flash keeps 3,514 bytes', 'keeps 890 bytes for each token', 'Sharing brings this to 890', 'with 1,000 tokens, and answers with 10.', 'answer of 10.', 'A file of 1,000 tokens')
only(r'(\d+,\d+) old tokens', '100,000', '5,120'); only(r'(\d,\d+) new (?:tokens|ones)', '1,000'); assert round(new / old, 2) == .25; says('about a quarter of what V4-Flash needs', 'about an eighth on disk')
f = config('V4-Flash'); r = f['compress_ratios'][:f['num_hidden_layers']]; assert sum(x in (4, 128) for x in r) == 41 and len(r) == 43; says('41 of 43 layers')
# idea 1
c = config('V4.1-Flash')['text_config']; L, W = c['num_hidden_layers'], 128; assert L == 40
assert 1000 * L == 40000 and 1000 * 20 + W * 20 == 22560 and round(100 * 22560 / 40000) == 56; says(r'1{,}000 \times 40 = 40{,}000', r'1{,}000 \times 20 + 128 \times 20 = 22{,}560', r'56\%', 'comes close to 50%', r'$$128 \times 20$$', 'the newest 128 tokens must')
assert (2 * 1 + 1 * 1, 2 * 0 + 1 * 3) == (3, 3); says('$$(2, 1)$$', r'\begin{pmatrix}1 & 0\\ 1 & 3\end{pmatrix}', r'(2 + 1,\ 0 + 3) = (3, 3)'); only(r'house with (\d+) floors', '40'); only(r'all (\d+) floors', '40'); only(r'last (\d+)(?! and| solved)', '128', '2'); only(r'climb (\d+) floors', '20'); only(r'after (\d+) layers', '20'); only(r'at layer (\d+)', '20')
# idea 2
src = c['kv_source_layer_ids']; m = [c['compress_ratios'][l] for l in src]; e = 512 * 4 // 8 + 512 // 16 + 128 * 4 // 8 + 4; assert m == [2, 2, 2, 1] and e == 356 and e * sum(1 / x for x in m) == 890
share = load('v41_part4_share'); assert round(share[1]['bytes']) == 10324 == 29 * e and share[1]['lists'] == 38
says('only 4 of the 40 layers', r'356 \times \left(\tfrac12 + \tfrac12 + \tfrac12 + 1\right) = 890', r'356 \times (9 + 20) = 10{,}324', 'The 18 lower ones', 'the 20 upper ones', 'each of the 38 layers', 'up to 512 entries', 'have 20 cabinets', '2 shared lists worked as well as 7'); only(r'\$\$e = (\d+)\$\$', '356'); assert 40 - 2 - 8 == 30
t = load('v41_part4_recall'); assert abs(t['own']['curve'][-1] - t['shared']['curve'][-1]) < .5
# idea 3
assert L * W == 5120 and 1 / 2 * 1 / 4 == 1 / 8; says(r'40 \times 128 = 5{,}120', r'\frac12 \times \frac14 = \frac18', 'by as much as 0.17', 'reads only the last 128')
# idea 4
k = 12 / 6; E2M1 = (0, .5, 1, 1.5, 2, 3, 4, 6); q = [min(E2M1, key=lambda a: abs(a - x / k)) for x in (12, 3, .3)]; assert k == 2 and q == [6, 1.5, 0] and [a * k for a in q] == [12, 3, 0] and 2 * len(E2M1) - 1 == 15
assert [x / k for x in (12, 3)] == [6, 1.5] and round(.3 / k, 2) == .15 and round(.3 / (.6 / 6)) == 3
says('only 15 different values: 0, 0.5, 1, 1.5, 2, 3, 4 and 6', '12, 3 and 0.3. The scale is $$12 / 6 = 2$$', 'they are 6, 1.5 and 0.15, and stored as 6, 1.5 and 0. We read back 12, 3 and 0.', 'both 12 and 0.3', 'the scale is 2, and 0.3 becomes 0.15', 'the scale is about 0.1, and 0.3 is stored as 3')
assert 512 * 4 / 8 == 256 and 512 / 16 == 32 and 256 + 32 == 288 and 448 + 128 + 8 == 584 and 288 + 68 == 356; says(r'512 \times 4 / 8 = 256', 'the 32 scales', 'one byte each: 288 bytes. V4 needed 584.', r'128 \times 4 / 8 + 4 = 68', '288 + 68 = 356', 'most of them had 8 bits', 'windows keep 8 bits', 'An entry has 512 numbers', 'Let 16 neighbours')
only(r'(\d+) bits', '4', '8'); only(r'(?:of the|all|only|The|are the|of) (\d+) numbers', '16'); only(r'(\d+) of them with their shared', '16'); says('From 4K to 1M tokens'); fl = load('v41_part1_flops')['V4.1-Flash']; assert 1.2 < fl[-1] / fl[0] < 1.3
# the machine
assert 14 * 3 == 42 and c['n_routed_experts'] == 384 and c['num_experts_per_tok'] == 6; says('552 billion weights', '6 of 384', 'only 16 billion weights', '8 billion on one that is read', '42 × 42')
n, d = 4, c['hidden_size']; assert (4 * n + 4, 2 * n + 2, d) == (20, 10, 5120); says(r'(4n + 4)\,d = 20\,d', r'(2n + 2)\,d = 10\,d', '$$n = 4$$', 'd = 5{,}120')
assert 2 * 3 * 8 == 48 and 2 * 196 == 392; says(r'2 \times 3 \times 8 = 48', '196 billion more weights', 'that is 392 billion', 'The last 2, 3 and 4 tokens', 'guesses five tokens')
assert round(1 + .9 + .9 * .8, 2) == 2.62; says('With 0.9 and 0.8', '1 + 0.9 + 0.72 = 2.62')
unit = lambda v: [round(x / math.hypot(*v), 2) for x in v]; assert math.hypot(6, 8) == 10 and unit((6, 8)) == [.6, .8] and unit((.02, .06)) == [.32, .95]; says('$$(6, 8)$$ has length 10 and becomes $$(0.6, 0.8)$$', '$$(0.02, 0.06)$$ becomes $$(0.32, 0.95)$$', 'need only 15 to read and 11 to write')
tr = str(load('v41_part9_train')); assert tr
# practice
fee = lambda b: .3 * math.exp(-(b - 25) / 30); assert fee(25) == .3 and round(fee(100), 3) == .025; says('$$k_0 = 0.3$$, $$b_{min} = 25$$', r'\tau = 30', 'costs 0.3 at effort 25', r'0.3 \times e^{-75/30} \approx 0.025', 'from 1 to 100', 'over 40 specialists')
v = [1, 1, 1, 2, 2, 3, 4, 18]; assert round(100 - 100 * sum(v) / (8 * max(v))) == 78; says('78% of the time', 'kept 99% of the places', 'gave 30%')
w = open(os.path.join(H, 'results', 'v41_part13_wait_stdout.txt')).read(); assert '99%' in w and '30%' in w
# results
best = lambda key: max(x for x in T3[key][:4] if x is not None)
for name, v in (('SimpleQA Verified, facts', T1['Simple-QA verified']), ('BigCodeBench, code', T1['BigCodeBench'])): says(f'| {name} | {v[0]} | {v[1]} | {v[2]} | |')
for name, key in (('GPQA Diamond, science questions', 'GPQA Diamond'), ('DeepSWE, tasks in real software', 'DeepSWE v1.1'), ('Terminal-Bench 2.1, work in a terminal', 'Terminal-Bench 2.1'), ('Terminal-Bench 4.0, harder work', 'Terminal-Bench 4.0')):
    v = T3[key]; says(f'| {name} | {v[5]} | {v[4]} | {v[6]} | {best(key)} |')
assert all(v[6] > v[5] for v in T3.values() if v[5] is not None); work = list(T3)[4:]; assert all(T3[k][6] > T3[k][4] for k in work if T3[k][4] is not None)
assert round(100 * (error(.742, 800) ** 2 + error(.74, 800) ** 2) ** .5, 1) == 2.2 and min(T4['DeepSWE v1.1']) == 65.5 and max(T4['DeepSWE v1.1']) == 74.2 and len(T4['DeepSWE v1.1']) == 8 and 20 < 51.8 - 31.2 < 21
says('1,600 billion weights, 49 billion at work', '74.2 against 74.0', '800 separate tries', 'about 2.2 points', 'Four layers are Full, four are Reindex and 30 are Reuse', 'between 65.5 and 74.2', 'more than 20 points ahead', 'from 67.1 to 76.3', 'roughly 2.5 times', 'From effort 25 to 100', 'each try had 8 hours', '30.04% of the tries were nearly perfect, and with a single agent 20.39%', 'up to about 64K tokens', 'eight reasoning tests')
# recall
assert 6 * 200 / 2 == 600 and 3 * 200 / 2 == 300; says(r'6 \times 200 / 2 = 600', 'there are 3 lists, so 300', 'keeps 6 lists', 'has 200 bytes and covers 2 tokens')
says('from Tables 1 and 3', 'Our 100,000 tokens now need', 'A_{l-1} X_l', 'these 100,000 old and 1,000 new tokens', 'only the mean of 0, 0 and 0', r'\frac{\max_i |x_i|}{6}', r'$$H_{L/2}$$ holds', r'C_l = H_{L/2}\, W_l', 'Idea 1: read with half', 'Idea 2: one cabinet', 'Idea 3: make the newest', 'Idea 4: write with four bits')
i = open(os.path.join(H, 'index.md')).read(); assert '(v41-the-whole-paper-on-one-page.md)' in i
links = re.findall(r'\[(?:Parts? )?(\d+)\]\(part-(\d+)-', s); assert len(links) > 8 and all(x == y for x, y in links), links      # the name of a link is the part that it opens
print('summary: all equations and numbers hold')
