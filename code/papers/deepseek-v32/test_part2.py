"""Checks each displayed equation and worked number of Part 2 from scratch. Usage: python test_part2.py"""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part2.md')).read()
def says(*words):
    for w in words: assert w in s, f'the page does not say: {w}'
q, w = [(1, 0), (0, 1)], [2, 1]; words = {'teapot': (3, -1), 'silver': (-2, 2), 'and': (-1, -1)}
dot = lambda a, b: sum(x * y for x, y in zip(a, b))
score = lambda k, relu=True: sum(wj * (max(dot(qj, k), 0) if relu else dot(qj, k)) for qj, wj in zip(q, w))
assert [score(k) for k in words.values()] == [6, 2, 0]; says('The scores are 6, 2 and 0')
assert score(words['silver'], False) == -2 and score(words['teapot'], False) == 5; says('| **2** | **-2** |', 'from 6 to 5')
one = tuple(sum(wj * qj[i] for qj, wj in zip(q, w)) for i in (0, 1)); assert one == (2, 1); says('= (2, 1)$$')
for k in words.values(): assert dot(one, k) == score(k, False)
a, b = 64 * 128, 128 * (576 + 512); assert round(b / a) == 17; says('8{,}192', '139{,}264', '17 times more')
r = json.load(open(os.path.join(H, 'results', 'v32_part2_speed.json')))['rows']; t = {x[0]: x for x in r}[131072]
says(f'takes {t[1]:.2f} ms', f'takes {t[3]:.2f} ms', f'{t[1] / t[3]:.1f} times faster')
d = json.load(open(os.path.join(H, 'results', 'v32_part2_real.json'))); i = d['layers'].index(12); R = d['rows']
says(f"hold {R['best possible'][i]:.1%}", f"hold {R['indexer with ReLU'][i]:.1%}", f"holds {R['recent + first'][i]:.1%}")
gaps = [100 * (x - y) for x, y in zip(R['best possible'], R['indexer with ReLU'])]; assert d['layers'][gaps.index(max(gaps))] == 18; says(f'layer 18: {max(gaps):.1f} points')
assert (2097152000 + 943718400000) > 940e9 and .5 + .3 == .8 and .5 + .2 == .7
assert round(100 * (R['indexer with ReLU'][i] - R['recent + first'][i])) == 5 and round(100 * sum(R['same pick in 8 bits']) / 3) == 98; says('In layer 12, the first token plus the 63 latest', 'about 98%', 'two small indexers', 'The current token is a candidate too')
print('part 2: all equations and numbers hold')
