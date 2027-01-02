"""Recomputes every worked number of source part 7 and checks that the text prints it. Usage: python test_h7.py [file]"""
import json, math, os, re, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); T = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, 'part7.md')).read()
res = lambda n: json.load(open(os.path.join(H, 'results', n + '.json'))); bad = []; n = 0
def has(*s):
    global n
    for x in s:
        n += 1
        if x not in T: bad.append(x)
f = lambda v, d=2: f'{v:.{d}f}'
pc = lambda v, d=1: f'{100 * v:.{d}f}%'
def sci(v, d=2): e = math.floor(math.log10(v)); return f'$${v / 10 ** e:.{d}f} \\times 10^{{{e}}}$$'

# 1. loss, perplexity, work
has(f'$$-\\ln 0.9 = {f(-math.log(.9), 3)}$$', f'the cost would be {f(-math.log(.01), 3)}', f'$$-\\ln 0.60 = {f(-math.log(.6), 3)}$$', f'one nat is about {f(1 / math.log(2))} bits', f'A loss of 2.0 is a perplexity of {f(math.exp(2))}', f'$$\\ln 128{{,}}000 = {f(math.log(128000))}$$', f'$$-\\ln 0.5 = {f(-math.log(.5), 3)}$$')
L = res('h7_letters'); c = L['count']; has(f'a letter costs {f(c[0])} bits', f'bring that to {f(c[6])}', f'needs {f(L["gpt2"])} bits', f'{L["letters"]:,} letters of Wikipedia', f'The machine counted {round(L["train"] / 1e6)} million letters')
for name, N, D in (('GPT-3 (2020) | 175B | 300B', 175e9, 300e9), ('Gopher (2021) | 280B | 300B', 280e9, 300e9), ('Chinchilla (2022) | 70B | 1.4T', 70e9, 1.4e12), ('Llama 3 405B (2024) | 405B | 15.6T', 405e9, 15.6e12), ('DeepSeek-V3 (2024) | 37B active | 14.8T', 37e9, 14.8e12), ('DeepSeek-V4-Pro (2026) | 49B active | 33T', 49e9, 33e12)):
    r = D / N; has(f'| {name} | {sci(6 * N * D)} | {r:.1f} |' if r < 10 or 'Llama' in name else f'| {name} | {sci(6 * N * D)} | {r:.0f} |')
has(f'| Llama 3 8B (2024) | 8B | 15T | {sci(6 * 8e9 * 15e12, 1)} | {15e12 / 8e9:,.0f} |', f'$$6 \\times 10^9 \\times 2 \\times 10^{{10}} = {6e9 * 2e10 / 1e20:.1f} \\times 10^{{20}}$$', f'$$10^{{-0.076}} = {f(10 ** -.076)}$$', f'by about {100 * (1 - 10 ** -.076):.0f}%')
def chin(N, D, E=1.69, A=406.4, B=410.7, a=.34, b=.28): return A / N ** a, B / D ** b, E + A / N ** a + B / D ** b
def opt(C, A=406.4, B=410.7, a=.34, b=.28): N = (a * A / (b * B)) ** (1 / (a + b)) * (C / 6) ** (b / (a + b)); return N, C / 6 / N
g, h = chin(280e9, 300e9), chin(70e9, 1.4e12)
has(f'The size part is {f(g[0], 4)} and the data part is {f(g[1], 4)}, so $$L = {f(g[2], 4)}$$', f'the parts are {f(h[0], 4)} and {f(h[1], 4)}, so $$L = {f(h[2], 4)}$$')
has(f'the exponent is {f(.28 / .62, 3)} for size and {f(.34 / .62, 3)} for data'); N, D = opt(5.76e23); has(f'{N / 1e9:.1f}B weights and about {D / N:.0f} tokens for each')
N, D = opt(5.76e23, 482.01, 2085.43, .3478, .3658); has(f'Their values give {D / N:.1f}')
C = 6 * 8e9 * 15e12; N, D = opt(C); s, o = chin(8e9, 15e12)[2], chin(N, D)[2]; has(f'gets a loss of {f(s, 4)}', f'has {N / 1e9:.1f}B weights and a loss of {f(o, 4)}', f'only {f(round(s, 4) - round(o, 4), 4)} worse, and it needs about {N / 8e9:.1f} times less arithmetic')
S = res('h7_scaling'); has(f'the same {S["letters"] / 1e6:.1f} million letters', f'power of {f(S["k"], 3)}', f'guessed {f(S["guess"], 3)} for the largest', f'really was {f(S["rows"][4][2], 3)}', f'within {100 * S["worst"]:.1f}%')

# 2. data
sh = lambda s: {tuple(s.split()[i:i + 3]) for i in range(len(s.split()) - 2)}; a, b = sh('the cat sat on the mat and looked out of the window'), sh('the cat sat on the mat and looked out of the door')
assert len(a) == len(b) == 10 and len(a & b) == 9 and len(a | b) == 11; has(f'$$J = 9/11 = {f(9 / 11, 3)}$$', f'$$J^8 = {f(.75 ** 8, 3)}$$', f'$$1 - 0.900^{{14}} = {f(1 - .9 ** 14)}$$'); assert abs(1 - (1 - .75 ** 8) ** 14 - .77) < .005 and round(1 - .75 ** 8, 3) == .9
p = .25 ** 8; assert abs(p - .000015) < 1e-6 and abs(1 - (1 - p) ** 14 - .0002) < 2e-5; assert 1.3 / 15 < .1 and 300 / 38 > 7
e = res('h7_clean')['edu']; has(f'a lesson {f(e["a lesson"])}, a maths example {f(e["a maths example"])}, a news item {f(e["a news item"])}, a diary minus {f(-e["a diary"])}, a shop page minus {f(-e["a shop page"])} and a menu bar {f(abs(e["a menu bar"]))}'); assert all((round(v) >= 3) == (k in ('a lesson', 'a maths example')) for k, v in e.items()); assert all(abs(h - fo) < .05 for _, h, fo in res('h7_clean')['pairs'])
t = res('h7_tokens'); assert t['steps'][0] == ['e', 's', 9] and list(t['lowest']) == ['low', 'est</w>'] and 6 + 3 == 9; has(f'one token holds {f(t["per"])} letters', f'the Tamil sentence takes {t["langs"]["Tamil"][0]} tokens, and the English one takes {t["langs"]["English"][0]}', f'Tamil takes {t["langs"]["Tamil"][1]}', f'| GPT-2 | 2019 | {t["sizes"][0]:,} |'); assert 2.9 < t['sizes'][1] / t['sizes'][0] < 3.1

# 3. the layer
x = np.array([1, 2, 3, 4.]); r = math.sqrt((x ** 2).mean()); has(f'$$30/4 = {(x ** 2).mean():.1f}$$, and its root is {f(r, 3)}', '$$[' + ', '.join(f(v, 3) for v in x / r) + ']$$'); r = math.sqrt(12.5); has(f'$$(9 + 16)/2 = 12.5$$, and its root is {f(r, 3)}. The result is $$[{f(3 / r, 3)}, {f(4 / r, 3)}]$$')
z = 2 / (1 + math.exp(-2)); has(f'SiLU(2) is {f(z, 4)}, so $${f(z, 4)} \\times 3 = {f(3 * z, 3)}$$'); assert abs(3 * 8 / 3 - 8) < 1e-12 and 2 * 4 == 8
R = lambda t: np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); q, k = np.array([1, .5]), np.array([.8, -.2]); sc = lambda m, n: (R(.3 * m) @ q) @ (R(.3 * n) @ k); assert abs(sc(102, 100) - sc(3, 1)) < 1e-9; has(f'At positions 3 and 1 the score is {f(sc(3, 1), 4)}', f'it is again {f(sc(102, 100), 4)}', f'it is $${f(sc(5, 1), 4)}$$')
has(f'takes {8192 ** 2 * 2 / 2 ** 20:.0f} MiB', f'takes {131072 ** 2 * 2 / 2 ** 30:.0f} GiB'); kv = lambda h: 2 * 80 * h * 128 * 2; has('= ' + f'{kv(64):,}'.replace(',', '{,}') + '$$ bytes', f'would need {kv(64) * 131072 / 2 ** 30:.0f} GiB', f'| {kv(1) / 1024:.0f} KiB |', f'| {kv(8) / 1024:.0f} KiB with 8 groups |', f'{61 * 576 * 2:,} bytes, which is {2 * 61 * 128 * 128 * 2 / (61 * 576 * 2):.0f} times less')
Y = res('h7_layer'); m = [(r[2] + r[3]) / 2 for r in Y]; has(f'from {f(m[0], 3)} to {f(m[-1], 3)}', f'from {f(m[0], 3)} to {f(m[1], 3)}')

# 4. experts
E1 = (10 - .5 * 6 - .5 * 14) ** 2; E2 = .5 * (10 - 6) ** 2 + .5 * (10 - 14) ** 2; assert E1 == 0; has(f'$$0.5 \\times 16 + 0.5 \\times 16 = {E2:.0f}$$', f'$$0.5 \\times 4 + 0.5 \\times 4 = {.5 * 4 + .5 * 4:.0f}$$')
p = np.exp([2, 1, .5, .1, -.3, -1, 0, .3]); p /= p.sum(); has(f'have shares {f(p[0], 4)} and {f(p[1], 4)}. Together that is {f(round(p[0], 4) + round(p[1], 4), 4)}', f'$$0.4528/0.6194 = {f(p[0] / (p[0] + p[1]), 3)}$$ and {f(p[1] / (p[0] + p[1]), 3)}'); assert 8 * 8 / 64 == 1
x = res('h7_experts'); has(f'{f(x["A"][0], 3)} for the blend and {f(x["B"][0], 3)} for the contest', f'uses {f(x["A"][1])} experts for a case on average, and the contest {f(x["B"][1])}', f'got {x["none"][0][0]:.1f}% of the tokens without help, and the idlest {x["none"][0][7]:.1f}%', f'the range was {x["bias"][0][0]:.1f}% to {x["bias"][0][7]:.1f}%', f'from {f(x["none"][1])} to {f(x["bias"][1])}')
has(f'The other {100 * (1 - 104 / 2800):.0f}% do nothing', f'About {100 * 37 / 671:.1f}%', f'grew {round(2800 / 47, -1):.0f} times from Mixtral to Kimi K3, and the working part only {104 / 13:.0f} times', f'$$14 \\times 14 = {(224 // 16) ** 2}$$', f'gives {(1024 // 16) ** 2:,} tokens', f'$$28 \\times 28 = {(448 // 16) ** 2}$$')

# 5. training
idle = lambda p, m: (p - 1) / (m + p - 1); has(f'$$3/7 = {100 * idle(4, 4):.0f}\\%$$', f'$$3/35 = {100 * idle(4, 32):.1f}\\%$$', f'= 7/63 = {100 * idle(8, 56):.0f}\\%$$'); assert idle(8, 56) == 7 / 63
has(f'that is {70 * 16:,} GB, the full memory of {70 * 16 / 80:.0f} chips', f'7.5 billion weights, so {7.5 * 16:.0f} GB'); pk = 989.4e12 * 16384 * 86400
def adam(g, w=1., eta=.001, lam=.1): return w - eta * (g / (abs(g) + 1e-8) + lam * w)
has(f'$$1 - 0.001 \\times (1 + 0.1) = {f(adam(.5), 4)}$$', f'again {f(adam(50), 4)}'); assert 8e-7 / 8e-5 - .01 < 1e-12
d5 = 7.5; has(f'each chip holds {d5 * (4 + 12 / 64):.1f} GB', f'too, it is {d5 * (2 + 14 / 64):.1f} GB', f'$$120/64 = {120 / 64:.1f}$$ GB')
day = lambda tf: 3.8e25 / (16384 * tf * 1e12 * 86400); has(f'we estimate {day(400):.0f} to {day(380):.0f} days')
ea, eb, eA, eB = .3392, .2849, 406.4, 410.7; eN = (ea * eA / (eb * eB)) ** (1 / (ea + eb)) * (5.76e23 / 6) ** (eb / (ea + eb)); has(f'gives {eN / 1e9:.1f}B weights and {5.76e23 / 6 / eN / eN:.0f} tokens for each')
gs, gd = 406.4 / 280e9 ** .34, 410.7 / 300e9 ** .28; has(f'{100 * gd / (gs + gd):.0f}% came from the data part')
has(f'$$3.36/(1 + 4 \\times 0.1) = {3.3616 / 1.4:.1f}$$', f'$$0.8 \\times 0.75 = {.8 * .75:.1f}$$', f'$$1.7616 \\times 3 = {2 / (1 + math.exp(-2)) * 3:.3f}$$', 'so the penalty is 0.01', '8 times larger, 0.08')
has(f'it is {54 * 24 * 60 / 419:.0f} minutes, and the rule below gives {math.sqrt(2 * 54 * 24 * 60 / 419):.1f}', f'= {.25 * 2 + .75 * 6:.0f}$$')
mt = 54 * 24 / 466; has(f'$$T_f = 54 \\times 24 / 466 = {f(mt)}$$ hours, or {mt * 60:.0f} minutes', f'$$T = \\sqrt{{2 \\times 1 \\times 167}} = {math.sqrt(2 * 167):.1f}$$', f'a stop every {mt:.1f} hours', f'= \\sqrt{{1600}} = {math.sqrt(1600):.0f}$$')
q = res('h7_failures'); u = dict(map(tuple, q['sim'])); has(f'With a save every 18 minutes, {pc(u[18])} of the time', f'every four hours, it is {pc(u[240])}'); assert max(u, key=u.get) == 18 and q['data'] < 1e-12 and q['tensor'] < 1e-12 and abs(q['young'] - 18.3) < .05

# 6. serving
sm = lambda z, t: np.exp(np.array(z) / t) / np.exp(np.array(z) / t).sum(); a, b = sm([6, 2, 0], 1), sm([6, 2, 0], 4); has(f'the shares are {f(a[0], 3)}, {f(a[1], 3)} and {f(a[2], 3)}', f'they are {f(b[0])}, {f(b[1])} and {f(b[2])}')
sp = lambda a, g: (1 - a ** (g + 1)) / (1 - a); has(f'$$(1 - 0.8^5)/0.2 = {f(sp(.8, 4))}$$', f'gives {f(sp(.85, 1))} to {f(sp(.9, 1))} tokens', f'= 0.875/0.5 = {f(sp(.5, 2))}$$', f'needs {70 * 2} GB in 16 bits, {70} GB in 8 and {70 // 2} GB in 4')
d = res('h7_distill'); M = d['mean']['60000']; has(f'The teacher gets {pc(d["teacher"])}', f'it names {pc(M["raw3"])} of the 3s', f'it names {pc(M["on3"])} of them', f'{pc(M["teacher"])} against {pc(M["labels"])} with all pictures'); assert 90 < d['weights'][0] / d['weights'][1] < 110; assert 2017 - 1991 == 26 and 2015 - 1994 == 21; has('Experts waited 26 years', 'tokens waited 21')

ALL = json.load(open(os.path.join(H, '../maps/history.json')))['pages']; M = {k: ALL['writings/' + k] for k in ['inside-a-modern-language-model'] + [re.search(r'^slug: (\S+)', h, re.M)[1] for h in re.findall(r'<!--PAGE\n(.*?)-->', T, re.S)]}; num = lambda s: set(re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?', s)); P = re.split(r'<!--PAGE\n', T)
for (k, m), page in zip(M.items(), P, strict=True):
    for s in [m['centre'], m['say']] + [q for b in m['branches'] for q in [b['t']] + b['n']]:
        for v in num(s): n += 1; bad += [] if v in num(page) else [f'map {k}: {v} in "{s}"']
print(f'{n} printed values checked, {len(bad)} wrong'); [print('  MISSING:', q) for q in bad]; sys.exit(bool(bad))
