"""Checks each equation and number of the six pages of Part 5. Usage: python test_part5.py"""
from testlib import Page, ceil, kv
p = Page('5'); says = p.says; r = p.r; p.outputs()
G = 2 ** 30; assert [round(g * G / kv(h, l) / 1000, 1) for g, h, l in ((12, 5120, 40), (21, 9216, 64), (264, 12288, 96))] == [15.7, 9.6, 60.1] and round(15728 / 2048, 2) == 7.68; says('7.68 requests', '9,557', '15,728 slots')
L = r['lengths']; assert round(L['ShareGPT']['prompt_mean'] / L['Alpaca']['prompt_mean'], 1) == 8.1; says('8.1 times longer'); assert round(161.31 / 19.31, 1) == 8.4 and round(337.99 / 58.45, 1) == 5.8; says('161 and 338 tokens', '19 and 58')
assert (2 / 100, 4 / 50, 2 / 10) == (.02, .08, .2) and round((.02 + .08 + .2) / 3, 2) == .1 and (3 / 30 + 1 / 5) / 2 == .15 or abs((3 / 30 + 1 / 5) / 2 - .15) < 1e-9; says('/ 3 = 0.10$$', 'The mean is 0.15', '6 / 100 = 0.06')
two = lambda n: 1 << (n - 1).bit_length(); assert 19 + 25 == 44 and two(44) == 64 == two(19 + two(25)) and ceil(44, 16) * 16 == 48 and round(2048 / 44) in (46, 47); says('= 44$$ slots', 'vLLM ends with 48', 'more than 46 times')
assert two(100 + two(40)) == 256 == two(140) and ceil(140, 16) * 16 == 144; says('100 + 64 = 164', 'so 144 slots')
W = lambda l, m=10: 1 / (m - l); assert [round(60 * W(x)) for x in (5, 8, 9)] == [12, 30, 60] and round(W(9.9)) == 10; says('or 12 seconds', '30 seconds', '$$W = 10$$ minutes'); assert 1 / (20 - 10) == .1 and 1 / (20 - 18) == .5
rho = .8; assert abs(sum(n * (1 - rho) * rho ** n for n in range(500)) - rho / (1 - rho)) < 1e-9 and abs(rho / (1 - rho) / 8 - W(8)) < 1e-9; says(r'L = \rho / (1 - \rho) = \lambda / (\mu - \lambda)')
c = r['capacity']['ShareGPT']; v = c['vLLM']; assert (round(v / c['Orca (Oracle)'], 1), round(v / c['Orca (Pow2)'], 1), round(v / c['Orca (Max)'], 1)) == (1.4, 1.9, 2.0); says('1.4 times the load of Orca (Oracle) and 2.0 times')
assert 40 * 4 / 16 == 10 and 100 * 4 / 20 == 20 and round(400 / 14, 1) == 28.6; says('40 \\cdot 4 / 16 = 10', '= 28.6 requests'); assert 15728 - 7 * 2048 == 1392 and round(15728 / 37.54) == 419; says('1,392 slots', '419 slots')
says('30.42', '13.62', '7.00', '2.4 times the tokens per step became only 1.3 times'); assert round(37.54 / 7, 1) == 5.4; says('5.4 times')
s = r['sharing']; assert round(s['Alpaca']['2'], 2) == 4.51 and round(s['ShareGPT']['6'], 2) == 34.56; says('4.51% to 7.52%', '20.74% to 34.56%')
bl = lambda P, n, l: (n * ceil(l, 16), P // 16 + n * (ceil(l, 16) - P // 16)); assert bl(18, 2, 24) == (4, 3) and bl(40, 4, 50) == (16, 10) and 6 / 16 == .375; says('1 block of 4, or 25%', '6 of 16, or 37.5%')
b = r['blocks']['latency']; assert round(b['Alpaca'][4], 3) == .1 and round(b['Alpaca'][-1], 3) == .392 and round(b['ShareGPT'][-1], 3) == .15; says('from 0.100 to 0.392', 'from 0.076 to 0.150')
assert round(.7 + .3 * 1.25, 3) == 1.075 and round(1.075 * 1.5, 2) == 1.61 and round(2 / 1.6125, 2) == 1.24; says('= 1.075 times', '= 1.61 times', 'That is 1.24 times')
says('Serving neural networks that are not LLMs', 'from about 137 ms to about 33 ms', 'near 0.25 requests per second', '20% to 26% slower', '1.7 to 2.7 times', '3.58 times', '37.6% to 55.2%, and 44.3% to 66.3%', '6.1% to 9.8%', '16.2% to 30.5%')
# replay of the simulator on the saved lengths and the saved step-time fit: numbers that the JSON does not hold
import json as _j, random, statistics
from collections import deque
import os as _o
_h = _o.path.dirname(_o.path.abspath(__file__)); _d = _j.load(open(_o.path.join(_h, 'results', 'part5.json'))); _src = open(_o.path.join(_h, 'vllm_part5.py')).read()
_code = _src[_src.index('def step_time'):_src.index('SYSTEMS = [')]; _a = 'area += len(running) * dt; iters += 1\n'; assert _code.count(_a) == 1
_code = _code.replace(_a, _a[:-1] + '; LOG.append((len(running), sum(P[q] + gen[q] + 1 for q in running), bool(waiting)))\n')
_g = dict(S=15728, A_STEP=_d['step']['a'], B_REQ=_d['step']['b'], C_TOK=_d['step']['c'], E_PRE=_d['step']['e'], LOG=[], deque=deque, statistics=statistics, random=random); exec(_code, _g)
def _run(ds, system):
    reqs = random.Random(1).sample(list(zip(_d['lengths'][ds]['prompts'], _d['lengths'][ds]['outputs'])), 1000); _g['LOG'].clear(); out = _g['simulate'](system, reqs, [0.0] * 1000); log = _g['LOG']; busy = [x for x in log if x[2]]
    assert abs(out['batched_busy'] - _d['batch'][ds][system]['sim']) < 1e-9
    return len(busy), len(log), sum(x[0] for x in log) / len(log), sum(x[1] for x in busy) / sum(x[0] for x in busy), 1000 * out['end'] / len(log)
_s, _o2, _al = _run('ShareGPT', 'vLLM'), _run('ShareGPT', 'Orca (Oracle)'), _run('Alpaca', 'vLLM')
assert round(_s[3]) == 404 and round(_s[4], 1) == 36.6 and round(_o2[4], 1) == 19.8 and _al[:2] == (248, 581) and round(_al[2], 2) == 103.92
says('About 404 of them hold tokens', '19.8 ms with Orca (Oracle) and 36.6 ms', 'only the 248 steps', 'Over all 581 steps its average is 103.92')
assert 8 / 160 == .05 and round(L['ShareGPT']['output_mean'] / L['Alpaca']['output_mean'], 1) == 5.0; says('its answers 5.0 times longer')
p.known('0.05', 103.92, 19.8, 248, 300, 404, 581, '0.01', '0.02', '0.06', '0.08', '0.10', '0.15', '0.20', .68, .85, 1.075, 1.24, 1.25, 1.61, 28.6, 37.5, 137, 144, 161, 164, 204, 338, 419, 1392, 4096, 5299, 7200, 7350, 8192); p.done()
