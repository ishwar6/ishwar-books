"""Checks each equation and number of the five pages of Part 6. Usage: python test_part6.py"""
from testlib import Page, ceil
p = Page('6'); says = p.says; r = p.r; p.outputs()
assert sum(r['package'].values()) == 501; says('501 lines'); assert 2 * 12 * 768 * 4 == 73728 == 72 * 1024 and round(73728 * 16 / 1e6, 1) == 1.2; says('73{,}728', '1.2 MB')
assert (1 + 1) + 2 == 4 and 4 * .25 + 8 * .25 + 2 * .5 == 4; says(r'(0.25, 0.25)', r'= 4$$')
assert [5, 0, 6][9 // 4] * 4 + 9 % 4 == 25; says('6 × 4 + 1 = 25'); assert [2, 3, 5][8 // 4] * 4 + 8 % 4 == 20; says('= 20$$')
e = r['eq4']; assert round(e['eq4_vs_lib'] * 1e7, 1) == 4.2; says(r'$$4.2 \times 10^{-7}$$'); assert r['greedy']['tokens_same'] == 8 * 48 == 384; says('384 of 384')
assert max(r['logits']) < 2.1e-5 and round(r['cow']['logprob_diff'] * 1e6, 1) == 6.2; says(r'$$6.2 \times 10^{-6}$$', r'$$2 \times 10^{-5}$$'); assert round(100 * r['sharing']['saving'], 1) == 11.2; says('11.2%', '42 block copies')
q = r['preempt']; assert q['preemptions'] == 7 and q['same'] == 6 and q['steps'] == 138 and 12 * 16 == 192 and abs(sum(q['prompt_lens']) + 6 * 64 - 460) < 5; says('192 slots', 'about 460 slots', '7 preemptions', '138 steps')
c = r['recompute']; assert round(c['token_by_token_ms'] / c['one_pass_ms']) == 28; says('28 times longer', '54 ms', '1,490 ms')
s = r['serve']; a, b = s['contiguous'], s['paged']; assert round(b['tok_s'] / a['tok_s'], 1) == 3.4 and round(b['mean_batch'] / a['mean_batch'], 1) == 3.9; says('3.4 times', '3.9 times', '259 tokens per second with blocks, 76', '14.5 requests at once on average, against 3.8')
assert round(100 * b['used_share'], 1) == 87.3 and round(100 * a['used_share'], 1) == 10.2; says('87.3%', '10.2%'); assert a['tokens'][0] == 81 and b['tokens'][0] == 1324 and 2048 - b['held'][0] * 16 == 272; says('only 81 slots', '1,324 slots', '272 slots')
assert 2048 // 256 == 8 and ceil(40, 16) * 16 == 48 and round(2048 / 48, 1) == 42.7; says('= 42.7'); assert 2048 // 512 == 4
# can_append must agree with what append_slot really takes, also when several samples share a last block
import importlib.util, os, random
_sp = importlib.util.spec_from_file_location('bm', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'minivllm', 'block_manager.py')); _bm = importlib.util.module_from_spec(_sp); import sys; sys.modules['bm'] = _bm; _sp.loader.exec_module(_bm)
for seed in range(3000):
    rr = random.Random(seed); m = _bm.BlockManager(rr.randint(2, 9), rr.randint(1, 4)); ids = []
    for root in range(rr.randint(1, 3)):
        n = rr.randint(1, 6)
        if m.can_allocate([n]):
            m.allocate((root, 0), n); ids.append((root, 0))
            for c in range(1, rr.randint(1, 4)): m.fork((root, 0), (root, c)); ids.append((root, c))
    ask = [i for i in ids if rr.random() < .7]; said = m.can_append(ask)
    try: [m.append_slot(i) for i in ask]; did = True
    except MemoryError: did = False
    assert said == did, (seed, said, did)
assert 7 + 112 == 119 and round(1917/128, 1) == 15.0 and round(1917/494, 1) == 3.9 and round(494/128, 1) == 3.9 and [round(1000*r['serve'][k]['seconds']/r['serve'][k]['steps']) for k in ('paged', 'contiguous')] == [58, 51]; says('the means are 15.0 and 3.9', 'each takes 58 ms instead of 51 ms', 'a cache of 119 tokens')
p.known(119, .25, .693, 42.7, 192, 272, 460, 768, 1324, 4096, 50272, 73728); p.done()
