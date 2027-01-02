"""Checks each equation and number of Part 2. Usage: python test_part2.py"""
from testlib import Page, config, load
from v41_part2_count import count
from v41_part2_balance import run
p = Page('2'); says = p.says; f = config('V4.1-Flash'); c, v = f['text_config'], f['vision_config']; o = config('V4-Flash'); o = o.get('text_config', o)
e = 3 * 5120 * 2304; assert e == 35389440 and (c['hidden_size'], c['moe_intermediate_size'], c['num_hidden_layers']) == (5120, 2304, 40); says(r'= 35{,}389{,}440')
a = 5120 * 1280 + 1280 * 64 * 512 + 5120 * 512 + 64 * 512 * 1024 + 1024 * 8 * 5120; V = 5120 * 129280
assert (f'{e / 1e6:.1f}', f'{a / 1e6:.1f}', f'{V / 1e6:.1f}') == ('35.4', '126.6', '661.9'); says('| 35.4 million |', '| 126.6 million |', '| 661.9 million |')
total, write, read = 40 * (385 * e + a) + 2 * V, 40 * (7 * e + a) + V, 20 * (7 * e + a); r = count()
assert abs(r['total'] / total - 1) < 1e-3 and abs(r['write'] / write - 1) < 6e-3 and r == load('v41_part2_count')
assert [round(x / 1e9) for x in (r['total'], r['write'], r['read'])] == [551, 16, 8] and (f"{r['write'] / 1e9:.1f}", f"{r['read'] / 1e9:.1f}") == ('15.7', '7.5'); says('gets 551, 16 and 8', 'exit list: 15.7 billion', 'no exit: 7.5 billion')
assert f"{100 * r['experts_share'] / r['total']:.1f}" == '98.8' and write / total < .03; says('98.8% of the main part', 'fewer than 3 in 100')
assert (o['num_hidden_layers'], o['n_routed_experts'], o['hidden_size'], o['num_experts_per_tok']) == (43, 256, 4096, 6) and (c['n_routed_experts'], c['num_experts_per_tok'], c['n_shared_experts']) == (384, 6, 1); says('43 layers, 256 experts to choose from in each, and 4,096', '40, 384 and 5,120')
assert c['kv_source_layer_ids'] == [2, 8, 14, 20]; says('layers 2, 8, 14 and 20')
s = v['patch_size'] * v['downsample_ratio']; assert s == 42 and v['num_hidden_layers'] == 32 and 840 // s * (420 // s) == 200 and (1344 // s) ** 2 == 1024 == v['max_image_tokens'] and (1344 // 14) ** 2 == 9216
says('3 \\times 14 = 42', '= 200$$', r'= 1{,}024$$', '9,216', 'factor is $$3 \\times 3 = 9$$')
assert 1260 // s * (840 // s) == 600 and 600 * 9 == 5400; says('= 600$$', '5,400')
assert round(.60 - .05, 2) == .55 and round(.57 + .01, 2) == .58; says('sums are 0.55 and 0.58')
(m, al), (m2, al2) = run(False), run(True)
assert (f'{al.max():.2f}', f'{al.min():.2f}', f'{m[1].max():.2f}', f'{m[1].min():.2f}') == ('1.01', '1.00', '3.45', '0.01') and max(m2.max(), al2.max()) < 1.02 and min(m2.min(), al2.min()) > .98; says('between 1.00 and 1.01', '3.45 times its share')
assert 1260 // 42 * (840 // 42) == 600 and 600 * 9 == 5400; says('$$1260/42 = 30$$ and $$840/42 = 20$$', '= 600$$ tokens', '5,400')
assert 384 * 5120 == 1966080; says('| 2.0 million |')
assert 840 * 420 == 352800 > 295936 > 420 * 420; says('fewer than 295,936 points', '352,800 points')
p.done()
