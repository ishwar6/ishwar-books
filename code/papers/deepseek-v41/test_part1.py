"""Checks each equation and number of Part 1. Usage: python test_part1.py"""
from testlib import Page, config, load
p = Page('1'); says = p.says; M = 2 ** 20
entry4, key, entry41 = 448 + 128 + 8, 64 + 4, 256 + 32
v4 = 21 * (entry4 + key) / 4 + 20 * entry4 / 128; share = 3 / 2 + 1; v41 = share * (entry41 + key); same = share * (entry4 + key)
b = load('v41_part1_room'); assert v41 == 890 == b['bytes']['V4.1-Flash'] and same == 1630 == b['same_format'] and int(v4) == 3514 and b['bytes']['V1 (67B)'] == 389120 and b['bytes']['V3.2'] == 48068
assert f'{890 * M / 1e9:.2f}' == '0.93' and round(890 * M / 1e6) == 933; says('933 million bytes, or 0.93 GB', '= 1{,}630$$ bytes', r'5 \times 356 / 2 = 890'); assert 5 * 652 / 2 == 1630 == same and 5 * 356 / 2 == 890
assert (f'{v4 / same:.2f}', f'{same / v41:.2f}', f'{v4 / v41:.2f}') == ('2.16', '1.83', '3.95'); says(r'2.16 \times 1.83 \approx 3.95', 'factor of about 2.2', 'give about 1.8')
assert 1 / 2 * 1 / 4 == 1 / 8 and round(389120 / 890) == 437; says(r'\frac12 \times \frac14 = \frac18', r'/ 890 \approx 437')
assert (40e9 // (v4 * M), 40e9 // (v41 * M)) == (10, 42); says('room for 10 of them, and V4.1-Flash for 42')
assert 10 + 20 / 2 + 40 / 4 == 30; says('$$10 + 10 + 10 = 30$$', 'Seventy calculations count as 30')
f = load('v41_part1_flops'); a, o = f['V4.1-Flash'], f['V4-Flash']
assert (f'{a[0]:.1f}', f'{a[-1]:.1f}', f'{a[-1] / a[0]:.2f}', f'{o[-1] / o[0]:.1f}') == ('20.0', '25.6', '1.28', '3.7'); says('from 20.0 to 25.6, so about 1.28 times', 'goes up 3.7 times')
k = f['K']; assert o[k.index(64)] < a[k.index(64)] and o[k.index(128)] > a[k.index(128)]; says('between 64K and 128K')
assert 1024 / 4 == 256 and 1200 / 2 / 2 == 300; says('= 300$$', '256-fold')
c = config('V4.1-Flash')['text_config']; assert c['num_hidden_layers'] == 40 and len(c['kv_source_layer_ids']) == 4; says('284 billion weights and 13 billion', '43.3 and 34.4')
assert 2 ** 20 == 1048576; says('890 bytes and 1,048,576 tokens')
says('an entry has 652 bytes'); assert entry4 + key == 652
p.done()
