"""Checks each number of the Background page. Usage: python test_partb.py"""
from testlib import Page, config, load
p = Page('b'); says = p.says; d = load('v41_partb_session'); r = d['rows']
new, wrote = sum(x['new'] for x in r), sum(x['out'] for x in r); old = 0; olds = []
for x in r: olds.append(old); old += x['new'] + x['out']
assert olds == [x['old'] for x in r] and len(r) == 13; prefix = sum(olds)
says(f'writes {wrote} tokens', f'{new:,} new ones: {new / wrote:.0f} for each', f'there are {olds[-1]:,} old tokens', f'add up to {prefix:,} tokens', f'That is {(new + prefix) / wrote:.0f} for each', f'With a perfect memory, it is {new / wrote:.0f}.', r'= 260{,}226')
says(f'it was {new / wrote:.0f} new tokens', f'again: {(new + prefix) / wrote:.0f} tokens')
def reads(n, w): t = 0; out = []; [(out.append(a + t), t := t + a + b) for a, b in zip(n, w)]; return out
assert reads([10] * 3, [1] * 3) == [10, 21, 32] and sum(reads([10] * 3, [1] * 3)) == 63; says('10, then $$10 + 11 = 21$$, then $$10 + 22 = 32$$', '63 tokens in place of 30')
assert reads([100] * 4, [10] * 4) == [100, 210, 320, 430] and sum(reads([100] * 4, [10] * 4)) == 1060; says(r'100 + 210 + 320 + 430 = 1{,}060')
c = config('V4-Flash')['text_config'] if 'text_config' in config('V4-Flash') else config('V4-Flash'); L = c['num_hidden_layers']; q = c['compress_ratios'][:L]
assert (L, sum(x > 0 for x in q), q.count(4)) == (43, 41, 21) and 21 * 652 / 4 == 3423 and int(21 * 652 / 4 + 20 * 584 / 128) == 3514; says('41 of 43 layers', '3,514 bytes', '3,423 of these', '21 layers')
t = config('V4.1-Flash')['text_config']; assert t['num_hidden_layers'] == 40 and len([x for x in t['kv_source_layer_ids'] if x >= 20]) == 1; says('20 layers share one')
assert 2 * 95 * 8 * 128 * 2 == 389120 and 61 * 788 == 48068 and 3 * 356 / 2 + 356 == 890; says('| 389,120 |', '| 48,068 |', '| 3,514 |', '| 890 |')
says('| 2023.11 |', '| 2025.12 |', '| 2026.04 |', '| 2026.09 |')
p.done()
