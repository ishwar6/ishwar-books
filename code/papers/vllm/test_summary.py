"""Checks each number of the one-page summary. Usage: python test_summary.py"""
import math
from testlib import Page, ceil, kv, load
p = Page('s', 'summary.md'); says = p.says
assert kv(5120, 40) == 819200 == 800 * 1024 and round(819200 * 2048 / 1e9, 2) == 1.68 and int(12e9 / 819200) == 14648 and 14648 // 2048 == 7; says('= 819{,}200', 'or 800 KB', '1.68 GB', '14,648 tokens', 'then 7 requests fit', '5,120 numbers wide and has 40 layers')
assert 2048 + 512 == 2560 and 11 + 5 == 16; says('In the end they hold 11 and 5 tokens. So 2,560 slots are booked, and 16 are ever used'); says('20.4%, 26.8% and 38.2%', '20.4% to 38.2%', 'only 20% to 38%')
assert [7, 1, 3][9 // 4] * 4 + 9 % 4 == 13; says('the table 7, 1, 3', r'9 = 2 \times 4 + 1', r'3 \times 4 + 1 = 13', 'which is 15 for blocks of 16', '96.3% of the cache')
e = [round(math.exp(x)) for x in (.693, 0, 0)]; assert e == [2, 1, 1] and [x / 4 for x in e] == [.5, .25, .25] and round(2 / 3, 2) == .67; says('scores 0.693 and 0', 'The block sums are 3 and 1, so the bottom is 4', '0.5, 0.25 and 0.25', '0.67 and 0.33')
assert round(load('part3')['check']['attn_max'] * 1e7, 1) == 7.7; says(r'$$7.7 \times 10^{-7}$$', '20% to 26% longer')
assert ceil(50, 16) * 4 == 16 and 2 + 4 * 2 == 10 and 6 / 16 == .375; says('a question has 40 tokens', r'$$2 + 4 \times 2 = 10$$', r'6 / 16 = 37.5\%'); says('6.1% to 9.8%', '16.2% to 30.5%', '37.6% to 66.3%')
assert 100 / 20 == 5 and round(10 * .05, 2) == .5 and round(1000 * .05) == 50; says('100 MB take 5 ms', '10 copies add 0.5 ms, and 1,000 copies add 50 ms'); assert load('part4')['sched']['swap']['preemptions'] == 356; says('356 such stops', 'blocks of 16 to 64 tokens')
assert 1 * 3 + 2 * 4 == 11; says('compute 3 and 8, and the sum is 11', '346 GB')
says('| 96.3% | Orca: 20.4% to 38.2% |', '| 30.42 | Orca (Oracle): 13.62, Orca (Max): 7.00 |', '1.7 to 2.7 times higher', '2.7 to 8 times higher', '341 tokens', '3.58 times', 'The largest factor of the paper, 22,', 'the factor is 1.7 to 2.7')
b = load('part5')['batch']['ShareGPT']; v = [round(next(x for x in b[k].values() if isinstance(x, float) and x > 5), 2) for k in ('vLLM', 'Orca (Oracle)')]; assert v == [37.54, 14.91], v; says('37.54', '14.91', 'it gives only 1.3 times the tokens a second'); assert round(b['vLLM']['tokens_per_s'] / b['Orca (Oracle)']['tokens_per_s'], 1) == 1.3
s = load('part6')['serve']; assert round(s['paged']['tok_s'] / s['contiguous']['tok_s'], 1) == 3.4 and sum(load('part6')['package'].values()) == 501; says('3.4 times faster', '501 lines', '64 short requests')
assert ceil(50, 16) * 16 - 50 == 14; says('which is 64 slots. So 14 slots are empty'); says('about 40 ms against 33 ms', '16 to 128 good for long chats')
assert round(30.42 / 13.62, 1) == 2.2 and round(30.42 / 7, 1) == 4.3; says('2.2 to 4.3 times as many')
p.known(1024, 512, 1.68, 2560, .67, .33, .693, .25, 37.5, 356, 819200, 501, 37.54, 14.91, 14648, '0.05'); p.done()
