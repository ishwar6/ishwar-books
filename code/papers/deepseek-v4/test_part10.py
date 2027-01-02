"""Checks each formula and number of Part 10 from scratch. Usage: python test_part10.py"""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, 'part10.md')).read()
def says(*w):
    for x in w: assert x in s, f'the page does not say: {x}'
def never(*w):
    for x in w: assert x not in s, f'an old mistake is back: {x}'
load = lambda n: json.load(open(os.path.join(H, 'results', f'v4_part10_{n}.json')))
def length(rounds, a, t, keep):                      # build the text round by round and count
    n = 0
    for _ in range(rounds): n += a + (t if keep else 0)
    return n
assert (length(100, 500, 2000, True), length(100, 500, 2000, False)) == (250000, 50000) and 250000 / 50000 == 5; says('= 250{,}000$$', '= 50{,}000$$', 'five times as fast')
assert (length(20, 300, 1500, True), length(20, 300, 1500, False)) == (36000, 6000); says('= 36{,}000$$', '= 6{,}000$$')
d = load('talk'); k, n = d['with'], d['without']; t = d['think']; assert t == 349; says('349 tokens')
# the real prompts follow the formula: each round adds the same a, and t more if the thoughts are kept
for i in range(4): assert abs((k['sizes'][i + 1] - k['sizes'][i]) - (n['sizes'][i + 1] - n['sizes'][i]) - t) == 1
assert min(k['new']) == 8 and max(k['new']) == 10 and all(19 <= v <= 21 for v in n['new']); says('8 to 10 tokens came after', 'it was 19 to 21', 'Keeping it adds 350')
assert d['slashes'] == [4, 14, 4]; says('has 4 backslashes', 'it needs 14: 8 for the backslashes, 4 for the quotation marks and 2 for the line breaks', 'ten backslashes fewer')
code = 'print("Hello, \\"Mira\\"")\nprint(\'C:\\\\new\')\n'; assert (2 * code.count('\\'), code.count('"'), code.count('\n')) == (8, 4, 2)
assert d['call_tokens'] == [34, 46]; says('takes 46 tokens, and the JSON form 34'); assert d['closing_mark'] == 'ValueError'; says('stops with an error')
assert d['keeps'] == {'system': True, 'user': False, 'nobody': False}; says('declared in a system or developer message')
assert d['ids']['<\uff5ctitle\uff5c>'] == [128836] and len(d['ids']['<|title|>']) == 5 and len(d['ids']['\uff5cDSML\uff5c']) == 1; says('`<\uff5ctitle\uff5c>`', '`\uff5cDSML\uff5c`'); never('<|title|>', '`DSML`')
# the unfinished HCA block at the end of the shared start is longer than the new text, in all four rounds with tools
left = [(a - b) % 128 for a, b in zip(k['sizes'][1:], k['new'])]; assert left == [126, 111, 96, 80] and all(a > b for a, b in zip(left, k['new'])); says('sometimes more than the new ones', 'That can be more than the new ones')
says('all counts use the real text with wide bars', 'the program must send them back', 'if the program sends them back', 'picks a mode of thinking'); assert 'drawn as | here' in open(os.path.join(H, 'results', 'v4_part10_talk_stdout.txt')).read()
never('does not pick the amount', 'Mostly the new end', 'must read the whole chat first', 'With tools, all thoughts are kept'); assert 'send back and keep' in open(os.path.join(H, 'maps_10.json')).read()
q = load('quick'); assert (round(q['read']), round(q['quick']), round(q['read'] / q['quick'])) == (202, 12, 17); says('202 milliseconds', 'only 12', 'about 17 times as long', '30 runs')
mid = lambda v: sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2; assert len(q['all_read']) == len(q['all_quick']) == 30 and abs(mid(q['all_read']) - q['read']) + abs(mid(q['all_quick']) - q['quick']) < 1e-9
assert max(q['all_read']) < 1.5 * q['read'], 'the timing was disturbed: measure again on a quiet machine'
never('one special token, because', 'grows with the length of the chat', 'fewer chances', 'for one token', 'price of one token')
print('part 10: all equations and numbers hold')
