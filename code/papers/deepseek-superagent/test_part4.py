"""Checks each number of Part 4: builds the cards again and counts. Usage: python test_part4.py"""
from checks import again, page, res
s, says = page(4); d = res('sa_part4_recall'); T, N, W, B = d['limits']
assert (T, N, W, B) == (4000, 1200, 400, 50); says('may now have 4,000 characters', 'get 1,200 each', 'get 400 each', 'a stub with 50 characters', '4,000 characters of the message itself, then 1,200, 400 and 50')


def worst(n, at):
    """Every message is endless: what may the card hold?"""
    win = set(range(min(5, n))) | set(range(max(0, at - 5), min(n, at + 6)))
    return sum(T if i == at else (N if abs(i - at) <= 2 else W) if i in win else B for i in range(n))


for n in (16, 46, 100): assert max(worst(n, a) for a in range(n)) == 13200 + B * (n - 16), n      # the bound is reached and never passed
assert 4000 + 4 * 1200 + 11 * 400 == 13200 and worst(46, 23) == 14700 and 13200 + 50 * 84 == 17400
says('4{,}000 + 4{,}800 + 4{,}400 = 13{,}200$$', '50 \\times 84 = 4{,}200$$', 'at most 17,400 characters', '= 14{,}700$$', 'at most 15 messages', '11 \\times 400 + 50 \\, (n - 16)\n')
g = {x[0]: x[1:] for x in d['grow']}; assert g[200] == [122289, 16955] and round(16955 / 122289 * 100) == 14; says('has 122,289 characters, and the view has 16,955', 'That is 14% of it')
assert round((g[200][0] - g[100][0]) / 100, -1) == 610 and round((g[200][1] - g[100][1]) / 100, -1) == 60; says('by about 610 characters', 'by about 60,')
assert d['total'] == sum(h[1] for h in d['hops']) == 461 and len(d['hops']) == 4 and d['everything'] == 9657 and round(9657 / 461) == 21
says('bring 461 new tokens', 'would bring 9,657 tokens, 21 times', 'brought in 461 tokens in place of 9,657', 'walk stopped there', 'first 600 characters')
assert [h[0] for h in d['hops']] == ['trigger/42', 'thread/08', 'worker/03', 'thread/15'] and d['broken'] == ['trigger/42', 'thread/08', 'worker/03']
assert d == again('sa_part4_recall')                                          # the whole script, played again
print('part 4: all checks passed')
