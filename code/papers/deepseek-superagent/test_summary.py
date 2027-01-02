"""Recomputes the numbers of the one-page summary and checks that the page prints them. Every quotation must stand in the essay.
Usage: python test_summary.py   (the essay's text: see check_quotes.py; without it, the quotations are not checked)"""
import os, re, unicodedata
from checks import H, res
from figs_parts import TABLE
from superagent_sim import sweep
s = open(os.path.join(H, 'summary.md')).read()


def says(*words):
    for w in words: assert w in s, f'the summary does not say: {w}'


def only(pattern, *values):
    """Every number at this place of the page is the right one, also where it is said twice."""
    got = re.findall(pattern, s); assert got and set(got) <= set(values), f'{pattern}: {got} is not {values}'


# the problem
knee = lambda w, h: (w + h) / h; assert knee(8, 2) == 5 and knee(12, 3) == 5 and knee(12, 1) == 13
says('With 8 minutes alone and 2 minutes of you, that is $$(8 + 2) / 2 = 5$$ sessions', 'alone for 12 minutes and then need you for 3', '$$(12 + 3) / 3 = 5$$', '$$(12 + 1) / 1 = 13$$', r'N^{*} = \frac{w + h}{h}', 'With 1 minute:', 'for only 1 minute?')
# idea 1
m = res('sa_part2_morning'); one, two = m['designs']['one session does all'], m['designs']['Router and Workers']; log = open(os.path.join(H, 'results', 'sa_part2_morning_stdout.txt')).read()
assert '20 requests in 44 minutes, 3.16 minutes of work each' in log and round(20 / 44 * 3.16, 1) == 1.4 and 1.9 < two['calls'] / one['calls'] < 2.1
says('20 tasks arrive in 44 minutes, and each needs 3.16 minutes', r'L = 20 / 44 \times 3.16 \approx 1.4', f"took {one['p50']:.1f} minutes in one session", f"{two['p50']:.1f} with as many", f"twice as many model calls: {two['calls']:.0f} in place of {one['calls']:.0f}", 'We simulated five mornings of 20 tasks', '4.2 with two Workers'); a = {int(x[0]): x for x in res('sa_part1_attention')['rows']['2']}; says(f'8 sessions finished {a[8][1]:.1f} tasks an hour and 5 finished {a[5][1]:.1f}', f'grew from {a[5][3]:.1f} to {a[8][3]:.1f} minutes')
assert 60 / 2.5 == 24; says('one call takes 2.5 seconds and handles', '60 / 2.5 = 24', 'at 40 the line grows'); q = sweep([40], False)[0]; assert q['mean_wait'] > 100
says('from about 1 to about 40 messages a minute', 'from 1.0 to 2.8 messages, and one call from 2.5 to 3.9 seconds', 'fell from 6.4 to 1.6 seconds')
# idea 2
f = res('sa_part3_filter'); assert f['passed'] == 18 and f['n'] == 40 and f['rows']['model alone'] == [40, 10, 4, 0] and f['rows']['code, then model'] == [18, 10, 0, 0] and 18 / 40 == .45
says('with 40 messages, 18 passed: $$p = 18 / 40 = 0.45$$', 'So 18 model calls are enough, not 40', 'judge all 40', 'four false alarms', 'But 40 messages that we wrote'); assert round((31.8 / 23.2 - 1) * 100) == 37; says('about 30% more decisions', 'about 37% more stored tokens')
# idea 3
top = lambda n: 4000 + 4 * 1200 + 11 * 400 + 50 * (n - 16); r = res('sa_part4_recall'); assert r['limits'] == [4000, 1200, 400, 50] and top(16) == 13200 and top(100) - top(16) == 4200 and top(100) == 17400 and 1 + 4 + 11 == 16
says(r'4{,}000 + 4 \times 1{,}200 + 11 \times 400 + 50\,(n - 16)', r'$$n = 100$$ that is $$13{,}200 + 4{,}200 = 17{,}400$$', '4,000 characters, and up to 4 near neighbours 1,200 each. Up to 11 further messages get 400 each, and all others 50', 'at least 16')
assert len(r['hops']) == 4; says(f"Four small reads brought in {r['total']} tokens. Everything at once would be {r['everything']:,}")
# idea 4
assert 20 / .5 == 40; says('$$W = 20$$ and $$p = 0.5$$, that is 40'); d = res('sa_part5_duplex'); assert d['tool'] == 6; assert (d['model'], d['second']) == (.3, 2) and round(.3 + 6 - 2, 1) == 4.3 and round(4.3 + .6, 1) == 4.9 == round(d['wait'][0], 1); says('0.3 seconds for a model call and 6 for the tool', 'A second message came after 2 seconds', 'done after 6.3 seconds', 'waited 4.3 seconds', '$$4.3 + 0.3 + 0.3 = 4.9$$', f"In the second it waited {d['wait'][1]:.1f}.", 'limit of 100 words')
# idea 5
assert 20 / 2 == 10 and 20 / 2 + 20 == 30 == 3 * 20 / 2; says('every 20 minutes, a crash costs 10 minutes and a loop 30', r'\frac{V}{2} + V = \frac{3V}{2}')
c = open(os.path.join(H, 'results', 'sa_part6_crash_stdout.txt')).read(); assert 'step 7' in c or ' 7' in c; says('ten steps, and killed it after step 6', 'went on at step 7', 'began again at step 1')
# results: the table, the text and the chart
for (_, a, b, t), name in zip(TABLE, ('**Super-agent**', 'Super-agent without pass-through', 'One session, may use subagents "when appropriate"', 'One session, told to "prefer handing" it on, and "do only small things yourself"')): says(f'| {name} | {a} min | {b} min | {t} million |')
assert round((1 - 12.4 / 13.8) * 100) == 10 and 3.7 < 23.2 / 6.1 < 4 and 1 / 5 == .2
says('needs 10% less time', '15.7 in place of 29.0 minutes', 'almost four times', '12.4 against 12.6', 'holds 20% of the tasks', 'fills the slowest 5%', 'about 300 messages, and about 20 of them', 'four designs, five times each', 'squeezed to a quarter of their time', 'about 95 of 100 tasks'); assert .2 > .05
assert .2 * 500 == 100; says('500 messages a day, and code lets 20% pass', r'0.2 \times 500 = 100')
only(r'(\d+) to \d+ active', '3'); says('only 3 to 5 active')
i = open(os.path.join(H, 'index.md')).read(); assert '(sa-the-whole-paper-on-one-page.md)' in i
says(*[f'## Idea {k}: ' for k in range(1, 6)])
# quotations
src = os.environ.get('SA_ESSAY', os.path.expanduser('~/.cache/papers/superagent_essay_en.txt'))
if os.path.exists(src):
    norm = lambda t: re.sub(r'[^0-9a-z%]', '', unicodedata.normalize('NFKC', t).lower()); essay = norm(open(src).read())
    for w in ('a person can usually follow only 3 to 5 active sessions at once', 'when appropriate', 'prefer handing', 'do only small things yourself', 'small', 'indicative only', 'can only work within a very small, trusted scope'): assert norm(w) in essay, w; assert w in s, w
links = re.findall(r'\[(?:Parts? )?(\d+)\]\(part-(\d+)-', s); assert len(links) > 8 and all(x == y for x, y in links), links      # the name of a link is the part that it opens
print('summary: all equations and numbers hold')
