"""Every number of the one-page summary. Run: python test_summary.py"""
from math import log
from testlib import Page, best, load
p = Page('s'); R = load('part1')
for n, t in ((0, '0%'), (26, '43.3%'), (31, '51.7%'), (46, '76.7%')): assert f'{100 * n / 60:.1f}'.replace('0.0', '0') + '%' == t; p.says(f'| {n} | {t} |')
assert (round(.5 * .9 + .5 * .5, 2), round(.5 * .7 + .5 * .8, 2)) == (.70, .75) and round(1e7 / 26000) == 385 and 12 * 50 // 100 == 6 and 2 * 50 // 100 == 1
p.says('0.5 \\times 0.9 + 0.5 \\times 0.5 = 0.70', '0.5 \\times 0.7 + 0.5 \\times 0.8 = 0.75', '\\approx 385', '6 tasks against 1', '12% of 50 tasks', 'agent and 2% inside')
a, b = log(4.5 / 1.5), log(3.5 / 2.5); assert (round(a, 2), round(b, 2), round(a / b)) == (1.10, .34, 3)
p.says('\\ln(4.5 / 1.5) = 1.10', '\\ln(3.5 / 2.5) = 0.34', '1.10 against 0.34')
t = R['feedback_tokens'].values(); assert round(max(t) / min(t)) == 1173 and R['right_but_rejected_B'] == 5; p.says('1,173 times longer', '5 answers were right')
for r, f, g in ((40.9, 48.6, 7.7), (70.2, 73.1, 2.9), (34.1, 38.8, 4.7), (37.5, 38.8, 1.3), (38.1, 38.8, .7), (74.7, 76.4, 1.7), (35.5, 37.6, 2.1)):
    assert round(f - r, 1) == g and any(l.startswith('|') and f'| {r}%' in l and l.endswith(f'| {f}% | +{g} |') for l in p.s.split('\n')), (r, f, g)
assert round(best(40, 100), 1) == 10.7 and round(100 / 89, 2) == 1.12 and round(1.7 * .89) == 2 == round(2.1 * .89)
p.says('the best score is 50.7% on average. So 10.7 points', '55%, 55% and 53% on new ones', 'with 40.1%', 'with 48.6%', '58.9% and 57.8%, against a start of 64.4%', 'on 34 terminal', '100 / 89 = 1.12', '+7.7 points on text, +4.7 on math, +1.7 and +2.1', 'from 56.7% to 41.3%', 'reached 41.3%', 'it was 38.7%', 'it was 56.7%', 'had 50.0%', '11.4 thousand extra tokens against 50.8 thousand', '81.8%', 'first on six, and one of these is a tie', '63.2% before and after', '58% on the search tasks and 50%', 'Three others had 56%', 'almost back, at 63.3%', '82 files in each round: 41% code and 40% traces', 'about 60 harnesses in 20 rounds', 'about 80 lines', '33% with 3,000 tokens loses to 35% with 2,000', 'one of 22 diseases', 'each of 60 descriptions', '200 olympiad', 'same 89 tasks', 'gets 89 hard', '1.5 billion', 'case 12', 'case 80', 'Each of about 60')
assert 46 - 1 == 45; p.says('45 of 59', 'slightly below ACE, a strong hand-made harness, at 40.9%')
p.explained('59; 2026; arXiv 2603.28052; 1.5 1.5B; 22 60 50 12 2; 10,000,000 26,000; 41 40 82 20; 45 5,000 33 3,000 35 2,000; 4.5 1.5 3.5 2.5 0.5; 40.9 48.6 70.2 73.1 34.1 38.8 37.5 74.7 76.4 35.5 37.6 200; 11.4 50.8; 41.3 38.7 56.7 50.0; 81.8 89; 50.7; 100; 58 55 56 53 34; 40.1 58.9 57.8 38.1; 63.2 63.3 64.4; Opus 4.6 Haiku 4.5; 90 70 80; case 12 case 80; 0.9 0.8 0.7 0.70 1.10', .75, 385, .34, 1173, 1.12, 10.7, 7.7, 2.9, 4.7, 1.3, 1.7, 2.1, 43.3, 51.7, 76.7, 26, 31, 46, 40); p.done()
