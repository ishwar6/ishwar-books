"""Numbers of the three pages of Part 1. Run: python test_part1.py"""
from testlib import Page, load
R = load('part1')
p = Page('1', 1); p.outputs()
for v, t in ((37.6 - 35.5, '$$37.6 - 35.5 = 2.1$$'), (37.6 - 27.5, '$$37.6 - 27.5 = 10.1$$'), (48.6 - 40.9, '7.7 points'), (76.4 - 74.7, '1.7 on Opus 4.6'), (50.8 / 11.4, 'is 4.46 when'), (100 / 89, '= 1.12$$'), (100 * 7.7 / 40.9, '$$7.7 / 40.9 = 18.8')):
    d = 2 if v in (50.8 / 11.4, 100 / 89) else 1
    assert str(round(v, d)) in t, (v, t); p.says(t)
p.says('from 27.5% to 35.5%', 'near evaluation 20', 'stops at 40 evaluations, not 60', 'from 50.8K to 11.4K', '38.8 - 34.1 = 4.7', 'ForgeCode with 81.8%', 'gets 48.6%', 'from 74.7 to 76.4', '200 hard problems')
p.explained('Figure 1: 57%, axis from 20, 40 evaluations; Table 7: 27.5; 89 tasks; 200 problems; +4.7; 60 proposals; ACE 2025; example 38 and 28 of 100; 1.1 points; 81.8 38.8 34.1 48.6', 10.1, 18.8, 1.12)
p.done()

p = Page('1', 2); p.outputs()
for (k, h), t in zip(R['harnesses'].items(), ('0%', '43.3%', '51.7%', '76.7%')):
    n = next(v for v in (0, 26, 31, 46) if f'{100 * v / 60:.1f}'.rstrip('0').rstrip('.') + '%' == t); p.says(t, f'{n}')
assert f'{100 * 45 / 59:.1f}' == '76.3' and 19 - 4 == 15 == 46 - 31; p.says('repairs 19 answers of C and breaks 4, so it gains 15', '45 of 59, or 76.3%')
assert round(368.0 / 145.4, 2) == 2.53 and 12 * 50 / 100 == 6 and 2 * 50 / 100 == 1 and 12 / 4 == 3
p.says('12% on Cursor but only 2% on OpenCode', '$$368.0 / 145.4 = 2.53$$', '853 training', '12% is 6 tasks and 2% is 1 task', 'the factor would be 3', 'the same 611 characters', 'one case is 1.7 points')
p.explained('SWE-Bench Mobile 2026, 2602.09540, Opus 4.5, Sonnet 4.5, GLM-4.6, 1.5x, Opus 4.6; 48.6; 200 tokens; stop after 30 steps', 2.5, 2.53, 43.3, 51.7, 50, 77, 1.7, 47, 76.3, 45, 59, 19, 15); p.done()

p = Page('1', 3); p.outputs()
t = R['feedback_tokens']; assert sorted(t.values())[0] == 10 and max(t.values()) == 11729 and round(11729 / 10) == 1173
assert R['wrong_B'] == 34 and R['unparsed_B'] == 13 and R['right_but_rejected_B'] == 5 and 10_000_000 // 30_000 == 333
p.says('1,173 times', '$$34 - 13 = 21$$', 'other 8 of these', 'from 26 to 31', 'factor of about 330', '11,729', '60 minus 26 right is 34', 'at case 80 to its cause at case 12', 'median of 82 files', 'over 20 prior')
p.explained('§1: 100 to 30,000 tokens; 82 files; over 20 candidates; Opus 4.6; 2,000 to 26,000; 10,000,000; three orders of magnitude 1,000; case 12 and case 80', 330, 21, 26, 31); p.done()
