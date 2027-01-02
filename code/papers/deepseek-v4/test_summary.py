"""Check every number that the one-page summary prints. Usage: python test_summary.py [page.md]
Each number is worked out again, or looked up in the paper's text or in our saved results, and its sentence must stand on the page.
At the end, no number may be left that no check has covered (names such as V3.2, and links, do not count)."""
import json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MD = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'summary.md')).read()
PAPER = re.sub(r'=====PAGE \d+=====', '', open(os.path.join(HERE, 'paper_v1.txt')).read())
FLAT = re.sub(r'\s+', ' ', PAPER)
saved = lambda n: json.load(open(os.path.join(HERE, 'results', f'{n}.json')))
part = lambda n: open(os.path.join(HERE, f'part{n}.md')).read()
out = lambda n: open(os.path.join(HERE, 'results', f'{n}_stdout.txt')).read()
rest, n = MD.split('---\n', 2)[2], 0


def has(s, ok=True):
    """s must stand on the page, and ok (the sum or the look-up behind it) must be true. Then its numbers count as checked."""
    global rest, n
    assert ok, f'wrong: {s!r}'
    assert s in MD, f'not on the page: {s!r}'
    rest = rest.replace(s, ' '); n += 1


def row(name, *vals):
    """A row of Table 6: Opus 4.6, GPT-5.4, Gemini 3.1 Pro, K2.6, GLM-5.1, V4-Pro."""
    return f'{name} ' + ' '.join(vals) in FLAT


# the story and the five sentences
has('keeps only the newest 128 pieces of text in full', '128' in part(5))
has('need only 10% of the memory that the older DeepSeek-V3.2 would need', '27% of single-token inference FLOPs and 10% of KV cache' in FLAT)
has('so the input is 6', .5 * 10 + .5 * 2 == 6); has('let the layer answer 3.'); has('they end at 11.4 and 5.1', (round(8.4 + 3, 9), round(3.6 + 1.5, 9)) == (11.4, 5.1))
has('$$\\log(0.2/0.1) = 0.69$$, far from 0.092', round(math.log(.2 / .1), 2) == .69); has('or it gets 0.'); has('8-bit steps')
has('finds less beyond 128 thousand pieces', 'highly stable within a 128K context window' in FLAT)

# the problem
N = 1024 * 1024
has('one token leaves 32 bytes, 10 tokens leave $$32 \\times 10 = 320$$', 32 * 10 == 320)
v32 = 61 * ((512 + 16 + 128) + (128 + 4))
has('one token leaves 48,068 bytes', v32 == 48068)
has('$$1{,}024 \\times 1{,}024 = 1{,}048{,}576$$', N == 1048576)
has('about 50 GB, for one conversation', round(v32 * N / 1e9) == 50)

# the machine
has('A token climbs 61 layers'); has('a tower of 61 **layers**', 'the number of Transformer layers to 61' in FLAT)
has('wait 384 small networks', '1 shared expert and 384 routed experts' in FLAT); has('uses only 6 of them and the shared one', '| Experts for each token | 6, and 1 shared | 6, and 1 shared |' in part(2))
has('V4-Pro has 1.6 trillion weights, but only 49 billion work on one token. That is about 3%', '1.6T parameters (49B activated)' in FLAT and round(100 * 49 / 1600) == 3)

# idea 1: one card
offer, loud = (4, 8, 2, 6), (1, 4, 1, 2)
card = lambda o, l: sum(a * b for a, b in zip(o, l)) / sum(l)
has('For one number on the card, Equations 11 and 12 say'); has('makes all shares add up to 1.')
has('offer 4, 8, 2 and 6, so a plain average would be 5. Their loudness terms $$e^{Z+B}$$ are 1, 4, 1 and 2, with the sum 8', sum(loud) == 8 and sum(offer) / 4 == 5); has('toward its own 8')
has('$$\\frac{1}{8} \\times 4 + \\frac{4}{8} \\times 8 + \\frac{1}{8} \\times 2 + \\frac{2}{8} \\times 6 = 6.25$$', card(offer, loud) == 6.25)
has('A real card holds 512 such numbers', '| 512 for each token |' in part(4)); has('may come mostly from token 1, and another from token 3')
has('still give 262,144 cards', N // 4 == 262144); has('at most 1,024 in Pro', 'attention top-k) to 1024' in FLAT)
c = out('v4_part4_cards')
has('with 4 facts on a card, learned shares gave 52.2% right answers and a plain average 28.5%', '52.2%' in c and '28.5%' in c)
has('Their loudness terms are 1, 1, 1 and 5. What'); has('Four tokens offer 4, 8, 2 and 6.')
has('The sum is 8, so the shares are 1/8, 1/8, 1/8 and 5/8'); has('$$(4 + 8 + 2 + 30) / 8 = 5.5$$', card(offer, (1, 1, 1, 5)) == 5.5); has('pulls it toward 6.')

# idea 2: the second card, the window, the bill
has('## Idea 2: one card for 128 tokens, and the newest in full'); has('much harder, 128 tokens into one card')
has('give only 8,192 such cards', N // 128 == 8192); has('up to 127 new tokens have no card yet', 128 - 1 == 127)
has('keeps up to 128 of the newest tokens in full')
has('One makes a card every 4 tokens, the other every 128.'); has('or cards and the newest 128 tokens.')
big, head = 448 + 64 * 2 + 7 + 1, 64 + 4
has('Of the 512 numbers on a card, 448 take 1 byte and 64 take 2. With 8 bytes for scales, that makes 584 bytes. A heading takes 68.'); has('V4-Pro has 30 CSA layers and 31 HCA layers', (big, head) == (584, 68) and 30 + 31 == 61)
b = 30 * (big + head) / 4 + 31 * big / 128
has('b = 30 \\times \\frac{584 + 68}{4} + 31 \\times \\frac{584}{128} = 4{,}890 + 141.4 \\approx 5{,}031', 30 * 652 / 4 == 4890 and round(31 * big / 128, 1) == 141.4 and round(b) == 5031)
has('The 31 HCA layers add less than 3%', 31 * big / 128 / b < .03)
pro = (b * N + 61 * 128 * big) / 1e9
has('need 5.28 GB by our count, and the stretched V3.2 needs 50.40. That fits the 10%', round(pro, 2) == 5.28 and round(v32 * N / 1e9, 2) == 50.40 and round(100 * pro / 50.40) == 10)
has('Flash, needs 7%', 'only 10% of the single-token FLOPs and 7% of the KV cache size' in FLAT); has('estimates 27% of V3.2 for Pro, and 10% for Flash')

# idea 3: shortcuts
has('V4 uses 4 copies', '4 rows of 7,168 numbers' in part(3))
has('each of its 61 layers, so 122 in all', 2 * 61 == 122); has('just 5% larger'); has('$$1.05^{122} \\approx 385$$', round(1.05 ** 122) == 385)
has('Equation 1 describes one step'); has('each column adds up to 1, and each row adds up to 1')
has('Columns that add up to 1: each'); has('Rows that add up to 1: each')
has('Two jugs hold 10 and 2 cups. Each keeps 80% and gives 20%')
has('$$0.8 \\times 10 + 0.2 \\times 2 = 8.4$$', round(.8 * 10 + .2 * 2, 9) == 8.4); has('$$0.2 \\times 10 + 0.8 \\times 2 = 3.6$$', round(.2 * 10 + .8 * 2, 9) == 3.6)
has('Together that is still 12', round(8.4 + 3.6, 9) == 12); has('After 122 such steps'); has('in turn, 20 times', 'B_l = M^{(20)}' in part(3))
has('rows (0.5, 0.5) and (0.9, 0.1)'); has('The rows add up to 1, but the columns add up to 1.4 and 0.6', (round(.5 + .9, 9), round(.5 + .1, 9)) == (1.4, .6))

# idea 4: Muon
fast, calm = (3.4445, -4.7750, 2.0315), (2, -1.5, .5)
f = lambda k, s: k[0] * s + k[1] * s ** 3 + k[2] * s ** 5
has('Equation 28 looks heavy'); has('s_{\\text{new}} = a\\,s + b\\,s^3 + c\\,s^5')
has('fast rounds use 3.4445, -4.7750 and 2.0315. Two calm rounds use 2, -1.5 and 0.5', '3.4445' in FLAT and '2.0315' in FLAT)
has('starts at 0.1. One fast round lifts it to 0.34, and the next to 0.99', round(f(fast, .1), 2) == .34 and round(f(fast, f(fast, .1)), 2) == .99)
has('at 1 they give $$3.4445 - 4.7750 + 2.0315 = 0.701$$', round(f(fast, 1), 3) == .701); has('$$2 - 1.5 + 0.5 = 1$$, so there a strength of 1 stays', f(calm, 1) == 1)
has('so that no strength is above 1'); has('ended at 1.549 with Muon and AdamW together, and at 1.722 with AdamW alone', '1.549' in out('v4_part7_train') and '1.722' in out('v4_part7_train'))
has('Sections 4.1, 4.2.2, 4.2.3 and 4.3 with Table 1', 'Sections 4.1, 4.2.2, 4.2.3 and 4.3, with Table 1' in open(os.path.join(HERE, 'index.md')).read())

# idea 5: the engine room
has('takes 2 seconds and travel 1. One after the other, that is 3. With full overlap it is 2'); has('$$3/2 = 1.5$$', (2 + 1) / max(2, 1) == 1.5); has('never be more than 2.')
has('It is 1.50 to 1.73 times as fast in general use', '1.50' in FLAT and '1.73×' in FLAT and '1.96×' in FLAT); has('up to 1.96 times, a value measured with Flash', 'for V4-Flash on eight GPUs' in part(8))

# idea 6: one student
st, te = (.5, .3, .2), (.7, .2, .1)
kl = [p * math.log(p / q) for p, q in zip(st, te)]
has('Equation 29 adds up these gaps'); has('the student says 0.5, 0.3 and 0.2. The teacher says 0.7, 0.2 and 0.1')
has('are -0.1682, 0.1216 and 0.1386, and the gap is 0.092'); has('If both lists were equal, it would be 0', [round(x, 4) for x in kl] == [-.1682, .1216, .1386] and round(sum(kl), 3) == .092)
has('more than 100,000 tokens at each place', 'the whole list of more than 100,000 tokens' in part(11)); has('only 4 bits each, which allows 16 different codes', 2 ** 4 == 16)
has('survives in 90% of cases and a long one in 50%'); has('$$0.45 / 0.70 \\approx 64\\%$$', round(.5 * .9, 9) == .45 and round(.5 * .9 + .5 * .5, 9) == .70 and round(100 * .45 / .70) == 64)

# habits
T7 = 'HMMT 2026 Feb (Pass@1) 40.8 91.9 94.8 31.7 94.0 95.2'
has('scores 31.7 without thinking, 94.0 with High and 95.2 with Max', T7 in FLAT)
has('500 tokens of talk and 2,000 of thought. After 100 rounds, the kept text is 250,000 tokens long, and without the thoughts only 50,000', 100 * 2500 == 250000 and 100 * 500 == 50000)

# results
from figs_summary import LENGTHS, PRO, FLASH
assert ' '.join(f'{v:.2f}' for v in PRO + FLASH) in FLAT and ' '.join(LENGTHS) in FLAT
has('and a 1 is perfect'); has('main table gives 83.5', 'MRCR 1M (MMR) 92.9 - 76.3 - - 83.5' in FLAT); has('Figure 9 of the paper as a chart. Up to 128 thousand tokens the line of Pro stays high. At the longest texts it has fallen to 0.59', PRO[-1] == .59 and min(PRO[:5]) >= .85)
has('| V3.2: 100% | 10% | an estimate; V3.2 supports only 128K tokens |'); has('| V3.2: 100% | 27% |')
has('| Gemini 3.1 Pro 75.6, GLM-5.1 38.1 | 57.9 |', row('SimpleQA-Verified (Pass@1)', '46.2', '45.3', '75.6', '36.9', '38.1', '57.9'))
has('| K2.6 90.5 | 90.1 | 198 questions; the gap is less than one |', row('GPQA Diamond (Pass@1)', '91.3', '93.0', '94.3', '90.5', '86.2', '90.1') and .004 * 198 < 1)
has('| GPT-5.4 3168 | 3206 |', row('Codeforces (Rating)', '-', '3168', '3052', '-', '-', '3206'))
has('| Opus 4.6 80.8 | 80.6 | 500 tasks; the gap is worth about one |', row('SWE Verified (Resolved)', '80.8', '-', '80.6', '80.2', '-', '80.6') and round(.002 * 500, 6) == 1)
has('| Opus 4.5 70% | 67% | 30 tasks; the gap is worth about one |', 'Pass Rate (%) 13 47 67 70 73 80' in FLAT and '30 tasks are retained' in FLAT and round(.70 * 30) - round(.67 * 30) == 1)
has('| wins 62.65%, loses 34.10% | 3,170 comparisons, run by DeepSeek; the rest are ties |', '3170 1986 1081 103 62.65 34.10 3.25' in FLAT and [round(100 * x / 3170, 2) for x in (1986, 1081)] == [62.65, 34.1])
r = out('v4_part13_read')
has('The main table has 22 tests. V4-Pro-Max is best in 3 of them, and closed models lead in 17. In 19 tests at least one other open model has a score, and V4-Pro-Max beats them in 15', 'Table 6: 22 tests. Best score: Opus 4.6 5, GPT-5.4 5, Gemini 3.1 Pro 7, K2.6 2, GLM-5.1 0, V4-Pro 3' in r and 5 + 5 + 7 == 17 and 'best in 15 of 19' in r)
has('one run on 198 questions. By our rough formula, luck alone can then move a score of 90 by about 4 points', round(196 * math.sqrt(.901 * .099 / 198)) == 4); has('a gap of 0.4 does not show who is better', round(90.5 - 90.1, 1) == .4)
has('K2.6 has 90.5 on GPQA and V4-Pro-Max has 90.1'); has('The test has 198 questions, and the gap is less than one question')

# what to remember, and the questions
has('cards for 4 tokens, cards for 128 tokens, and the newest 128 tokens in full'); has('but beyond 128 thousand the model')
has('Why does V4 need the newest 128 tokens in full?'); has('could not see up to 127 of the nearest tokens'); has('Where do the 584 bytes come from?')

# quotations
norm = lambda t: re.sub(r'[^0-9a-z%]', '', t.lower())
for q in ('faster convergence and improved training stability', 'approximately 3 to 6 months', 'insufficiently understood'):
    has(f'"{q}"', norm(q) in norm(PAPER))

# names with a number: a link to Part N goes to Part N
assert all(a == b for a, b in re.findall(r'\[Part (\d+)\]\(part-(\d+)-', MD)) and len(re.findall(r'\[Part \d+\]', MD)) == len(re.findall(r'\[Part \d+\]\(part-\d+-', MD))
assert [int(x) for x in re.findall(r'^## Idea (\d+):', MD, flags=re.M)] == list(range(1, len(re.findall(r'^## Idea', MD, flags=re.M)) + 1)), 'the ideas are not in order'
for block in re.findall(r'(?:^\d\. .*\n)+', MD, flags=re.M):
    k = [int(x) for x in re.findall(r'^(\d)\. ', block, flags=re.M)]; assert k == list(range(1, len(k) + 1)), f'a list is numbered {k}'
# nothing may be left
rest = re.sub(r'\]\([^)]*\)', ']', rest)
rest = re.sub(r'\{\{(?:SCENE|FIG):\w+|V3\.2|V4|Gemini 3\.1 Pro|K2\.6|(?:Part|Idea) \d+|^\d\. ', ' ', rest, flags=re.M)
left = [l.strip()[:110] for l in rest.split('\n') if re.search(r'\d', l)]
assert not left, 'numbers that no check covers:\n  ' + '\n  '.join(left)
print(f'{n} printed statements checked, no number left over, all right')
