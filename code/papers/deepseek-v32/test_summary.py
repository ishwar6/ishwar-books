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
rest, n = MD.split('---\n', 2)[2], 0


def has(s, ok=True):
    """s must stand on the page, and ok (the sum or the look-up behind it) must be true. Then its numbers count as checked."""
    global rest, n
    assert ok, f'wrong: {s!r}'
    assert s in MD, f'not on the page: {s!r}'
    rest = rest.replace(s, ' '); n += 1


def table2(name, *vals):
    """A row of Table 2: Sonnet 4.5, GPT-5 High, Gemini 3.0 Pro, K2 Thinking, MiniMax M2, V3.2."""
    return f'{name} ' + ' '.join(vals) in FLAT


# the problem: counting looks
looks = lambda L: L * (L + 1) // 2
has('For 8 tokens that makes $$1 + 2 + \\dots + 8 = 36$$ looks', sum(range(1, 9)) == looks(8) == 36)
has('\\frac{L\\,(L+1)}{2}', all(looks(L) == sum(range(1, L + 1)) for L in range(1, 40)) and round(looks(200000) / looks(100000), 3) == 4)
has('Token 1 looks at itself. Token 2 looks at two tokens, token 3 at three')
has('each token read at most 2 tokens. The first reads 1, the other seven read 2 each, and the total falls from 36 to 15', sum(min(t, 2) for t in range(1, 9)) == 15)

# idea 1
c = saved('v32_part1_cut')
has('keep only the 64 tokens that full attention used most, out of 1,536 on average at the places that we scored', 'could read 1,536 tokens on average' in part(1)); has('only the 64 raised tiles')
has('with the best 64 tokens the loss is 2.413, close to the 2.350', round(c['cut']['64'][0], 3) == 2.413 and round(c['base'], 3) == 2.350)
has('With 64 random tokens it is 8.145', round(c['cut']['64'][3], 3) == 8.145)
relu = lambda v: max(v, 0)
has('has trust 2. Judge 2'); has('and has trust 1.'); has('Judge 1 asks')
has('the matches are 3 and -1. The score is $$2 \\times 3 + 1 \\times 0 = 6$$', 2 * relu(3) + 1 * relu(-1) == 6)
has('they are -2 and 2. The score is $$2 \\times 0 + 1 \\times 2 = 2$$', 2 * relu(-2) + 1 * relu(2) == 2)
has('turns a negative match into 0')
full, score = 128 * (576 + 512), 64 * 128
has('V3.2 has 64 judges, and reads at most 2,048 tokens', 'select 2048 key-value tokens' in FLAT)
has('about 17 times fewer multiplications than one full look', full / score == 17); has('needs about 17 times fewer multiplications than a full look', round(full / score) == 17)
T, k = 131072, 2048
has('a text of 131,072 tokens. Count one score as 1 and one full look as 17'); has('$$17 \\times 131{,}072$$. V3.2 costs $$131{,}072 + 17 \\times 2{,}048$$, which is 13.4 times less', round(17 * T / (T + 17 * k), 1) == 13.4)
cross = saved('v32_part5_fig3')['decode']['cross']
has('only after about 4,900 tokens', round(cross, -2) == 4900); has('the first 4,900 tokens save nothing')
fig3 = part(5)
has('became 8.6 times cheaper, and reading a prompt token 3.6 times', '| Prefill | $0.666 | $0.187 | 3.6 times |' in fig3 and '| Decoding | $2.154 | $0.249 | 8.6 times |' in fig3 and round(2.154 / .249, 1) in (8.6, 8.7) and round(.666 / .187, 1) == 3.6)
has('lists 13 test percentages: six rose, six fell and one stayed', 'Of the 13 percentages on DeepSeek\'s card, six rose, six fell and one stayed' in fig3)
has('The full looks are limited to 2,048 tokens'); has('only up to 2,048 tokens are read in full')

# idea 2
m = [1, 0, 0, 0]; mean = sum(m) / 4
has('more than 10% of its pre-training cost', 'post-training computational budget exceeding 10% of the pre-training cost' in FLAT)
has('a mark of 1 good'); has('get the marks 1, 0, 0 and 0. The mean is 0.25', mean == .25)
has('$$1 - 0.25 = 0.75$$', 1 - mean == .75); has('$$0 - 0.25 = -0.25$$', 0 - mean == -.25)
has('stands 0.75 above the group mean. Each wrong answer stands 0.25 below')
has('get the marks 1, 1, 0 and 0. What'); has('The mean is 0.5. So they are 0.5, 0.5, -0.5 and -0.5', [x - .5 for x in (1, 1, 0, 0)] == [.5, .5, -.5, -.5])

# idea 3
new, old, ref = .05, .10, .25
has('\\log\\frac{\\pi_{ref}}{\\pi_\\theta} - 1\\right)')
has('chance 0.05 now, 0.10 in the old model and 0.25 in the reference')
has('$$5 - \\log 5 - 1 = 2.39$$', round(ref / new, 9) == 5 and round(5 - math.log(5) - 1, 2) == 2.39); has('$$0.05/0.10 = 0.5$$', new / old == .5)
has('$$0.5 \\times 2.39 = 1.20$$', round(.5 * 2.39056, 2) == 1.20); has('$$\\log 2 = 0.69$$', round(math.log(2), 2) == .69)
has('$$1 - 0.25/0.05 = -4$$', round(1 - ref / new, 9) == -4); has('$$0.5 \\times \\log(0.05/0.25) = -0.80$$', round(new / old * math.log(new / ref), 2) == -.80)
h = 1e-6                                                       # the two weights again, as slopes in log(new chance)
k3 = lambda p: ref / p - math.log(ref / p) - 1
slope = lambda f: (f(new * math.exp(h)) - f(new * math.exp(-h))) / (2 * h)
assert abs(slope(k3) + 4) < 1e-5 and abs(slope(lambda p: p / old * k3(p)) - .5 * math.log(.2)) < 1e-5

# idea 4
P, S = 600, 100
has('$$P = 600$$ tokens and each step $$S = 100$$'); has('P + (n+1)\\,S'); has('there are $$n + 1$$ rounds'); has('each of the 4 rounds repeats'); has('That is 4 plans and $$1 + 2 + 3 + 4 = 10$$ steps', 1 + 2 + 3 + 4 == 10)
has('For 3 calls that is $$600 + 4 \\times 100 = 1{,}000$$', P + 4 * S == 1000)
has('$$4 \\times 600 + 10 \\times 100 = 3{,}400$$', sum(P + i * S for i in range(1, 5)) == 3400)
has('it scores 26.5 on MCP-Mark', 'MCP-Mark (Pass@1) 26.5 38.0' in FLAT); has('With thinking it scores 38.0')
has('the gain is only 1 point', 'SWE Verified (Resolved) 72.1 73.1' in FLAT and round(73.1 - 72.1, 1) == 1)

# idea 5
piles = (24667, 50275, 4417, 5908)
has('on about 85,000 tasks', '85,000 complex prompts' in FLAT); has('There are 85,267 tasks in four piles', sum(piles) == 85267)
for s, v in (('**Search, 50,275 tasks.**', 'search agent 50275'), ('**Code, 24,667 tasks.**', 'code agent 24667'), ('**Code interpreter, 5,908 tasks.**', 'code interpreter 5908'), ('**General, 4,417 tasks.**', 'general agent 4417')):
    has(s, v in FLAT)
has('builds 1,827 small worlds', '1,827 environments' in FLAT)
q = .99 ** 100
has('1 - (1-p)^k'); has('$$p = 1\\%$$ and $$k = 100$$'); has('$$0.99^{100} = 0.366$$', round(q, 3) == .366)
has('with chance 0.634. A hard but good task is lost in about 37 of 100 cases', round(1 - q, 3) == .634 and round(100 * q) == 37); has('at least one of 100 tries passes', 'non-zero pass@100' in FLAT)
has('from about 0.55 to 0.83', '| τ²-bench, overall | 0.55 | 0.46 | 0.83 |' in part(9)); has('$$\\tau^2$$')

# more effort
has('it scores 96.0 where V3.2 scores 93.1. It writes about 23,000 tokens for an answer, where V3.2 writes 16,000', '93.1 (16k) 96.0 (23k)' in FLAT)
has('$$7{,}000 / 2.9 \\approx 2{,}414$$', round((23000 - 16000) / (96.0 - 93.1)) == 2414)
has('it wrote 500 programs and a filter sent in 50', '500 candidate' in FLAT and '50 samples with the longest thinking' in FLAT)
has('clean up when 80% is full'); has('that is 128K tokens', 'exceeds 80% of the context window' in FLAT and 'context length of only 128K' in FLAT)
has('the score is 51.4 without cleaning, 60.2 with summaries and 67.6 with the fresh start', 'improvement of up to 60.2' in FLAT and 'a score of 67.6' in FLAT and 'the score is 51.4 without context management' in FLAT)

# the results table
has('Seven tests from Table 2')
has('| Cost of writing, at token 131,072 | 1, the older model | 8.6 times less |')
has('| AIME 2025 | GPT-5 High 94.6 | 93.1 | 30 questions; a gap of 1.5 may be luck |', table2('AIME 2025 (Pass@1)', '87.0', '94.6', '95.0', '94.5', '78.3', '93.1') and round(94.6 - 93.1, 1) == 1.5)
has('| HLE, a very hard general exam, without search | Gemini 3.0 Pro 37.7 | 25.1 |', table2('HLE (Pass@1)', '13.7', '26.3', '37.7', '23.9', '12.5', '25.1')); has('with the official prompt V3.2 gets 23.9', 'resulting in a score of 23.9' in FLAT)
has('| SWE Verified, repairs to real code | Kimi K2 Thinking 71.3 | 73.1 | best of the open models here; Sonnet 4.5 has 77.2 |', table2('SWE Verified (Resolved)', '77.2', '74.9', '76.2', '71.3', '69.4', '73.1'))
has('| GPT-5 High 35.2 | 46.4 | the helper program matters; without thinking, 37.1 with the same one and 39.3 with the usual one |', table2('Terminal Bench 2.0 (Acc)', '42.8', '35.2', '54.2', '35.7', '30.0', '46.4') and 'Terminal Bench 2.0 (Acc) 37.1 46.4' in FLAT and 'with Terminus framework is 39.3' in FLAT)
has('| BrowseComp, with cleaning | Kimi K2 Thinking 60.2 | 67.6 | the methods differ; without cleaning, 51.4 |', '-/60.2* 44.0 51.4/67.6*' in FLAT)
has('On 30 questions, one question is worth 3.3 points', round(100 / 30, 1) == 3.3)
has('a score of 93 by about 9 points', round(100 * 1.96 * math.sqrt(.931 * .069 / 30)) == 9)
has('The same model got 51.4 or 67.6')
f6 = saved('v32_part11_fig6')
has('about 68.5, but with 874 steps against 411', round(f6['Parallel-fewest-step'][-1][1], 1) == 68.5 and round(f6['Parallel-fewest-step'][-1][0]) == 874 and round(f6['Discard-all'][-1][0]) == 411)
has('V3.2 has 93.1 on AIME and GPT-5 High has 94.6'); has('only 30 questions, and the gap of 1.5 points is less than one of them', 1.5 < 100 / 30); has('all advantages are 0.')

# the chart draws the same rows
from figs_summary import ROWS
paper_rows = {'AIME 2025': 'AIME 2025 (Pass@1)', 'HMMT Feb 2025': 'HMMT Feb 2025 (Pass@1)', 'GPQA Diamond': 'GPQA Diamond (Pass@1)', 'HLE': 'HLE (Pass@1)', 'SWE Verified': 'SWE Verified (Resolved)', 'Terminal Bench 2.0': 'Terminal Bench 2.0 (Acc)', 'Tool-Decathlon': 'Tool-Decathlon (Pass@1)'}
for t, (v, g, gem) in ROWS.items():
    r = re.search(re.escape(paper_rows[t]) + r'((?: [\d.-]+){6})', FLAT)[1].split()
    assert [r[5], r[1], r[2]] == [f'{x:.1f}' for x in (v, g, gem)], (t, r)
behind = sum(v < gem for v, _, gem in ROWS.values())
has('behind Gemini 3.0 Pro on all seven', behind == len(ROWS) == 7)

# quotations
norm = lambda t: re.sub(r'[^0-9a-z%]', '', t.lower())
for q in ('not observe substantial performance degradation', 'crucial', 'in certain training scenarios', 'occasionally', 'fewer total training FLOPs'):
    has(f'"{q}"', norm(q) in norm(PAPER))

# names with a number: a link to Part N goes to Part N, and the three equations are the ones that we explain
assert all(a == b for a, b in re.findall(r'\[Part (\d+)\]\(part-(\d+)-', MD)) and len(re.findall(r'\[Part \d+\]', MD)) == len(re.findall(r'\[Part \d+\]\(part-\d+-', MD))
for s in ('This is Equation 1:', 'Equation 7 puts one ratio in front', 'Equation 9 switches off the marks', 'the limit of Equation 9', 'Equation 9 needs both conditions'):
    has(s)
assert [int(x) for x in re.findall(r'^## Idea (\d+):', MD, flags=re.M)] == list(range(1, len(re.findall(r'^## Idea', MD, flags=re.M)) + 1)), 'the ideas are not in order'
for block in re.findall(r'(?:^\d\. .*\n)+', MD, flags=re.M):
    k = [int(x) for x in re.findall(r'^(\d)\. ', block, flags=re.M)]; assert k == list(range(1, len(k) + 1)), f'a list is numbered {k}'
# nothing may be left
rest = re.sub(r'\]\([^)]*\)', ']', rest)
rest = re.sub(r'\{\{(?:SCENE|FIG):\w+|Qwen2\.5-0\.5B|V3\.[12]|GPT-5|Gemini 3\.0 Pro|DeepSeek-R1|Kimi K2|Sonnet 4\.5|AIME 2025|Terminal Bench 2\.0|(?:Part|Idea|Repair|Repairs|Judge) \d+(?: and \d)?|in 2025|^\d\. ', ' ', rest, flags=re.M)
left = [l.strip()[:110] for l in rest.split('\n') if re.search(r'\d', l)]
assert not left, 'numbers that no check covers:\n  ' + '\n  '.join(left)
print(f'{n} printed statements checked, no number left over, all right')
