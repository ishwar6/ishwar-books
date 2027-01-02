"""Checks of the one-page summary (summary.md): recompute every worked number, find each paper number in paper_v1.txt
or in a saved result, and check that the page prints it.   Usage: python test_summary.py [file]"""
import json, math, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
page = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'summary.md')).read()
paper = re.sub(r'\s+', ' ', open(os.path.join(HERE, 'paper_v1.txt'), errors='replace').read())
bad = n = 0


def check(ok, what):
    global bad, n
    n += 1
    if not ok:
        bad += 1
        print('FAIL', what)


def on(text, times=1):
    check(page.count(text) == times, f'the page has {text!r} {page.count(text)} times, expected {times}')


def table(model):
    """The numbers of one row of Tables 2, 5 or 6 of the paper (six columns; five for Table 6)."""
    return [[float(x) for x in m.split()] for m in re.findall(re.escape(model) + r' ((?:[\d.]+ ){5,6})', paper)]


def row4(name):
    """The six columns of a row of Table 4: Sonnet, GPT-4o, V3, o1-mini, o1-1217, R1."""
    m = re.search(re.escape(name) + r' ((?:[\d.]+ |- ){6})', paper)
    return m[1].split()


# --- the worked examples
marks = [1, 0, 0, 0]
m, s = st.mean(marks), st.pstdev(marks)
on(r'The mean is $$0.25$$'); check(m == 0.25, 'mean')
on(rf'\sqrt{{(0.75^2 + 3 \times 0.25^2)/4}} = {s:.3f}')
on(rf'$$0.75/0.433 = {(1 - m) / s:+.3f}$$'); on(rf'$$-0.25/0.433 = {(0 - m) / s:+.3f}$$')
on(f'an advantage of {(1 - m) / s:+.3f}, and each wrong answer gets {-m / s:.3f}')
on(rf'1 - 0.99^{{16}} - 0.01^{{16}} = {1 - .99 ** 16 - .01 ** 16:.3f}')
g = math.sqrt((.75 ** 2 + 3 * .25 ** 2) / 3); on(f'divide by one less, 3, which gives {.75 / g:+.1f} and {-.25 / g:.1f}.')
on(f'pass@1 is only {3 / 8}'); on('12 comes three times in eight answers, and five wrong numbers')
ring = [1] + [0] * 15
on(f'One right answer gets {(1 - 1 / 16) / st.pstdev(ring):+.3f}, and each of the other fifteen only {-1 / 16 / st.pstdev(ring):.3f}')
on(f'the one mistake gets {-math.sqrt(15):.3f}')
on(f'from 0.20 to 0.25, the ratio is {0.25 / 0.20:.2f}'); on(f'limit of 20% (our example), the objective stops paying above {1 + .2:.1f}')
on(f'$$(1 + 0 + 0 + 0)/4 = {st.mean(marks)}$$')
on(f'but no thinking tags gets $$1 + 0 = {1 + 0}$$'); on(f'in tags gets $$1 + 1 = {1 + 1}$$'); on(f'perfect tags gets $$0 + 1 = {0 + 1}$$')
on(f'only and gets $$1 + 1 = {1 + 1}$$'); on(f'$$1 + 6/11 = {1 + 6 / 11:.3f}$$'); on('only 6 of its 11 words')
p = [0.5, 0.25, 0.9]; c = [-math.log(x) for x in p]
on('chances 0.5, 0.25 and 0.9'); on(f'{c[0]:.3f} for a chance of 0.5'); on('10% is 7, 5% is 5, so 12'); on(f'$$({c[0]:.3f} + {c[1]:.3f} + {c[2]:.3f})/3 = {st.mean(c):.3f}$$')
se = math.sqrt(.798 * .202 / 30)
on(rf'\sqrt{{0.798 \times 0.202 / 30}} = {se:.3f}$$, or {100 * se:.1f} points'); on(f'30 problems is about {100 * se:.0f} points')
two = [1, 1, 0, 0]
on(f'The mean is {st.mean(two)} and the std is {st.pstdev(two)}'); on(f'$$(1 - 0.5)/0.5 = {(1 - .5) / st.pstdev(two):+.0f}$$')
on(f'10% is {80 * .1:.0f}, 5% is {80 * .05:.0f}, so {80 * .15:.0f}'); on('you need one number: 12.'); on('it ends with 12, 1.2, 20 and 95')

on('can mark them: 1, 0, 0, 0.'); on('with the marks 1, 0, 0, 0.'); on('with rewards 1, 1, 0, 0.'); on(r'\text{pass@1} = \frac{1}{k}'); on('each part is 1 or 0'); on('scores 2, one check scores 1, and neither scores 0')
on('is 1 if answer $$i$$ is right, and 0 if not'); on('every try gets 1'); on('every advantage becomes 0'); on('All advantages are 0'); on('a 0.5B chat model'); on('once in 100 tries'); on('a group of 16', 2)
for i, name in enumerate(['reward the result', 'compare answers', 'let it run', 'switch between', 'hand the skill'], 1):
    on(f'## Idea {i}: {name}')

# --- the paper's tables
T = {'DeepSeek-V3': 2, 'DeepSeek-R1': 5, 'OpenAI o1-1217': 4}
for name, key in [('AIME 2024', 'AIME 2024 (Pass@1)'), ('MATH-500', 'MATH-500 (Pass@1)'), ('Codeforces', 'Codeforces (Rating)'),
                  ('LiveCodeBench', 'LiveCodeBench (Pass@1-COT)'), ('GPQA Diamond', 'GPQA Diamond (Pass@1)'), ('MMLU', 'MMLU (Pass@1)'),
                  ('SWE-bench Verified', 'SWE Verified (Resolved)'), ('SimpleQA', 'SimpleQA (Correct)'), ('IF-Eval', 'IF-Eval (Prompt Strict)')]:
    r = row4(key)
    line = next(l for l in page.split('\n') if l.startswith(f'| {name} |'))
    o1 = 'not given' if r[4] == '-' else r[4]
    check(line.endswith(f'| {r[2]} | **{r[5]}** | {o1} |'), f'Table 4, {name}: {line}')
v3, r1, o1 = (float(row4('AIME 2024 (Pass@1)')[i]) for i in (2, 5, 4))
zero, o912 = table('DeepSeek-R1-Zero')[0], table('OpenAI-o1-0912')[0]
d32, z32 = table('DeepSeek-R1-Distill-Qwen-32B')[0], table('DeepSeek-R1-Zero-Qwen-32B')[0]
d15, gpt = table('DeepSeek-R1-Distill-Qwen-1.5B')[0], table('GPT-4o-0513')[0]
check('increases from 15.6% to 71.0%' in paper, 'paper: 15.6 to 71.0')
on(f'rose from 15.6% to {zero[0]}%.'); on(f'rose from 15.6% early in training to {zero[0]}%'); on(f'from 15.6% to {zero[0]}% on AIME')
on(f'With the vote of 64 it was {zero[1]}%'); on(f'had {o912[0]}% and {o912[1]}%'); on(f'{zero[4]} against {o912[4]} on LiveCodeBench')
on(f'The 32B student gets {d32[0]}% on AIME'); on(f'it reaches {z32[0]}% on AIME'); on(f'With copied samples, it reaches {d32[0]}%')
on(f'Copying the 800,000 samples gives {d32[0]} on AIME 2024'); on(f'on the model alone give {z32[0]}'); on(f'by {d32[0] - z32[0]:.1f} points on AIME')
on(f'1.5B student gets {d15[0]}%, above the {gpt[0]}% of GPT-4o'); on(f'{d15[3]} against {gpt[3]}')
on(f'R1 reaches {r1}% on AIME'); on(f'So {r1} against {o1} does not'); on(f'The jump from {v3} '); on(f'{r1} to {o1}'); on(f'The gap is {r1 - o1:.1f} points')

# --- words and counts of the paper
for q in ['an open question for the research community', 'a slight degradation', 'aha moment I can flag here', 'Wait, wait. Wait.', 'thousands of cold-start data',
          'about 600k reasoning', 'approximately 200k training samples', '800k samples', 'typically the same size as the policy model', 'for over 10K steps',
          '671B', 'first open research to validate', 'function calling, multi-turn, complex role-playing, and JSON output', 'Few-shot prompting consistently degrades']:
    check(q in paper, f'paper: {q!r}')
on('an open question for the research community'); on('a slight degradation'); on("Wait, wait. Wait. That's an aha moment I can flag here.")
on('About 800,000 samples'); on('about 600,000 reasoning samples'); on('About 200,000 others'); on('from all 800,000'); on('The same 800,000 samples'); on('together with 200k samples')
check(600_000 + 200_000 == 800_000, 'sum'); on('671 billion', 3); on('from 1.5 to 70 billion parameters'); on('over 10,000 steps'); on('Over 10K steps'); on('six open models'); on('six small models', 2)
on('with 30 hard problems'); on('AIME has 30 problems'); on('sample 64 answers')

# --- our own results, and values read from the later version
res = lambda f: json.load(open(os.path.join(HERE, 'results', f)))
src = {k: open(os.path.join(HERE, f'part{k}.md')).read() for k in '4578b'}
run = res('r1_part8_eval_instruct.json')
on(f"from {100 * run['before']['acc']:.1f}% to {100 * run['after']['acc']:.1f}%")
run = res('r1_part8_eval_base.json')
on(f"from {100 * run['before']['acc']:.1f}% down to {100 * run['after']['acc']:.1f}%")
for k, t in [('4', 'about 530 tokens'), ('4', 'about 9,000'), ('4', 'It goes from 529 tokens to about 8,900 near step 8,000.'), ('4', 'about 11,600 near step 8,500')]:
    check(t in src[k], f'part {k}: {t!r}'); on(t)
check('77.9%' in src['4'], 'part 4: 77.9%'); on('reports 77.9% on AIME, not 71.0%'); on('one point for every 500 steps')

# --- every number in the two drawings is on the page
for key, svg in res('sketches_s.json').items():
    for x in re.findall(r'\d+\.\d', ' '.join(re.findall(r'<text[^>]*>([^<]*)</text>', svg))):
        check(x in page, f'{key}: {x} is not on the page')
print(f'{n - bad} of {n} checks pass'); sys.exit(bool(bad))
