---
title: "Algorithm 1 as a Running Loop"
description: "Seeds, a folder, a proposer, a check, an evaluation: the whole outer loop in Python with a small model and a scripted proposer. Then how the paper's agent reads its folder, and the authors' practical tips."
part: 2.2
covers: "Algorithm 1, Appendix A.1, Table 8, Appendix D"
date: 2026-10-18
tags: [meta-harness, harness-engineering, agents, optimization, llm]
---

A harness with four examples scores 0.167, and one with no examples scores 0.500. The score alone looks strange, because examples usually help. One look into the saved answers explains it in a minute.

This page runs the search loop of Meta-Harness for real, in small. A **harness** is the code around a language model. In the loop, a **proposer** reads a folder of earlier harnesses and writes new ones; each is checked, scored and stored. We ask what the folder holds, and how a proposer should read it.

## Algorithm 1 as Python

We run [Algorithm 1](part-2-the-method.md#algorithm-1-the-outer-loop) with these pieces:

- **Tasks.** SST-2 movie reviews. A memory of 64 labelled reviews from the training split, which harnesses may show to the model. A search set of 24 reviews, and a test set of 48 other reviews.
- **The model $$M$$.** Qwen2.5-0.5B-Instruct, frozen, greedy decoding, on a laptop. Each answer stops after 20 tokens. The library's default repetition penalty of 1.1 stays on; [a later page](harness-the-found-harnesses-tested.md) shows what it does.
- **A harness.** One Python file with one function, `run(x, model, memory)`, that returns a label and a trace.
- **The proposer $$P$$.** A stub: a short Python function that reads the folder the way an agent would. It writes a diagnosis and picks the next edit from a fixed list. It is not a language model. [Part 6](part-6-build-it-from-scratch.md) replaces it with a real local model.

The **search set** holds the tasks that guide the search. The **test set** is used once, at the end. The search set follows a tip from the paper's Appendix D: make it hard for the baseline. We ran the zero-shot harness on 96 reviews and kept 12 that it got wrong and 12 that it got right.

```text
== search set: 96 candidate reviews, zero-shot greedy
  zero-shot on the pool: 0.875 (12 misses, 1 unclear answers), 273 s
  search set: 12 misses + 12 hits = 24 reviews;  test set: 48 other reviews
```

An answer is **unclear** when it names both labels or neither. It counts as a miss.

Here is the first harness of the population, exactly as the loop writes it to `000_zero_shot/harness.py`:

```python
"""Zero-shot: ask for the label, show no examples."""

def parse(out):
    """Read the model's answer: 'positive', 'negative', or None if it is not clear."""
    o = out.lower()
    pos, neg = 'positive' in o, 'negative' in o
    return 'positive' if pos and not neg else 'negative' if neg and not pos else None


def run(x, model, memory):
    prompt = f"Review: {x}\nIs the sentiment of this review positive or negative?"
    out = model(prompt)
    return parse(out), [dict(step='answer', prompt=prompt, output=out)]
```

`evaluate` runs one harness file on a list of tasks. It returns the scores and one trace record per task. `validate` is line 11 of Algorithm 1: it loads the file and calls `run` once on a fake model.

```python
def evaluate(path, tasks, model):
    """Run one harness on a list of (x, gold) tasks. Return the scores and one trace record per task."""
    h = load_harness(path)
    traces, right, chars = [], 0, 0
    for i, (x, gold) in enumerate(tasks):
        pred, steps = h.run(x, model, memory)
        right += pred == gold
        chars += sum(len(s.get('prompt', '')) for s in steps)
        traces.append(dict(id=i, x=x, gold=gold, pred=pred, correct=pred == gold, steps=steps))
    return dict(accuracy=right / len(tasks), avg_prompt_chars=chars / len(tasks), n=len(tasks)), traces


def validate(path):
    """Interface validation (line 11): the file imports, has run(), and run() answers one tiny task."""
    try:
        h = load_harness(path)
        label, trace = h.run('a fine film .', lambda prompt: 'positive', memory[:4])
        return label in ('positive', 'negative', None) and isinstance(trace, list)
    except Exception as e:                              # a syntax error, a missing run(), a crash...
        return False
```

`store` is lines 6 and 12: one new folder per harness, with the code, the scores and the traces.

```python
def store(name, source, proposal, model):
    """D <- D + {(H, Evaluate(H, M, X))}: one new folder with the code, the scores and the traces."""
    d = D_ROOT / f'{len([p for p in D_ROOT.iterdir() if p.is_dir()]):03d}_{name}'
    d.mkdir()
    (d / 'harness.py').write_text(source)
    (d / 'proposal.md').write_text(proposal)
    scores, traces = evaluate(d / 'harness.py', search, model)
    (d / 'scores.json').write_text(json.dumps(scores, indent=1))
    (d / 'traces.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in traces))
    log(f'  stored {d.name:24s} search acc {scores["accuracy"]:.3f}   prompt chars {scores["avg_prompt_chars"]:7.1f}')
    return d
```

The stub proposer is line 8 and line 9. It reads every score file, the code of the two best harnesses and every earlier proposal note. It also reads the list of rejected candidates and the traces of the best harness. It counts unclear answers and wrong labels in those traces and writes them into its note. Then it takes the next untried edits from its list. The function `read` is its `cat`: it opens a file and records the access.

```python
def stub_proposer(it, k=2):
    """Stand-in for the paper's coding agent. It reads D like an agent would (scores, code, traces), writes a
    short diagnosis, and returns k new harness files. Unlike the real proposer, it picks the edits from a fixed list."""
    folders = sorted(p for p in D_ROOT.iterdir() if p.is_dir())
    scores = {f.name: json.loads(read(f / 'scores.json', it)) for f in folders}       # every score
    ranked = sorted(scores, key=lambda n: -scores[n]['accuracy'])
    for n in ranked[:2]:
        read(D_ROOT / n / 'harness.py', it)                                             # the code of the top two
    for f in folders:
        read(f / 'proposal.md', it)                                                     # what earlier steps tried
    best = ranked[0]
    traces = [json.loads(l) for l in read(D_ROOT / best / 'traces.jsonl', it).splitlines()]
    unclear = sum(t['pred'] is None for t in traces)
    wrong = sum(t['pred'] is not None and not t['correct'] for t in traces)
    tried = {f.name.split('_', 1)[1] for f in folders}
    rejected = D_ROOT / 'rejected.jsonl'
    if rejected.exists():                                                               # candidates that failed line 11
        tried |= {json.loads(l)['name'] for l in read(rejected, it).splitlines()}
    new = [(n, why, src) for n, why, src in EDITS if n not in tried][:k]
    out = []
    for n, why, src in new:
        note = (f'# iteration {it}: {n}\nRead {len(folders)} score files. Best so far: {best} '
                f'(search acc {scores[best]["accuracy"]:.3f}). In its traces: {unclear} unclear answers, '
                f'{wrong} wrong labels out of {len(traces)}.\nEdit: answers "{why}".\n')
        out.append((n, src, note))
    return out
```

And the loop itself, with the line numbers of Algorithm 1 in the comments:

```python
if D_ROOT.exists():
    shutil.rmtree(D_ROOT)
D_ROOT.mkdir(parents=True)                                                  # line 3: D <- empty
CALLS['n'] = 0
t = time.time()
log('-- lines 4-6: evaluate the initial population')
for name, src in SEEDS.items():
    store(name, src, f'# seed: {name}\nA baseline harness from the initial population.\n', greedy)
N = 2
for it in range(1, N + 1):                                                  # line 7
    log(f'-- iteration {it}: the proposer reads D and proposes')
    for name, src, note in stub_proposer(it):                               # lines 8-9
        cand = D_ROOT.parent / 'part2_candidate.py'
        cand.write_text(src)
        ok = validate(cand)                                                 # line 11
        cand.unlink()
        if ok:
            store(name, src, note, greedy)                                  # line 12
        else:
            log(f'  rejected {name}: failed interface validation (not evaluated; one line in rejected.jsonl)')
            with open(D_ROOT / 'rejected.jsonl', 'a') as fh:
                fh.write(json.dumps(dict(iteration=it, name=name, reason='interface validation failed')) + '\n')
log(f'  search done: {CALLS["n"]} model calls, {time.time() - t:.0f} s')

# line 13: the Pareto frontier of D (search accuracy up, prompt characters down)
pts = {f.name: (json.loads((f / 'scores.json').read_text())['accuracy'],
                json.loads((f / 'scores.json').read_text())['avg_prompt_chars']) for f in sorted(D_ROOT.iterdir()) if f.is_dir()}
front = pareto_sweep(pts)
assert front == pareto_brute(pts)
log(f'-- line 13: Pareto frontier of D: {front}')
(D_ROOT / 'frontier.json').write_text(json.dumps(front, indent=1))

# After the search: the test set, once, on the frontier only. Written outside D.
log('')
log('== after the search: the held-out test set (48 reviews), frontier only')
T = {}
for n in front:
    s, _ = evaluate(D_ROOT / n / 'harness.py', test, greedy)
    T[n] = dict(search=pts[n][0], test=s['accuracy'], prompt_chars=s['avg_prompt_chars'])
    log(f'  {n:24s} search {pts[n][0]:.3f}   test {s["accuracy"]:.3f}   gap {pts[n][0] - s["accuracy"]:+.3f}')
TEST_OUT.write_text(json.dumps(T, indent=1))
```

```text
== 4. Algorithm 1: the outer loop
-- lines 4-6: evaluate the initial population
  stored 000_zero_shot            search acc 0.500   prompt chars   178.9
  stored 001_few_shot_4           search acc 0.167   prompt chars   430.9
-- iteration 1: the proposer reads D and proposes
  stored 002_one_word_answer      search acc 0.583   prompt chars   230.9
  rejected broken_rename: failed interface validation (not evaluated; one line in rejected.jsonl)
-- iteration 2: the proposer reads D and proposes
  stored 003_retrieve_4           search acc 0.333   prompt chars   637.5
  stored 004_retrieve_balanced    search acc 0.292   prompt chars   660.8
  search done: 120 model calls, 315 s
-- line 13: Pareto frontier of D: ['000_zero_shot', '002_one_word_answer']
== after the search: the held-out test set (48 reviews), frontier only
  000_zero_shot            search 0.500   test 0.917   gap -0.417
  002_one_word_answer      search 0.583   test 0.938   gap -0.354
```

Read the log from the top. The two seeds score 0.500 and 0.167 on the search set.

In iteration 1 the stub reads the folder and sees one unclear answer in the best harness. It proposes two files. The one-word-answer harness scores 0.583, the best so far. The renamed file fails the interface check in a second, and it costs no model call at all. In iteration 2 the stub proposes two retrieval harnesses, and both score worse than zero-shot.

The frontier has two harnesses. Zero-shot uses the shortest prompts (178.9 characters on average). The one-word-answer harness has the best accuracy for 230.9 characters. Each of the other three is both less accurate and longer, so each is dominated.

Now the traces. Here is the reading a real proposer would do, in a few lines of Python over the saved folder. It calls no model.

```python
for folder in sorted(p for p in D.iterdir() if p.is_dir()):
    traces = [json.loads(l) for l in (folder / 'traces.jsonl').read_text().splitlines()]
    unclear = [t for t in traces if t['pred'] is None]
    wrong = [t for t in traces if t['pred'] is not None and not t['correct']]
    log(f'{folder.name:22s} unclear {len(unclear):2d}   wrong {len(wrong):2d}   right {len(traces) - len(unclear) - len(wrong):2d}   of {len(traces)}')
    if unclear:
        out = unclear[0]['steps'][0]['output'].replace('\n', ' ')
        log(f'   first unclear answer: {out[:90]!r}')
```

```text
== what the traces of each harness say
000_zero_shot          unclear  1   wrong 11   right 12   of 24
   first unclear answer: 'The sentiment of this review is clearly negative. The reviewer criticizes Jason X for bein'
001_few_shot_4         unclear 12   wrong  8   right  4   of 24
   first unclear answer: 'Based on the sentiment analysis provided for each review, I would categorize them as follo'
002_one_word_answer    unclear  0   wrong 10   right 14   of 24
003_retrieve_4         unclear  8   wrong  8   right  8   of 24
   first unclear answer: "I apologize, but I'm not able to review or provide feedback on any specific movie reviews "
004_retrieve_balanced  unclear  8   wrong  9   right  7   of 24
   first unclear answer: 'The sentiment of this review can be categorized as **negative**.  ### Analysis: 1. **Posit'
```

This output holds the real diagnosis. A few-shot prompt is four blocks of `Review: …` and `Sentiment: …`, then the new review with an empty `Sentiment:`.

The few-shot harness gave 12 unclear answers out of 24. Its first one starts "Based on the sentiment analysis provided for each review, I would categorize them as follows". With several reviews in one message, the small model often starts a long analysis. The 20-token limit cuts it off before a label. Of the 12 clear answers, 8 are wrong.

The two retrieval harnesses use the same prompt format and give 8 unclear answers each. Most are again analyses that were cut off. A few are apologies, and two name a label but then the other one too, so our parser rejects them.

Our stub cannot see this. It counts unclear answers only in the best harness, and it picks its edits from a list. A proposer that reads the few-shot traces would see the bug at once. It might then write a harness that asks for one word after the examples. This is the paper's argument in small form: the score said "few-shot is bad", but only the trace said why.

Last, the test set. Both frontier harnesses score much higher on the 48 test reviews (0.917 and 0.938) than on the search set.

That is not a miracle. The search set was built to be hard: half of it is reviews that zero-shot got wrong. The test set is a random sample, where zero-shot gets most reviews right. So the two numbers measure different things, and only the test number estimates accuracy on new reviews. On the test set, the one-word-answer harness is ahead by 0.021, which is one review out of 48.

<figure class="fig"><svg viewBox="0 0 720 158" role="img" aria-label="Bars for each harness on the Pareto frontier of our run: accuracy on the 24 search reviews and on the 48 test reviews. 000_zero_shot: search 0.500, test 0.917; 002_one_word_answer: search 0.583, test 0.938"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Our run: the frontier on the search set and on the test set</text><text class="t-tick" x="180.0" y="74.0" text-anchor="end">zero_shot</text><g class="mark"><title>000_zero_shot search: 0.500</title><rect class="s1" x="190" y="56.0" width="230.0" height="14" rx="3"/></g><text class="t-val" x="426.0" y="67.0" text-anchor="start">search 0.500</text><g class="mark"><title>000_zero_shot test: 0.917</title><rect class="s2" x="190" y="73.0" width="421.7" height="14" rx="3"/></g><text class="t-val" x="617.7" y="84.0" text-anchor="start">test 0.917</text><text class="t-tick" x="180.0" y="120.0" text-anchor="end">one_word_answer</text><g class="mark"><title>002_one_word_answer search: 0.583</title><rect class="s1" x="190" y="102.0" width="268.3" height="14" rx="3"/></g><text class="t-val" x="464.3" y="113.0" text-anchor="start">search 0.583</text><g class="mark"><title>002_one_word_answer test: 0.938</title><rect class="s2" x="190" y="119.0" width="431.2" height="14" rx="3"/></g><text class="t-val" x="627.2" y="130.0" text-anchor="start">test 0.938</text></svg><figcaption>The harnesses on the Pareto frontier of our run, with their accuracy on the 24 search reviews and on the 48 test reviews. The search set was built to be hard for zero-shot, so the two scores are not the same measurement.</figcaption></figure>

The whole search made 120 model calls and took 315 seconds on a laptop GPU that other jobs also used. The paper's runs evaluate about 60 harnesses with large models. [Inside a Search Run](harness-inside-a-search-run.md) discusses that cost.

## How the proposer uses the filesystem {§Appendix A.1, Table 8}

> [!PAPER] · Appendix A.1
> [![Appendix A.1 and Table 8, with median of 82 files per iteration, non-Markovian, majority of available history, and Files read per iteration (median) highlighted](/img/papers/meta-harness/p2-table8.png)](/img/papers/meta-harness/p2-table8.png)
>
> **What it says:** in the TerminalBench-2 run (10 iterations, Opus 4.6), the proposer read a "median of 82 files per iteration" (range 69 to 99). About 41% were harness source code, 40% execution traces, 6% score summaries and 13% other files. Its access pattern is "non-Markovian": it reads the "majority of available history".
>
> **What it means:**
>
> This table answers a fair doubt. Maybe the agent ignores the big folder and only edits the last harness? The log of its file reads says no. It opens about 80 files each time, and it splits its attention almost evenly between code and traces. The scores themselves are only 6% of its reading. It looks up the numbers, then spends its time on the evidence behind them.
>
> "Markovian" means "depends only on the last step". An optimizer that only edits the latest candidate is Markovian. Reading most of the history is the opposite, and it is the behaviour the design was built to allow.

> [!DEFINITION] Markovian
> A process whose next step depends only on its current state, not on how it got there. A proposer that only reads the most recent harness is Markovian. One that reads the whole history is not.

Our stub proposer records its reads in the same way. The numbers below are not a result about agents: the stub follows a fixed reading plan, and our folder is tiny. They only show the bookkeeping that produced Table 8.

```text
== the proposer's file reads (Table 8 style; a scripted proposer, so only a picture of the bookkeeping)
  iteration 1: 7 files read
  iteration 2: 10 files read
  source   4   23.5%
  trace    2   11.8%
  score    5   29.4%
  other    6   35.3%
```

The stub read 7 files in iteration 1 and 10 in iteration 2, because the folder had grown. Its mix is very different from Table 8: it reads every score file but only one trace file per iteration. That is the stub's fixed plan, and it is the reason it missed the few-shot bug. The paper's agent spent 40% of its reads on traces.

## The folder, listed and searched

The paper's proposer moves through the folder with standard tools. Here is our folder after the run. Method 1 walks it with our own loop over `os.walk`. Method 2 lets Python's `pathlib` library do the walking. Then the same two ways for `grep`: a search in Python, and the real `grep` program that an agent would call.

```python
def tree(root):
    """Method 1: walk the folders ourselves with os.walk; return every file path relative to root."""
    out = []
    for folder, dirs, files in os.walk(root):
        dirs.sort()
        for f in sorted(files):
            out.append(os.path.relpath(os.path.join(folder, f), root))
    return sorted(out)


def tree_lib(root):
    """Method 2: the standard library's pathlib does the walking."""
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob('*') if p.is_file())


def grep(root, pattern):
    """Method 1: grep -rl in Python. Return the files that contain the pattern."""
    rx = re.compile(pattern)
    return sorted(p for p in tree(root) if rx.search((Path(root) / p).read_text()))


def grep_tool(root, pattern):
    """Method 2: the real grep program, the tool the paper's proposer calls."""
    out = subprocess.run(['grep', '-rlE', pattern, '.'], cwd=root, capture_output=True, text=True).stdout
    return sorted(l[2:] for l in out.split())
```

```text
== 5. The filesystem D
  000_zero_shot/harness.py                     520 bytes
  000_zero_shot/proposal.md                     66 bytes
  000_zero_shot/scores.json                     71 bytes
  000_zero_shot/traces.jsonl                13,110 bytes
  001_few_shot_4/harness.py                    589 bytes
  001_few_shot_4/proposal.md                    67 bytes
  001_few_shot_4/scores.json                    86 bytes
  001_few_shot_4/traces.jsonl               19,204 bytes
  002_one_word_answer/harness.py               605 bytes
  002_one_word_answer/proposal.md              209 bytes
  002_one_word_answer/scores.json               86 bytes
  002_one_word_answer/traces.jsonl          11,852 bytes
  003_retrieve_4/harness.py                    825 bytes
  003_retrieve_4/proposal.md                   229 bytes
  003_retrieve_4/scores.json                    73 bytes
  003_retrieve_4/traces.jsonl               28,608 bytes
  004_retrieve_balanced/harness.py           1,009 bytes
  004_retrieve_balanced/proposal.md            228 bytes
  004_retrieve_balanced/scores.json             85 bytes
  004_retrieve_balanced/traces.jsonl        24,594 bytes
  frontier.json                                 44 bytes
  rejected.jsonl                                83 bytes
  os.walk: 22 files, pathlib: 22 files, same list: True
  files with an unclear answer ("pred": null): ['000_zero_shot/traces.jsonl', '001_few_shot_4/traces.jsonl', '003_retrieve_4/traces.jsonl', '004_retrieve_balanced/traces.jsonl']
  Python grep and grep -rlE agree: True
  D holds 102,243 characters: about 25,561 tokens by the rule of thumb, 25,303 by the Qwen tokenizer
  Table 1 says up to 10,000,000 tokens per evaluation in the paper: 395x our whole D
```

Each evaluated harness has its own folder with four files: `harness.py` (the code), `proposal.md` (why it was written), `scores.json` and `traces.jsonl`. The rejected candidate left one line in `rejected.jsonl` and no folder. The traces are by far the largest files, as in the paper.

Both ways of listing give the same 22 files, and both ways of searching give the same four trace files with an unclear answer. One `grep` found every harness that has the parsing problem, without opening a single file by hand. That is the kind of query the paper's proposer runs.

The last two lines compare sizes. A token count by the rule of thumb (characters divided by 4) gives 25,561; the real Qwen tokenizer gives 25,303, close enough. Our whole folder, after five harnesses, is about 26,000 tokens. That is the largest step of any earlier optimizer in Table 1 of the paper. The paper's 10 million tokens per evaluation is 395 times our whole folder.

[![Terminal output of mh_part2.py with the results of Part 2](/img/papers/meta-harness/part2-run.png)](/img/papers/meta-harness/part2-run.png)

## Practical tips from the authors {§Appendix D}

Appendix D lists what the authors learned while building the system. They say clearly that these are engineering lessons, not scientific claims. The four boxes below show its six tips.

> [!PAPER] · Appendix D
> [![The tip Write a good skill, with primary interface for steering the search, not the proposer's diagnosis procedure, and iterating on the skill text had a larger effect on search quality highlighted](/img/papers/meta-harness/p2-tip-skill.png)](/img/papers/meta-harness/p2-tip-skill.png)
>
> **What it says:** the skill text is the "primary interface for steering the search". It should constrain outputs and safety, "not the proposer's diagnosis procedure". After enough iterations, the traces shape the proposer more than the skill does. Still, "iterating on the skill text had a larger effect on search quality" than changing the number of iterations or the population size.
>
> **What it means:**
>
> Think of a manager and a skilled engineer. A good manager says what to deliver, what is off limits, and how success is measured. A bad manager also dictates how to debug. The skill should be the good manager: rules about outputs, not a checklist for thinking.
>
> The last sentence is a surprise worth keeping. The wording of one instruction file mattered more than running the search longer. The authors suggest a few short runs of 3 to 5 iterations just to fix the skill before the real run.

> [!PAPER] · Appendix D
> [![The tip Start with a baseline harness and a search set that is hard for it, with filtering for examples that the baseline gets wrong and roughly 50 full evaluations per run highlighted](/img/papers/meta-harness/p2-tip-searchset-1.png)](/img/papers/meta-harness/p2-tip-searchset-1.png)
> [![Its end on the next page, with a fast, discriminative eval is more valuable than a large one highlighted](/img/papers/meta-harness/p2-tip-searchset-2.png)](/img/papers/meta-harness/p2-tip-searchset-2.png)
>
> **What it says:** write a baseline first, then build the search set by "filtering for examples that the baseline gets wrong" or by picking hard, varied examples. Keep it small enough for "roughly 50 full evaluations per run": 50 to 100 examples for classification, 88 problems for math. "A fast, discriminative eval is more valuable than a large one."
>
> **What it means:**
>
> If the baseline already gets 95% of the search set right, every new harness scores between 95% and 100%. The differences are lost in noise, and the search has nothing to learn from. A search set full of hard cases makes good and bad ideas look different. That is what "discriminative" means here.
>
> Size is a trade. A larger set gives a more exact score, but each evaluation costs more, and the loop needs about 50 of them. Our run took this advice: its search set is half zero-shot misses. The price is a search score that is not a fair estimate of accuracy on new reviews. That is one more reason to keep a separate test set.

> [!PAPER] · Appendix D
> [![The tips Log everything in a format that is easy to navigate and Make logs queryable through a small CLI, with machine-readable formats such as JSON and lists the Pareto frontier highlighted](/img/papers/meta-harness/p2-tip-logging.png)](/img/papers/meta-harness/p2-tip-logging.png)
>
> **What it says:** write code, scores and traces in "machine-readable formats such as JSON", in a clear folder tree with steady file names, so that regex search works well. A small command-line tool that "lists the Pareto frontier", shows the top harnesses and diffs two runs helps the proposer save tokens.
>
> **What it means:**
>
> The proposer is a reader, and the folder is its book. A well-organized book is faster to read. If every folder has the same four files with the same names, one `grep` over `*/scores.json` finds every score. If a trace is one JSON object per line, one `grep` for `"pred": null` finds every unclear answer, as our run did.
>
> The small command-line tool is a shortcut for questions the agent asks again and again. Without it, the agent spends tokens to work out the frontier by hand each time. With it, one command gives the answer.

> [!DEFINITION] JSON
> A plain-text format for structured data, such as `{"accuracy": 0.75, "n": 24}`. Programs and language models can both read it reliably.

> [!PAPER] · Appendix D
> [![The tips Lightweight validation before expensive benchmarks and Automate evaluation outside the proposer, with imports the module, instantiates the class, and calls both methods, catch most malformed or nonfunctional candidates in seconds, and Automate evaluation outside the proposer highlighted](/img/papers/meta-harness/p2-tip-validation.png)](/img/papers/meta-harness/p2-tip-validation.png)
>
> **What it says:** write a small test that "imports the module, instantiates the class, and calls both methods" on a few examples. Every proposed harness must pass it first; it can "catch most malformed or nonfunctional candidates in seconds". And "Automate evaluation outside the proposer": a separate program scores candidates and writes the results.
>
> **What it means:**
>
> This is line 11 of Algorithm 1 in practice. A full evaluation can take many minutes. A broken file should fail in a second, not after it has used that budget. Our `validate` function is a smaller version of this, and in our run it caught the renamed entry point without any call to the model.
>
> The second tip keeps the roles clean. The proposer writes harnesses; a fixed program runs them. If the proposer ran its own evaluations, it could make mistakes in them, or change how they work. Keeping evaluation outside the proposer also makes every score in the folder come from the same code.

## What a small local run cannot show

Our loop runs, but at a toy scale, and it is fair to say what that hides. Our task model has 0.5 billion parameters; the paper's text-classification model is GPT-OSS-120B. Our search set has 24 reviews, so one review moves the score by 1/24.

Above all, our proposer is a script. It reads the folder and writes a diagnosis, but it does not reason over the traces, and its edits come from a list we wrote. The paper's main claim is that a strong coding agent can do that reasoning. A stub cannot test that claim; it can only show the machinery around it. [Part 6](part-6-build-it-from-scratch.md) tries a local language model as the proposer and reports what happens.

> [!TAKEAWAYS] Key takeaways
> - **The loop is short.** Evaluate the seeds, then repeat: read the folder, write harnesses, validate, evaluate, store.
> - **The score said that few-shot was bad; the trace said why.** In 12 of 24 cases the model started an analysis and was cut off before a clear label. Another 8 answers were clear but wrong.
> - **The paper's proposer reads widely:** a median of 82 files per iteration, 41% code and 40% traces (Table 8).
> - **Tips from Appendix D:** work on the skill text, and make the search set small and hard. Log in JSON, validate cheaply, and keep the evaluation outside the proposer.
> - **Our proposer is a script.** It shows the machinery, not the reasoning of a strong agent.

## Check yourself

<details><summary>Both frontier harnesses score above 0.9 on the test set and near 0.5 on the search set. Did they get better?</summary>

No. The two sets differ. Half of the search set is reviews that zero-shot got wrong, so it is much harder than a random sample.

</details>

<details><summary>Why did both retrieval harnesses fail in our run?</summary>

They used the prompt format of the few-shot harness. With several reviews in one message, the small model often started an analysis, and the 20-token limit cut it off. Each gave 8 unclear answers out of 24, and of the 16 clear ones only 8 and 7 were right.

</details>

**Try it yourself.** Write the instruction line that you would add to the few-shot harness so that the model gives one word. Which file in the folder told you that you need it?

Next: [why search over code at all](harness-why-search-in-code.md), and what earlier methods could not see.

