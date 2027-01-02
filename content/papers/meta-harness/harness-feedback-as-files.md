---
title: "Why the Optimizer Needs the Whole Record"
description: "Earlier optimizers see a score or a summary. We measure how much that hides in our own run, and read the paper's answer: a coding agent that searches a folder with every trace."
part: 1.3
covers: "§1 (feedback, horizons, filesystem), footnote 1"
date: 2026-10-18
tags: [harness-engineering, agents, llm, optimization, coding-agents]
---

At case 80, a harness gives a wrong answer. The cause is at case 12, where it stored a wrong label. The final score tells you that something is worse. It does not tell you to look at case 12.

An optimizer that should improve a **harness**, the code around a language model, has the same problem. This page asks what it must see to find the cause, and how it can see that much.

## Why earlier optimizers are a poor fit {§1}

> [!PAPER] · §1
> [![The second paragraph of the introduction, with condition only on the current candidate, rely primarily on scalar scores, short templates or LLM-generated summaries, and pragmatic scalability choice highlighted](/img/papers/meta-harness/p1-intro-textopt.png)](/img/papers/meta-harness/p1-intro-textopt.png)
>
> **What it says:** text optimizers are a natural start, but they use "short-horizon or heavily compressed feedback": some "condition only on the current candidate", others "rely primarily on scalar scores", and others restrict feedback to "short templates or LLM-generated summaries". The paper calls this "a pragmatic scalability choice, not evidence that longer-range dependencies are uninformative".
>
> **What it means:**
>
> These are three ways to lose information. The references show which methods the authors mean. Self-Refine and TextGrad mostly look at the current attempt. The sentence puts OPRO there too, but OPRO shows earlier prompts with their scores, as Table 1 of the paper says.
>
> AlphaEvolve and AdaEvolve mostly use scores. GEPA and Feedback Descent use templates or summaries. [Optimizers Before Meta-Harness](harness-optimizers-before.md) explains the main ones.
>
> The last sentence is fair to these methods. They compress the feedback because a model can read only so much text at once, not because the full record is useless. The designers had a good reason. The paper's claim is that this reason no longer holds when the proposer is an agent that reads files one at a time.

> [!DEFINITION] Context window
> The largest amount of text that a model can read in one call, counted in tokens. Text beyond it does not fit. A feedback record larger than the context window cannot go into one prompt, so older methods had to shorten it.

> [!PAPER] · §1
> [![The third paragraph of the introduction, with affect behavior many reasoning steps later, trace downstream failures to earlier harness decisions, ranges from only 100 to 30,000 tokens, and accessed adaptively highlighted](/img/papers/meta-harness/p1-intro-horizon.png)](/img/papers/meta-harness/p1-intro-horizon.png)
>
> **What it says:** "Harnesses act over long horizons": one choice about what to store or retrieve "can affect behavior many reasoning steps later". Compressed feedback removes the information needed to "trace downstream failures to earlier harness decisions". The context per optimization step of earlier optimizers "ranges from only 100 to 30,000 tokens". Useful context should often be "accessed adaptively" instead of packed into one prompt.
>
> **What it means:**
>
> A harness failure often shows up far from its cause. Suppose that a harness stores a wrong label for case 12. Nothing goes wrong at case 12. At case 80, the harness retrieves that stored case as an example, and the model copies the wrong label. The score drops at case 80, but the cause is the storage rule that ran at case 12. 
>
> A trace that holds both moments lets you connect them. Open case 80 and see that it used case 12. Then open case 12 and compare the stored label with the true one.
>
> The numbers show the size of the problem. The paper gives earlier optimizers 100 to 30,000 tokens per step. Its Table 1 estimates how much one evaluation writes in the earlier papers: 2,000 to 26,000 tokens. A harness run on many tasks can write far more than that. So the old methods must throw most of the record away. The link from case 80 back to case 12 is one of the things that gets lost.
>
> The last sentence names the way out. Do not pack everything into one prompt. Leave the record outside and let the reader fetch the parts it needs, as a search engine or a database does. "Adaptively" means that the next thing to read depends on what the reader found so far.

## Feedback three ways, in our run

Our own run can measure this compression. We had [four harnesses around one small model](harness-same-model-different-score.md), which name a disease for 60 patient messages. Harness B shows the list of diseases and accepts only an answer that is exactly one of them. It scored 26 of 60. Take B and write its feedback in three forms: a score, a short summary, and the full traces. Then count the tokens of each with the model's own tokenizer:

```text
== 4. Feedback about harness B, three ways
a score:               10 tokens  -> B_labels: accuracy 0.433
a short summary:       32 tokens
the full traces:    11729 tokens  (60 prompts, outputs and verdicts)
traces / score = 1173x
what only the traces show: 34 wrong answers, and 13 of them are outputs that match no label
  output 'gastroesophageal reflux disease (GERD)' gold 'gastroesophageal reflux disease'
  output 'gastroesophageal reflux disease (GERD)' gold 'gastroesophageal reflux disease'
  output 'Urinary tract infection (UTI)'    gold 'urinary tract infection'
5 of the 13 rejected outputs name the right disease inside a longer answer
```

The traces are 1,173 times longer than the score, for only 60 short cases. They also hold the one fact that tells you what to fix. Five answers were right but had an abbreviation in brackets, and the strict reader threw them away. The score cannot say this. Our summary, "The model often gives answers that do not match a label", comes close, but it does not say which answers or in what form.

The fix that the traces suggest is a more lenient reader, and that is exactly our harness C. It went from 26 to 31 right answers, a gain of 5. This is the paper's argument on a small scale: the diagnosis was in the raw record, and our short summary had dropped it. A better summary could have kept it. But the person who writes a summary must guess what will matter later.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_mh_trace"></div><figcaption>Eighty cases, one after the other. A score only says that the run got worse. The full traces let you walk back from the wrong answer at case 80 to its cause at case 12. Compare the two kinds of feedback.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 720 256" role="img" aria-label="Bars on a log scale. Our run: a score is 10 tokens, a summary 32 tokens, the full traces 11,729 tokens. The paper: earlier optimizers see at most about 30,000 tokens per step; one Meta-Harness evaluation can produce up to 10,000,000 tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">How much feedback the optimizer can read (tokens, log scale)</text><line class="axis" x1="290.0" y1="50" x2="290.0" y2="226"/><text class="t-tick" x="290.0" y="242.0" text-anchor="middle">10^0</text><line class="axis" x1="338.6" y1="50" x2="338.6" y2="226"/><text class="t-tick" x="338.6" y="242.0" text-anchor="middle">10^1</text><line class="axis" x1="387.1" y1="50" x2="387.1" y2="226"/><text class="t-tick" x="387.1" y="242.0" text-anchor="middle">10^2</text><line class="axis" x1="435.7" y1="50" x2="435.7" y2="226"/><text class="t-tick" x="435.7" y="242.0" text-anchor="middle">10^3</text><line class="axis" x1="484.3" y1="50" x2="484.3" y2="226"/><text class="t-tick" x="484.3" y="242.0" text-anchor="middle">10^4</text><line class="axis" x1="532.9" y1="50" x2="532.9" y2="226"/><text class="t-tick" x="532.9" y="242.0" text-anchor="middle">10^5</text><line class="axis" x1="581.4" y1="50" x2="581.4" y2="226"/><text class="t-tick" x="581.4" y="242.0" text-anchor="middle">10^6</text><line class="axis" x1="630.0" y1="50" x2="630.0" y2="226"/><text class="t-tick" x="630.0" y="242.0" text-anchor="middle">10^7</text><text class="t-tick" x="282.0" y="77.0" text-anchor="end">our run: a score</text><rect class="s2" x="290.0" y="61.0" width="48.6" height="22.0" rx="3"/><text class="t-val" x="344.6" y="77.0" text-anchor="start">10</text><text class="t-tick" x="282.0" y="111.0" text-anchor="end">our run: a summary</text><rect class="s2" x="290.0" y="95.0" width="73.1" height="22.0" rx="3"/><text class="t-val" x="369.1" y="111.0" text-anchor="start">32</text><text class="t-tick" x="282.0" y="145.0" text-anchor="end">our run: full traces</text><rect class="s2" x="290.0" y="129.0" width="197.6" height="22.0" rx="3"/><text class="t-val" x="493.6" y="145.0" text-anchor="start">11,729</text><text class="t-tick" x="282.0" y="179.0" text-anchor="end">paper: prior optimizers, top of range</text><rect class="s3" x="290.0" y="163.0" width="217.5" height="22.0" rx="3"/><text class="t-val" x="513.5" y="179.0" text-anchor="start">30,000</text><text class="t-tick" x="282.0" y="213.0" text-anchor="end">paper: one evaluation, up to</text><rect class="s1" x="290.0" y="197.0" width="340.0" height="22.0" rx="3"/><text class="t-val" x="636.0" y="213.0" text-anchor="start">10,000,000</text></svg><figcaption>Feedback sizes on a log scale. Our three forms of feedback for one harness, and the two sizes that §1 of the paper gives: at most about 30,000 tokens per step for earlier optimizers, and up to 10,000,000 tokens for one Meta-Harness evaluation.</figcaption></figure>

## The answer: a coding agent and a filesystem {§1}

> [!PAPER] · §1
> [![The fourth paragraph of the introduction, with coding agent, the amount of experience quickly exceeds context limits, expose full history through a filesystem, and grep and cat highlighted](/img/papers/meta-harness/p1-intro-agent.png)](/img/papers/meta-harness/p1-intro-agent.png)
>
> **What it says:** the proposer of Meta-Harness is a "coding agent", a system built on a language model "that can invoke developer tools and modify code". This matters because "the amount of experience quickly exceeds context limits". The key design choice is to "expose full history through a filesystem", which the proposer reads with "grep and cat".
>
> **What it means:**
>
> A plain language model gets one prompt and writes one answer. If the history does not fit in the prompt, the model never sees it. A coding agent works in steps. It can list a folder, search the files for a word, open one file, and then decide what to open next. A person who debugs a large codebase works the same way: nobody reads all of it, but anyone can find the right part.
>
> The filesystem is the store of experience. Each earlier harness has a folder with its code, its scores and its traces. The proposer uses ordinary tools on it. `grep` finds lines that contain a pattern, in many files at once. `cat` prints one file. With these two tools, a history of millions of tokens is no problem, because the agent reads only the parts it chooses.
>
> The method needs an agent that is good at exactly this: searching a codebase, forming a theory, and editing code. In a footnote of §3, the authors say they think this workflow became practical only recently, after coding agents improved.

> [!DEFINITION] Coding agent
> A system built on a language model that can run developer tools in a loop. It can list, read and search files, run programs and edit code. After each tool call it sees the result and decides the next step.

> [!DEFINITION] Filesystem
> The folders and files on a computer's disk. Here it is the store of experience: one folder per harness, with its code, scores and traces as ordinary files.

> [!PAPER] · §1
> [![An excerpt of the introduction, with median of 82 files per iteration and over 20 prior candidates per step highlighted](/img/papers/meta-harness/p1-intro-82.png)](/img/papers/meta-harness/p1-intro-82.png)
> [![The next lines of the introduction, with up to 10,000,000 tokens of diagnostic information and roughly three orders of magnitude highlighted](/img/papers/meta-harness/p1-intro-10m.png)](/img/papers/meta-harness/p1-intro-10m.png)
>
> **What it says:** the proposer reads "a median of 82 files per iteration" in the most demanding setting, "referencing over 20 prior candidates per step". One evaluation can produce "up to 10,000,000 tokens of diagnostic information", "roughly three orders of magnitude" beyond the largest feedback budgets of earlier text optimizers.
>
> **What it means:**
>
> These numbers show that the proposer really uses the history. It does not read only the last harness and tweak it. In each round it opens about 82 files and looks at more than 20 earlier harnesses. Appendix A gives the split: about as many files of harness code as files of traces.
>
> "Three orders of magnitude" means a factor of about 1,000. Ten million tokens against at most 30,000 tokens is a factor of about 330, and against the typical budgets the gap is larger. Ten million tokens are far more than Opus 4.6, the model of the paper's agent, can read in one prompt. So the agent searches the record and reads parts. [Inside a Search Run](harness-inside-a-search-run.md) shows the proposer's own notes from such a search.

## grep, two ways

Our run wrote its own small filesystem: one folder per harness, with `scores.json` and `traces.jsonl`. A proposer would search it. Here we count the wrong answers in each folder in two ways. Method 1 is our own Python. Method 2 is the real `grep` program that a coding agent would run:

```python
def grep_count(root, pattern):
    """Count matching lines in every traces.jsonl under root, like grep -rc."""
    counts = {}
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn == 'traces.jsonl':
                p = os.path.join(dirpath, fn)
                counts[os.path.relpath(p, root)] = sum(pattern in line for line in open(p))
    return dict(sorted(counts.items()))


ours = grep_count(FS, PATTERN)
out = subprocess.run(['grep', '-rc', '--include=traces.jsonl', PATTERN, '.'], cwd=FS, capture_output=True, text=True).stdout
```

```text
== 5. Search the trace files: our Python (Method 1) and grep (Method 2)
A_bare/traces.jsonl              Method 1  60   grep  60
B_labels/traces.jsonl            Method 1  34   grep  34
C_labels_lenient/traces.jsonl    Method 1  29   grep  29
D_labels_retrieval/traces.jsonl  Method 1  14   grep  14
Method 1 and grep agree: True
```

The pattern is `"correct": false`, so each count is the number of wrong answers of one harness. They match the accuracies: 60 minus 26 right is 34 wrong for B. One command answers a question about every harness at once, and its output is a few lines, not 11,729 tokens. That is why an agent with `grep` can work with a history far larger than its context window.

> [!TAKEAWAYS] Key takeaways
> - **Harness failures travel.** A bad storage rule at case 12 can show up at case 80. Only a trace that holds both moments links them.
> - **Earlier optimizers compress feedback** to 100 to 30,000 tokens per step, because a model can read only so much at once.
> - **In our run,** the full traces were 1,173 times longer than the score. They showed 5 right answers that a strict reader rejected.
> - **Meta-Harness** leaves the record in a filesystem. A coding agent opens what it needs with tools like `grep` and `cat`: a median of 82 files per round.

## Check yourself

<details><summary>Why not simply paste all traces into one big prompt?</summary>

One evaluation can write up to 10,000,000 tokens, more than a context window holds. So the agent searches the record and reads only parts.

</details>

<details><summary>Our summary said that the model "often gives answers that do not match a label". What was missing in it?</summary>

Which answers, and in what form. The traces show "Urinary tract infection (UTI)": a right answer with an abbreviation in brackets. That detail is the fix.

</details>

**Try it yourself.** In our traces, 13 of B's outputs match no label, and 5 of those name the right disease. What should you look at next: the other 8 of these outputs, or the $$34 - 13 = 21$$ answers that are a valid but wrong label? Each group needs another kind of fix.

Next: [The Goal as One Formula](part-2-the-method.md) says exactly what the search looks for. Then [a running loop in Python](harness-algorithm-1-in-python.md) shows it at work.

<details>
<summary>Run it yourself</summary>

The script behind the three pages of Part 1 is [`code/papers/meta-harness/mh_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/meta-harness/mh_part1.py). It loads Qwen2.5-1.5B-Instruct and Symptom2Disease, runs the four harnesses on 60 test cases, and writes one folder per harness to `results/part1_fs/`. It then checks the prompt and the accuracy two ways, counts the feedback tokens, and runs `grep` on the folders. The main numbers are in `results/part1.json`, and the full output is in `results/part1_stdout.txt`. A new run replaces these files. On an Apple M-series laptop it takes a few minutes.

```bash
pip install torch transformers datasets scikit-learn
python mh_part1.py   # downloads Qwen/Qwen2.5-1.5B-Instruct (about 3 GB) and gretelai/symptom_to_diagnosis
```

<figure><img src="/img/papers/meta-harness/part1-run.png" alt="Terminal output of mh_part1.py: the accuracy table of the four harnesses, the prompt check, the accuracy check, the feedback sizes, the grep check and the paper's numbers" loading="lazy" /><figcaption>The full output of mh_part1.py, as it ran for this article.</figcaption></figure>

</details>

> [!TIP] Try it
> Open a real harness search in your browser, with every candidate's code, scores and traces: [the interactive demo](/papers/meta-harness/demo).

## The paper and the code

[Meta-Harness on arXiv](https://arxiv.org/abs/2603.28052) · [project page](https://yoonholee.com/meta-harness/) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness)
