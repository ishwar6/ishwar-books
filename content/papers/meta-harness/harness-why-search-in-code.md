---
title: "Why Search in Code, With the Whole History"
description: "A prompt is one text, a harness is a program with a memory. Section 2 and Table 1 place Meta-Harness among earlier methods, and §3 says why code is a good place to search."
part: 2.3
covers: "§2, Table 1, §3 (code-space search, practical implementation), Appendix E"
date: 2026-10-18
tags: [meta-harness, harness-engineering, agents, optimization, llm]
---

A search tries a new version of a program. It fixes a bug and changes the prompt, both at once, and the score falls. Which of the two changes did the harm? One number cannot tell you. The record of the runs often can.

Meta-Harness searches over the code around a language model, the **harness**, and its proposer may read the whole record. This page asks two questions. Where does this idea come from? And why should code be a better place to search than a prompt?

## Where Meta-Harness sits {§2}

> [!PAPER] · §2
> [![The first paragraph of Section 2, with credit assignment, assigns credit at the harness level, and rewrites the external code that governs future behavior highlighted](/img/papers/meta-harness/p2-related-intro.png)](/img/papers/meta-harness/p2-related-intro.png)
>
> **What it says:** Meta-Harness takes ideas from "credit assignment" and meta-learning. Rather than updating model weights, it "assigns credit at the harness level". It reads past rollouts, finds the steps that caused failures, and then "rewrites the external code that governs future behavior".
>
> **What it means:**
>
> Think of a football team that loses a match. Credit assignment is the question "which player, at which moment, caused the goal against us?". A coach who only sees the final score cannot answer it. A coach who watches the full video can.
>
> Machine learning usually answers this question with gradients, and then changes the weights of the model. Meta-Harness leaves the weights alone. It answers the question by reading records of past runs, and then it changes the code around the model. The "player" that gets the blame is a line of harness code: a retrieval rule, a prompt, a memory update.
>
> The paper names three older lines of work that it builds on. The next three boxes take them one by one.

> [!DEFINITION] Credit assignment
> Finding which earlier choice caused a later result. In a long task, a choice at step 2 can cause a failure at step 40. The hard part is to connect the two.

> [!DEFINITION] Meta-learning
> Learning how to learn. A meta-learning system does not solve one task. It improves the procedure that solves many tasks. Here, the procedure is the harness, and the system that improves it is Meta-Harness.

> [!PAPER] · §2
> [![The paragraph External memory and adaptive access, with adaptive access to external context and selectively inspects a large external history of code, scores, and execution traces highlighted](/img/papers/meta-harness/p2-external-memory.png)](/img/papers/meta-harness/p2-external-memory.png)
>
> **What it says:** retrieval-augmented generation, interleaved retrieval and reasoning, memory-based agents and recursive language models are all "mechanisms for adaptive access to external context". Meta-Harness uses the same pattern: the proposer "selectively inspects a large external history of code, scores, and execution traces".
>
> **What it means:**
>
> A student in an open-book exam does not read the whole library before each question. They look up the one page they need. That is adaptive access. The books stay on the shelf until a question calls for them.
>
> Retrieval-augmented generation does this for facts: it fetches a few passages and puts them in the prompt. Meta-Harness does it for experience. Its "library" is the record of every earlier harness. The proposer opens only the files that look useful for the problem in front of it.

> [!DEFINITION] Retrieval-augmented generation (RAG)
> A harness that searches a collection of documents for text that matches the question, and puts the best matches into the prompt. The model then answers with that text in front of it.

> [!PAPER] · §2
> [![The paragraph Executable code search, with evolve designated functions within fixed program scaffolds, deliberately minimal, and unrestricted filesystem access to prior experience highlighted](/img/papers/meta-harness/p2-code-search.png)](/img/papers/meta-harness/p2-code-search.png)
>
> **What it says:** earlier methods search over code: some use large models as mutation operators in evolutionary search, some "evolve designated functions within fixed program scaffolds", some search over agent workflows or memory designs. The outer loop of Meta-Harness is "deliberately minimal". It gives the proposer "unrestricted filesystem access to prior experience".
>
> **What it means:**
>
> Evolutionary search is simple. Keep a population of programs, make small random changes, keep the ones that score best, repeat. Later methods let a language model make the changes. Some still fix the frame: a "scaffold" program with one marked function, and only that function may change. Others write whole agents or workflows.
>
> Meta-Harness removes the frame. There is no fixed scaffold, no rule for which parent to change, and no special memory. There is only a folder of everything that happened and an agent that may read any of it. The bet is that a capable agent makes better choices than a fixed search rule.

> [!DEFINITION] Evolutionary search
> A search method that keeps a population of candidate solutions. In each round it changes some of them (mutation), sometimes mixes two (crossover), scores the results, and keeps the best. AlphaEvolve and OpenEvolve do this with a language model that writes the changes.

> [!PAPER] · §2
> [![The paragraph Text optimization methods, with complete executable procedure, hard to summarize up front, and reason over failed examples and their execution traces highlighted](/img/papers/meta-harness/p2-text-opt.png)](/img/papers/meta-harness/p2-text-opt.png)
>
> **What it says:** ProTeGi, TextGrad, OPRO, GEPA, AlphaEvolve/OpenEvolve and Feedback Descent improve prompts and other text with feedback from earlier attempts. They fit harness engineering less well. There, the target is a "complete executable procedure", and the useful feedback is spread over code, scores and traces "in a way that is hard to summarize up front".
>
> **What it means:**
>
> A prompt optimizer changes one piece of text, runs it, and reads a score or a short critique. That works when one prompt gives one answer. A harness is a whole program. It may call the model many times, store things, and fetch things. A bad choice at the start can show up as a wrong answer much later.
>
> To find such a cause, you need the details: which examples failed, what the prompt looked like at that moment, what the model said. A summary written before anyone knows the bug must guess which details matter, and it often guesses wrong. Meta-Harness keeps all the details and lets the proposer look for the cause itself.

> [!DEFINITION] Execution trace
> The full record of one run of a harness: every prompt it built, every model answer, every tool call and every change to its memory. In our code, a trace is one line of JSON per task.

## Table 1: how much each optimizer sees {§Table 1}

> [!PAPER] · Table 1
> [![Table 1 of the paper. Six methods with their history type, log content and MTok per iteration: OPRO 0.002, TextGrad 0.015, AlphaEvolve 0.022, GEPA 0.008, Feedback Descent 0.012, TTT-Discover 0.026. Meta-Harness has Full history, all logs and scores, 10.0](/img/papers/meta-harness/p2-table1.png)](/img/papers/meta-harness/p2-table1.png)
>
> **What it says:** for each method, the table gives what history the optimizer keeps (Window, Last, Summary or Full), what the log holds, and "MTok/iter", the authors' estimate of the context made by one evaluation. Meta-Harness has "all logs and scores", about 10.0 million tokens, which is "orders-of-magnitude more context per artifact evaluation".
>
> **What it means:**
>
> Read the "History" column first. **Last** means the optimizer sees only the current attempt. **Window** means it sees a few recent attempts. **Summary** means it sees a short text that someone, often another model, wrote about the attempts. **Full** means it can see every attempt in full.
>
> Then read the last column. The earlier methods get between 2,000 and 26,000 tokens per step. Meta-Harness gets up to 10 million. That is far more than any model can read at once. This is why [the method](part-2-the-method.md#the-search-loop) needs a folder, and an agent that searches it.
>
> The numbers are the authors' own estimates for the largest setting in each paper. They show the scale of the gap, not an exact measurement.

> [!DEFINITION] Token and MTok
> A **token** is the unit of text a language model reads: a word or a part of a word. "MTok" means a million tokens. A page of English text is roughly 500 to 700 tokens.

<figure class="fig"><svg viewBox="0 0 720 334" role="img" aria-label="Horizontal bars on a log scale. Six earlier optimizers get between 2,000 and 26,000 tokens of context per evaluation. Meta-Harness gets up to 10,000,000, about 385 times the largest of them."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Context the proposer can get from one evaluation (Table 1, log scale)</text><line class="grid" x1="150.0" y1="44" x2="150.0" y2="288"/><text class="t-tick" x="150.0" y="306.0" text-anchor="middle">1,000</text><line class="grid" x1="265.0" y1="44" x2="265.0" y2="288"/><text class="t-tick" x="265.0" y="306.0" text-anchor="middle">10,000</text><line class="grid" x1="380.0" y1="44" x2="380.0" y2="288"/><text class="t-tick" x="380.0" y="306.0" text-anchor="middle">100,000</text><line class="grid" x1="495.0" y1="44" x2="495.0" y2="288"/><text class="t-tick" x="495.0" y="306.0" text-anchor="middle">1,000,000</text><line class="grid" x1="610.0" y1="44" x2="610.0" y2="288"/><text class="t-tick" x="610.0" y="306.0" text-anchor="middle">10,000,000</text><text class="t-tick" x="140.0" y="71.0" text-anchor="end">OPRO</text><g class="mark"><title>OPRO: 0.002 MTok = 2,000 tokens</title><rect class="s1" x="150" y="56" width="34.6" height="22" rx="3"/></g><text class="t-val" x="192.6" y="71.0" text-anchor="start">2,000</text><text class="t-tick" x="140.0" y="105.0" text-anchor="end">GEPA</text><g class="mark"><title>GEPA: 0.008 MTok = 8,000 tokens</title><rect class="s1" x="150" y="90" width="103.9" height="22" rx="3"/></g><text class="t-val" x="261.9" y="105.0" text-anchor="start">8,000</text><text class="t-tick" x="140.0" y="139.0" text-anchor="end">Feedback Descent</text><g class="mark"><title>Feedback Descent: 0.012 MTok = 12,000 tokens</title><rect class="s1" x="150" y="124" width="124.1" height="22" rx="3"/></g><text class="t-val" x="282.1" y="139.0" text-anchor="start">12,000</text><text class="t-tick" x="140.0" y="173.0" text-anchor="end">TextGrad</text><g class="mark"><title>TextGrad: 0.015 MTok = 15,000 tokens</title><rect class="s1" x="150" y="158" width="135.3" height="22" rx="3"/></g><text class="t-val" x="293.3" y="173.0" text-anchor="start">15,000</text><text class="t-tick" x="140.0" y="207.0" text-anchor="end">AlphaEvolve</text><g class="mark"><title>AlphaEvolve: 0.022 MTok = 22,000 tokens</title><rect class="s1" x="150" y="192" width="154.4" height="22" rx="3"/></g><text class="t-val" x="312.4" y="207.0" text-anchor="start">22,000</text><text class="t-tick" x="140.0" y="241.0" text-anchor="end">TTT-Discover</text><g class="mark"><title>TTT-Discover: 0.026 MTok = 26,000 tokens</title><rect class="s1" x="150" y="226" width="162.7" height="22" rx="3"/></g><text class="t-val" x="320.7" y="241.0" text-anchor="start">26,000</text><text class="t-tick t-strong" x="140.0" y="275.0" text-anchor="end">Meta-Harness</text><g class="mark"><title>Meta-Harness: 10.0 MTok = 10,000,000 tokens</title><rect class="s2" x="150" y="260" width="460.0" height="22" rx="3"/></g><text class="t-val" x="618.0" y="275.0" text-anchor="start">10,000,000</text><text class="t-tick" x="380.0" y="324.0" text-anchor="middle">tokens per evaluation (each grid line is 10 times the one before)</text></svg><figcaption>Table 1 drawn on a log scale, where each grid line is ten times the one before. The six earlier methods sit between 2,000 and 26,000 tokens. Meta-Harness sits at 10,000,000.</figcaption></figure>

A few lines of Python turn the table into ratios:

```python
TABLE1 = {'OPRO': 0.002, 'TextGrad': 0.015, 'AlphaEvolve': 0.022, 'GEPA': 0.008,
          'Feedback Descent': 0.012, 'TTT-Discover': 0.026, 'Meta-Harness': 10.0}
largest_prior = max(v for k, v in TABLE1.items() if k != 'Meta-Harness')
```

```text
== 1. Table 1: context per evaluation (MTok/iter, the paper's estimates)
  OPRO                0.002 MTok =        2,000 tokens   x     0.1 of the largest prior
  TextGrad            0.015 MTok =       15,000 tokens   x     0.6 of the largest prior
  AlphaEvolve         0.022 MTok =       22,000 tokens   x     0.8 of the largest prior
  GEPA                0.008 MTok =        8,000 tokens   x     0.3 of the largest prior
  Feedback Descent    0.012 MTok =       12,000 tokens   x     0.5 of the largest prior
  TTT-Discover        0.026 MTok =       26,000 tokens   x     1.0 of the largest prior
  Meta-Harness       10.000 MTok =   10,000,000 tokens   x   384.6 of the largest prior
  Meta-Harness / largest prior (TTT-Discover): 385x
  log10 of that ratio: 2.59 orders of magnitude
```

The largest earlier budget is TTT-Discover's 26,000 tokens. Meta-Harness has about 385 times that. On a log scale, 385 is 2.59 steps of ten, because $$10^{2.585} \approx 385$$. The paper rounds this to "three orders of magnitude" in §1.

> [!PAPER] · Appendix E
> [![Two paragraphs of Appendix E. AlphaEvolve / OpenEvolve, with program database with scalar scores and single stateless function with a clean scalar objective highlighted. GEPA, with operates on one candidate at a time and access to all prior candidates simultaneously highlighted](/img/papers/meta-harness/p2-appE.png)](/img/papers/meta-harness/p2-appE.png)
>
> **What it says:** AlphaEvolve and OpenEvolve give the proposer a "program database with scalar scores" (4K to 22K tokens per step). They suit problems where the target is a "single stateless function with a clean scalar objective". GEPA reads rollout traces, but it "operates on one candidate at a time" (2K to 8K tokens per step). Meta-Harness gives "access to all prior candidates simultaneously".
>
> **What it means:**
>
> This appendix explains the rows of Table 1 that are closest to Meta-Harness. AlphaEvolve is very good at problems like "find a faster sorting function". There, the function has no memory, and one number says how good it is. A small change gives a small, local effect.
>
> A harness is different: it is "stateful". It keeps a memory across many examples, so one choice about what to store can change every later answer. GEPA comes closer, because it reads traces. But it reads the traces of one candidate at a time. To see why a retrieval rule helps on one kind of problem and hurts on another, you must compare traces across many candidates. That is what the full folder allows.

> [!DEFINITION] Stateful program
> A program that remembers things between calls. A calculator is stateless: 2 + 2 always gives 4. A harness that stores every labelled example it has seen is stateful: its answer to the next question depends on what it stored before.

## Why search in code space {§3}

> [!PAPER] · §3
> [![The paragraph Advantages of code-space search on page 4, with small changes to retrieval, memory, or prompt-construction logic can affect behavior many steps later highlighted](/img/papers/meta-harness/p2-advantages-1.png)](/img/papers/meta-harness/p2-advantages-1.png)
> [![Its continuation on page 5, with infer why a harness failed, identify confounded edits, natural regularization bias, and coherent algorithms rather than brittle, hard-coded solutions highlighted](/img/papers/meta-harness/p2-advantages-2.png)](/img/papers/meta-harness/p2-advantages-2.png)
>
> **What it says:** in code space, "small changes to retrieval, memory, or prompt-construction logic can affect behavior many steps later", so local search rules fit badly. Traces let the proposer "infer why a harness failed" and "identify confounded edits". Writing harnesses as programs gives a "natural regularization bias": coding models propose "coherent algorithms rather than brittle, hard-coded solutions".
>
> **What it means:**
>
> Two ideas sit in this paragraph.
>
> The first is about cause and effect. When a candidate changes two things and gets worse, a score alone cannot say which change hurt. That is a **confounded edit**. With the traces, the proposer can look at the failed examples and often infer which change caused them. Appendix A shows a real case: two candidates each changed a bug fix and a prompt together, and both got worse. The proposer concluded that the prompt was the cause.
>
> The second idea is about what kind of solution the search finds. A search could "win" on the search set with a rule like "if the review contains the word 'Seagal', answer negative". That is brittle: it fits a few examples and nothing else. A coding model, trained on real software, tends to write general code instead, such as "retrieve similar examples and show both labels". That habit pushes the search toward harnesses that also work on new data. The authors call it a regularization bias, and [Part 5](part-5-limits-and-what-came-after.md) checks how far it holds.

> [!DEFINITION] Confounded edit
> A change that alters two or more things at once. If the score moves, you cannot tell which part caused it. The fix is to test each part alone.

> [!DEFINITION] Regularization
> Anything that pushes a learner toward general solutions, so it does not just memorize its training examples. Here, the push comes from the habits of a model that writes code.

> [!PAPER] · §3
> [![The paragraph Practical implementation, with single-file Python program, minimal domain-specific skill, always frozen, and roughly 60 harnesses over 20 iterations highlighted](/img/papers/meta-harness/p2-practical.png)](/img/papers/meta-harness/p2-practical.png)
>
> **What it says:** each harness is a "single-file Python program" that changes prompting, retrieval, memory and orchestration. The proposer is Anthropic's coding agent with Opus 4.6, guided by a "minimal domain-specific skill" that says where to write harnesses, how to read old ones, and which files it may not change. The base model is "always frozen". A typical run evaluates "roughly 60 harnesses over 20 iterations".
>
> **What it means:**
>
> Three practical choices make the loop work. One file per harness keeps each candidate easy to read, diff and load. A **skill** is a short instruction document for the agent: the rules of the game, not a recipe for how to think. And the task model never changes, so any gain comes from the harness alone.
>
> The last number sets the scale. Sixty harnesses in 20 iterations is about three per iteration. Each harness needs a full evaluation on the search set, and evaluation is the expensive part. That is why the search set must be small, as the [tips of Appendix D](harness-algorithm-1-in-python.md#practical-tips-from-the-authors) say too.

> [!DEFINITION] Skill (for an agent)
> A short text file with instructions that an agent reads before it starts. It gives the agent its role, the folder layout and the commands it may run. It also says what the agent must not touch and what it must produce.

> [!TAKEAWAYS] Key takeaways
> - **Meta-Harness assigns credit to code.** It reads records of past runs, finds what caused failures, and rewrites the code. The weights never change.
> - **Table 1:** earlier optimizers see 2,000 to 26,000 tokens per step. Meta-Harness can see up to 10 million, about 385 times the largest earlier value.
> - **A harness is stateful.** One choice about what to store can change every later answer, so the cause and the failure can be far apart.
> - **Traces help to separate confounded edits,** where two things changed at once.
> - **Code pushes toward general rules.** The authors argue that coding models tend to write coherent algorithms, not a list of special cases.

## Check yourself

<details><summary>What is missing in "fixed program scaffolds", compared with Meta-Harness?</summary>

The freedom to change the whole program. A fixed scaffold allows changes in one marked function only. Meta-Harness may change storage, retrieval, prompt and control logic together.

</details>

<details><summary>GEPA reads traces too. What can it not do that the full folder allows?</summary>

It works on one candidate at a time. With the full folder, the proposer can compare the traces of many candidates side by side.

</details>

**Try it yourself.** A candidate changes the retrieval rule and the output format, and it loses 3 points. Name the two candidates you would test next to find the cause. (Answer: one with only the new retrieval rule, and one with only the new format.)

Next: [Part 3](part-3-text-classification.md) puts the method to work on three kinds of text.

## The paper and the code

[Paper (arXiv 2603.28052)](https://arxiv.org/abs/2603.28052) · [Project page](https://yoonholee.com/meta-harness/) · [Our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness)
