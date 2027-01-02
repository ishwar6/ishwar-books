---
title: "The Whole Paper on One Page: an Agent That Writes the Code Around a Model"
label: Summary
order: -1
description: "Meta-Harness in one sitting: what a harness is, how a coding agent searches for a better one, what the three tests show, and where the results are weak. With small examples and no knowledge needed."
covers: "The whole paper, §1 to §5 and the main appendices"
date: 2027-01-02
tags: [meta-harness, harness-engineering, agents, llm, optimization, summary]
---

You give the same question to the same language model twice. The first time it fails. The second time, a small program first looks up five similar solved cases and puts them in front of the question. Now it is right. The model did not change. The program around it did.

That program is called a **harness**. This page tells the story of a paper that lets an agent write it: "Meta-Harness: End-to-End Optimization of Model Harnesses" by Lee and others (2026).

## The paper in five points

1. The code around a language model, its harness, has a large effect on what the model can do.
2. People write this code by hand, and earlier automatic methods see too little of what went wrong.
3. Meta-Harness gives a coding agent a folder with the code, the scores and the full records of all earlier harnesses. A coding agent is a model that can read and write files.
4. The agent reads what it wants and writes a new harness; a fixed program tests it and adds the result to the folder.
5. The harnesses it found had the best average on text classification and on olympiad mathematics. On terminal tasks they came first with one model and second with another.

## The problem: the same model, very different scores

> [!DEFINITION] Language model, prompt and token
> A **language model** reads text and writes the next words. The text that it reads is the **prompt**. It is counted in **tokens**, short pieces of text that are often a word or a part of a word. The model knows only what it learned in training and what stands in the prompt.

A harness decides what goes into the prompt, what is kept for later, and how the answer is read. The paper defines it as "a stateful program that wraps a language model and determines what context the model sees at each step". **Stateful** means that it remembers things between calls.

How much can it change? We tried it with a small open model. It has 1.5 billion **parameters**, or weights: the numbers that a model learns in training. The model had to choose one of 22 diseases for each of 60 descriptions of symptoms.

| Our harness | Right answers of 60 | Accuracy |
|---|---|---|
| asks the bare question | 0 | 0% |
| also shows the list of diseases and asks for exactly one | 26 | 43.3% |
| also accepts a name inside a longer answer | 31 | 51.7% |
| also shows 5 similar solved cases | 46 | 76.7% |

The 0% has a simple reason. This harness accepts only the exact name of a disease, and the model answered in free text. The model was frozen in all four: its weights never changed. (One of the 60 cases had an exact copy among the solved cases; without it the last row is 45 of 59. [How we measured this](harness-same-model-different-score.md).)

The paper opens with a similar case from another study. One model solved 12% of 50 tasks inside one coding agent and 2% inside another. That is a factor of six, but it is also only 6 tasks against 1.

{{FIG:p1_harness|A harness as five steps. Four of them are code that you can change. Only step 4 is the model, and the paper keeps it frozen.}}

So good harnesses are worth a lot. But finding one is slow work. A person reads failures, guesses the cause, changes the code and runs it again. Can a machine do that?

## Idea 1: write the goal as one average

**The problem.** A harness can be lucky on one task. We need one number that says which harness is better.

**The idea.** Run each harness on many tasks and take the average reward. The paper writes it like this:

$$
H^{*} = \arg\max_{H} \; \mathbb{E}_{x \sim \mathcal{X},\; \tau \sim p_M(H, x)} \; r(\tau, x)
$$

Read it from the right.

- $$r(\tau, x)$$ is the **reward**: for example 1 for a right answer and 0 for a wrong one.
- $$\tau$$ is everything that happened in one run, and $$x$$ is the task.
- $$\mathcal{X}$$ is the collection of tasks. $$p_M(H, x)$$ stands for all runs that the model $$M$$ can produce inside $$H$$, because it may answer differently each time.
- $$\mathbb{E}$$ means the average over tasks and over runs. The sign $$\sim$$ means "drawn from".
- $$\arg\max_H$$ means "the harness $$H$$ with the largest average". That best harness is $$H^{*}$$.
- The model $$M$$ is not under the $$\arg\max$$, because it may not change.

**A tiny example.** Two kinds of task come equally often. Harness A is right in 90% and 50% of them: $$0.5 \times 0.9 + 0.5 \times 0.5 = 0.70$$. Harness B is right in 70% and 80%: $$0.5 \times 0.7 + 0.5 \times 0.8 = 0.75$$. B wins, although A is the star on the first kind.

**What it changes.** The search has a clear target, and the model stays out of it.

Often there are two goals, such as a high accuracy and a short prompt. A harness goes out if another one is at least as good on both goals and better on one. So 33% with 3,000 tokens loses to 35% with 2,000. What is left is called the **Pareto frontier**. More is in [The Goal as One Formula](part-2-the-method.md).

## Idea 2: keep the full record, not a grade

**The problem.** Earlier optimizers also let a language model improve a prompt or a program. But they often show it very little: one score, the last try, or a short summary. The paper says that they "compress feedback too aggressively".

Why is that bad for a harness? Suppose that a harness stores a wrong label at case 12. Nothing happens. At case 80 it looks that case up, shows it to the model, and the answer is wrong. The score falls, but it cannot say why. Only the full record links case 80 to case 12.

> [!DEFINITION] Execution trace
> The full record of one run: every prompt, every answer, every tool call and every change of the memory.

**The idea.** Keep everything. Each harness that was tried gets a folder with its code, its scores and its traces.

**How much is that?** One test of a harness can write up to 10,000,000 tokens. The largest earlier method in the paper's Table 1 writes about 26,000. The ratio is

$$
\frac{10{,}000{,}000}{26{,}000} \approx 385
$$

In our own small run, the traces of one harness were 1,173 times longer than its score. They also held the repair: 5 answers were right, but the code rejected them because of a short form in brackets.

**What it changes.** The cause of a failure can be found, because nothing was thrown away. But ten million tokens are far more than the agent of the paper can read in one prompt. That leads to the next idea. ([Why the Optimizer Needs the Whole Record](harness-feedback-as-files.md))

## Idea 3: let an agent search the folder

**The problem.** The record is far larger than what a model can read at once.

**The idea.** Do not paste it into a prompt. Give the job to a **coding agent**: a language model in a loop that can list files, search them, read them and write code. The paper calls it the **proposer**. It uses ordinary tools such as `grep`, which finds lines with a pattern, and `cat`, which prints a file.

The loop around it, Algorithm 1 in the paper, is short:

1. Test a few known harnesses and store them.
2. The proposer reads what it wants in the folder.
3. It writes new harnesses, each one a Python file.
4. A quick check throws out files that do not run.
5. The others are tested on the **search set**, the tasks that guide the search.
6. Code, scores and traces go into a new folder. Go back to step 2, until the planned number of rounds is over.
7. Return the best harnesses. If there are separate test tasks, score them there, once.

{{FIG:rks_system|The whole system. The proposer reads the folder and writes a harness. The harness wraps the frozen model and is tested on the search tasks. Everything goes back into the folder. In the text and math experiments, the test tasks stay outside until the end.}}

The loop itself makes no clever choice. It has no rule for which harness to change next. In the terminal experiment, the agent read a median of 82 files in each round: 41% code and 40% traces. A typical search tests about 60 harnesses in 20 rounds.

**What it changes.** The agent can compare many old tries, form a theory and test it. In one search, two tries both got worse: 58.9% and 57.8%, against a start of 64.4%. Each had changed the code, and both had the same new prompt. The agent suspected the prompt and tested two of the repairs without it. The score was almost back, at 63.3%.

More is in [the running loop in Python](harness-algorithm-1-in-python.md) and in [the log of that search](harness-inside-a-search-run.md).

## Idea 4: search in code, not only in words

**The problem.** A prompt can ask the model to think again. But it cannot open a store of old cases and search it a second time, with the first guess in hand. That needs code.

**The idea.** Let the agent change the whole program: what to store, what to look up, how often to call the model. Three harnesses that the search found show what this gives.

**Draft Verification** sorts texts into classes. It looks up 5 similar solved cases and asks for a first guess. Then it searches again: 5 cases that have the guessed label and 5 close cases that have another one. The model may keep or change its guess. The second search depends on the first answer, so this is a new program, not a new prompt.

It had the shortest prompts of the eight best trade-offs, with 40.1%. That is slightly below ACE, a strong hand-made harness, at 40.9%.

**Label-Primed Query** was the most accurate one, with 48.6%. It makes one long call. The model sees all labels, one close example for each label, and pairs of similar texts with different labels.

**The math retriever** looks up solved problems before the model tries a new one. A few keywords send each problem to one of four recipes: combinatorics, geometry, number theory or the rest. All recipes use **BM25**, a formula that scores a text by the words it shares with the question. Its heart is the weight of a word:

$$
\text{idf}(q) = \ln \frac{N - n(q) + 0.5}{n(q) + 0.5}
$$

$$N$$ is the number of texts, $$n(q)$$ is how many contain the word $$q$$, and $$\ln$$ is the natural logarithm. The two 0.5s avoid a zero. In 5 texts, a word that occurs in one of them gets $$\ln(4.5 / 1.5) = 1.10$$. A word in two of them gets $$\ln(3.5 / 2.5) = 0.34$$. So the rare word has about three times the weight. The full score also depends on how often the word occurs and how long the text is.

**What it changes.** A search over programs finds strategies with several steps. And a person can read the result, line by line. ([Two Harnesses That the Search Found](harness-two-found-harnesses.md), [BM25](harness-bm25.md), [the math retriever](harness-the-discovered-retriever.md))

## How the ideas fit together

Each idea needs the next one. The average reward says which harness is better. The traces suggest why one failed, and the agent can test its guess. The traces are too large for a prompt, so an agent must search them. And because the agent can write code, it may repair any part of the program that the traces point at.

The model that does the tasks stays frozen all the time. Only the code around it gets better.

The third experiment shows all of this at work. An agent gets 89 hard tasks in a computer terminal. The search started from two strong hand-written harnesses. Six tries to change one of them failed. Then the proposer changed its plan: leave the loop alone and only add information.

One command looks around before the first step. It lists the folder, the programming languages and the memory of the computer. The agent no longer spends its first turns on this. The change has about 80 lines, and it became the best harness. ([TerminalBench-2](harness-terminalbench-2.md))

## The results in one table

All numbers here are from the paper. A **point** is the difference between two percentages. On 200 problems, one point is two problems, so the small gains on mathematics are only a few problems per model. Goose is an agent written by people; it had the best earlier score with Haiku 4.5.

| Test | Compared with | Harness found | Gain |
|---|---|---|---|
| Text classification, average of 3 datasets | 40.9% (ACE) | 48.6% | +7.7 |
| The same harness on 9 new datasets | 70.2% (ACE) | 73.1% | +2.9 |
| 200 olympiad-level problems, average of 5 models | 34.1% (no look-up) | 38.8% | +4.7 |
| The same problems | 37.5% (plain BM25) | 38.8% | +1.3 |
| The same problems | 38.1% (search by meaning, 5 examples) | 38.8% | +0.7 |
| Terminal tasks with the model Opus 4.6 | 74.7% (Terminus-KIRA, its starting point) | 76.4% | +1.7 |
| Terminal tasks with the model Haiku 4.5 | 35.5% (Goose) | 37.6% | +2.1 |

{{FIG:s_results|The main results of the paper as pairs of bars. Blue is the rival named beside the bar, green is the harness that the search found. The gain is largest on text classification and small on the terminal tasks.}}

**ACE** is a strong harness made by people; it collects written lessons as it sees examples. The found harness is more accurate and also shorter: 11.4 thousand extra tokens against 50.8 thousand.

**Is it really the traces?** The paper took them away to find out. With scores and code only, the best harness reached 41.3% on the search tasks. With summaries added, it was 38.7%. With full traces it was 56.7%, and even the middle one of all tries had 50.0%.

This is the strongest evidence for the main idea. ([Against Other Optimizers](harness-against-other-optimizers.md))

**How to read the table with care.**

- On text and math, the final tasks were new. On the terminal tasks they were not: the search and the final score used the same 89 tasks. With Opus 4.6 it is second: ForgeCode has 81.8%, a score that the authors could not reproduce.
- On 89 tasks, one task is $$100 / 89 = 1.12$$ points. So gains of 1.7 and 2.1 points are as large as one or two tasks.
- The found harness does not win everywhere. On nine new datasets it is first on six, and one of these is a tie.

## The limits

**The best of many tries looks too good.** Imagine 40 harnesses that are all equally good: each is right in 40% of all cases. Test each on 100 examples and keep the best score. If they make their mistakes independently, the best score is 50.7% on average. So 10.7 points are luck.

Real harnesses often fail on the same questions, and then the luck is smaller. A new set of tasks removes it.

{{SCENE:pp_mh_luck|All candidates are equally good: 40%, the amber level. Their scores on 100 questions still differ by luck. Go from 1 to 40 candidates and watch the highest tower. It looks 10.7 points too good.}}

We saw the same in [our own small search](harness-the-scripted-search.md). The winner had 58% on the search tasks and 50% on new ones. Three others had 56% on the search tasks, and 55%, 55% and 53% on new ones.

**Everything rests on one strong agent.** The proposer was always the same coding agent with the model Opus 4.6. The paper says that other proposers are future work. When we put a 1.5B model in its place, half of its ten proposals crashed or were copies. That does not test the paper's claim; it shows how much the loop needs a good proposer. ([A Small Model Writes the Harness](harness-a-small-model-as-proposer.md))

**A search is heavy.** Each of about 60 harnesses must run on the whole search set. The paper says that a run takes a few hours. People still write the instructions for the agent and choose the search tasks.

**Later work is more careful.** One study tested another harness search on 34 terminal tasks that the search had not seen. The average was 63.2% before and after. **Self-Harness** throws an edit away if either of two groups of tasks gets worse. **Harness-Zero** trains the gains into the model, so the special harness is no longer needed. ([What Came After](harness-what-came-after.md))

This page leaves out the full list of baselines, the details of the datasets, and the code of our experiments.

> [!TAKEAWAYS] Seven points to remember
> - **A harness** is the code that decides what a model sees and how its answer is used.
> - **With a frozen model,** our four harnesses went from 0% to 76.7% on the same 60 cases.
> - **Meta-Harness** is a loop: read the folder, write a harness, check it, test it, store everything.
> - **Full traces matter most.** Without them the best result on the search tasks falls from 56.7% to 41.3%.
> - **An agent searches the record,** because one test can write up to 10,000,000 tokens.
> - **The gains:** +7.7 points on text, +4.7 on math, +1.7 and +2.1 on terminal tasks.
> - **Trust scores on new tasks.** The best of many tries on old tasks looks too good on average.

## Check yourself

<details><summary>A friend says: "They trained a better model." What do you answer?</summary>

No. The weights of the model never changed. The search changed only the code around it: what is stored, looked up and shown.

</details>

<details><summary>Why can a single score not repair a harness that stored a wrong label?</summary>

The mistake happens at one case and the failure at a much later one. The score only falls. The trace holds both moments.

</details>

<details><summary>Why does the paper use an agent as the proposer, and not one call to a model?</summary>

The record can be far larger than a prompt. An agent can search it in steps and decide after each step what to read next.

</details>

<details><summary>Which of the three tests gives the weakest evidence, and why?</summary>

The terminal tasks. The search and the final score used the same 89 tasks, and the gains are as large as one or two tasks.

</details>

<details><summary>In 5 texts, a word occurs in one. Another occurs in two. Which one counts more in BM25, and by how much?</summary>

The first: its weight is 1.10 against 0.34, about three times as much. A rare word says more about a text.

</details>

## Where to go next

- To see a harness in code, start with [What a Harness Is](background-what-a-harness-is.md).
- To read the paper line by line, start with [Part 1](part-1-the-big-idea.md).
- To build the loop yourself, go to [Part 6](part-6-build-it-from-scratch.md).

## The paper and the code

[Paper (arXiv 2603.28052)](https://arxiv.org/abs/2603.28052) · [Project page](https://yoonholee.com/meta-harness/) · [Our scripts](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness)
