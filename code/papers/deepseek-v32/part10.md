---
title: "The Results: How to Read a Table of Scores"
description: "Every benchmark of Table 2 in one line, the scores read with rough error bars, and the small notes that change what a number means."
part: 10
covers: "Figure 1, §4.1, Table 2, Appendix C, Table 9"
date: 2027-01-01
tags: [deepseek, benchmarks, evaluation, error-bars, agents, llm]
---

Mira and her brother sit a maths exam with 30 questions. Mira gets 28 right, he gets 27. Mira's report says 93.3% and his says 90.0%. Is she better at maths?

{{FIG:rk10_exam|One question decides 3.3 points. On another day it could go the other way.}}

One test in this paper, AIME 2025, joins two exams of 15 questions, so it has 30 too. DeepSeek-V3.2 has 93.1% there and GPT-5 High has 94.6%. Wait: how can anyone get 93.1% of 30 questions? One exam cannot give that score. The mean of several exams can.

This page has one question: **when should you believe that one model is better than another?**

## The picture that everybody shares {§Figure 1}

> [!PAPER] · Figure 1 · page 1
> [![Figure 1: five models on eight benchmarks](/img/papers/deepseek-v32/p10-figure1.png)](/img/papers/deepseek-v32/p10-figure1.png)
>
> **What it says:** Five models on eight tests: thinking on the left, work with tools on the right. "For HMMT 2025, we report the February competition, consistent with the baselines."
>
> **What it means:**
>
> The blue bars are DeepSeek's. The light one is Speciale, which has no bars on the right because it was trained only to reason. [Part 11](part-11-speciale-long-searches-and-limits.md) is about Speciale.
>
> As [Part 1](part-1-the-big-idea.md) showed, one bar has a slip. The chart gives V3.2 90.2 on HMMT, but Table 2 gives 92.5 for February and 90.2 for November.

## What do the tests ask? {§4.1}

We invented these examples to show the kind of task. The sizes come from each benchmark's own paper or data.

| Test | Tasks | What a question is like |
|---|---|---|
| [MMLU-Pro](https://arxiv.org/abs/2406.01574) | 12,032 | "Which law links pressure and volume?" Choose 1 of up to 10 |
| [GPQA Diamond](https://arxiv.org/abs/2311.12022) | 198 | "What does this reaction produce?" Science for PhDs, choose 1 of 4 |
| [HLE](https://arxiv.org/abs/2501.14249) | 2,158 with text only | "Translate this line of an old inscription." Made to be hard for the best models |
| [LiveCodeBench](https://arxiv.org/abs/2403.07974) | about 450 | "Print the longest run of equal numbers." Hidden tests check your program |
| Codeforces | contests | Programming problems in timed contests. The result is an Elo-style rating |
| [AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025) | 30 | "How many numbers below 1,000 have digits that add up to 10?" |
| HMMT [Feb](https://huggingface.co/datasets/MathArena/hmmt_feb_2025), [Nov](https://huggingface.co/datasets/MathArena/hmmt_nov_2025) | 30 each | "Find the exact area of this shape." Harder school contests |
| [IMOAnswerBench](https://arxiv.org/abs/2511.01846) | 400 | "For which n does this hold?" Olympiad level, short answer |
| [Terminal Bench 2.0](https://arxiv.org/abs/2601.11868) | 89 | "This server does not start. Repair it." Work in a command line |
| [SWE Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified), [Multilingual](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multilingual) | 500, 300 | "Users report this bug. Fix the code." Real projects |
| [BrowseComp](https://arxiv.org/abs/2504.12516), [Zh](https://arxiv.org/abs/2504.19314) | 1,266, 289 | "Which singer was born in this town and wrote that book?" Long web searches, in English or Chinese |
| [τ²-Bench](https://arxiv.org/abs/2506.07982) | 278 | "I want to change my flight." Help a customer and keep the company's rules |
| [MCP-Universe](https://arxiv.org/abs/2508.14704), [MCP-Mark](https://arxiv.org/abs/2509.24002) | 231, 127 | "Find the shortest route past three shops." Real tools: maps, files, browsers |
| [Tool-Decathlon](https://arxiv.org/abs/2510.25726) | 108 | "Read the mails, update the sheet, send the report." Many apps in one job |

HLE has 2,500 questions, and [342 of them](https://github.com/google-deepmind/gbench/blob/main/docs/evals/humanitys_last_exam.md) need an image. For τ²-Bench we count the [released tasks](https://github.com/sierra-research/tau2-bench/tree/main/data/tau2/domains); its paper lists one retail task more. The size of LiveCodeBench is an estimate: we use the 454 problems that [another team](https://huggingface.co/datasets/nvidia/LiveCodeBench-CPP) counts for almost the same dates.

> [!DEFINITION] Pass@1
> The share of tasks that the model solves with one try. If you run the whole exam several times and take the mean, it is still Pass@1. The table has other words for its scores, such as EM, Acc and Resolved. All are shares of tasks done right. τ²-Bench averages three such shares.

## The whole table {§4.1, Table 2}

> [!PAPER] · Table 2 · page 13
> [![Table 2: DeepSeek-V3.2 against three closed and two open models](/img/papers/deepseek-v32/p10-table2.png)](/img/papers/deepseek-v32/p10-table2.png)
>
> **What it says:** Three closed models on the left, three open ones on the right. Bold is the best in each of the two groups, not the best of all.
>
> **What it means:**
>
> Read it row by row, never as a column average. The text also names Aider-Polyglot as a test, but the table has no such row.

Start with one row, SWE Verified:

| Closed | Score | Open | Score |
|---|---|---|---|
| Sonnet 4.5 | **77.2** | Kimi K2 Thinking | 71.3 |
| GPT-5 High | 74.9 | MiniMax M2 | 69.4 |
| Gemini 3.0 Pro | 76.2 | V3.2 | **73.1** |

V3.2 is the best open model here, and Sonnet is the best of all. Now all rows:

{{FIG:place|Each row is one test. A blue dot right of the green one leads the other open models. An orange dot further right means that a closed model leads.}}

We leave out Codeforces, because it is a rating, and the starred BrowseComp scores (see below). Of the other 18 rows:

- **Among open models**, V3.2 has the best reported score in 14. In 11 of these, both rivals have a score, but the conditions can differ. K2 Thinking leads in GPQA, AIME, IMOAnswerBench and HLE with search.
- **Against the best closed model**, V3.2 is behind in 16. It leads in SWE Multilingual and BrowseCompZh. In both of these rows, Gemini 3.0 Pro has no score.

And Codeforces? V3.2 has 2386 and GPT-5 has 2537. The gap is 151 points. With the Elo formula of [Part 5](part-5-quality-and-cost.md), V3.2 would get about 30 points from 100 meetings with GPT-5.

## How much is luck?

> [!PAPER] · §4.1 · page 13
> [![Similar to GPT-5-high on reasoning, slightly worse than Gemini-3.0-Pro](/img/papers/deepseek-v32/p10-reasoning.png)](/img/papers/deepseek-v32/p10-reasoning.png)
>
> **What it says:** V3.2 "achieves similar performance with GPT-5-high on reasoning tasks, but is slightly worse than Gemini-3.0-Pro". It uses "substantially fewer output tokens" than K2 Thinking.
>
> **What it means:**
>
> How big must a gap be before we take it seriously?

Luck comes in two kinds. The exam could have had **other questions**. Or the model could give **other answers** to the same questions, on another run. First, questions.

Imagine a student who can solve 93.1% of all possible questions. We send this student to 20,000 exams, each with 30 new questions.

```python
import random

def exam(p, n):
    """One exam: n questions, each right with chance p. Returns the score in percent."""
    return 100 * sum(random.random() < p for _ in range(n)) / n

scores = [exam(0.931, 30) for _ in range(20000)]
print(scores[:5])      # your numbers will differ
```

{{FIG:luck|The student never changes, but the score does. Nearly all of the exams end between 83.3 and 100.}}

Now send a second student, whose true level is 94.6%. That is GPT-5's score on AIME. If their answers do not depend on each other, the weaker student wins about 30 exams of 100.

{{SCENE:ds_v32_exams|Every pair of results in one exam with 30 questions. The height is how often the pair comes. One side of the diagonal belongs to the student at 93.1%, the other to the student at 94.6%. Pick a result and see how many towers light up: the weaker student wins 30 exams of 100, 22 are ties, and the stronger one wins 48.}}

A short formula gives a rough margin without simulation:

| What do we estimate? | Score | Rough margin |
|---|---|---|
| V3.2 on AIME | 93.1 | 9.1 points |
| GPT-5 on AIME | 94.6 | 8.1 points |
| The gap between them | 1.5 | 12.2 points |

The gap is much smaller than its margin. So this exam cannot tell us who is better. The numbers come from the formula of [Part 5](part-5-quality-and-cost.md#test-3-long-texts). $$p$$ is the score as a share, and $$n$$ is the number of questions:

$$
m = 1.96\,\sqrt{\frac{p\,(1-p)}{n}}
$$

**By hand, for V3.2 on AIME:** $$1.96 \times \sqrt{0.931 \times 0.069 / 30} = 0.091$$, so 9.1 points. For GPT-5 it is 8.1 points.

For the gap between two models, both margins count. If we treat the two results as independent, they add up as squares:

$$
m_{\text{gap}} = \sqrt{m_A^2 + m_B^2}
$$

Here that is $$\sqrt{9.1^2 + 8.1^2} = 12.2$$ points.

Now all rows, always V3.2 against GPT-5. For SWE Verified, OpenAI used only 477 tasks. The dot is the gap, and the bar is its margin. The bar of AIME crosses zero, so either model could be the better one.

τ²-Bench counts three parts equally. GPT-5 scored 62.6 (Airline), 81.1 (Retail) and 96.7 (Telecom), on 50, 114 and 114 tasks. With V3.2's scores [below](#who-plays-the-customer), the gap margins are 18.90, 10.16 and 4.80. Together: $$\sqrt{18.90^2 + 10.16^2 + 4.80^2}/3 = 7.33$$ points.

{{FIG:gaps|A yellow bar touches the zero line, so luck could explain the gap. The two orange rows do not count, because there the two models probably had different questions.}}

<details><summary>Our run, with every margin</summary>

[![Terminal: exam simulation, margins for 18 rows, and how many runs a score needs](/img/papers/deepseek-v32/v32_part10_luck-run.png)](/img/papers/deepseek-v32/v32_part10_luck-run.png)

</details>

So three of the other 16 gaps are bigger than our rough margin. V3.2 leads in SWE Multilingual. GPT-5 leads in MMLU-Pro and MCP-Mark.

HLE with search, 40.8 against 35.2, is a trap. V3.2 was tested on the questions with text only. But [Kimi's model card](https://huggingface.co/moonshotai/Kimi-K2-Thinking) gives 35.2 as GPT-5's score on **all** questions, with images. In a test of its own on text only, the Kimi team got 41.7 for GPT-5. That is above V3.2, though the setups may differ.

And the contests? "Similar" may be true, but 30 questions are too few to show it. Also, if the models were equal on all 18 tests, and each test had a 5% false-alarm rate, we would still expect 0.9 false alarms.

> [!WARNING] These margins are rough
> - **The formula is simple.** Near 100% it breaks: 93.1 + 9.1 is more than 100.
> - **We assume one run.** But 93.1% of 30 is 27.93 questions, which no single run can give. If all runs had the same 30 questions, it takes at least 12: 335 right of 360 is 93.1%. More runs remove the luck of the day, not the luck of **which** questions are on the paper.
> - **We treat the models as independent.** Most of the time both saw the same questions. A better estimate needs every single answer.

The paper prints no error bars at all. Compare [Tool-Decathlon's own paper](https://arxiv.org/abs/2510.25726): it ran each model three times and prints "38.6 ± 2.7" for Sonnet 4.5. That 2.7 is the spread between the runs, not our kind of margin.

## Same model, other conditions {§4.1}

{{FIG:rk10_wrap|Nothing inside the model changed. Only the conditions around it did.}}

### How you ask

> [!PAPER] · §4.1 · page 13
> [![The question template, and a score of 23.9 with the official template](/img/papers/deepseek-v32/p10-template.png)](/img/papers/deepseek-v32/p10-template.png)
>
> **What it says:** For maths and HLE they add one fixed sentence to each question. On HLE they also tried "the official template, resulting in a score of 23.9".
>
> **What it means:**
>
> Table 2 shows 25.1, from their own words. With the [official words](https://github.com/centerforaisafety/hle), the same model gets 23.9. And 23.9 is exactly the score of K2 Thinking in the same row. So the lead of 1.2 points is gone. The paper does not say how much of that is the wording and how much is luck.

We tried this on a small model, with 30 easy sums. One prompt uses the paper's sentence, the other uses the official words of HLE:

[![Terminal: twenty runs of a small model with two templates](/img/papers/deepseek-v32/v32_part10_template-run.png)](/img/papers/deepseek-v32/v32_part10_template-run.png)

With the paper's sentence, the mean is 87.5. With the official words it is 62.2. Same model, same sums, and a gap of 25 points. But the two prompts differ in wording, in place and in answer format. About one answer in eight had no marked result, and there our program took the last number. So we cannot say how much is arithmetic and how much is format.

The 20 scores of the first block go from 80 to 97, and **nothing** changed between those runs. That is the second kind of luck, on a real model.

> [!WARNING] What this test does not show
> It does not show how much a strong model depends on the wording. On HLE, V3.2 moved by 1.2 points, not 25.

### What surrounds the model

> [!PAPER] · §4.1 · page 14
> [![Code agents: 46.4 with one framework, 39.3 with Terminus without thinking, 72 to 74 on SWE](/img/papers/deepseek-v32/p10-code.png)](/img/papers/deepseek-v32/p10-code.png)
>
> **What it says:** On Terminal Bench, 46.4 was reached with a command-line framework, because their context management for thinking mode is "incompatible with Terminus". On SWE-bench Verified they used "our internal framework". Other settings gave "72 to 74".
>
> **What it means:**
>
> A model cannot press keys. A program around it, the **framework**, runs its commands and shows it the results. The framework can change the score. [Part 8](part-8-thinking-with-tools.md) explains why V3.2 and Terminus do not fit. Terminus sends tool results as user messages, and V3.2 drops its old thoughts when a user message arrives.
>
> Terminus is the benchmark's usual framework. [Google](https://blog.google/products-and-platforms/products/gemini/gemini-3/) gives 54.2 for Gemini and [Sonnet's makers](https://www.anthropic.com/news/claude-sonnet-4-5) say that they used Terminus. So the models in this row used different programs around them. On SWE the setup mattered little: with other frameworks, or without thinking, the score barely moves.
>
> The text also says that V3.2 "significantly outperforms" open models on both tests. On SWE Verified, that is 73.1 against 71.3. With 500 tasks, such a gap could be luck. Later, in 2026, OpenAI [stopped using this test](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/), because of faulty tasks and leaked answers.

### How much it can remember

> [!PAPER] · §4.1 · page 14
> [![Search: 20% or more of the cases exceed the context limit](/img/papers/deepseek-v32/p10-search.png)](/img/papers/deepseek-v32/p10-search.png)
>
> **What it says:** With a limit of 128K tokens, "20%+ of the test cases exceed this limit". With context management the score is 67.6, and "51.4 without".
>
> **What it means:**
>
> A long search fills the model's memory before the answer comes. Context management clears old pages away, so the search can go on. That is worth 16.2 points.
>
> The star in the table marks such scores. So compare star with star: 67.6* for V3.2 against 60.2* for K2 Thinking. Even that is not quite equal, because K2 had a limit of 256K tokens and another way of cleaning. Compare 51.4 with GPT-5's 54.9, which has no star. [Part 11.2](v32-long-searches-and-limits.md#when-the-window-is-full) shows how the cleaning works.

### Who plays the customer

> [!PAPER] · §4.1 · page 14
> [![Tool use: tau-squared category scores and redundant self-verification](/img/papers/deepseek-v32/p10-tools.png)](/img/papers/deepseek-v32/p10-tools.png)
>
> **What it says:** V3.2 "remains below frontier models". In τ²-bench "the model itself" plays the user. It scores 63.8 (Airline), 81.1 (Retail) and 96.2 (Telecom). It also does "redundant self-verification".
>
> **What it means:**
>
> In this test, one model serves and another plays the customer. Here V3.2 plays both. So the score belongs to the pair, not only to the one who serves.
>
> The last quote is about other tests, above all GitHub and Playwright tasks of MCP-Mark. There V3.2 often checks its work again and again, until it passes 128K tokens.

{{FIG:rk10_tau|One number hides three very different ones.}}

Check the average: $$(63.8 + 81.1 + 96.2)/3 = 241.1/3 = 80.37$$. That rounds to 80.4, and Table 2 prints 80.3. Each of the three was rounded first, so the true mean can be anything from 80.32 to 80.42. So 80.3 is possible.

The choice of average matters more. Airline has 50 tasks, the other two have 114 each. If every **task** counts the same, the result is 84.2:

$$
\frac{50 \times 63.8 + 114 \times 81.1 + 114 \times 96.2}{278} = 84.2
$$

The paper counts every **category** the same, and says so. Airline has the fewest tasks and the lowest score, so the second average is higher.

### Who ran the test

> [!PAPER] · §4.1 · page 13
> [![All models are evaluated in the authors' internal environment for two benchmarks](/img/papers/deepseek-v32/p10-setup.png)](/img/papers/deepseek-v32/p10-setup.png)
>
> **What it says:** For MCP-Universe and MCP-Mark, "we evaluate all models with our internal environment". Temperature is 1.0 and the context window is 128K tokens.
>
> **What it means:**
>
> In these two rows, all models met the same conditions. That is fair inside the row. But you cannot compare them with scores from other places. The MCP-Universe paper reports 43.7 for GPT-5, and Table 2 says 47.9.

For the other rows, the paper does not say who ran each rival. We compared with the rivals' own pages:

- **K2 Thinking:** 11 of its scores are the same as on [its own model card](https://huggingface.co/moonshotai/Kimi-K2-Thinking).
- **Sonnet 4.5:** 77.2 on SWE Verified is its makers' number, a mean of 10 runs.
- **GPT-5:** 74.9 on SWE Verified is [OpenAI's number](https://openai.com/index/introducing-gpt-5-for-developers/). It leaves out 23 of the 500 tasks. If all 23 counted as failed, it would be 71.5, which is below V3.2's 73.1.

> [!WARNING] A common mistake
> Do not take the bold number, call it the winner and stop. First ask three things: how many tasks, which conditions, and who ran it?

## With and without thinking {§C, Table 9}

> [!PAPER] · Appendix C, Table 9 · page 22
> [![Table 9: non-thinking against thinking on seven agent tests](/img/papers/deepseek-v32/p10-table9.png)](/img/papers/deepseek-v32/p10-table9.png)
>
> **What it says:** Without thinking, the performance is "slightly worse than the thinking mode, but still competitive".
>
> **What it means:**
>
> Thinking costs tokens and time. This table shows where it pays.

{{FIG:think|For fixing bugs, thinking adds one point. For long jobs with many tools, it adds 7 to 12.}}

"Slightly" fits the two SWE rows. It does not fit MCP-Mark: 26.5 without thinking and 38.0 with it. The rise is $$38.0 - 26.5 = 11.5$$ **points**. Compared with the start, it is $$11.5/26.5 = 43$$ **percent** more solved tasks.

The caption hides a second lesson. Put all three Terminal Bench scores together:

| Framework | Without thinking | With thinking |
|---|---|---|
| The command-line framework of Table 2 | 37.1 | 46.4 |
| Terminus | 39.3 | not reported |

Go across a row, and only the thinking changes: 9.3 points. Go down a column, and only the framework changes: 2.2 points. That is about two tasks of 89, so it may be luck.

## Does it work in new places? {§4.1}

> [!PAPER] · §4.1 · page 14
> [![The environments were not encountered during RL training](/img/papers/deepseek-v32/p10-general.png)](/img/papers/deepseek-v32/p10-general.png)
>
> **What it says:** The environments and tools of these tests "were not encountered during RL training". So V3.2 can "generalize its reasoning strategies".
>
> **What it means:**
>
> The authors say that their model practised elsewhere. Only they can check that. They also measured how practice tasks help on such tests, and we read that in [Do the Tasks Work?](v32-do-the-tasks-work.md) Our fair summary: on tool tests, V3.2 is clearly the best of these three open models.

**Try it yourself.** Take two percentages from one row of Table 2, with the same tasks for both models and equal weight for each task. Is the gap bigger than the margin?

```python
from math import sqrt
a, b, n = 73.1, 71.3, 500                       # SWE Verified: V3.2, K2 Thinking
print(abs(a - b), 1.96 * sqrt(a*(100-a)/n + b*(100-b)/n))    # about 1.8 and 5.6
```

> [!TAKEAWAYS]
> - V3.2 has the best reported open score in 14 of 18 rows, and is behind the best closed model in 16.
> - On an exam with 30 questions, luck alone can move a score of 93 by about 9 points.
> - Against GPT-5 High, only 3 of 16 gaps are larger than our rough margin. Two more rows probably compare different questions.
> - With other instructions in the prompt, HLE gave 23.9 or 25.1. Context management moved BrowseComp from 51.4 to 67.6.
> - DeepSeek ran all models on the two MCP tests. For the other rows, the paper does not say who ran the rivals. Many numbers match the rivals' own reports.
> - Thinking adds about 1 point on bug fixing and 7 to 12 points on most tool tests.

## Check yourself

1. AIME has 30 questions. How many points is one question worth?
2. Why should you not compare 67.6* with GPT-5's 54.9?
3. On AIME, the gap of 1.5 points has a margin of 12.2. Does this prove that the two models are equally good?
4. Why is the Terminal Bench row not a clean comparison?

<details><summary>Answers</summary>

1. $$100/30 = 3.3$$ points.
2. The star means context management. GPT-5's score has no star, so the conditions differ.
3. No. The exam is too small to say who is better. They may still be different.
4. V3.2 worked in another framework than the benchmark's usual one.

</details>

V3.2 held back on purpose: its training punished long answers. What happens if you loosen that limit, and train only on reasoning? Part 11 meets Speciale.

## The page on one map

{{MAP:part-10-results}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
