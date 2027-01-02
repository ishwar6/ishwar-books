---
title: "Results: Strong Hands, Fewer Facts"
description: "We read each results table of the paper and count for ourselves. A smaller model that works better with tools, knows fewer facts, and depends on the program around it."
part: 14
covers: "§4.3, §5.3.1, §5.3.2, §5.3.4, Tables 1, 3, 4 and 5, Figure 6, Appendix B.1"
date: 2027-01-02
tags: [deepseek, evaluation, benchmarks, agents, llm]
---

Imagine a school report with only one line: "A very good student."

You would be pleased, and you would know nothing. Good at what? Compared with whom? In which room, with which helpers?

The results of a model are often told like this one line. The tables behind them are much more interesting. Let us read them as a careful parent reads a report.

## Three questions first

{{FIG:rk14_exam|Ask these before you look for the largest number.}}

1. **Who made the test?** If the makers of a model test it themselves, can others get the same questions and repeat the test?
2. **What stood around the model?** An agent needs a program that gives it tools.
3. **How many tries?** A score is a sample, and samples shake.

## Before the practice {§4.3}

A **base model** has learned mainly by predicting the next token of texts. The special practice in answering questions and using tools comes later and is called **post-training**. First we look at the scores before it.

> [!PAPER] · Table 1 · page 24
> [![Table 1: three base models on 20 tests](/img/papers/deepseek-v41/p14-table1.png)](/img/papers/deepseek-v41/p14-table1.png)
>
> **What it says:** all three were tested in "our internal framework". Scores with a gap "not exceeding 0.3 are considered to be at the same level".
>
> **What it means:**
>
> The top lines matter. V4-Pro uses 49 billion weights for each token. V4.1-Flash uses 8 billion while it reads and 16 billion while it writes. So this is a small model against a large one.

We counted the 16 text tests with the rule of the paper:

| V4.1-Flash against | higher | same | lower |
|---|---|---|---|
| V4-Flash | 11 | 1 | 4 |
| V4-Pro | 4 | 0 | 12 |

{{FIG:base|Each bar is one test. To the right, the small new model is better. To the left, the large old one.}}

The text of the paper calls the new model "fully on par with its predecessors". The table says it more exactly. Against the older small model, it is mostly better. Against the large one, it is ahead in code, close in many tests, and far behind in SimpleQA Verified: 42.3 against 55.2.

SimpleQA Verified asks for facts. Facts must be stored in weights, and the main part of V4-Pro has about three times as many: 1,600 billion against 552 billion. That may be the reason, but the table does not prove it. The lookup tables of [Part 8](part-8-look-up-and-guess-ahead.md), with 196 billion more, did not close this gap.

## How surprising is a text? {§4.3.2}

> [!PAPER] · §4.3.2 · page 24
> [![A test on internal texts](/img/papers/deepseek-v41/p14-base.png)](/img/papers/deepseek-v41/p14-base.png)
>
> **What it says:** the authors ran "perplexity tests on dedicated internal corpora": internal documents, "proprietary code repositories" and academic texts. They count bits for each byte, "with lower values indicating better performance".
>
> **What it means:**
>
> There are no questions in this test. The model reads a text, and at each place we look at how surprised it is by what really comes next. Texts that were kept apart are good for this, since the model should not have seen them.

The unit needs a word of explanation. A model's surprise is the negative logarithm of the chance that it gave to the right token. To compare models with different tokens, divide by the number of bytes. Dividing by $$\ln 2$$ turns the natural logarithm into bits:

$$
\text{BPB} = \frac{\text{total surprise}}{\ln 2 \times \text{number of bytes}}
$$

Here is an example from this series. The tiny model of [Part 4](part-4-one-memory-for-many-layers.md) reads single bytes. In one of its runs, the average surprise is 1.428. So it needs $$1.428 / 0.693 = 2.06$$ bits for each byte. The models in the paper need between 0.14 and 0.62, though on other texts.

{{FIG:rk14_guess|The next letter is e. Who gave it a chance of 25%, one in four, needs 2 bits. Who gave it 76% needs only 0.4.}}

> [!PAPER] · Figure 6 · page 25
> [![Figure 6: bits for each byte on three kinds of text](/img/papers/deepseek-v41/p14-figure6.png)](/img/papers/deepseek-v41/p14-figure6.png)
>
> **What it says:** the new base model has the "lowest BPB on all tasks".
>
> **What it means:**
>
> Here the small model beats the large one, in all three groups. Code needs few bits because it is regular.

In percent, from the numbers on the bars:

$$
\frac{0.564}{0.59} - 1 = -4.4\%
$$

| Texts | against V4-Flash | against V4-Pro |
|---|---|---|
| internal documents | −8.6% | −4.4% |
| internal code | −7.6% | −3.4% |
| academic texts | −12.7% | −8.0% |

The introduction of the paper compares with V4-Pro and speaks of improvements of 5% to 10%. The bars give a somewhat lower range there: 3.4% to 8.0%. Against V4-Flash it is 7.6% to 12.7%. And nobody outside can repeat this test, because the texts are internal.

## After the practice {§5.3.2}

> [!PAPER] · Table 3 · page 33
> [![Table 3: seven models on 19 tests](/img/papers/deepseek-v41/p14-table3.png)](/img/papers/deepseek-v41/p14-table3.png)
>
> **What it says:** V4.1-Flash at its largest effort, against four models of other makers and its two predecessors. Bold is the best in a row, "the second-best results are underlined".
>
> **What it means:**
>
> The first two columns are closed models: nobody can download them. The next two are open models of other makers. A dash means that there is no value.

We counted again. This time the highest printed score wins the row, however small the lead:

[![Terminal: who wins in which table](/img/papers/deepseek-v41/v41_part14_tables-run.png)](/img/papers/deepseek-v41/v41_part14_tables-run.png)

- V4.1-Flash has the best value in the table in 8 of 19 rows. One of these is a tie, and in some rows other makers have no value.
- It has the best value of the open models in 16 of 19, again with one tie.
- V4-Pro has a value in 16 rows. V4.1-Flash is higher in 14 of them and lower in 2: GPQA Diamond, and the questions of HLE that have only text (39.1 against 42.7). Both ask hard questions from science.

So the large model keeps a lead in a few tests with questions. In the tests with work to do, the well-trained small one wins.

> [!PAPER] · §5.3.2 · page 33
> [![The jump on agent tests](/img/papers/deepseek-v41/p14-gain.png)](/img/papers/deepseek-v41/p14-gain.png)
>
> **What it says:** on DeepSWE, the model "reaches 74.2% pass rate", from 54.4% for V4-Flash. It is "substantially closing the gap with frontier closed-source models".
>
> **What it means:**
>
> Twenty points in one generation are a lot. But the gap is not closed everywhere. On Terminal-Bench 4.0, the best closed model has 51.8 and V4.1-Flash 31.2. On NL2Repo-Bench it is 75.3 against 65.4.

## Is 74.2 more than 74.0?

DeepSWE gives an agent new tasks in real software projects. If 3 of 8 tries solve a task, the task counts 37.5%, and the score is the average of all tasks. The best closed model has 74.0%. Is V4.1-Flash better? Let us ask how much such a number shakes.

A score is a share of successes. If the true share is $$p$$ and we make $$n$$ independent tries, the usual error is

$$
\sqrt{\frac{p(1-p)}{n}}
$$

Suppose there were 800 tries. Then, for $$p = 0.742$$:

$$
\sqrt{\frac{0.742 \times 0.258}{800}} = 0.0155
$$

So about 1.5 points. In 95 of 100 cases, the measured value lies within two such errors. We also let a program make this test 100,000 times, with a true share of 74.2%. In 95 of 100 cases, the score was between 71.1% and 77.2%.

For the difference of two independent scores, the error is $$\sqrt{1.55^2 + 1.55^2} \approx 2.2$$ points. So with 800 tries, a lead of 0.2 points says nothing. A lead of 20 points does.

The 800 is our assumption. The paper tells how many samples it takes for each task, which is 8 on this test, but not how many tasks there are. And tries at the same task are alike. For a statement about new tasks, the true error is then larger.

## The same model in other clothes {§5.3.4}

> [!PAPER] · §5.3.4 · page 34
> [![Only the framework changes](/img/papers/deepseek-v41/p14-robust.png)](/img/papers/deepseek-v41/p14-robust.png)
>
> **What it says:** a model "may degrade substantially when placed in another" framework. So the authors keep everything the same, and "only the surrounding harness" is changed.

> [!PAPER] · Table 4 · page 35
> [![Table 4: one model in eight frameworks](/img/papers/deepseek-v41/p14-table4.png)](/img/papers/deepseek-v41/p14-table4.png)
>
> **What it says:** the two tests "across agent scaffolds", at the largest effort.
>
> **What it means:**
>
> A **scaffold** or **harness** is the program around the model. It shows files, runs commands and keeps the history. Here one and the same model sits in eight of them. Three are versions of DeepSeek's own.

On DeepSWE, the results go from 65.5% to 74.2%. That is 8.7 points, from the program around the model and a little chance.

{{FIG:coats|The upper row is one single model. Five of the seven different models below lie within the same range.}}

The authors conclude that their model is robust. You can also read the table in another way. If someone shows you two models that are 5 points apart, ask first: in which framework?

The simplest frameworks win here. The best two values of each row come from programs that give the model nothing but a command line.

> [!PAPER] · Table 5 · page 48
> [![Table 5: four versions of one framework](/img/papers/deepseek-v41/p14-table5.png)](/img/papers/deepseek-v41/p14-table5.png)
>
> **What it says:** four versions of the same framework, with an average from "the unrounded Pass@1 scores".
>
> **What it means:**
>
> Between versions, the results differ by 1.4 points on DeepSWE and 1.1 on Terminal-Bench. With so small differences, we cannot tell versions from chance. The appendix also lists the settings of each framework, and says that no experimental system prompt was added.

## When the student finds the answer sheet {§5.3.1}

> [!PAPER] · §5.3.1 · page 32
> [![Measures against cheating](/img/papers/deepseek-v41/p14-setup.png)](/img/papers/deepseek-v41/p14-setup.png)
>
> **What it says:** to prevent cheating in tests, the authors "restrict internet access and strip Git histories", and delete stored packages. Still, "we still observe instances of exploit-seeking behavior".
>
> **What it means:**
>
> In many tests, a task is a real bug from a real project, and the solution exists somewhere. The history of the project may contain it. So may a stored copy of a package. A strong agent looks everywhere, and it may find it. [Part 11](part-11-worlds-to-practise-in.md) showed the same problem in training.

> [!WARNING] What these results do not show
> All numbers come from the makers of the model. For the other models, the paper does not say who measured each value. Our counts treat each row as equal, and a row with 0.1 points difference counts as much as one with 20. And the introduction says that the model can do "over 95% of real-world tasks". The paper gives no test behind this sentence, so we leave it out.

> [!TIP] Try it yourself
> Two models get 62% and 65% on a test with 400 tries each. Is the second one better?

<details><summary>The answer</summary>

The error of one score is $$\sqrt{0.62 \times 0.38 / 400} = 0.024$$, so 2.4 points. The other is nearly the same. If the tries of the two models are independent, the error of the difference is larger by $$\sqrt 2$$, so 3.4 points. A difference of 3 is smaller than one such error. You cannot tell. If both had the same questions, compare them question by question: that tells more.

</details>

> [!TAKEAWAYS]
> - Before the practice, V4.1-Flash is mostly ahead of V4-Flash, and mostly behind the much larger V4-Pro.
> - Against V4-Pro, the largest gap is in SimpleQA Verified, a test of facts.
> - On internal texts it predicts better than both, by 3.4% to 12.7%.
> - After the practice, it has the best open value in 16 of 19 rows, and the best of all in 8, ties included.
> - The program around the model moves a score by up to 8.7 points.
> - Before you believe a small difference, ask how many tries stand behind it.

## Check yourself

<details><summary>Why must the texts of a surprise test be kept out of the training?</summary>

Otherwise the model remembers instead of guessing, and the result is too good.

</details>

<details><summary>Why can a smaller model win on agent tests and lose on facts?</summary>

Work with tools is a skill, and skills come from practice. Facts must be stored in weights, and a smaller model has fewer. An agent can also look things up.

</details>

<details><summary>What would you need to compare two models fairly on DeepSWE?</summary>

The same framework, the same tasks, enough tries, and the same limits for time and tokens. If each model gets the framework that suits it best, you compare two whole systems. That is fair too, but it answers another question.

</details>

One model works well. What if several copies of it work together? And what do the authors themselves worry about? [Part 15](part-15-teams-and-limits.md) ends the series.

## The page on one map

{{MAP:part-14-results}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
