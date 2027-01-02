---
title: "Real Work, Real Limits"
description: "The last part: how DeepSeek-V4 was judged in writing, search, office work and code, which results luck could easily produce, and what the authors say is still missing."
part: 14
covers: "§5.4 with Tables 8 to 14 and Figures 11 to 15, §6, Appendices A and B"
date: 2027-01-01
tags: [deepseek, evaluation, agents, search, limits, llm]
---

Two cups of coffee stand in front of you, without names. You taste both. Which one is better? Or are they the same?

You need no list of right answers for this test. That makes it good for work where no single answer is right: a letter, a report, a plan. DeepSeek compared V4 with other models in such pairs. For office work, the paper says that human judges saw the answers without names. For writing and search, it does not say who judged, or whether the names were hidden.

{{FIG:rk14_blind|The blind test of the office tasks. The judge does not know which model wrote which answer.}}

Each comparison has three possible ends: won, lost or tied. Here are the main results on one page:

{{FIG:wins|Five tests against four rivals: Gemini 3.1 Pro in daily and creative writing, Opus 4.5 in hard writing, V3.2 in search, Opus 4.6 in office work. Creative writing was judged twice, so it has two bars.}}

All these tests were made by DeepSeek itself. A test of code comes later. It has no pairs: it gives the share of solved tasks.

## Writing in Chinese {§5.4.1}

> [!PAPER] · §5.4.1 · page 41
> [![Daily writing](/img/papers/deepseek-v4/p14-writing.png)](/img/papers/deepseek-v4/p14-writing.png)
>
> **What it says:** V4-Pro beats Gemini 3.1 Pro "with an overall win rate of 62.7% versus 34.1%".
>
> **What it means:**
>
> The tasks are everyday ones: reports, e-mails, notices, speeches. The authors give a reason. Gemini sometimes follows its own style more than the wish of the user. (The counts in the next box give 62.6498...%. Rounded once, that is 62.6%. Table 12 prints 62.65%.)

> [!PAPER] · Table 12 · page 57
> [![All kinds of daily writing](/img/papers/deepseek-v4/p14-table12.png)](/img/papers/deepseek-v4/p14-table12.png)
>
> **What it says:** the "Comparative Analysis of DeepSeek-V4-Pro and Gemini-3.1-Pro in Chinese Functional Writing", with 3,170 comparisons.
>
> **What it means:**
>
> Read the column with the number sign first. Reports have 527 comparisons, so their 66% rests on many cases. Some rows have only 1 or 3. The "100%" for spoken congratulations is one single win.

> [!PAPER] · Table 13 · page 58
> [![Creative writing](/img/papers/deepseek-v4/p14-table13.png)](/img/papers/deepseek-v4/p14-table13.png)
>
> **What it says:** two questions for each text, "Instruction Following" and "Writing Quality".
>
> **What it means:**
>
> V4-Pro wins 60.0% in the first and 77.5% in the second. Song lyrics go the other way: there it followed the wishes better in only 8 of 30 cases. It also lost this question in two other small rows, 11 to 12 and 2 to 4.

> [!NOTE]
> We added up each row of these tables. In Table 13, three rows do not fit. They print 836, 662 and 410 comparisons, but the counts give 832, 661 and 406. The percentages and the total follow the counts. So this is a small slip and changes nothing.

Now the harder tasks, with many wishes at once or several rounds:

> [!PAPER] · Table 14 · page 58
> [![Hard writing tasks](/img/papers/deepseek-v4/p14-table14.png)](/img/papers/deepseek-v4/p14-table14.png)
>
> **What it says:** the rival is now Opus 4.5, in "Complex Instruction Following and Multi-Turn Writing".
>
> **What it means:**
>
> V4-Pro won 90 times and lost 102 times. The paper says openly that Opus 4.5 keeps an advantage here.

## Could a coin do this?

Before we go on, we need a tool. A gap of 90 to 102 is small. Is it a real difference, or luck?

First leave out the ties. They favour nobody. Daily writing then has $$1{,}986 + 1{,}081 = 3{,}067$$ decisions, and V4-Pro won 65% of them.

Now imagine that each decision is the toss of a fair coin. One toss does not know about the others, and each model wins with chance one half. With $$n$$ decisions, the chance for exactly $$k$$ wins is

$$
P(k) = \binom{n}{k} \left(\frac{1}{2}\right)^n
$$

The first factor counts the ways to place $$k$$ wins among $$n$$ decisions. The second is the chance of each single way. Add up all results that are at least as far from half as the real one. If the sum is large, a coin does this often.

**By hand**, with a small case. Ten decisions, 8 wins. As far or farther from 5 are 8, 9 and 10, and also 0, 1 and 2. Eight wins leave two losses, and two losses can stand in $$10 \times 9 / 2 = 45$$ places. One loss can stand in 10 places.

Ten wins have only one way. The other side is the same. Each way has the chance $$1 / 2^{10} = 1 / 1{,}024$$. So we get:

$$
\frac{(45 + 10 + 1) + (1 + 10 + 45)}{1{,}024} = \frac{112}{1{,}024} \approx 11\%
$$

You can also let all 1,024 ways fall through a board of pegs:

{{SCENE:pp_v4_coin|Ten tosses are ten rows of pegs, and each ball is one of the 1,024 ways. Pink balls are as far from five wins as the real result, or farther. Try 7, 8 and 9 wins.}}

So even 8 of 10 is weak evidence. Now the real numbers:

[![Terminal: the sums of the tables, and the chance of a coin](/img/papers/deepseek-v4/v4_part14_wins-run.png)](/img/papers/deepseek-v4/v4_part14_wins-run.png)

{{FIG:rk14_coin|Left, an invented example with 59% wins. Right, daily writing with 65%. The shares look alike, but only the right one is strong evidence against luck.}}

In the last column, 9e-61 means $$9 \times 10^{-61}$$: a zero, a point, 60 more zeros, and then a 9. This is the chance for daily writing. That is extremely strong evidence against a fair coin. For 90 to 102, a coin gives this gap or a larger one in 43% of cases. So this table does not settle who is better.

> [!WARNING] What this test does not show
> It treats each decision as independent and fair. But one judge may decide many cases, and DeepSeek chose the tasks. The sum says only how easily luck could make such a gap. It cannot find a bias.

## Search {§5.4.2}

> [!PAPER] · §5.4.2 · page 42
> [![Search against V3.2](/img/papers/deepseek-v4/p14-search.png)](/img/papers/deepseek-v4/p14-search.png)
>
> **What it says:** V4-Pro "outperforms DeepSeek-V3.2 by a substantial margin". But V3.2 "remains relatively competitive" in some tasks.
>
> **What it means:**
>
> In this test, both models answer questions with pages from the web.

> [!PAPER] · Table 11 · page 55
> [![The search test in detail](/img/papers/deepseek-v4/p14-table11.png)](/img/papers/deepseek-v4/p14-table11.png)
>
> **What it says:** the "Comparative Evaluation of DeepSeek-V4-Pro and DeepSeek-V3.2 on Search Q&A Tasks".
>
> **What it means:**
>
> Look at the ties: 588 of 956, or 61.5%. In most cases neither answer was judged better. In the others, V4 won 269 to 99. Both facts belong together.

Table 11 is about plain retrieval, the way that DeepSeek's app searches without thinking. With thinking, V4 searches in another way. It sends a question, reads, and asks again, like a person. This is agentic search.

> [!PAPER] · Table 9 · page 55
> [![An agent against plain retrieval](/img/papers/deepseek-v4/p14-table9.png)](/img/papers/deepseek-v4/p14-table9.png)
>
> **What it says:** "Agentic Search vs. Retrieval Augmented Search for DeepSeek-V4-Pro".
>
> **What it means:**
>
> In plain retrieval (RAG), the model answers from pages that were found for it. The agent can search and open pages again and again. It wins 61.7% and loses 18.3%. On hard questions without one right answer, it even wins 68.5%.

> [!PAPER] · Table 10 · page 55
> [![What the two ways cost](/img/papers/deepseek-v4/p14-table10.png)](/img/papers/deepseek-v4/p14-table10.png)
>
> **What it says:** the agent makes 16.2 tool calls on average, and most of them run at the same time.
>
> **What it means:**
>
> The text calls it "only marginally more expensive". Do the sum: $$13{,}649 / 10{,}453 \approx 1.31$$ and $$1{,}526 / 1{,}308 \approx 1.17$$. So the agent reads 31% more tokens, and it writes 17% more.

## Office work {§5.4.3}

> [!PAPER] · §5.4.3 · page 42
> [![Thirty tasks for office workers](/img/papers/deepseek-v4/p14-office.png)](/img/papers/deepseek-v4/p14-office.png)
>
> **What it says:** the test has "30 advanced Chinese professional tasks", and "human evaluations" decide.
>
> **What it means:**
>
> The tasks come from 13 fields, such as finance, law and teaching. The model works with a few tools and hands in a finished document. The rival is Opus 4.6. Both models ran at their highest effort, called Max.

> [!PAPER] · Figures 11 and 12 · page 43
> [![Wins and points in office work](/img/papers/deepseek-v4/p14-figure11.png)](/img/papers/deepseek-v4/p14-figure11.png)
>
> **What it says:** left is the "Win-rate comparison", right are the "Detailed dimension scores".
>
> **What it means:**
>
> V4-Pro-Max won 53%, tied 10% and lost 37%. The paper adds wins and ties and speaks of 63% without a loss. On the right, be careful: the axis starts at 70, so small gaps look large.

Can we use our tool? Not directly, because the paper does not print how many judgments there were, or how it combined them. One decision for each of the 30 tasks does not fit. Even in whole percent, the 55%, 8% and 37% for analysis need at least 38 decisions, if each counts the same.

So take an invented example. With 30 decisions, 16 wins, 3 ties and 11 losses would give the same 53%, 10% and 37% in whole percent. A coin gives 16 to 11, or a larger gap, in 44% of cases. With the same shares and more independent decisions, the evidence would usually be stronger. The result is good news for V4, but we cannot say how sure it is.

The paper also names weak points. V4 sometimes misses a wish about the format. It is less good at short summaries, and its slides could look better. You can judge with your own eyes:

> [!PAPER] · Figure 13 · page 43
> [![A plan for a tea brand and a metro](/img/papers/deepseek-v4/p14-figure13.png)](/img/papers/deepseek-v4/p14-figure13.png)
>
> **What it says:** a task "which requires drafting a joint marketing proposal".
>
> **What it means:**
>
> The model made a set of slides, with a calendar and a budget.

> [!PAPER] · Figure 14 · page 56
> [![A comparison of two ways to invest](/img/papers/deepseek-v4/p14-figure14.png)](/img/papers/deepseek-v4/p14-figure14.png)
>
> **What it says:** a task "that requires comparing two regular investment strategies".
>
> **What it means:**
>
> The report has tables and charts. Only some of its pages are shown.

> [!PAPER] · Figure 15 · page 56
> [![A report about Nobel Prizes](/img/papers/deepseek-v4/p14-figure15.png)](/img/papers/deepseek-v4/p14-figure15.png)
>
> **What it says:** a task "which requires researching 2020-2025 Nobel Science Prizes".
>
> **What it means:**
>
> Here the model had to search first, then count, then write. All three examples were chosen by the authors.

## Code {§5.4.4}

> [!PAPER] · Table 8 · page 44
> [![Coding tasks from DeepSeek's own work](/img/papers/deepseek-v4/p14-table8.png)](/img/papers/deepseek-v4/p14-table8.png)
>
> **What it says:** from about 200 tasks of its own engineers, "30 tasks are retained as the evaluation set". V4-Pro-Max solves 67%.
>
> **What it means:**
>
> The tasks are real ones: new features, bugs, clean-ups. Opus 4.5 has 70%, and 73% with thinking. Opus 4.6 with thinking has 80%.

{{FIG:code|The same table in tasks. The paper prints only percentages, so these counts are ours. They hold if each of the 30 tasks counts once, as solved or not. V4-Pro-Max and Opus 4.5 are then one task apart.}}

DeepSeek also asked 85 of its own developers and researchers, who all used V4-Pro for code in their daily work. Is it ready to be their main model for code? 52% said yes, 39% leaned toward yes, and fewer than 9% said no.

These numbers do not quite fit 85 people. 52% and 39% are 44 and 33 people, and the other 8 would be 9.4%. The paper does not explain this.

The people asked also saw simple mistakes, and sometimes too much thinking. Remember who was asked: the makers of the model.

## What is still open {§6}

> [!PAPER] · §6 · page 44
> [![What the authors are not happy with](/img/papers/deepseek-v4/p14-limits.png)](/img/papers/deepseek-v4/p14-limits.png)
>
> **What it says:** many kept parts "made the architecture relatively complex". And the principles behind two training tricks "remain insufficiently understood".
>
> **What it means:**
>
> This is honest. V4 has many parts, and not all may be needed. The authors want to make the next version simpler.
>
> The two tricks fight a danger in training: the error can suddenly jump. Anticipatory Routing picks the experts with slightly older weights. SwiGLU Clamping cuts off extreme values inside the experts. Both helped in practice, but the authors do not yet fully understand why.

> [!PAPER] · §6 · page 45
> [![What comes next](/img/papers/deepseek-v4/p14-next.png)](/img/papers/deepseek-v4/p14-next.png)
>
> **What it says:** the plans include "more sparse embedding modules", "low-latency architectures" and "multimodal capabilities".
>
> **What it means:**
>
> In plain words: look up more and compute less, answer faster, and understand pictures too. The V4 of this paper reads only text.

Appendix A has the list of authors and a word of thanks. Appendix B holds Tables 9 to 14 and Figures 14 and 15, which you have just seen.

> [!TIP] Try it yourself
> A new model wins 5 of 5 comparisons. How often does a fair coin give a result that is this far from half?

<details><summary>The answer</summary>

All five heads or all five tails: $$2 \times (1/2)^5 = 1/16 \approx 6\%$$. Impressive, but still weak evidence.

</details>

> [!TAKEAWAYS]
> - In daily Chinese writing, V4-Pro clearly beats Gemini 3.1 Pro. In hard tasks it won 90 times and lost 102 times to Opus 4.5, too close to settle who is better.
> - In search, V4 beats V3.2 by 269 to 99, but 588 comparisons were ties.
> - In office work V4-Pro-Max won 53% and lost 37% against Opus 4.6 Max. The paper gives no number of judgments, so we cannot work out how easily luck could give this gap.
> - In code V4-Pro-Max solved 67% of 30 tasks. Opus 4.5 solved 70%, and Opus 4.6 with thinking 80%.
> - The authors say that the design is complex, and that two of its tricks are not yet fully understood.

## Check yourself

<details><summary>Why is 59% of 27 decisions weaker evidence than 65% of 3,067?</summary>

With few decisions, luck moves the share a lot. A coin gives 16 to 11, or a larger gap, in 44% of cases. For 1,986 to 1,081, the chance is far below one in a billion.

</details>

<details><summary>What does "63% without a loss" hide?</summary>

It adds 10% ties to 53% wins. Both numbers should be given.

</details>

<details><summary>V4 beats V3.2 in search by 269 to 99. Which number is missing in this sentence?</summary>

The 588 ties. In 61.5% of all cases neither answer was judged better.

</details>

That was the last part. You now know how V4 reads a million tokens. It makes short cards of the whole text, and keeps the newest pages in full beside them. It has many helpers, and only a few work at a time. Go back to [the front page](index.md) and look at the map again. It should look like a story now.

## The page on one map

{{MAP:part-14-real-work-and-limits}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [the open weights](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
