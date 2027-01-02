---
title: "Results: How to Read a Score"
description: "The big tables of the DeepSeek-V4 paper, read with care: where it wins, where it does not, when a gap is less than one question, and what the thinking modes bring."
part: 13
covers: "§5.3 with Tables 6 and 7 and Figures 8, 9 and 10"
date: 2027-01-01
tags: [deepseek, benchmarks, evaluation, long-context, llm]
---

Two models take a test with 198 questions. The table says 90.1% for one and 90.5% for the other. Who is better?

Do the sum: 0.4% of 198 is 0.8. So the gap is worth less than one question. Keep these two scores in mind. We will meet them in the table.

## The big table {§5.3.2}

> [!PAPER] · Table 6 · page 38
> [![V4-Pro against five other models](/img/papers/deepseek-v4/p13-table6.png)](/img/papers/deepseek-v4/p13-table6.png)
>
> **What it says:** this is the "Comparison between DeepSeek-V4-Pro-Max and closed/open source models". By the caption, bold is best and underlined is second.
>
> **What it means:**
>
> The first three columns are closed models, the last three are open ones. V4-Pro is on the right. A dash means that the paper gives no score. Some services were too busy to answer all questions. One small slip: in SWE Multilingual, the 76.2 of V4-Pro is underlined too, although it is third.

Do not read all 132 places. Count first:

{{FIG:best|V4-Pro has the best score in 3 tests: LiveCodeBench, Codeforces and Apex Shortlist.}}

So the closed models lead in 17 of 22 tests. Among the three open models, the picture is different. V4-Pro is best in 15 of the 19 tests where at least one open rival has a score. Where both have one, it is best in 13 of 17.

> [!PAPER] · §5.3.2 · page 38
> [![Knowledge](/img/papers/deepseek-v4/p13-knowledge.png)](/img/papers/deepseek-v4/p13-knowledge.png)
>
> **What it says:** V4-Pro "significantly outperforms all existing open-source baselines" in one test of facts. But it "currently trails the leading proprietary model". And it "marginally outperforms Kimi and GLM" in three others.
>
> **What it means:**
>
> SimpleQA Verified asks for plain facts. V4-Pro has 57.9, the next open model 38.1, and Gemini 75.6. These are large gaps, in both directions.

Now look at the last claim. In GPQA, the table says 90.1 for V4-Pro and 90.5 for K2.6. So here V4-Pro is *not* ahead. It leads K2.6 in the other two tests, and on average over the three. Read the sentence as a summary, not as a win in each test.

## When is a gap real?

Many scores are a share of right answers. With few questions, luck plays a part. A simple rule gives a rough size of this luck, for one score:

$$
\text{margin} = 1.96 \times \sqrt{\frac{p \, (1 - p)}{n}}
$$

Here $$p$$ is the share of right answers and $$n$$ the number of questions. Why this form? We imagine that each question is drawn by chance, and that no question depends on another. One question gives 1 with chance $$p$$ and 0 otherwise. Its variance, a measure of spread, is $$p(1 - p)$$.

The mean of $$n$$ questions has a variance $$n$$ times smaller, and the root turns it back into a share. We do not know the true $$p$$, so we put in the measured one. With the factor 1.96, the margin covers the true value in about 95% of cases, if there are enough right and wrong answers. With few questions, or a score near 0% or 100%, the rule can be far off.

**By hand**, for our two models. GPQA Diamond has 198 questions:

$$
1.96 \times \sqrt{\frac{0.901 \times 0.099}{198}} \approx 1.96 \times 0.0212 \approx 0.042
$$

So in this simple model, with one right or wrong answer for each question, the margin of each score is about 4 points. That is ten times the gap of 0.4. The paper does not say enough to work out the real margin. From the table alone, we cannot say who is better.

The two scores themselves show that the model is too simple. Out of 198, 178 right answers give 89.9%, 179 give 90.4% and 180 give 90.9%. So neither 90.1% nor 90.5% can come from one answer for each question. They may be averages over several tries.

{{FIG:rk13_margin|The boxes show the margin of each score alone, in our simple model. The gap between the two scores is tiny beside them.}}

We did the same for two more pairs, and for the contest that comes next:

[![Terminal: best scores, small gaps and the coding contest](/img/papers/deepseek-v4/v4_part13_read-run.png)](/img/papers/deepseek-v4/v4_part13_read-run.png)

SWE Verified has 500 tasks. There, the gap between 80.6 and 80.8 is worth one task. It does not mean that one model solved exactly one task more. Published scores can be averages: for Opus 4.6, [Anthropic averaged 25 runs](https://www.anthropic.com/news/claude-opus-4-6).

For HLE we count only the 2,158 questions without a picture. The 36.4 of K2.6 is its score on these, says [its model card](https://huggingface.co/moonshotai/Kimi-K2.6). The paper does not say which questions V4 got. So the 28 questions in our output are right only if V4 got the same ones.

> [!WARNING] What this test does not show
> The margin belongs to one score, not to the gap between two. It is also a simple model, not the measured uncertainty of these scores. If both models answer the same questions, a comparison question by question can be much sharper. For that we would need the single answers, and the paper does not give them. Real questions are also not a random draw.

## How a model gets a contest rating {§5.3.1}

Two lines of the table are ratings and not percentages: Codeforces, with 3,206 for V4-Pro, and GDPval-AA, with 1,554. Take the first. Codeforces holds programming contests, and people can earn a rating there. How does a model get one?

> [!PAPER] · §5.3.1 · page 36
> [![How the contest rating is made](/img/papers/deepseek-v4/p13-elo.png)](/img/papers/deepseek-v4/p13-elo.png)
>
> **What it says:** the test has "14 Codeforces Division 1 contests comprising 114 problems". For each problem there are "32 candidate solutions", and 10 are drawn. A solved problem gets the "median score of human participants" with the same number of failed tries.
>
> **What it means:**
>
> The ten solutions are handed in one after the other, in a random order. Say the first three are wrong and the fourth is right. Then the model gets the middle score of the people who also failed three times first. So the order matters.
>
> The points of all problems are added up. The sum gives a place among the real people of that contest, and the place gives a rating. This is averaged over all possible draws and orders, and then over the 14 contests. The model did not take part in a live contest.

{{FIG:rk13_tries|The first right try counts. The number of wrong tries before it decides which people the model is compared with.}}

**By hand.** Let 4 of the 32 solutions be right. What is the chance that at least one is among the 10?

Write $$\binom{32}{10}$$ for the number of ways to draw 10 solutions from 32. In $$\binom{28}{10}$$ of them, all 10 come from the 28 wrong ones. So the fraction is the chance to miss all four:

$$
1 - \frac{\binom{28}{10}}{\binom{32}{10}} \approx 1 - 0.203 \approx 80\%
$$

So with only 4 right solutions in a pool of 32, about 80% of the draws solve the problem.

And how many wrong tries come first? Put all 32 in a random order and hand in the first ten. Say that exactly $$k$$ wrong ones come before the first right one. The other three right ones can then stand in any of the $$31 - k$$ places after it. That makes $$\binom{31-k}{3}$$ ways. Weight each $$k$$ from 0 to 9 by its number of ways:

$$
\frac{\sum_{k=0}^{9} k \binom{31-k}{3}}{\sum_{k=0}^{9} \binom{31-k}{3}} = \frac{101{,}892}{28{,}645} \approx 3.6
$$

So in the draws that solve the problem, 3.6 wrong tries come before the right one on average.

In Section 5.3.2, the paper says that V4-Pro-Max "currently ranks 23rd among human candidates" on the Codeforces list. Remember what is behind this number: ten tries for each problem, and no clock that we are told about.

## How much does thinking help? {§5.3.2}

> [!PAPER] · Table 7 · page 39
> [![Two sizes and three modes](/img/papers/deepseek-v4/p13-table7.png)](/img/papers/deepseek-v4/p13-table7.png)
>
> **What it says:** a "Comparison among different sizes and modes of DeepSeek-V4 series".
>
> **What it means:**
>
> Left is Flash, right is Pro. For each, the three columns are the modes from [Part 10](part-10-specialists-and-habits.md): no thinking, High and Max.

{{FIG:think|V4-Pro in three tests. Here the first step is the larger one. In other tests it is not.}}

In the maths contest HMMT, V4-Pro goes from 31.7 to 94.0 when it may think. Max adds only 1.2 more. In SWE Verified, where the model repairs programs with tools, thinking brings much less: 73.6 to 79.4. For Pro, facts are the other way round. In SimpleQA Verified, High adds only 1.2, and Max adds 11.7. Flash gains a little more from High there: 5.8, and then 5.2 from Max.

The modes differ in more than the length of thinking. They may also use different amounts of text: 8K, 128K and 384K tokens in the tests of knowledge and reasoning. And V4-Pro at Max got a longer instruction for maths. So the table compares whole settings.

The same table compares the sizes. At Max, Pro is far ahead in facts: 57.9 against 34.1 in SimpleQA Verified. In reasoning, Flash comes close: 94.8 against 95.2 in HMMT. Max helps Flash with facts too, from 23.1 without thinking to 34.1. But even then it stays below Pro without thinking, which has 45.0. The authors expected this: more weights can hold more knowledge.

> [!PAPER] · Figure 10 · page 41
> [![Score against tokens](/img/papers/deepseek-v4/p13-figure10.png)](/img/papers/deepseek-v4/p13-figure10.png)
>
> **What it says:** two tests, "HLE and Terminal Bench 2.0 performance by reasoning effort".
>
> **What it means:**
>
> To the right means more tokens, and up means better. A good model is high and far to the left.
>
> Look at HLE near 35,000 tokens. There V4-Pro at High has 34.5, and V3.2-Speciale has 30.6. Speciale is a special version of V3.2 for hard thinking. At fewer tokens, near 20,000, the line of V3.2 is the higher one. But V4-Pro has no point of its own there.

## A million tokens, tested {§5.3.2}

The title of the paper promises a million tokens. Does the model still find things in such a long text?

> [!PAPER] · Figure 9 · page 40
> [![Finding things in longer and longer texts](/img/papers/deepseek-v4/p13-figure9.png)](/img/papers/deepseek-v4/p13-figure9.png)
>
> **What it says:** "DeepSeek-V4 series performance on the MRCR task", from 8 thousand to a million tokens.
>
> **What it means:**
>
> In this test, the same request stands eight times in a long talk, each time with another answer. The model must repeat one of these answers, for example the third, and put a given code in front. The score says how well the text matches. A 1 is perfect, and without the code it is 0. [The makers of the test](https://huggingface.co/datasets/openai/mrcr) explain the rules.

> [!PAPER] · §5.3.2 · page 39
> [![Stable up to 128K](/img/papers/deepseek-v4/p13-context.png)](/img/papers/deepseek-v4/p13-context.png)
>
> **What it says:** V4-Pro beats Gemini 3.1 Pro in this test but "remains behind" Opus 4.6. The score "remains highly stable within a 128K context window".
>
> **What it means:**
>
> Up to 128 thousand tokens, V4-Pro stays between 0.85 and 0.94. Then it falls: 0.82, 0.66, and 0.59 for the longest texts, up to a million. So a million tokens fit in, but the model repeats the right passage less well.

> [!NOTE]
> Table 6 gives 83.5 for "MRCR 1M". The last point in Figure 9 is 0.59, which would be 59. In the original test, it stands for all texts from 524,289 to 1,048,576 tokens, answer included. The mean of all eight points is 82.25, close to 83.5 but not equal. Rounding cannot explain the rest. The paper does not say how the 83.5 was made.

## Proofs that a machine checks {§5.3.2}

> [!PAPER] · Figure 8 · page 40
> [![Formal proofs](/img/papers/deepseek-v4/p13-figure8.png)](/img/papers/deepseek-v4/p13-figure8.png)
>
> **What it says:** "Formal reasoning under practical and frontier regimes". On the right, V4 "reaches a proof-perfect 120/120".
>
> **What it means:**
>
> The proofs are written in Lean, a language in which a small program can check every step of a proof. There is no judge to persuade. In both settings, a proof counts only if a strict checking program, Comparator, accepts it.
>
> Left is the lighter setting. Flash at Max solves 81% of 200 problems. "Pass@8" means that a problem counts if at least one of eight tries works. Right is the Putnam contest of 2025, with very much computing. It has 12 problems with 10 points each, so 120 points are the full score.

The left side is easier to compare, because all models had the same problems. But DeepSeek used another search tool than the original test, and the paper does not say that all had equal computing. On the right, another system also has 120 of 120 points.

> [!TIP] Try it yourself
> A test has 100 questions, and a model gets 80% right. How large is the margin? Is a rival with 84% clearly better?

<details><summary>The answer</summary>

$$1.96 \times \sqrt{0.8 \times 0.2 / 100} = 1.96 \times 0.04 \approx 0.078$$, so about 7.8 points. From these two scores alone, the rival is not clearly better. Answers to the single questions could tell more.

</details>

> [!TAKEAWAYS]
> - V4-Pro leads the open models in 15 of 19 tests, and in 13 of the 17 where all three have a score. The closed models lead in 17 of 22.
> - Its best fields are code and maths. In plain facts it is far ahead of open models.
> - Always ask how many questions a test has. A gap of 0.4 can be less than one question.
> - The thinking modes bring the largest gains in maths, mostly with High. In SimpleQA Verified, Pro gains more from Max, and Flash slightly more from High.
> - A million tokens fit in, but beyond 128 thousand the model repeats the right passage less well.

## Check yourself

<details><summary>In GPQA, K2.6 has 90.5 and V4-Pro 90.1. What can you conclude?</summary>

From the table alone, not who is better. The gap is worth less than one question, and in our simple model the margin of each score is about 4 points. A comparison question by question could tell more.

</details>

<details><summary>Both models run at Max. In which percentage score is Flash furthest behind Pro?</summary>

In SimpleQA Verified, the test of plain facts: 34.1 against 57.9. The authors point to the size: more weights can hold more knowledge.

</details>

<details><summary>Why does the order of the ten tries matter in the contest?</summary>

The number of wrong tries before the first right one decides the points. The model gets the middle score of the people who failed equally often.

</details>

Tests are one thing, and daily work is another. [Part 14](part-14-real-work-and-limits.md) looks at writing, search and office work, and at what the authors leave open.

## The page on one map

{{MAP:part-13-results}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [GPQA, whose Diamond part has 198 questions](https://arxiv.org/abs/2311.12022) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
