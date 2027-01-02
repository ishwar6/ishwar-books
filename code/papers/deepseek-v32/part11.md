---
title: "Speciale: What Happens When a Model May Think Longer"
description: "A sister model may think longer, and reaches gold-medal scores in four contests. We work out what each extra point costs and check every medal line."
part: 11
covers: "§4.2, Table 3, Table 4, Appendix D"
date: 2027-01-01
tags: [deepseek, reasoning, reinforcement-learning, olympiad, llm]
---

In July 2025, 630 of the best young mathematicians met for the International Mathematical Olympiad. Only five of them got full marks. The line for a gold medal was 35 points out of 42.

Later, a model called DeepSeek-V3.2-Speciale tried the same six problems. It scored 35. For the last problem it handed in a proof and gave itself a perfect mark. The human mark was 0.

Both halves of that story matter. What made this model so strong? And what did it get wrong in that last proof? We will find the exact step.

## What changed in Speciale {§3}

> [!PAPER] · §3 · page 6
> [![Speciale: reasoning data only, with a reduced length penalty](/img/papers/deepseek-v32/p11-recipe.png)](/img/papers/deepseek-v32/p11-recipe.png)
>
> **What it says:** Speciale "was trained exclusively on reasoning data with a reduced length penalty during RL".
>
> **What it means:**
>
> RL is reinforcement learning. The model tries, gets a score, and moves towards what scored well. Speciale had three changes:
>
> - It practised only on reasoning problems.
> - Long answers lost less of their reward. That is the smaller length penalty.
> - For proofs, it used the data and the scoring of an older model, DeepSeekMath-V2.
>
> The paper does not tell us how much each change helped.

What is a length penalty? Say a model can add one more step of reasoning before it answers. That step may make the answer better. But in training, the reward also depends on how many **tokens**, the small pieces of text, the model writes.

A right answer brings a reward, and a long answer loses some of it. So the model learns a habit: how long to think. With a large penalty it stops early, and with a small one it can think longer. The penalty exists only in training. When you use the model, a longer answer still takes more time and money.

The V3.2 paper does not tell us its penalty. A later DeepSeek paper does, and we use that one to see the idea.

> [!PAPER] DeepSeek-V4.1-Flash (2026) · Equation 9 · page 29
> [![The length penalty that a later DeepSeek paper prints](/img/papers/deepseek-v32/p11-penalty-v41.png)](/img/papers/deepseek-v32/p11-penalty-v41.png)
>
> **What it says:** "we add the length-penalty term" to the reward of each response.
>
> **What it means:**
>
> The penalty grows with the number of thinking tokens, up to a fixed maximum. We do not know if V3.2 used exactly this form. So read the next section as a model of the idea, not as DeepSeek's recipe.

### A toy: how long is best?

Let us build a small world. In it, more thinking helps a lot at first, and then less and less:

$$
P(\ell) = 0.9 - 0.8 \, e^{-\ell/s}
$$

With almost no thinking, the chance to solve a problem is 10%. With endless thinking it comes near 90%. The reward is this chance minus the penalty:

$$
R(\ell) = 0.9 - 0.8 \, e^{-\ell/s} - k \, \frac{\ell}{L}
$$

| Symbol | Meaning | Our value |
|---|---|---|
| $$\ell$$ | the number of thinking tokens | we look for the best one |
| $$P(\ell)$$, $$R(\ell)$$ | the chance to solve the problem, and the average reward | |
| $$e$$ | the number 2.718..., used for things that fade away | |
| $$s$$ | how slowly thinking pays off | 8,000 tokens |
| $$k$$ | the size of the penalty | 0.2, then smaller |
| $$L$$ | the length that costs exactly $$k$$ | 10,000 tokens |

We leave out the fixed maximum of Equation 9. The best length is where one more token brings exactly as much as it costs. For our values that is:

$$
\ell^{*} = s \, \ln \frac{0.8 \, L}{k \, s} = 8{,}000 \times \ln \frac{1}{k}
$$

Here $$\ln$$ is the natural logarithm, the opposite of $$e$$ to a power.

- For $$k = 0.1$$: $$8{,}000 \times 2.3026 \approx 18{,}421$$ tokens, and a chance of 82%.
- For $$k = 0.05$$: $$8{,}000 \times 2.9957 \approx 23{,}966$$ tokens, and a chance of 86%.

<details><summary>Where this formula comes from</summary>

At the best length, the slope of $$R$$ is zero:

$$
\frac{dR}{d\ell} = \frac{0.8}{s} e^{-\ell/s} - \frac{k}{L} = 0
$$

Move the second part to the other side, and take the logarithm:

$$
e^{-\ell/s} = \frac{k \, s}{0.8 \, L} \quad\Rightarrow\quad \ell^{*} = s \, \ln \frac{0.8 \, L}{k \, s}
$$

With our values, $$0.8 \times 10{,}000 / 8{,}000 = 1$$, and only $$1/k$$ is left. Before this point the slope is positive, and after it negative, so it is a maximum.

</details>

Each time you halve the penalty, the best answer grows by $$8{,}000 \times \ln 2 \approx 5{,}545$$ tokens. We also let a program search for the best length, without the formula:

[![Terminal: the best thinking length for four penalties, by search and by formula](/img/papers/deepseek-v32/v32_part11_penalty-run.png)](/img/papers/deepseek-v32/v32_part11_penalty-run.png)

Look at the last column. Going from 0.2 to 0.1 buys 1.44 points for each 1,000 extra tokens. From 0.1 to 0.05 it is 0.72, and from 0.05 to 0.025 only 0.36. In this toy you pay the same again and get half as much.

So a smaller penalty gives longer and better answers, at a rising price. Does the real model look like that?

> [!NOTE] What is real here
> The shape of the curve follows Appendix C of the [V4.1-Flash paper](https://arxiv.org/abs/2609.19969). All its numbers are ours, not DeepSeek's. A real model does not compute this formula when it stops. It learned a habit. And for a real model, more thinking can also do harm.

## What the longer thinking brought {§4.2}

> [!PAPER] · §4.2 · page 14
> [![Speciale reaches better results with more reasoning tokens](/img/papers/deepseek-v32/p11-more-tokens.png)](/img/papers/deepseek-v32/p11-more-tokens.png)
>
> **What it says:** Speciale "achieves superior performance by leveraging increased reasoning tokens".
>
> **What it means:**
>
> The authors link the gain to more tokens. But Speciale also had other training data, so the table cannot prove that length alone did it. They say that they did not train it specially for the two programming contests. For the proofs they did, as we saw above.

> [!PAPER] · Table 3 · page 15
> [![Table 3: accuracy and output tokens of five reasoning models](/img/papers/deepseek-v32/p11-table3.png)](/img/papers/deepseek-v32/p11-table3.png)
>
> **What it says:** "cells show accuracy and output token count (in thousands)".
>
> **What it means:**
>
> Read each cell as a pair: how good, and how long. On AIME, V3.2 gets 93.1 with 16,000 tokens. Speciale gets 96.0 with 23,000. Pass@1 is the chance that one single answer is right. It is usually measured with several answers to each question, and then averaged.

Most tables of scores hide the second number. This one shows it, so we can ask a better question: what does one extra point cost?

$$
c = \frac{n_S - n_V}{p_S - p_V}
$$

Here $$n$$ is the number of tokens for one answer and $$p$$ is the score in percent. $$S$$ stands for Speciale and $$V$$ for V3.2. The idea is ours, not the paper's, and it is the usual "extra cost for extra gain" of any purchase. For AIME:

$$
c = \frac{23{,}000 - 16{,}000}{96.0 - 93.1} = \frac{7{,}000}{2.9} \approx 2{,}414 \text{ tokens for each point}
$$

This compares two finished models. It does not promise that V3.2 gains a point if you let it write 2,414 tokens more.

> [!TIP] Try it yourself
> Take the HLE row: V3.2 has 25.1 with 21,000 tokens, Speciale 30.6 with 35,000. What does one extra point cost there? Is it cheaper or dearer than on AIME?

<details><summary>The answer</summary>

$$14{,}000 / 5.5 \approx 2{,}545$$ tokens. AIME gave 2,414. The table is rounded, so this small difference cannot show which point is really dearer.

</details>

{{FIG:tokens|Six tests of Table 3. Every line goes from V3.2 up (better) and to the right (longer) to Speciale. Gemini 3.0 Pro stands left of Speciale each time. HLE and Codeforces do not fit on this scale.}}

A second view is the cost of one *right* answer. Ask $$Q$$ questions of the same kind. On average you pay $$Q \times n$$ tokens, and $$Q \times p/100$$ answers are right. Divide, and $$Q$$ goes away:

$$
\frac{Q \, n}{Q \, p / 100} = \frac{n}{p/100}, \qquad \text{for Speciale on AIME: } \frac{23{,}000}{0.96} \approx 23{,}958
$$

[![Terminal: points gained and tokens added for the eight tests of Table 3. Below: tokens for one right answer, without Codeforces](/img/papers/deepseek-v32/v32_part11_extra-run.png)](/img/papers/deepseek-v32/v32_part11_extra-run.png)

1. **The price of a point differs.** It is 1,194 tokens on HMMT February, and 2,903 on IMOAnswerBench.
2. **Speciale always writes more.** It uses 1.4 to 2.3 times the tokens of V3.2.
3. **Gemini 3.0 Pro needs fewer tokens.** Speciale beats it on four of the eight tests, but writes more on all eight.

The table rounds its numbers, so our prices are rough. For AIME, the true value can lie anywhere from about 2,000 to 2,860.

> [!PAPER] · §4.2 and footnote 5 · page 14
> [![Token efficiency is still inferior, and V3.2 got stricter limits](/img/papers/deepseek-v32/p11-efficiency.png)](/img/papers/deepseek-v32/p11-efficiency.png)
>
> **What it says:** Speciale's token efficiency "remains significantly inferior to that of Gemini-3.0-Pro", and for the official V3.2 "we imposed stricter token constraints".
>
> **What it means:**
>
> This is why there are two models. V3.2 is the one for daily use, and it was trained to be shorter. Speciale shows what the same body can do when time matters less. Footnote 5 adds that the Chinese olympiad was tried in its English version. It also says where the problems and the code are.

**Did others see it too?** The site [MathArena](https://matharena.ai/models/deepseek_deepseek_v32_special) tested both models. On its hardest set, Apex, V3.2 got 2.08% and Speciale 9.38%. The answers grew from 43,901 to 73,369 tokens on average. But for V3.2 the site lists [a limit of 64,000 tokens](https://matharena.ai/models/deepseek_deepseek_v32_dec). So a part of the gain may come from more room to think.

## Did Speciale reach gold? {Table 4}

Speciale did not sit in the hall with the others. DeepSeek gave it the contest problems and compared its marks with the medal lines. The paper does not say who marked the proofs.

Also, the tries were counted in different ways:

| Test | What counts |
|---|---|
| seven tests of Table 3, such as AIME | the chance that one answer is right |
| Codeforces, also in Table 3 | a rating from programming contests |
| IOI, ICPC | many programs are written, a filter picks which ones to send in |
| IMO, CMO | a proof is written, checked and repaired many times |

> [!PAPER] · Table 4 · page 15
> [![Table 4: results in four contests](/img/papers/deepseek-v32/p11-table4.png)](/img/papers/deepseek-v32/p11-table4.png)
>
> **What it says:** Speciale "ranked 2nd in ICPC WF 2025 and 10th in IOI 2025".
>
> **What it means:**
>
> The IMO and the CMO ask for written proofs. The IOI and the ICPC World Finals ask for programs. In the last table, the numbers under A to L are tries: 3 means two rejected programs and then a good one.

DeepSeek put the [submitted answers](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/tree/main/assets/olympiad_cases) online. For the IMO and the CMO, we added up the marks in those files. For the IOI and the ICPC, we checked the sums of the table itself. We also checked that the files hold programs for the same ten ICPC problems.

[![Terminal: the marks in the released files, their sums, and the gold lines](/img/papers/deepseek-v32/v32_part11_medals-run.png)](/img/papers/deepseek-v32/v32_part11_medals-run.png)

All four sums are right. Now the medal lines, from the contests themselves:

| Contest | Speciale | Needed for gold | Source |
|---|---|---|---|
| IMO 2025 | 35 of 42 | 35; 72 of 630 people got gold | [official results](https://www.imo-official.org/editions/2025) |
| CMO 2025 | 102 of 126 | 78 | [a news report](https://news.qq.com/rain/a/20251201A05K5900); we found no official page |
| IOI 2025 | 492 of 600 | 438.30; 28 of 330 people got gold | [official statistics](https://stats.ioinformatics.org/olympiads/2025) |
| ICPC World Finals 2025 | 10 of 12 | the top four of 139 teams | [final scoreboard](https://www.cs.cmu.edu/~yangp/icpc/20250904WF.pdf) |

So 35 points is exactly the line: one point less, and the medal is silver. In the IOI, the ninth person had 502.78 and the tenth 491.65. With 492, Speciale fits between them, and that makes tenth place.

The ICPC place is harder to check. Two human teams solved 10 problems, and then time decides.

The contest adds the minutes until each solution, plus 20 for each rejected try before it. A program that does not compile [costs no minutes](https://docs.icpc.global/wp-content/uploads/2025/07/2025JudgingNotes.pdf). Speciale has 14 tries for 10 problems, so 4 were rejected: up to $$4 \times 20 = 80$$ minutes. The second team had 1,116 minutes in total. The paper does not give Speciale's minutes, so second place is DeepSeek's claim.

One result stands out: problem C. No university team solved it, and Speciale did.

> [!WARNING] A common mistake
> "The model won four gold medals." It reached the *score* for gold, outside the contest.

## How the answers were chosen {Appendix D}

> [!PAPER] · Appendix D · page 22
> [![500 candidates, then the 50 with the longest thinking](/img/papers/deepseek-v32/p11-ioi-method.png)](/img/papers/deepseek-v32/p11-ioi-method.png)
>
> **What it says:** "we selected the 50 samples with the longest thinking traces for final submission".
>
> **What it means:**
>
> The model did not write one program and win. It wrote 500 for each problem. The rules allow 50 tries, so a filter had to choose. No tools and no internet were used, and no answer could be longer than 128K tokens.

{{FIG:rk11_funnel|The filter for one IOI problem. Each step throws some programs out. Nobody looks at the real tests of the contest.}}

1. Write 500 programs for the problem.
2. Run each one on the sample tests from the problem text. Throw out those that fail, or are too long.
3. Let V3.2-Exp read the rest, and throw out those where the model says that it gave up.
4. Of what is left, send in the 50 with the longest thinking.

For the ICPC they wrote only 32 programs for each problem, and filtered them by the same rules. The paper does not say how many were left, or in which order they were sent.

Why the *longest* thinking? The paper gives no reason. Our guess: among programs that pass the samples, a long trace may mean that the model checked more cases. We cannot test it, because only the final answers were released.

And why so many? One reason is in the IOI rules. A problem has several parts, and for each part the best of all your programs counts. Say one program earns 30 points on the first part and 0 on the second. Another earns 0 and 70. Together they give 100.

The other reason is chance. Say one program is right with chance $$q$$. If the tries do not depend on each other, all $$m$$ fail with chance $$(1-q)^m$$. So at least one is right with chance:

$$
1 - (1 - q)^m, \qquad q = 0.02,\; m = 50: \quad 1 - 0.98^{50} \approx 0.64
$$

The 2% is our example, not a measurement. But what if the model makes the same mistake in every program? Then 50 tries are worth no more than one. More tries help when they differ.

### The proofs: write, mark, repair

A program can be run on examples. These proofs were ordinary text, so there was nothing to run. The model had to judge them by reading.

> [!PAPER] · Appendix D · page 22
> [![The generate-verify-refine loop](/img/papers/deepseek-v32/p11-proof-loop.png)](/img/papers/deepseek-v32/p11-proof-loop.png)
>
> **What it says:** the model improves its solution "until it achieves a perfect self-evaluation or hits the maximum revision cap".
>
> **What it means:**
>
> The model writes a proof, marks it, and repairs it. Then it marks it again. The process comes from [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570). That paper starts with 64 proofs and checks each of them 64 times. It goes on for up to 16 rounds. The V3.2 paper does not print the numbers for Speciale.

{{FIG:rk11_loop|The loop works only as well as the marker. On IMO problem 6 the model was sure, and wrong.}}

Now back to problem 6. In the released file, `average_automatic_rating` is 1.0. That is the average mark of the automatic checks, and 1 is the best. The human mark is 0. What went wrong?

The problem: a board has 2,025 rows and 2,025 columns. Place rectangular tiles along the grid lines, and never let two overlap. Each row and each column must keep exactly one open square. What is the smallest number of tiles?

Speciale's proof gives the columns new names, so that the open square of row 1 is in "column 1", and so on. That is allowed, because nothing moves. But later the proof says that a tile covers every column between two column numbers. That is true for places, not for names.

Say the open square of row 1 is in the third column, and that of row 2 is in the first. Now the third column is called 1, and the first is called 2. The names are neighbours, but the columns are not.

A small board shows the trap:

{{SCENE:ds_v32_columns|A board of 5 by 5 in place of 2,025 by 2,025. Each column carries the number of the row whose open square it holds. Sort the columns by these names, and one tile covers columns 1 and 2. Put them back in their places: the tile is torn, and between its halves lies an open square. A real tile cannot do that.}}

So the proof holds when the open squares really lie on one of the two diagonals, but not for every arrangement. That is an easier question, and its answer is 4,048. The [right answer](https://web.evanchen.cc/exams/IMO-2025-notes.pdf) is 2,112.

So a model that checks itself has a blind spot. We know that all its checks passed a false step. We do not know why.

## What Speciale could not do

Speciale only thinks. Its [model card](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Speciale) says that it "does not support the tool-calling functionality". So it cannot ask for a web search or a calculator in the middle of its thinking. Its special training was on reasoning data only.

DeepSeek's own service offered it only for a short time. [DeepSeek's note](https://api-docs.deepseek.com/news/news251201) of 1 December 2025 offers it "until Dec 15th, 2025, 15:59 (UTC Time)", at the same price for a token as V3.2. That is two weeks. The weights stay open for anyone to download.

> [!TAKEAWAYS]
> - A length penalty takes reward away from long answers. Make it smaller, and the model can learn to think longer.
> - Speciale gains 2.9 to 6.7 points on seven tests, for 1.4 to 2.3 times the tokens.
> - All sums of Table 4 are right, and all four results reach the score for gold.
> - The contest answers were chosen from many: 500 programs for an IOI problem, of which 50 were sent in.
> - The proof of IMO problem 6 mixed up names and places of columns, and all automatic checks passed it.

## Check yourself

<details><summary>Why does a smaller length penalty make answers longer?</summary>

In training, a long right answer now keeps more of its reward. So it pays more to think longer, when that helps to get the answer right.

</details>

<details><summary>Speciale beats V3.2 on every test of Table 3. Why not always use it?</summary>

It writes up to 2.3 times as many tokens, so you wait longer and pay more. It also cannot use tools.

</details>

<details><summary>The IOI filter never sees the real tests. What does it use?</summary>

The sample tests in the problem text, a check for giving up, and the length of the thinking.

</details>

<details><summary>Why is a perfect self-mark not a proof?</summary>

The same model writes and marks. It can miss the same mistake twice, as on IMO problem 6.

</details>

Speciale shows one way to spend more effort: think longer in one go. But it cannot use tools. V3.2 can, and it can search the web for hundreds of steps. What happens when its memory fills up? [The last page](v32-long-searches-and-limits.md) shows it.

## The page on one map

{{MAP:part-11-speciale-long-searches-and-limits}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the Speciale model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Speciale) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)

<!--PAGE
slug: v32-long-searches-and-limits
title: "Long Searches, and What V3.2 Still Could Not Do"
description: "When an agent's memory is full, forgetting everything can beat a careful summary. Figure 6 read dot by dot, a small experiment, the three limits, and the whole paper in one picture."
covers: "§4.4, Figure 6, §5"
-->

A model searches the web for an answer. It opens a page, follows a link, goes back, and tries other words. Every page stays in its context, and soon there is no room for the next one.

What should it do? It could write a summary of what it found. It could throw out the oldest results. Or it could throw out all of them and start again with only the question.

DeepSeek tested exactly these three. The winner may surprise you.

## When the window is full {§4.4}

This page is about V3.2 again, the model that can use tools. When it searches the web, it works in **steps**. In each step it calls a tool, such as a search, and reads what comes back. Everything lands in its **context window**, the text that it can see at one time. For V3.2 that is 128K tokens, or 131,072.

> [!PAPER] · §4.4 · page 16
> [![Three ways to clean up the context, and one to work in parallel](/img/papers/deepseek-v32/p11-strategies.png)](/img/papers/deepseek-v32/p11-strategies.png)
>
> **What it says:** the strategies start "when the token usage exceeds 80% of the context window length".
>
> **What it means:**
>
> They do not wait until the window is full. At 80% a simple rule cleans up, and the search goes on. The model itself does not change, and it gets no new training for this.

{{FIG:rk11_desks|The same window, just over 80% full, cleaned in three ways. The question always stays.}}

- **Summary**: write a summary of the work so far, and start again with it.
- **Discard-75%**: throw out the first 75% of the tool-call history.
- **Discard-all**: throw out the whole tool-call history, and start fresh.

The fourth way, **Parallel-fewest-step**, cleans nothing. It runs several separate searches and keeps the answer of the one that needed the fewest steps.

Say three searches end after 140, 60 and 95 steps. You take the answer of the second. But you pay for all three: $$140 + 60 + 95 = 295$$ steps.

Why the shortest? The paper gives no reason. Our guess: a search that ends quickly has often found a clear trail.

### How many steps fit?

Let us try round numbers. The rule starts at $$0.8 \times 131{,}072 \approx 104{,}858$$ tokens. Say the question takes 1,000 tokens, and each step adds 1,200. Then the room for steps lasts for:

$$
n = \frac{0.8 \, W - q}{t} = \frac{104{,}858 - 1{,}000}{1{,}200} \approx 86.5
$$

So step 87 goes over the line, and the rule cleans up. After that, a rule that frees the part $$f$$ of the room gives $$f \times n$$ more steps each time. After $$r$$ clean-ups, the window reaches 80% again at about:

$$
S_r \approx n \, (1 + f \, r)
$$

| Symbol | Meaning | Our value |
|---|---|---|
| $$W$$, $$q$$, $$t$$ | the window, the question, and what one step adds | 131,072, 1,000 and 1,200 tokens |
| $$n$$ | steps until the first clean-up | 86.5 |
| $$f$$ | the part that is freed | 1 for Discard-all, 0.75 for Discard-75% |
| $$r$$ | how many clean-ups so far | |

After two clean-ups, Discard-all reaches 80% again at about $$86.5 \times 3 = 259.5$$ steps, and Discard-75% at $$86.5 \times 2.5 = 216.25$$. Counted step by step, it is 261 and 217. Real steps are not all equally long, so this is only a feeling for the sizes. The formula is ours; the paper has none.

Watch three windows fill at the same speed:

{{SCENE:ds_v32_window|The same search with three rules, 1,200 tokens in each step. At 80% a rule cleans up: a summary leaves 9,000 tokens, Discard-75% about a quarter, and Discard-all only the question. Stop at step 87 to see the three rests side by side. After 300 steps, Discard-75% has cleaned four times and the others three times.}}

{{FIG:saw|The same search with three rules. The window fills, a rule cleans up, and it fills again. Discard-75% must clean four times where the others clean three times.}}

## Figure 6, dot by dot

The test is BrowseComp: questions whose answers are short, but very hard to find on the web.

> [!PAPER] · Figure 6 · page 17
> [![Figure 6: BrowseComp score against the number of steps, for four strategies](/img/papers/deepseek-v32/p11-figure6.png)](/img/papers/deepseek-v32/p11-figure6.png)
>
> **What it says:** "Accuracy of Browsecomp with different test-time compute expansion strategies."
>
> **What it means:**
>
> To the right are more steps, on average. Up is better: the share of right answers. Each dot is one measurement. The smooth lines only show the trend and miss some of the dots, so trust the dots.

> [!PAPER] · §4.4 · page 17
> [![The text about Figure 6](/img/papers/deepseek-v32/p11-figure6-text.png)](/img/papers/deepseek-v32/p11-figure6-text.png)
>
> **What it says:** "Summary extends the average steps to 364, achieving a performance improvement of up to 60.2." Discard-all reaches "a score of 67.6, comparable to parallel scaling while using significantly fewer steps".
>
> **What it means:**
>
> Read the first sentence with care. 60.2 is the score itself, not the gain. Without any clean-up, V3.2 scores 51.4 (see [Part 10](part-10-results.md)).

| Method | BrowseComp score | Gain over no clean-up |
|---|---|---|
| no clean-up | 51.4 | |
| Summary | 60.2 | 8.8 |
| Discard-all | 67.6 | 16.2 |

The text gives only two dots. But the figure in the PDF is a drawing, not a photo, so each dot has an exact place in the file. We measured them all against the grid lines.

[![Terminal: every dot of Figure 6, read from the PDF](/img/papers/deepseek-v32/v32_part11_fig6-run.png)](/img/papers/deepseek-v32/v32_part11_fig6-run.png)

{{FIG:fig6|All the dots of Figure 6, joined with straight lines. We read 365 and 67.7 where the text says 364 and 67.6, so small errors are possible in the other dots too.}}

Which method gets the same score with fewer steps?

- **At the end, Discard-all needs fewer steps.** It gets 67.7 with 411 steps. Parallel needs about 700 steps for 67.8, which is 1.7 times as many.
- **At the start, it does not.** With 175 steps, Parallel has 58.9. A straight line between the dots gives Discard-all about 57.5 there.
- **Parallel has the highest dot of all**: 68.5, for 874 steps.
- **Discard-75% stops early.** Its last dot is at 160 steps. The paper does not say why.
- **Summary is the weakest.** At an equal number of steps it stays below both Discard-all and Parallel from about 200 steps on.

How much does one point cost? For Discard-all, from the first dot to the last:

$$
\frac{411 - 118}{67.7 - 51.0} = \frac{293}{16.7} \approx 17.5 \text{ steps for each point}
$$

For Parallel, from 87 steps to 700, it is $$613 / 16.3 \approx 37.6$$.

> [!NOTE]
> A step is not a fixed cost. The context grows between two clean-ups and shrinks after each one. Parallel searches can run at the same time, which can shorten the wait. The figure does not show computing work, money or time, so it cannot say which method is faster or cheaper.

## Why can forgetting win?

The paper reports that Discard-all works well. It does not explain it. So we built a pretend agent to see when this can happen. No language model runs here. It is dice and a token counter.

The rules of our small world, all invented:

- An answer needs 3 clues. Each step finds a new clue with a chance of 1 in 30.
- A step adds 400 to 2,000 tokens. The question takes 1,000. After 400 steps the agent gives up.
- The three rules clean up at 80% of 131,072 tokens. "Stop" has no rule: it runs until the window is full, and then it ends.
- A summary takes 8,000 tokens, and each clue survives it with a chance of 80%.
- **World A:** every lead is good.
- **World B:** each fresh start follows a false lead with a chance of one half. On a false lead the agent finds nothing.

In world B, only Discard-all frees the agent from a false lead. We built that in. A summary carries the wrong idea along, and the newest 25% of the steps still follow it.

[![Terminal: solved questions, steps and resets for four rules in two worlds](/img/papers/deepseek-v32/v32_part11_context-run.png)](/img/papers/deepseek-v32/v32_part11_context-run.png)

{{FIG:worlds|The order turns around. With good leads, keeping notes is best. With false leads, dropping everything is best. "Stop" means no clean-up at all.}}

When every lead is good, Summary wins with 99.9%, and Discard-all comes last of the three with 97.0%. When half are false, Discard-all wins with 76.2%, and Summary gets 50.7%. It can hardly get more than half, because it never leaves a false lead. The bit above 50 is luck.

So a summary can keep a wrong idea alive. A fresh start can remove it, but it throws away good clues too.

> [!WARNING] What this test does not show
> It shows that false leads *can* make forgetting useful. We built the rules so that this could happen. Which case was more common in DeepSeek's searches? The paper does not tell us.

> [!WARNING] A common mistake
> "So a summary is always worse." The result holds for this model, this test and this way to summarise. In our world A, Summary was the best.

> [!PAPER] · §4.4 · page 17
> [![Count the real compute cost when you compare models](/img/papers/deepseek-v32/p11-compute-costs.png)](/img/papers/deepseek-v32/p11-compute-costs.png)
>
> **What it says:** "it is crucial to account for actual compute costs when benchmarking model performance".
>
> **What it means:**
>
> The same model scores 51.4 or 67.6 on the same test. Only the effort around it differs. So a score without its cost tells you half of the story.

The idea lived on. The [V4 paper](https://arxiv.org/abs/2606.19348) says that for BrowseComp it uses "the same discard-all context management strategy as DeepSeek-V3.2".

> [!TIP] Try it yourself
> Go back to our drawing of Figure 6. Find a Discard-all dot and a Parallel dot at nearly the same height. Which one needs fewer steps? Does that mean you wait less?

<details><summary>The answer</summary>

Take 67.7 and 67.8: Discard-all needs 411 steps, Parallel about 700. But the parallel searches can run at the same time. So fewer steps do not always mean a shorter wait. To compare the computing work, we would need more measurements.

</details>

## Three limits, in the paper's own words {§5}

> [!PAPER] · §5 · page 17
> [![The first limit: breadth of world knowledge](/img/papers/deepseek-v32/p11-limits-1.png)](/img/papers/deepseek-v32/p11-limits-1.png)
>
> **What it says:** "due to fewer total training FLOPs, the breadth of world knowledge in DeepSeek-V3.2 still lags behind".
>
> **What it means:**
>
> FLOPs count the arithmetic of training. Most facts come from **pretraining**, the first long reading of text. The authors say that they spent less computing on training than the makers of the closed models. They plan to spend more on pretraining.

> [!PAPER] · §5 · page 18
> [![The second and third limits: token efficiency and complex tasks](/img/papers/deepseek-v32/p11-limits-2.png)](/img/papers/deepseek-v32/p11-limits-2.png)
>
> **What it says:** "Second, token efficiency remains a challenge"; "Third, solving complex tasks is still inferior to frontier models".
>
> **What it means:**
>
> V3.2 typically needs more tokens than Gemini 3.0 Pro for the same quality. And on the hardest tasks it is still behind. They put both on their list for later work.

### Did later models fix them?

| Limit | What came later | Solved? |
|---|---|---|
| World knowledge | V4-Pro was trained on more than 32 trillion tokens. Its base model gets 55.2 on SimpleQA-Verified, a test of facts. The V3.2 base gets 28.3, and the smaller V4-Flash only 30.1. | The big base model knows much more. In other tests, after all training, V4-Pro still trails Gemini 3.1 Pro on knowledge. |
| Token efficiency | V4-Pro "demonstrates higher token efficiency than DeepSeek-V3.2" on tasks like HLE. V4.1-Flash has a setting for effort. | Better |
| Complex tasks | On reasoning tests, the V4 paper puts V4-Pro "approximately 3 to 6 months" behind the best models. For V4.1-Flash, its paper says "a performance gap remains on the most challenging tasks". | Still open |

The numbers are DeepSeek's own, from the [V4 paper](https://arxiv.org/abs/2606.19348), its [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) and the [V4.1-Flash paper](https://arxiv.org/abs/2609.19969). The US centre CAISI used other tests, and puts V4-Pro [about 8 months behind](https://www.nist.gov/news-events/news/2026/05/caisi-evaluation-deepseek-v4-pro).

> [!PAPER] DeepSeek-V4 (2026) · Figure 10 · page 41
> [![V4's figure of score against tokens, with V3.2 and Speciale in grey](/img/papers/deepseek-v32/p11-v4-figure10.png)](/img/papers/deepseek-v32/p11-v4-figure10.png)
>
> **What it says:** "HLE and Terminal Bench 2.0 performance by reasoning effort."
>
> **What it means:**
>
> Look at the left picture. The grey line is V3.2, and its last dot is Speciale: about 31 points for 35,000 tokens. Straight above it stands V4-Pro "High". We read about 34.5 points there, for nearly the same number of tokens. That is what better token efficiency looks like.

## The whole paper in one picture

{{FIG:rk11_recap|Three answers to three faults give V3.2. Speciale is a side branch.}}

That was the last section of the paper. Here is the whole paper again, in six steps.

1. **The problem.** Long text is costly to read, because each token looks at all earlier ones ([Part 1](part-1-the-big-idea.md)).
2. **Read less.** A small scorer looks at every token so far and picks up to 2,048. The costly main reading uses only those ([Part 2](part-2-the-lightning-indexer.md), and our page on [sparse attention](/writings/deepseek-5-sparse-attention-and-v3-2)). The scores stayed close, and the cost fell ([Part 5](part-5-quality-and-cost.md)).
3. **Practise more.** Much more reinforcement learning follows. Small repairs keep it stable ([Parts 6](part-6-grpo-and-the-kl-fix.md) and [7](part-7-keeping-rl-stable.md)).
4. **Practise with tools.** The model learns to think between tool calls, with real tools and in 1,827 made-up worlds ([Parts 8](part-8-thinking-with-tools.md) and [9](part-9-practice-tasks-for-agents.md)).
5. **The result.** V3.2 comes near the closed models of its time, at a low price ([Part 10](part-10-results.md)).
6. **The edge.** [Speciale](part-11-speciale-long-searches-and-limits.md) thinks longer, and a cleaned window lets a search go on. Three limits stay.

And one habit to take to the next paper. When a model gets a better score, ask what it cost: how much training, how many tokens, how many tries, how many steps?

> [!TAKEAWAYS]
> - At 80% of the window, a rule cleans up, and the search goes on.
> - Discard-all lifts BrowseComp from 51.4 to 67.6. Parallel needs about 1.7 times the steps for nearly the same score.
> - Forgetting can win when old notes carry a wrong idea. That is our explanation, not the paper's.
> - A score without its cost is half of the story.
> - The three limits: knowledge, token efficiency, and the hardest tasks. V4 improved on the first two, and hard tasks stay open.

## Check yourself

<details><summary>What stays in the window after Discard-all?</summary>

The question. All earlier tool calls and their results are gone.

</details>

<details><summary>Parallel has the highest score in Figure 6. Why does the paper still praise Discard-all?</summary>

Parallel peaks at 68.5, after 874 steps. Discard-all reaches 67.7 after only 411. Even for 67.8, Parallel needs about 700.

</details>

<details><summary>What does "a performance improvement of up to 60.2" really mean?</summary>

The score became 60.2. The gain over 51.4 is 8.8 points.

</details>

<details><summary>Why do the authors want more pretraining to close the gap in world knowledge?</summary>

Pretraining is where the model reads most of its facts. The authors blame the gap on less computing in training, so they plan to add more there.

</details>

<details><summary>What links the three answers of the paper?</summary>

Cost. Cheap reading helps both the long practice and the long agent runs.

</details>

That is the end of the series. To see where the story went next, read our pages on [V4](/writings/deepseek-6-v4-and-v4-1) and [V4.1-Flash](/writings/deepseek-one-cache-for-many-layers). To see where it began, go back to [the road to V3.2](background-the-road-to-v32.md).

## The page on one map

{{MAP:v32-long-searches-and-limits}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
