---
title: "Speculative Decoding: Several Tokens per Step, With the Same Odds"
description: "How a small model can guess ahead and a big model can check all the guesses at once, what exactly stays the same in the output, and what it buys on real hardware: speculative decoding built from scratch and measured, from 1.14x on a story to 1.89x on code."
date: 2026-09-28
tags: [inference, speculative-decoding, llm]
series: "LLM Inference from the Ground Up"
series_part: 4
motif: waves
accent: "#f5b942"
---

My test machine needs **30.9 ms** to write one token with a 3B model. Now suppose that a smaller model has already guessed the next **16 tokens**. The big model can check all 16 together in **38.2 ms**.

So if enough of the guesses are right, we save time. This is **speculative decoding**. With a small model as the guesser, the big model wrote code **1.89 times faster**. For a rewrite I tried an even cheaper trick, and copied the guesses from the prompt itself. That was **3.49 times faster**, in [an earlier run](#a-drafter-that-costs-almost-nothing-prompt-lookup). In both cases the big model decides what goes into the answer.

[Part 1](llm-inference-1-prefill-and-decode.md#the-idle-cores-can-guess) ended with the reason why this can work. In decode, the GPU reads all the weights and then does almost no arithmetic with them. Here that idle arithmetic gets a job.

{{SK:s4_map|The path of this page. The first five stops are the main idea, in order.}}

> [!TIP] The whole idea in one minute
> A **small, fast model** guesses the next few tokens. The **big model** then checks all of those guesses **in one pass**, which costs about the same as writing one token. It keeps every guess before the first one it disagrees with, and replaces that one with its own choice. Good guesses give several tokens per pass. Bad guesses cost a little time, never correctness.

## Checking is cheap, writing is not

In Part 1, writing "The capital is Paris." took one step for each token, because each word depended on the one before.

Now suppose someone **hands** the model the finished sentence and asks, "is this what you would have written?" Every word is already there. So the model reads the whole sentence at once, like a prefill. At every position it computes the word it would have picked. One pass answers the question for all the words.

**Writing** is one token after another. **Checking** is all at once. The whole method rests on that difference.

One detail matters. A model that reads a token predicts the token *after* it. So a pass that checks 16 guesses reads 17 tokens: the last token of the text, and then the guesses.

Here is the cost of such a pass, measured on Qwen2.5-3B-Instruct. It is the big model of this page, also called the **target model**.

{{FIG:pass_cost|Time for one pass of the 3B model as it reads more tokens at once. A pass over 17 tokens checks 16 guesses.}}

A pass over 17 tokens takes only about 1.2 times as long as a pass over one. The weights are read once either way.

One of the two papers that introduced the method found the same on a 70-billion-parameter model spread over many chips.

<details>
<summary>From the paper: checking a few tokens costs about as much as writing one</summary>

> [!PAPER] Chen et al. (2023), Accelerating Large Language Model Decoding with Speculative Sampling · Abstract · page 1
> [![The abstract, with the latency of parallel scoring of short continuations and is comparable to that of sampling a single token highlighted](/img/writings/llm-inference/p4-chen-abstract.png)](/img/writings/llm-inference/p4-chen-abstract.png)
>
> **What it says:** "the latency of parallel scoring of short continuations", written by a faster draft model, "is comparable to that of sampling a single token" from the large one.
>
> **What it means:** a continuation is a handful of guessed tokens. Scoring them means that the big model computes, at every position, how likely each token was. The abstract also gives the result: 2 to 2.5 times faster, with the same distribution of text.

</details>

## Draft, then verify

Someone has to make the guesses. The classic choice is a **draft model**: a much smaller model from the same family. The tokens of the two models are compared one by one, so in this form of the method both must use the same vocabulary. Here the draft is Qwen2.5-0.5B-Instruct, six times smaller than the 3B target.

Each round has three steps:

1. **Draft.** The small model writes the next $$K$$ tokens the normal way, one at a time.
2. **Verify.** The big model takes all $$K$$ guesses and runs **one** pass over them. At every position it computes which token it would have chosen.
3. **Accept.** Walk along the guesses and keep each one that matches. Stop at the first mismatch. Throw away that guess and everything after it, and use the big model's choice instead.

{{SK:s4_round|In short: a quick junior guesses four words and a careful editor reads them once. The editor keeps the words before the first mistake and corrects that one, so this single pass gives three words.}}

Look at the pass in the middle of that picture, because the check is shifted by one place. The last word of the text was `keeps`. The big model reads that word and the four guesses side by side:

| The big model reads | Its choice for the next word | The guess there | Verdict |
|---|---|---|---|
| `keeps` | `food` | `food` | keep |
| `food` | `cold` | `cold` | keep |
| `cold` | `through` | `by` | replace with `through` |
| `by` | not used | `utilizing` | drop |
| `utilizing` | not used | none | drop |

Each position sees its own word and everything before it, but never the later guesses. That is why reading `keeps` can predict `food`, and why a wrong guess cannot disturb the checks before it.

Why throw away *everything* after a mismatch? Each later guess, and the big model's opinion about it, came after the wrong word. Both answer a question that no longer exists.

If all $$K$$ guesses are right, the big model adds the token that comes after the last guess. Its pass has already computed that one, in the last row. So a round gives between 1 and $$K + 1$$ tokens.

{{SCENE:draft|Four guesses, one check. The big model reads five tokens in one pass: the last word of the text and the four guesses. Each row on the right is its choice for the next word, so compare it with the guess one row lower on the left. Green choices agree with the guess. The blue one is the big model's own word.}}

### A real round, from our run

These are the first eight rounds of an actual run with $$K = 4$$. The prompt was "Explain how a refrigerator keeps food cold". The sketch above shows round 2.

| Round | Draft guessed | Added |
|---|---|---|
| 1 | **refrigerator** ~~works by utilizing~~ | keeps |
| 2 | **food cold** ~~by utilizing~~ | through |
| 3 | **a process called refriger** | ation |
| 4 | **.** ~~Here 's a~~ | It |
| 5 | **works by using a** | cycle |
| 6 | **of** ~~heat and cold~~ | heating |
| 7 | **and cooling** ~~to transfer~~ | . |
| 8 | ~~When food is placed~~ | The |

Bold guesses were kept, and the others were dropped. The last column is the big model's own token. So round 1 gave two tokens, and round 3 gave five.

**The result:** both methods write these 23 tokens. Plain decoding takes 23 passes, about 711 ms. With guesses it takes 8 rounds, about 586 ms. That is **1.21 times faster**. (Both times are [estimates from average step times](#what-a-round-costs).)

Round 3 is the best case: five tokens for one pass. Round 8 is the worst. The first guess was wrong, so the round gave only the big model's own token, about 42 ms later than plain decoding would have. But even a bad round moves the text forward. So the big model never needs more passes than before. Only time can be lost.

<details>
<summary>From the paper: at least one new token per pass</summary>

> [!PAPER] Leviathan et al. (2023), Fast Inference from Transformers via Speculative Decoding · §2.1 · page 2
> [![The overview of the method, with evaluate all of the guesses, will produce at least one new token and it can potentially generate many new tokens highlighted](/img/writings/llm-inference/p4-leviathan-overview.png)](/img/writings/llm-inference/p4-leviathan-overview.png)
>
> **What it says:** the target model is used to "evaluate all of the guesses" in parallel. Each parallel run "will produce at least one new token", but "it can potentially generate many new tokens".
>
> **What it means:** the paper's $$M_p$$ is our big model and $$M_q$$ is the draft. Its $$\gamma$$ is our $$K$$, so "up to $$\gamma + 1$$" is the five tokens of round 3.

</details>

### Two caches to cut back

The draft model needs GPU memory for its own weights and its own [KV cache](llm-inference-2-kv-cache.md). After each round, both caches must forget the dropped guesses. It is easy to be wrong by one token here, because the draft never reads its own last guess.

In round 2 the big model read five tokens and the draft four. Two guesses were dropped, so the big model's cache loses two tokens, `by` and `utilizing`. The draft's cache loses only `by`.

In round 3 every guess was kept, so nothing is cut. But now the draft is one token behind. It starts round 4 by reading two tokens, `refriger` and `ation`.

{{SCENE:rollback|Two caches after one round. Each strip is one token in all the layers of a model: 36 in the big one, 24 in the small one. A dropped guess is cut out of every layer at once. When all four guesses are kept, the small model ends one token behind.}}

<h2 id="why-the-output-does-not-change-at-all">What stays the same</h2>

Speculative decoding is not an approximation of the big model. What stays the same depends on how the model picks its words. If it always takes the most likely token, the **text** is the same. If it picks at random, the **chances** are the same: no answer becomes more or less likely than before. Two runs can still give two different answers.

### Always the most likely token

With **greedy decoding** the reason is short. A guess is kept only if it is *the same token* the big model would have picked at that position. When a guess is wrong, the big model's own pick goes in. So every token in the output is a token the big model chose. The draft only decides how many of them come out of each pass.

### Picking at random

Most chatbots **sample**: they pick the next token at random, according to its probability. What must stay the same now is the **chance of every token**.

The old test still works: let the big model draw its own token, and keep the guess if the two agree. But two random draws often disagree, even when both models think alike. A better rule keeps far more.

Take one position and a small vocabulary of six words. The draft is badly wrong on purpose: it thinks "a" is the most likely word, but the big model prefers "the".

| Word | Big model $$p$$ | Draft $$q$$ | Kept, $$\min(p, q)$$ | Lacking, $$\max(0, p - q)$$ |
|---|---|---|---|---|
| the | 0.45 | 0.20 | 0.20 | 0.25 |
| a | 0.25 | 0.40 | 0.25 | 0 |
| this | 0.12 | 0.10 | 0.10 | 0.02 |
| one | 0.08 | 0.20 | 0.08 | 0 |
| my | 0.06 | 0.05 | 0.05 | 0.01 |
| our | 0.04 | 0.05 | 0.04 | 0 |
| **all** | 1 | 1 | **0.72** | **0.28** |

Imagine that this position comes up 100 times. The draft proposes "a" about 40 times, but the big model wants it only 25 times. So we keep 25 and refuse 15. In the same way we refuse 12 of the "one" and 1 of the "our". That leaves 28 empty places.

Now look at the words that the draft proposed too rarely. We are 25 short of "the", 2 short of "this" and 1 short of "my". Together that is 28, exactly enough. So each refused guess is replaced by "the" with chance 25/28, by "this" with 2/28, or by "my" with 1/28.

{{SK:s4_sample|In short: what the draft proposes too often is cut away, and exactly that amount goes to the words it proposed too rarely. The bars are drawn to scale.}}

The two equations say the same for a vocabulary of any size. Let $$p(x)$$ be the big model's probability for token $$x$$, and $$q(x)$$ the draft's. Both are the final chances the token is drawn with, after settings such as temperature and top-p. The first equation says how often to keep a proposed token:

$$
\text{chance to keep } x = \min\left(1,\ \frac{p(x)}{q(x)}\right)
$$

It divides how much the big model wants the token by how often the draft proposes it. For "a" that is 0.25 ÷ 0.40 = 0.625, which is 25 of the 40. For "the" the ratio is above 1. A chance cannot be larger than 1, so $$\min$$ stops it there, and "the" is always kept.

The second equation gives the chance $$p'(x)$$ that the replacement for a refused guess is $$x$$:

$$
p'(x) = \frac{\max\left(0,\ p(x) - q(x)\right)}{\sum_{y} \max\left(0,\ p(y) - q(y)\right)}
$$

The top is what token $$x$$ lacks, or zero if the draft already proposed it often enough. The bottom adds up the same quantity over every token $$y$$, so that all the chances add up to 1. For "the" it is 0.25 ÷ 0.28.

**In a whole round**, test the guesses from left to right. At the first refusal, draw the replacement and drop every later guess. If all of them pass, draw the extra token directly from the big model's chances.

### Check that it gives the right chances

First, how often is a guess kept, whatever the token is? Call that chance $$\beta$$. It is the sum of the "kept" column, 0.72 in the example:

$$
\beta = \sum_x \min\left(p(x),\ q(x)\right)
$$

The rest are refusals. Because $$p$$ adds up to 1, that rest is

$$
\begin{aligned}
1 - \beta &= \sum_x \left[\,p(x) - \min(p(x), q(x))\,\right] \\
&= \sum_x \max\left(0,\ p(x) - q(x)\right)
\end{aligned}
$$

In the example it is 0.25 + 0.02 + 0.01 = 0.28. This is also the bottom of the fraction in $$p'$$, so the two will cancel.

Now follow one token $$x$$. It can reach the output in two ways. It is proposed and kept, or another proposal is refused and $$x$$ is the replacement. The first way has the chance

$$
q(x)\,\min\left(1, \tfrac{p(x)}{q(x)}\right) = \min(p(x), q(x))
$$

If the draft never proposes $$x$$, then $$q(x) = 0$$. There is no ratio to compute, and this part is simply 0. The token can still come in as a replacement. Add the two ways:

$$
\begin{aligned}
\text{chance of } x &= \underbrace{\min(p(x), q(x))}_{\text{proposed and kept}} \\
&\quad + \underbrace{(1 - \beta)\,p'(x)}_{\text{refused, then drawn}} \\
&= \min(p(x), q(x)) \\
&\quad + \max(0,\ p(x) - q(x)) \\
&= p(x)
\end{aligned}
$$

The smaller of $$p$$ and $$q$$, plus whatever is missing up to $$p$$, is always $$p$$. For "the" it is 0.20 + 0.28 × (0.25 ÷ 0.28) = 0.45, exactly what the big model wants.

A simulation of one million tokens agrees.

{{FIG:guesses|The draft's guesses (orange) look nothing like what the big model wants (blue). After the keep-or-replace rule, the output (green) matches the big model to within 0.0006 on every word.}}

The share of kept guesses came out at **72.0%**, as $$\beta$$ predicts. The old test would keep only $$\sum_x p(x)\,q(x)$$ of them, which is 22% here. A worse draft never makes the output wrong, only slower.

### From one token to a whole answer

The proof covers one position, for any text before it. An answer is a chain of such positions, and its chance is the product of the chances along the chain:

$$
P(x_1, \ldots, x_n) = \prod_{i=1}^{n} p(x_i \mid x_1, \ldots, x_{i-1})
$$

Here $$x_i$$ is token number $$i$$ of an answer with $$n$$ tokens, and the bar means "given the tokens before it". If "The" has chance 0.6 and "cat" after "The" has chance 0.5, then the answer starts with "The cat" with chance 0.6 × 0.5 = 0.3. The chance to stop there is one more factor of the same kind. Every factor is unchanged, so the product is unchanged too.

> [!NOTE] The limit of "exactly the same"
> Checking five tokens in one pass uses slightly different floating-point operations than producing them one at a time. In 16-bit precision, two almost-tied words can therefore swap now and then.
>
> We saw exactly this. A few of our speculative outputs drifted from plain decoding after more than a hundred tokens, each time at a near-tie. The first one came at token 142, where the two top choices were only 0.125 apart in score. In BF16, a common 16-bit format, that is a single rounding step for scores between 16 and 32.
>
> We then repeated all 8 speculative runs in full 32-bit precision. All of them were identical to plain decoding, token for token. (I did not keep the logs of these two comparisons.) vLLM's documentation describes the same limit: lossless "up to the precision limits of hardware numerics."

## How many guesses pay off

More guesses per round can give more tokens. Each one also costs a step of the draft. The best number follows from two short equations.

### Tokens per pass

Let $$\alpha$$ be the **acceptance rate**: the chance that a guess is right, given that all the guesses before it were right. A guess counts only if every earlier one was right too. With $$\alpha = 0.7$$, the first guess adds 0.7 of a token on average. The second adds 0.7 × 0.7 = 0.49, and the third 0.34.

The big model's own token comes on top, and it is certain. For $$K$$ guesses, the average number of tokens $$E$$ from one pass is

$$
E = 1 + \alpha + \alpha^2 + \dots + \alpha^K = \frac{1 - \alpha^{K+1}}{1 - \alpha}
$$

Each term $$\alpha^i$$ is the chance that guess number $$i$$ is reached and right. The fraction on the right is the short form of that sum, for $$\alpha$$ below 1. With two guesses at 0.7 it gives (1 - 0.343) ÷ 0.3 = 2.19. The formula assumes that $$\alpha$$ is the same at every position. Real text has easy and hard stretches, so it is a guide and not a law.

{{FIG:expected|Average tokens per pass of the big model as the number of guesses grows. Each extra guess adds less. At 70%, going from four guesses to eight adds only 0.43 of a token.}}

At 50% you never quite reach 2 (eight guesses give 1.996), because the sum can never pass $$1 / (1 - \alpha)$$.

### What a round costs

Now the time. One round is $$K$$ draft steps and one check. As an estimate:

$$
\text{speedup} = \frac{E \cdot t_1}{K \cdot t_d + t_{K+1}}
$$

The top is the time plain decoding needs for the same $$E$$ tokens, at $$t_1$$ for each. The bottom is the time of the round: a draft step takes $$t_d$$, and the check of $$K + 1$$ tokens takes $$t_{K+1}$$.

On our machine $$t_1$$ = 30.9 ms and $$t_d$$ = 9.9 ms. A round with 4 guesses costs 4 × 9.9 + 33.7 = **73.3 ms**. That is as long as 73.3 ÷ 30.9 = 2.4 plain steps.

{{SK:s4_cost|In short: a round with four guesses pays only if it gives more than 2.4 tokens on average. The bars are drawn to scale.}}

The eight rounds from before take 8 × 73.3 = 586 ms, and 23 plain steps 23 × 30.9 = 711 ms.

Here is the test for the hardest text we tried, an original story.

| Guesses $$K$$ | Estimated round | Break-even tokens | Average tokens | Measured speedup |
|---|---|---|---|---|
| 1 | 42.6 ms | 1.38 | 1.67 | **1.14x** |
| 2 | 53.3 ms | 1.72 | 1.96 | 1.08x |
| 4 | 73.3 ms | 2.37 | 2.32 | 0.89x |
| 8 | 113.6 ms | 3.68 | 2.84 | 0.72x |

The gain is gone at four guesses. The break-even point keeps rising by about a third of a token per guess, and the average soon stops rising.

The measured speedup is lower than the estimate. At four guesses, 2.32 ÷ 2.37 gives 0.98x, but the clock says 0.89x. The estimate counts only the two models. A real loop also has other work in every round, $$h$$:

$$
\text{speedup} = \frac{E \cdot t_1}{K \cdot t_d + t_{K+1} + h}
$$

Solve it for $$h$$ with the measured speedup: 2.32 × 30.9 ÷ 0.89 - 73.3 = 7 ms. Over the four tasks, with 1, 2, 4 and 8 guesses, it comes out between about 3 and 12 ms per round. I did not measure where that time goes.

### When can it help at all?

Leviathan and others simplify the equation. They make the check exactly as long as one plain step, and call the cost of a draft step $$c = t_d / t_1$$. The speedup becomes

$$
\frac{1 - \alpha^{K+1}}{(1 - \alpha)(1 + K c)}
$$

For $$K = 1$$ this is $$(1 + \alpha) / (1 + c)$$. It is above 1 exactly when $$\alpha > c$$. **In this simple model, a drafter helps only if it is right more often than it is expensive.**

Our $$c$$ is 9.9 ÷ 30.9 = 0.32, which is a costly drafter. The real limit is a little higher, because our check of two tokens takes 32.7 ms and not 30.9. Then $$\alpha$$ must be above (9.9 + 32.7) ÷ 30.9 - 1 = 0.38, even before the extra time $$h$$. The paper pairs an 11B model with a 77M one, and there its measured $$c$$ is 0.02.

## Measured: what it really buys

I implemented the method from scratch; the code is at the end. The big model is Qwen2.5-3B-Instruct and the draft is Qwen2.5-0.5B-Instruct. Every answer has 200 tokens, with greedy decoding, for one user on an Apple M5 Pro GPU. Plain decoding ran at about 31 tokens per second.

I kept only the averages of these runs, not the raw timing logs. So I cannot give the spread between runs, or say how many answers had reached their natural end before token 200.

{{FIG:speedup|Speedup against plain decoding as the number of guesses per round grows, for four kinds of task. Follow the line at 1.0x: below it, guessing makes the model slower. The story falls below it at four guesses. Code is still getting faster at eight.}}

<details>
<summary>All the points of this figure, with the share of guesses kept</summary>

| Guesses $$K$$ | Rewrite | Code | Explanation | Story |
|---|---|---|---|---|
| 1 | 1.27x, 98% | 1.30x, 94% | 1.05x, 63% | 1.14x, 67% |
| 2 | 1.53x, 94% | 1.56x, 96% | 1.16x, 58% | 1.08x, 48% |
| 3 | 1.69x, 91% | 1.67x, 90% | 1.09x, 49% | 1.02x, 41% |
| 4 | 1.84x, 95% | 1.77x, 89% | 1.08x, 43% | 0.89x, 33% |
| 6 | 1.79x, 83% | 1.81x, 83% | 0.94x, 34% | 0.75x, 24% |
| 8 | 1.86x, 79% | 1.89x, 81% | 0.76x, 26% | 0.72x, 23% |

</details>

**There are two ways to count good guesses.** Say the draft makes four guesses. The first two are right and the third is wrong, so the fourth is thrown away without a test. We kept two of four: the **share kept** is 50%. But only three guesses were tested, and two of those passed. The **acceptance rate** $$\alpha$$ counts only tested guesses, so here it is 2 of 3, about 67%.

The table below shows the share kept, $$s$$. It gives the tokens per round directly, as long as every round makes all $$K$$ guesses:

$$
E = 1 + (K s), \quad s = \frac{\text{guesses kept}}{\text{guesses made}}
$$

For code with eight guesses that is 1 + 8 × 0.81 = 7.5 tokens.

| Task | Best K | Speedup | Guesses kept | Tokens per round |
|---|---|---|---|---|
| write a Python function | 8 | **1.89x** | 81% | 7.5 |
| rewrite a paragraph (copy with small edits) | 8 | **1.86x** | 79% | 7.3 |
| explain how a fridge works | 2 | **1.16x** | 58% | 2.2 |
| write an original story | 1 | **1.14x** | 67% | 1.7 |

**Predictable text wins big.** Code and the rewrite kept 79 to 98% of the guesses. With eight guesses on code, a round gave about twice the 3.7 tokens that it must give.

**Open text barely wins.** One or two guesses per round gave about 1.15x. At $$K = 8$$ the story ran at **0.72x**. Most guesses were thrown away, and each one still cost a draft step.

**The drafter is expensive here.** One of its steps takes about a third of a pass of the big model. The draft has six times fewer weights, but a small model's step on this machine is [mostly fixed overhead](llm-inference-1-prefill-and-decode.md#check-it-against-the-clock). Even if every guess were right, eight guesses could give at most 9 × 30.9 ÷ 113.6 = 2.4x here. The published 2x to 3x results come from a much cheaper drafter beside a much larger model.

<details>
<summary>Research notes: from the share kept to the acceptance rate</summary>

A guess after a mistake is thrown away without a test. So the share kept tends to fall as $$K$$ grows, even when the draft is just as good. The sum from above connects the two:

$$
s = \frac{E - 1}{K} = \frac{\alpha + \alpha^2 + \dots + \alpha^K}{K}
$$

For the story, the share fell from 67% at one guess to 23% at eight. Solve the equation for $$\alpha$$ and it stays between 0.60 and 0.67 for 1, 2, 4 and 8 guesses. So most of the fall is wasted work, not a worse draft. For code, eight guesses give an $$\alpha$$ of about 0.95.

A single $$\alpha$$ is still a simplification. The exact form gives each place in the round its own chance:

$$
\begin{aligned}
E = 1 &+ \alpha_1 + \alpha_1 \alpha_2 + \dots \\
&+ \alpha_1 \alpha_2 \cdots \alpha_K
\end{aligned}
$$

Here $$\alpha_i$$ is the chance that guess $$i$$ is right when it is reached. In our eight fridge rounds the first guess was right 7 times out of 8. The second was right in 4 of those 7, the third in 2 of those 4, and the fourth in both. That gives $$E$$ = 1 + 7/8 + 4/8 + 2/8 + 2/8 = 2.875, which is 23 tokens in 8 rounds.

</details>

### When it helps, and when it hurts

Speculative decoding spends **idle compute** to save **steps**. It needs both good guesses and compute to spare.

| It helps when | It hurts or does nothing when |
|---|---|
| the text is predictable (code, structured output, copying from the input) | the text is open-ended and creative, so few guesses are kept |
| the GPU is lightly loaded, with compute to spare | the GPU already runs [a large batch](llm-inference-1-prefill-and-decode.md#the-fix-write-many-answers-in-one-step), which uses that compute |
| the big model is slow relative to the drafter | the drafter is expensive relative to the big model |
| you care about latency for one user | you care only about total throughput, and the batch is already large |

{{SK:s4_when|In short: with the same machine and drafter, the text alone decides between almost twice as fast and slower than plain decoding.}}

The other limit is the load. A batch of 64 users with 4 guesses each sends 320 tokens through every pass instead of 64. The cores that sat idle for one user are then close to their limit, and every dropped guess takes work away from another user.

How fast the gain shrinks depends on the drafter. The EAGLE-3 paper shows the total tokens per second of an 8B model on one H100, compared with plain decoding, at three guesses per round. EAGLE and EAGLE-3 are two of the [better drafters](#better-drafters) below.

| Users in the batch | EAGLE | EAGLE-3 |
|---|---|---|
| 2 | 1.40x | 1.81x |
| 16 | 1.02x | 1.48x |
| 24 | 0.93x | 1.39x |
| 64 | 0.99x | 1.38x |

At 16 users the gain of the older drafter has shrunk to 2%, and at 24 users it is 7% slower than plain decoding. The better one still gains 38% at 64. So measure at the load you expect.

**That is the main idea.** The rest of this page is about cheaper and better guesses, and about the settings in a real server.

## A drafter that costs almost nothing: prompt lookup

In a lot of real work the answer **copies from the prompt**: summarising a document, answering questions about it, editing code, rewriting text. There, a good guess for the next word is the word that followed the last time this phrase appeared.

**Prompt lookup decoding** (Saxena, 2023) does exactly that. It takes the last few tokens written and searches the prompt and the answer so far for the same sequence. Then it proposes whatever followed. If there is no match, the big model writes one token the normal way, and the search tries again after it. There is no second model, so there are no extra weights and no second cache in GPU memory. The only cost is a text search.

{{SK:s4_lookup|An example. The answer has just reached "the old harbour". The same words are in the prompt, followed by "town sleeps in winter", so those four words become the guesses.}}

In the rewrite task, the answer is the prompt's paragraph with a few words changed. There, prompt lookup was the **fastest method on this page**: **3.49x** with 8 guesses per round, and 2.70x with 4. The draft model reached 1.86x on the same task. In the speedup equation, a lookup makes $$t_d$$ almost zero, so a round costs little more than one plain step.

On code it gave 1.23x, which cuts the time by about 19%. On the explanation and the story it was slightly **slower** than plain decoding (0.93x and 0.97x). There is little to copy there, and a match that then continues differently still costs a longer check. So try it when the answer repeats the prompt, or repeats its own earlier text, as code often does.

> [!NOTE] About these numbers
> All the prompt lookup speeds here come from an earlier run whose log was not kept. Read them as a guide.

## Better drafters

Newer methods look for guesses that are both cheaper and more often right. They share one trick. A separate draft model starts from the raw text. These drafters start from what the big model has already computed. Inside the big model, each layer turns the text so far into a list of numbers, its **features**. A small network that reads those numbers can guess well, because most of the work is done.

| Drafter | Where the guesses come from | What its paper reports |
|---|---|---|
| **Medusa** (Cai et al., 2024) | a few extra output layers ("heads") on the big model, one for each position ahead | over 2.2x with the original model frozen |
| **EAGLE** (Li et al., 2024) | a small network that predicts the big model's next features, and from them the next token | 2.7x to 3.5x on LLaMA2-Chat 70B |
| **EAGLE-3** (Li et al., 2025) | a small network that predicts the next token directly, from features of several layers | up to 6.5x |
| **Multi-token prediction** | extra layers that are trained together with the model | depends on the model |

Medusa and EAGLE can also check a **tree** of guesses instead of one line. The drafter proposes two or three candidates for a position, and different words after each of them. One pass checks all the branches, because each guess is allowed to see only the words on its own branch. With greedy decoding, the branch that agrees longest with the big model is kept.

Sampling needs a more careful rule, so that a word does not gain chance by being on two branches. EAGLE has such a rule. Medusa also offers a looser one that is faster but no longer exact.

## Turning it on in vLLM

vLLM has these methods built in: a draft model, EAGLE, multi-token prediction and prompt lookup, which it calls n-gram. Medusa is no longer in its list of methods. The commands below are for a server GPU. My measurements above come from my own loop, not from vLLM.

A draft model looks like this:

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct \
  --speculative-config '{"method": "draft_model", "model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 4}'
```

and prompt lookup like this:

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 3}'
```

`num_speculative_tokens` is our $$K$$. Start small and measure.

One default differs from the sampling rule above. In vLLM, a draft model proposes its most likely token, even when the request samples. A guess is then kept only if the big model's own random draw is the same token. That is the old test, and it is still exact. Set `draft_sample_method` to `probabilistic` to use the rule with $$p/q$$. It needs extra memory for the draft's probabilities.

> [!TIP] In production
> Let the number of guesses follow the load. vLLM's dynamic speculative decoding takes a list of ranges in `num_speculative_tokens_per_batch_size`. The EAGLE example in its documentation uses 3 guesses up to 64 requests at once, 1 guess up to 128, and none above that. It is tested with EAGLE, EAGLE-3 and DFlash only, so check that your method works with it.

## Summary

- **Checking** many tokens costs about the same as writing one: 38.2 ms for 16 guesses here, against 30.9 ms for a plain step.
- A cheap drafter guesses $$K$$ tokens and the big model checks them in one pass. It keeps the ones before the first mistake and adds its own next token.
- **The odds stay the same.** With greedy decoding, every kept token is the big model's own choice. With sampling, a guess is kept with chance $$\min(1, p/q)$$, and a refused one is drawn again from $$\max(0, p - q)$$. That gives back the big model's chances, not the same text twice.
- One pass gives $$(1 - \alpha^{K+1}) / (1 - \alpha)$$ tokens on average. A round pays only if that is more than its time in plain steps, which was 2.4 for four guesses here.
- Measured: **1.89x** on code, and **3.49x** with prompt lookup on a rewrite (an earlier run, log not kept). On open text it reached only about **1.15x**, and with too many guesses it was slower than plain decoding.
- It is mainly a **latency** tool: best at low load, on predictable text, with a cheap drafter.

<details>
<summary>Speculative decoding from scratch (greedy)</summary>

```python
"""Greedy speculative decoding with a draft model, from scratch.
target: the big model, draft: a small model with the same tokenizer (e.g. Qwen2.5-3B and 0.5B).
eos: the ids that end an answer; with the default, it always writes max_new tokens.
Tested with transformers 5.18. Newer versions rename the argument past_key_values to cache."""
import torch
from transformers import DynamicCache

@torch.inference_mode()
def run(model, ids, cache):
    return model(input_ids=torch.tensor([ids], device=model.device), past_key_values=cache).logits[0]

def cut_back(cache, keep):
    extra = cache.get_seq_length() - keep
    if extra > 0:
        cache.crop(-extra)                                    # drop the notes of the last `extra` tokens

@torch.inference_mode()
def speculative(target, draft, prompt, k=4, max_new=200, eos=()):
    tcache, dcache = DynamicCache(config=target.config), DynamicCache(config=draft.config)
    out = [int(run(target, prompt, tcache)[-1].argmax())]    # prefill: the first token is the target's
    run(draft, prompt, dcache)
    while len(out) < max_new and out[-1] not in eos:
        committed = prompt + out                              # out[-1] is not in the target's cache yet
        # 1. the draft guesses k tokens, one at a time
        guesses, x = [], committed[dcache.get_seq_length():]
        for _ in range(k):
            g = int(run(draft, x, dcache)[-1].argmax())
            guesses.append(g)
            x = [g]
        # 2. the target checks every guess in ONE pass: preds[i] is its choice after position i
        preds = run(target, [out[-1]] + guesses, tcache).argmax(-1).tolist()
        # 3. keep guesses while they match, then take the target's own token
        n = 0
        while n < k and guesses[n] == preds[n]:
            n += 1
        keep = len(prompt) + len(out) + n                     # roll both caches back past rejected guesses
        cut_back(tcache, keep)
        cut_back(dcache, keep)
        new = guesses[:n] + [preds[n]]
        end = next((i for i, t in enumerate(new) if t in eos), None)
        if end is not None:                                   # the answer can end inside a round
            new = new[:end + 1]
        out += new
    return out[:max_new]
```

Plain greedy decoding with the target alone produces exactly the same tokens (up to floating-point ties), one per pass. Only the number of target passes differs.

</details>

## References

1. Y. Leviathan, M. Kalman, Y. Matias. [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192). ICML 2023. (2x to 3x on T5-XXL "with identical outputs"; the speedup rule is its Theorem 3.8.)
2. C. Chen et al. [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318). 2023. (2x to 2.5x on Chinchilla 70B, preserving the target distribution "within hardware numerics.")
3. T. Cai et al. [*Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*](https://arxiv.org/abs/2401.10774). 2024.
4. Y. Li et al. [*EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*](https://arxiv.org/abs/2401.15077). 2024.
5. Y. Li et al. [*EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*](https://arxiv.org/abs/2503.01840). 2025.
6. A. Saxena. [*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding). 2023.
7. vLLM documentation: [Speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/), [dynamic speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/). Read in December 2026.
