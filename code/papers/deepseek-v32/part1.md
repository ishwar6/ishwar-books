---
title: "The Big Idea: Read Less, Practise More"
description: "What DeepSeek-V3.2 set out to fix, in the paper's own words, and a test on a small real model: does it need to read every earlier word?"
part: 1
covers: "Title, Abstract, Figure 1, §1"
date: 2027-01-01
tags: [deepseek, sparse-attention, reinforcement-learning, agents, llm]
---

Think of a student in an open-book exam. Before writing each word of the answer, this student reads the whole book again, from page one. The answers are good, but the exam never ends.

A language model works like that student. DeepSeek-V3.2 is about teaching it to open the book at the right page. Each piece below shows the lines of the paper, then explains them.

## The title {§Title}

> [!PAPER] · Title · page 1
> [![The title of the paper](/img/papers/deepseek-v32/p1-title.png)](/img/papers/deepseek-v32/p1-title.png)
>
> **What it says:** "Pushing the Frontier of Open Large Language Models."
>
> **What it means:**
>
> "Open" means that you can download the model and run it yourself. The best models of 2025 were mostly closed: you could use them online, but you could not download them. The title promises to bring an open model close to those.

The model appeared in December 2025. It starts from DeepSeek-V3.1-Terminus, which builds on the design of [DeepSeek-V3](/writings/deepseek-2-the-v3-architecture). It practises with GRPO, the method of [DeepSeek-R1](/papers/deepseek-r1). You do not need to read those first. The new part is how the model looks back through a text.

## Four words that you need

> [!DEFINITION] Token
> A piece of text that a model reads as one unit: a short word, or part of a longer one. "teapot" can be two tokens, " te" and "apot".

> [!DEFINITION] Pre-training and post-training
> First a model learns from a huge collection of text. This is **pre-training**. Later it practises special tasks and learns from feedback. This is **post-training**.

> [!DEFINITION] Reinforcement learning (RL)
> Practice with a score. The model tries a task, gets a mark, and makes its good tries more likely.

> [!DEFINITION] Agent
> A model that does more than talk. It calls tools, such as a search engine or a terminal, reads the result, and decides what to do next.

## Three problems {§1}

> [!PAPER] · §1 · page 2
> [![Three critical deficiencies of open models](/img/papers/deepseek-v32/p1-three-problems.png)](/img/papers/deepseek-v32/p1-three-problems.png)
>
> **What it says:** Open models have "three critical deficiencies": attention that "severely constrains efficiency for long sequences", "insufficient computational investment during the post-training phase", and weak "generalization and instruction-following" as agents.
>
> **What it means:**
>
> Picture our student again. First, the student rereads everything, so long books take too long. Second, the student read a whole library but did few practice exams. Third, the student is good on paper but lost in a real workshop, with real tools.
>
> One task shows how the three are linked. A model must repair a Python program. It reads the code, changes it, runs the tests and reads the errors. Each try adds more text, so looking back costs more and more. Cheaper reading pays for more practice.

## Three answers {§1}

> [!PAPER] · §1 · page 2
> [![The three answers of the paper: DSA, a stable RL protocol, and a pipeline of tool tasks](/img/papers/deepseek-v32/p1-three-answers.png)](/img/papers/deepseek-v32/p1-three-answers.png)
>
> **What it says:** "we first introduce DSA". Then a "stable and scalable RL protocol" with a budget "exceeding 10% of the pre-training cost". Then "over 1,800 distinct environments and 85,000 complex prompts".
>
> **What it means:**
>
> There is one answer for each problem. DSA, or DeepSeek Sparse Attention, lets each token read only a few chosen tokens. The RL protocol is a set of rules that keeps long practice from going wrong. An environment is a practice world where the model must use tools to finish a task.
>
> The paper gives the practice budget only as a share, "exceeding 10%". It does not give the cost in dollars or GPU hours.

{{FIG:map|Each row is one problem, the paper's answer to it, and the parts of this series that explain it.}}

The rest of this page looks at the first row, because cheaper reading helps the other two.

## Why long texts cost so much

To predict the next token, the model looks at the tokens that it has seen so far. Some matter more than others. **Attention** gives each of them a share, and all the shares add up to 100%. [The Transformer series](/papers/transformer/part-3-attention) builds it from zero.

Let us count the looks. At each place, we count the current token and every earlier one. Token 1 looks only at itself. Token 2 looks at two tokens, token 3 at three, and so on.

{{FIG:rk1_double|Each square is one pair: a token, and a token that it reads. Twice the tokens make a staircase twice as wide and twice as tall.}}

For 4 tokens, we must add 1 + 2 + 3 + 4. There is a trick: write the sum twice, the second time backwards.

```text
1 + 2 + 3 + 4
4 + 3 + 2 + 1
-------------
5 + 5 + 5 + 5 = 20
```

That is two staircases, so one staircase is $$20 / 2 = 10$$. For a text of $$L$$ tokens, the same trick gives $$L$$ columns of $$L + 1$$, divided by 2:

$$
\text{pairs}(L) = 1 + 2 + \dots + L = \frac{L\,(L+1)}{2}
$$

Here $$L$$ is the number of tokens. With $$L = 8$$: $$8 \times 9 / 2 = 36$$.

Now add one rule: a token may read at most $$k$$ tokens. With $$k = 2$$ and 8 tokens, the first token reads 1 and the other seven read 2 each. That makes $$1 + 7 \times 2 = 15$$ pairs, not 36.

{{FIG:rk1_limit|The same 8 tokens, but each may read only two. We picked the two at random here. How to pick them well is the question of this series.}}

For a text longer than $$k$$, the count is:

$$
\text{pairs}(L, k) = kL - \frac{k\,(k-1)}{2}
$$

Every token reads $$k$$, so start with $$kL$$. The first few tokens have less than $$k$$ to read, so take away what they miss. With $$L = 8$$ and $$k = 2$$: $$16 - 1 = 15$$.

> [!TIP] Try it yourself
> Run this. You should get 36 and 15. Then set `k = L`. What do you expect to see?
>
> ```python
> L, k = 8, 2
> full = L * (L + 1) // 2                          # token 1 reads 1, token 2 reads 2, ...
> few = sum(min(t, k) for t in range(1, L + 1))    # never more than k
> print(full, few)
> ```

The paper uses $$k = 2{,}048$$. For real lengths, the same two lines give:

{{FIG:pairs|At 131,072 tokens, full attention compares 8.59 billion pairs. With at most 2,048 tokens each, it is 0.27 billion, 32 times fewer.}}

> [!NOTE]
> This is the count for a whole text. A model that writes keeps its earlier work in a store, the **cache**. So one new token costs $$L$$ looks, not the whole staircase. Add up all the tokens, and you are back at the staircase.

A count is not a clock. So we also timed full attention, and only full attention, on a laptop with an Apple M5 Pro:

[![Terminal: pairs for five text lengths, then the time of full attention for 2,048 to 16,384 tokens](/img/papers/deepseek-v32/v32_part1_pairs-run.png)](/img/papers/deepseek-v32/v32_part1_pairs-run.png)

Look at the last block. Each line has twice the tokens of the line above, and takes 3.5 to 5.4 times as long. The count says about 4. Time also depends on the memory of the machine and on how the sum is done, so the two never match exactly.

> [!PAPER] · Abstract · page 1
> [![The abstract introduces DeepSeek Sparse Attention](/img/papers/deepseek-v32/p1-abstract-dsa.png)](/img/papers/deepseek-v32/p1-abstract-dsa.png)
>
> **What it says:** DSA "substantially reduces computational complexity while preserving model performance in long-context scenarios".
>
> **What it means:**
>
> There are two promises in one sentence. The first is "less work". We just counted it for the main reading. Choosing the tokens also costs something, and Part 2 counts that.
>
> The second promise is "just as good". If you skip most of the book, can your answer stay the same?

{{FIG:rk1_library|Full attention opens every book for every question. Sparse attention scans small cards first, then opens a few books. It works only if the cards point to the right books.}}

## Test it yourself: does a model need every word?

Can we see this happen inside a model? We take a small open one, Qwen2.5-0.5B, and look.

### First, watch it read

We give it a little story and stop just before the last word:

> Mira hid the silver key inside the blue **teapot**. Then she fed the cat, watered the plants, washed two cups, read a letter from her brother and closed the curtains. In the morning she needed the silver key, so she looked inside the blue ...

What word comes next? You did not need to reread the part about the cat. Does the model do the same?

[![Terminal: the next token is te, and the most read tokens include apot, te and blue from the first sentence](/img/papers/deepseek-v32/v32_part1_pick-run.png)](/img/papers/deepseek-v32/v32_part1_pick-run.png)

It says " te", the start of "teapot", with probability 0.95. The list shows its attention, averaged over all layers and heads.

Two tokens are not in the list. The first token of the text takes 31% of all attention, and the current token takes 9%. We set them aside and share out the rest as 100%. Of that rest, "apot" gets the most. It stands at place 11, far back in the first sentence. " te" and " blue" from that sentence are in the list too.

{{FIG:pick|The same story, shaded by attention. The model goes back to "teapot" and mostly passes over the cat, the plants and the cups.}}

Of the attention that is left, the top 8 tokens hold 52%. The bottom half of the tokens holds only 16%.

> [!NOTE]
> Models often park spare attention on the first token, even when it means little. Remember this: it matters in the next test. Also, a high share is a hint, not a proof, that a token caused the answer. So we need that test.

### Then, hide most of the tokens

The model gave the cat little attention. Could we hide the cat and lose nothing? One story cannot tell us. So we repeat the test on many predictions, and for that we need a longer text: Wikipedia.

Here is the plan. We let the model look at everything, and then choose what each token may keep. This saves no time at all. It only answers one question: **how much can we hide before the predictions get worse?**

We need a score for the predictions.

> [!DEFINITION] Loss
> How surprised the model is by the true next token. Lower is better.

$$
\text{loss} = -\frac{1}{N} \sum_{i=1}^{N} \ln p_i
$$

Here $$p_i$$ is the probability that the model gave to the true token number $$i$$. $$\ln$$ is the natural logarithm, and $$N$$ is the number of predictions. It is the plain average of the surprises. Two predictions with probabilities $$1/2$$ and $$1/8$$ have surprises 0.693 and 2.079, so the loss is 1.386. With nothing hidden, our model has a loss of 2.350.

Now each token may keep only $$k$$ tokens, in every layer. We choose them in four ways:

- **best**: the tokens with the most attention
- **recent**: the last $$k$$ tokens
- **recent + first**: the first token, and the last $$k - 1$$
- **random**: any $$k$$ tokens

Which one wins? Make a guess before you read on.

| How we choose 64 tokens | Loss |
|---|---|
| all tokens (nothing hidden) | 2.350 |
| best | 2.413 |
| recent + first | 2.948 |
| recent | 4.874 |
| random | 8.145 |

{{FIG:cut|The lowest line barely moves. With the 64 best tokens, the model predicts almost as well as with all of them. With random tokens, it is lost.}}

Two lessons. First, 64 good tokens do almost the work of all. On average, 64 is only about 4% of what these tokens could read. Second, look at the two "recent" rows. One single token, the first, brings the loss from 4.874 down to 2.948. A model leans on it.

So in this test, a model can skip most of its reading and lose little, **if it skips the right part**. The hard part is to know which tokens to keep.

<details><summary>How we ran it: the code, the full output and the details</summary>

The text is 8 pieces of 2,048 tokens from the WikiText-2 test set. We score the second half of each piece, which makes 8,184 predictions. The heart of the code ranks the tokens, keeps the top `KEEP`, and hides the rest:

```python
scores = scores.masked_fill(later, -torch.inf)    # never look at the future
rank = scores.float().softmax(-1).sum(1)          # add the heads: one list for all
rank = rank.masked_fill(later, -1.0)
chosen = rank.topk(KEEP, -1).indices              # the places of the best tokens
keep = torch.zeros_like(rank, dtype=torch.bool).scatter_(-1, chosen, True)
scores = scores.masked_fill(~(keep & ~later).unsqueeze(1), -torch.inf)
```

[![Terminal: the loss for k from 16 to 512 with four ways to choose the tokens](/img/papers/deepseek-v32/v32_part1_cut-run.png)](/img/papers/deepseek-v32/v32_part1_cut-run.png)

The check line shows that our code gives the same loss as the library when nothing is hidden.

</details>

> [!WARNING] What this test does not show
> Our "best" list cheats: it needs full attention first. Every token is still in the text, and each layer makes its own choice. So this is not the same as deleting words. It is also one small model, one kind of text, and pieces of 2,048 tokens, not 128,000.

That leaves the real question of the paper: **how do you find the best tokens without reading everything first?** DeepSeek's answer is a tiny, cheap scorer called the **lightning indexer**. It is the small card in our library, and it is the topic of [Part 2](part-2-the-lightning-indexer.md).

## Practise more, and practise with tools {§Abstract}

The other two answers need only a short look now.

> [!PAPER] · Abstract · page 1
> [![The abstract on scaled reinforcement learning and the Speciale variant](/img/papers/deepseek-v32/p1-abstract-rl.png)](/img/papers/deepseek-v32/p1-abstract-rl.png)
>
> **What it says:** With more post-training compute, V3.2 "performs comparably to GPT-5". A second model, "DeepSeek-V3.2-Speciale", reaches gold-medal level in two olympiads.
>
> **What it means:**
>
> More practice should help. But long practice can also go wrong, like a student who picks up bad habits. Parts 6 and 7 show the repairs.
>
> Speciale is a second version that was punished less for long answers during practice. It often scores higher, and each answer costs more. For the contests it also made many tries. Part 11 tells that story.

> [!PAPER] · Abstract · page 1
> [![The abstract on the pipeline that makes agent tasks](/img/papers/deepseek-v32/p1-abstract-agents.png)](/img/papers/deepseek-v32/p1-abstract-agents.png)
>
> **What it says:** A pipeline "systematically generates training data at scale", to "integrate reasoning into tool-use scenarios".
>
> **What it means:**
>
> Here is one task from the paper, made shorter: plan a three-day trip and never visit the same city twice. The model has tools that list hotels and restaurants. A program then checks the plan against the rules.
>
> The pipeline made 1,827 such small worlds. Other tasks use real search engines and real code. Part 9 opens the workshop.

## Did it work? {§Figure 1}

> [!PAPER] · Figure 1 · page 1
> [![Bar chart of V3.2, Speciale and three closed models on eight benchmarks](/img/papers/deepseek-v32/p1-figure1.png)](/img/papers/deepseek-v32/p1-figure1.png)
>
> **What it says:** Five models on eight tests. The left side is reasoning, the right side is work with tools.
>
> **What it means:**
>
> Start with one group, AIME 2025, a maths contest. V3.2 scores 93.1, GPT-5 scores 94.6 and Gemini 3.0 Pro scores 95.0. Those are close. Speciale scores 96.0.
>
> Now look at Terminal Bench 2.0, where the model works in a terminal. V3.2 scores 46.4, GPT-5 scores 35.2 and Gemini 3.0 Pro scores 54.2. Be careful here. The model works inside a helper program. The one called Terminus did not fit the thinking mode of V3.2, so the paper used another. With Terminus and no thinking, V3.2 scores 39.3.
>
> The authors ran these comparisons themselves. On HLE, a very hard general exam, V3.2 has 25.1. GPT-5 is close, with 26.3, and Gemini 3.0 Pro is far ahead, with 37.7.
>
> There is also a slip in the chart. The caption says that HMMT is the February contest, and the bar of V3.2 says 90.2. But Table 2 gives V3.2 92.5 for February and 90.2 for November.

Speciale has no bars for the tool tests. The paper says that it was trained only on reasoning data. Part 10 reads the full tables.

One more thing to keep in mind: the chart compares whole models. It cannot tell you how much of a score comes from sparse attention.

> [!WARNING] A common mistake
> "32 times fewer pairs" does not mean "32 times faster". Choosing the tokens is also work, and the clock depends on the machine.

> [!TAKEAWAYS]
> - Full attention compares $$L(L+1)/2$$ pairs, so twice the text costs about four times the work.
> - With at most 2,048 tokens each, the main reading of 131,072 tokens needs 32 times fewer pairs.
> - In our test, the 64 best tokens gave a loss of 2.413, against 2.350 with everything and 8.145 with random ones.
> - The paper gives one answer to each problem: sparse attention, more stable practice, and practice worlds with tools.

## Check yourself

Say the answer aloud before you open it.

<details><summary>Why does twice the text cost about four times the work?</summary>

There are twice as many tokens, and each has about twice as many tokens to look at. Two times two is four.

</details>

<details><summary>Why did the best 64 tokens do so much better than 64 random ones?</summary>

Most of the attention falls on a few tokens. The best 64 hold the ones that matter, such as "teapot". A random 64 mostly misses them.

</details>

<details><summary>Our test saved no time. Why not?</summary>

To find the best tokens, we first computed full attention. We had already paid the full price.

</details>

<details><summary>So what must DeepSeek find?</summary>

A cheap way to guess which tokens matter, before the real reading.

</details>

## The page on one map

{{MAP:part-1-the-big-idea}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
