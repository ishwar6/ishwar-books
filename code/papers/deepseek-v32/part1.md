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
> "Open" means that you can download the model and run it yourself. The best models of 2025 were mostly closed: you could use them, but not hold them. The title promises to bring an open model close to those.

The model appeared in December 2025. It keeps the body of [DeepSeek-V3](/writings/deepseek-2-the-v3-architecture) and learns to reason with the method of [DeepSeek-R1](/papers/deepseek-r1). So you will meet two old friends here, and one new part.

## Three problems {§1}

A good teacher starts with what is going wrong. So does this paper.

> [!PAPER] · §1 · page 2
> [![Three critical deficiencies of open models](/img/papers/deepseek-v32/p1-three-problems.png)](/img/papers/deepseek-v32/p1-three-problems.png)
>
> **What it says:** Open models have "three critical deficiencies": attention that "severely constrains efficiency for long sequences", "insufficient computational investment during the post-training phase", and weak "generalization and instruction-following" as agents.
>
> **What it means:**
>
> Picture our student again. First, the student rereads everything, so long books take too long. Second, the student read a whole library but did few practice exams. Third, the student is good on paper but lost in a real workshop, with real tools.
>
> The three problems are linked. Practice means writing very long answers, and long answers are slow when every word rereads all the others. Fix the reading first, and practice becomes cheaper too.

> [!DEFINITION] Token
> A piece of text that a model reads as one unit: a short word, or part of a longer one. "teapot" can be two tokens, "te" and "apot".

> [!DEFINITION] Agent
> A model that does more than talk. It calls tools, such as a search engine or a terminal, reads the result, and decides what to do next.

## Three answers {§1}

> [!PAPER] · §1 · page 2
> [![The three answers of the paper: DSA, a stable RL protocol, and a pipeline of tool tasks](/img/papers/deepseek-v32/p1-three-answers.png)](/img/papers/deepseek-v32/p1-three-answers.png)
>
> **What it says:** "we first introduce DSA". Then a "stable and scalable RL protocol" with a budget "exceeding 10% of the pre-training cost". Then "over 1,800 distinct environments and 85,000 complex prompts".
>
> **What it means:**
>
> There is one answer for each problem. DSA, or DeepSeek Sparse Attention, lets each token read only a few chosen earlier tokens. The RL protocol is a set of rules that keeps long practice from going wrong. The environments are small practice worlds where the model must use tools to finish a task.
>
> The paper gives the practice budget only as a share, "exceeding 10%". It does not give the cost in dollars or GPU hours.

{{FIG:map|Each row is one problem, the paper's answer to it, and the parts of this series that explain it.}}

The rest of this page looks at the first row, because everything else depends on it.

## Why long texts cost so much

When a model writes a word, it looks back at the earlier words and asks each one: "do you matter now?" This looking back is called **attention**. [The Transformer series](/papers/transformer/part-3-attention) builds it from zero.

Let us count the questions. Token 1 can look only at itself. Token 2 looks at two tokens, token 3 at three, and so on.

{{FIG:rk1_double|Each square is one pair: a token, and a token that it reads. Twice the tokens make a staircase twice as wide and twice as tall.}}

For a text of $$L$$ tokens, the total is:

$$
\text{pairs}(L) = 1 + 2 + \dots + L = \frac{L\,(L+1)}{2}
$$

Here $$L$$ is the number of tokens. Check it by hand with $$L = 4$$: $$4 \times 5 / 2 = 10$$. With $$L = 8$$: $$8 \times 9 / 2 = 36$$.

Now add one rule: a token may read at most $$k$$ tokens. With $$k = 2$$ and 8 tokens, the first token reads 1 and the other seven read 2 each. That makes $$1 + 7 \times 2 = 15$$ pairs, not 36. From then on, each new token adds 2 pairs and no more.

The paper uses $$k = 2{,}048$$. Here is the same count in Python, for real lengths:

```python
full = L * (L + 1) // 2                                  # token 1 reads 1, token 2 reads 2, ...
few = sum(min(t, 2048) for t in range(1, L + 1))         # never more than 2,048
```

{{FIG:pairs|At 131,072 tokens, full attention compares 8.59 billion pairs. With at most 2,048 tokens each, it is 0.27 billion, 32 times fewer.}}

A count is not a clock. So we also timed full attention on a laptop, an Apple M5 Pro:

[![Terminal: pairs for five text lengths, then the time of full attention for 2,048 to 16,384 tokens](/img/papers/deepseek-v32/v32_part1_pairs-run.png)](/img/papers/deepseek-v32/v32_part1_pairs-run.png)

Look at the last block. Each line has twice the tokens of the line above, and takes 3.5 to 5.4 times as long. The theory says 4. A laptop's clock is never perfect, but the pattern is clear.

> [!PAPER] · Abstract · page 1
> [![The abstract introduces DeepSeek Sparse Attention](/img/papers/deepseek-v32/p1-abstract-dsa.png)](/img/papers/deepseek-v32/p1-abstract-dsa.png)
>
> **What it says:** DSA "substantially reduces computational complexity while preserving model performance in long-context scenarios".
>
> **What it means:**
>
> There are two promises in one sentence. The first is "less work", and we just counted it. The second is "just as good", and it should make you doubt. If you skip most of the book, how can your answer stay the same?

{{FIG:rk1_library|Full attention opens every book for every question. Sparse attention scans small cards first, then opens a few books. It works only if the cards point to the right books.}}

## Test it yourself: does a model need every word?

Let us not take the promise on trust. We take a small open model, Qwen2.5-0.5B, and look inside.

### First, watch it read

We give it a little story and stop in the middle of a word:

> Mira hid the silver key inside the blue **teapot**. Then she fed the cat, watered the plants, washed two cups, read a letter from her brother and closed the curtains. In the morning she needed the silver key, so she looked inside the blue ...

You know the next word. To find it, you did not reread the part about the cat. Does the model do the same?

[![Terminal: the next token is te, and the most read tokens include apot, te and blue from the first sentence](/img/papers/deepseek-v32/v32_part1_pick-run.png)](/img/papers/deepseek-v32/v32_part1_pick-run.png)

It says "te", the start of "teapot", with probability 0.95. The list shows where it looked. The most read token is "apot", at place 11, far back in the first sentence. "te" and "blue" from that sentence are in the list too.

{{FIG:pick|The same story, shaded by attention. The model goes back to "teapot" and mostly passes over the cat, the plants and the cups.}}

The top 8 of 51 tokens hold 52% of this attention. The bottom half of the tokens holds only 16%.

> [!NOTE]
> We left out the first token, which takes 31% of all attention, and the last token itself, which takes 9%. Models often park spare attention on the first token, even when it means little. This will matter in a moment.

### Then, take the words away

One story proves little. So we cut the reading for real. We give the model Wikipedia text and allow each token to read only $$k$$ tokens, in every layer. Then we measure how well it predicts the next token.

We choose the $$k$$ tokens in four ways:

- **best**: the tokens with the most attention
- **recent**: the last $$k$$ tokens
- **recent + first**: the same, but the first token always stays
- **random**: any $$k$$ tokens

The heart of the code is short. It ranks the earlier tokens, keeps the top $$k$$, and hides the rest:

```python
rank = scores.float().softmax(-1).sum(1)          # add the heads: one list for all
rank = rank.masked_fill(later, -1.0)              # never look at the future
chosen = rank.topk(KEEP, -1).indices              # (B, L, k)
keep = torch.zeros_like(rank, dtype=torch.bool).scatter_(-1, chosen, True)
scores = scores.masked_fill(~(keep & ~later).unsqueeze(1), -torch.inf)
```

[![Terminal: the loss for k from 16 to 512 with four ways to choose the tokens](/img/papers/deepseek-v32/v32_part1_cut-run.png)](/img/papers/deepseek-v32/v32_part1_cut-run.png)

The number is the **loss**: how surprised the model is by the true next token. Lower is better. With nothing cut, it is 2.350. The check line shows that our code then gives the same loss as the library.

{{FIG:cut|The lowest line barely moves. With the 64 best tokens, the model predicts almost as well as with all of them. With random tokens, it is lost.}}

Read the row for $$k = 64$$. Each token reads about 4% of what it could:

| How we choose 64 tokens | Loss | It feels like guessing between |
|---|---|---|
| all tokens (nothing cut) | 2.350 | about 10 tokens |
| best | 2.413 | about 11 tokens |
| recent + first | 2.948 | about 19 tokens |
| random | 8.145 | about 3,400 tokens |

The last column is $$e^{\text{loss}}$$, called the **perplexity**. For example, $$e^{2.350} \approx 10.5$$.

So the promise is possible. A model can skip most of the text and lose very little, **if it skips the right part**. Choosing is everything.

> [!WARNING] What this test does not show
> Our "best" list cheats. To find the best tokens, we first computed full attention, so we saved no time at all. We also used one small model and 2,048-token pieces, not 128,000.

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
> Reinforcement learning is practice with a score. The model tries, gets a mark, and makes the good tries more likely. More practice should help, but long practice can also go unstable, like a student who starts to learn bad habits. Parts 6 and 7 show the repairs.
>
> Speciale is the sister who may think as long as she likes. She scores higher, and her answers cost more.

> [!PAPER] · Abstract · page 1
> [![The abstract on the pipeline that makes agent tasks](/img/papers/deepseek-v32/p1-abstract-agents.png)](/img/papers/deepseek-v32/p1-abstract-agents.png)
>
> **What it says:** A pipeline "systematically generates training data at scale", to "integrate reasoning into tool-use scenarios".
>
> **What it means:**
>
> You cannot learn to cook by reading about kitchens. The authors build many small practice kitchens, each with its own tools, a task, and an automatic check of the result.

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
> Now look at Terminal Bench 2.0, where the model works in a terminal. V3.2 scores 46.4, GPT-5 scores 35.2 and Gemini 3.0 Pro scores 54.2. So V3.2 beats one and loses to the other.
>
> Read such charts with care. The authors ran and chose these tests themselves. "Comparable" is fair for the first group, but not for all. On HLE, a very hard general exam, V3.2 has 25.1 and Gemini 3.0 Pro has 37.7.
>
> There is also a slip in the chart. The caption says that HMMT is the February contest, and the bar of V3.2 says 90.2. But Table 2 gives V3.2 92.5 for February and 90.2 for November.

Speciale has no bars for the tool tests. The paper says that it was trained only on reasoning data. Part 10 reads the full tables.

> [!TAKEAWAYS]
> - Full attention compares $$L(L+1)/2$$ pairs, so twice the text costs about four times the work.
> - With at most 2,048 tokens each, a text of 131,072 tokens needs 32 times fewer pairs.
> - In our test, a small model that read only its 64 best tokens had a loss of 2.413, against 2.350 with everything.
> - With 64 random tokens, the loss was 8.145. The choice matters more than the amount.
> - The paper gives one answer to each problem: sparse attention, more stable practice, and practice worlds with tools.
> - V3.2 is close to GPT-5 on reasoning tests, and behind Gemini 3.0 Pro on most.

## The page on one map

{{MAP:part-1-the-big-idea}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
