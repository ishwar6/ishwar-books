---
title: "Attention on One Map: Revise the Whole Section"
description: "The 35 pages of this section on one map, then each stage retold in a minute, with the one formula and the one number to keep."
date: 2027-01-01
tags: [attention, transformers, llm]
series: "Attention, From the Ground Up"
series_part: 36
motif: graph
accent: "#4fd1a1"
---

You have read how a word looks back, and how that look was made cheap. Will you still know it in a month? Reading a page again feels like learning, but it mostly shows you that the page looks familiar. To **remember**, you have to pull the idea out of your head, and then check.

So this page is made for checking. Every map has a button that hides its notes. Say a branch aloud, then tap it. You need no notes of your own.

{{BIG}}

## How to revise in four short visits

1. **Today.** Hide the notes of the big map. Say one sentence for every stage, then open it.
2. **Tomorrow.** Go through the six small maps below. Open a page again only where you got stuck.
3. **After a week.** Write down the chain of formulas from memory, and compare it with [the maths in one chain](attention-revise-the-maths.md).
4. **After three weeks.** Take [the cards](attention-revise-with-cards.md). They ask you again what you missed.

## Stage 1: the idea

A word becomes three vectors. The query asks, the key says what a word is, and the value is what it hands over. Score every key with the dot product, divide by √d, turn the scores into shares with softmax, and add up the values by share:

$$
\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) V
$$

The mask $$M$$ hides the future, so one pass over a text of $$n$$ tokens gives $$n - 1$$ lessons. Several heads do this side by side on short pieces. Their answers are joined, mixed by one more matrix, and added to the word.

Some heads copy what came next the last time. The price is the table: twice the words, four times the scores.

{{MAP:stage-1|The number to keep: the scores 4, 0, 2, 0 become the shares 0.61, 0.08, 0.22, 0.08.}}

## Stage 2: which word came first

Attention alone does not see the order of the words. The first repair added a wave or a learned vector to each word. Both tell the absolute place. Language cares more about the **distance**.

RoPE gets it with a turn. Cut the query and the key into pairs, and turn each pair by its place times its speed. In the score, only the difference of the two places is left:

$$
(R_m q) \cdot (R_n k) = q^\top R_{n-m}\, k
$$

For longer texts, YaRN slows the slow pairs, because only they meet angles that the training never showed. The fast pairs stay, and those in between get a mix.

{{MAP:stage-2|The number to keep: the pair from the example scores 6.83 at places 1 and 3, and again at 7 and 9.}}

## Stage 3: store less for each word

While a model writes, it keeps the key and the value of every old token. Each step reads all of them. The bill for one token is a product of layers, key/value heads, numbers in a key and bytes for a number. The 2 stands for key and value:

$$
2 \times L \times H_{kv} \times d_h \times b
$$

GQA makes the number of key/value heads smaller: a group of queries shares one pair. MLA stores one short note, and never opens it. It changes the query instead.

A turn would spoil that trick, so the position gets a small key of its own. The bill of MLA is $$L \times (\text{note} + \text{position key}) \times b$$. Layers can also share a store, numbers can have fewer bits, and tokens that nobody reads can go.

{{MAP:stage-3|The numbers to keep: 512 KiB for a token in Llama 2 7B, 128 in Llama 3.1 8B, and 68.6 in the much larger DeepSeek-V3.}}

## Stage 4: look at fewer words

A window hides every token that is too far back. Stacked layers still reach further, $$L(W-1)+1$$ tokens, but what arrives is mixed. Two things go wrong. A model without window training needs its first tokens as a place to rest. And an exact old word is gone, so a few global layers must stay.

In DeepSeek Sparse Attention the model chooses. A cheap scout ranks all old tokens, and the real attention reads the best 2,048. For a long text that saves reading and work. In the example of the maths pages, a new token gets cheaper after 2,304 tokens. It saves no memory, because every token stays in the cache.

{{MAP:stage-4|The number to keep: 8.6 billion comparisons in one head at 128K tokens, and 134 million with a window of 1,024.}}

## Stage 5: a memory that never grows

Use a plain product as the score in place of softmax, and the brackets can move. Keys times values comes first, and the past becomes one matrix of fixed size. The first linear attention also divided by the total of the scores. For that it kept one vector more, the sum of the keys.

But adding mixes the facts up, and it cannot replace one. So the delta rule writes only the gap between the new value and what the memory says now. A forget gate fades old topics. Gated DeltaNet does both:

$$
S_t = \alpha_t S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top
$$

Mamba-2 is a close relative: it adds and fades, without the correction. A small matrix still loses exact details. So hybrid models keep one attention layer in four or eight.

{{MAP:stage-5|The number to keep: in Qwen3-Next, one list of attention is as large as one memory at 512 tokens, and larger after that.}}

## Stage 6: the maths

Six facts carry all the proofs. Softmax knows only gaps. The dot product of two random vectors has the variance $$d$$, if their numbers are independent with mean 0 and variance 1. A turn and its inverse cancel, so the distance stays.

The best short note drops the smallest directions. A scout pays when the text is long enough. And the delta rule is one step of learning.

{{MAP:stage-6|If you can prove these six from an empty sheet, you have the maths of this section.}}

## Which method for which problem?

| The problem | First look at | What it does not solve |
|---|---|---|
| The table of scores does not fit | [FlashAttention](attention-the-cost-and-flashattention.md) | the work stays the same |
| The cache fills the GPU | [GQA](attention-gqa.md), [MLA](attention-mla.md), [fewer bits](attention-smaller-caches.md) | it still grows with every token |
| The text is longer than in training | [YaRN](attention-longer-than-trained.md) | the model may still miss the middle |
| Each step reads too many tokens | [windows with global layers](attention-local-and-global-layers.md), [DSA](attention-sparse-attention-dsa.md) | DSA keeps the whole cache |
| The memory must not grow at all | [Gated DeltaNet](attention-gated-deltanet-and-kda.md), [Mamba](attention-state-space-models.md) | exact lookups become weak |
| Cheap, and exact lookups too | [a hybrid](attention-hybrid-models.md) | harder to train and to serve |

**Next:** the same trip once more, this time only in formulas: [the maths in one chain](attention-revise-the-maths.md).
<!--PAGE
slug: attention-revise-the-maths
title: "The Maths in One Chain: Twelve Formulas, One Small Example"
description: "From the dot product to the gated memory: twelve formulas, each with a small sum to do by hand before you look."
-->
Can you write down attention from an empty sheet, and then all that came after it? You need twelve formulas. Each one answers a question that the one before leaves open, so you can find your way along the chain if you forget a link.

Cover the right answer, do the sum, then open it. All numbers come from the pages of this section.

{{MAP:chain|The chain in six steps. Each branch is one question, and its notes are the formulas that answer it.}}

## Look back once

**1. Score.** How well does a question fit a label? Multiply and add: $$r_j = q \cdot k_j$$.

Try it: $$q$$ = (2, 2, 0, 0), and the key of "cat" is (1, 1, 0, 0).

<details>
<summary>Answer</summary>

2 × 1 + 2 × 1 = **4**. The keys of "sat", "mat" and "it" give 0, 2 and 0.

</details>

**2. Shrink.** Why not use the scores as they are? With $$d$$ independent random numbers of mean 0 and variance 1, the variance of a score is $$d$$. A large spread makes softmax choose one word. So divide by the spread: $$s_j = r_j / \sqrt{d}$$.

Try it with $$d = 4$$.

<details>
<summary>Answer</summary>

√4 = 2, so the scores 4, 0, 2, 0 become **2, 0, 1, 0**.

</details>

**3. Share.** How do scores become parts of one whole?

$$
a_j = \frac{e^{s_j}}{\sum_l e^{s_l}}
$$

Try it. You need $$e^2$$ = 7.39, $$e^1$$ = 2.72 and $$e^0$$ = 1.

<details>
<summary>Answer</summary>

The sum is 7.39 + 1 + 2.72 + 1 = 12.11. The shares are **0.61, 0.08, 0.22, 0.08**.

</details>

**4. Mix.** What does the word take home? $$z = \sum_j a_j v_j$$.

Try it: "cat" hands over (10, 0), "mat" (0, 10), and the others nothing.

<details>
<summary>Answer</summary>

0.61 × (10, 0) + 0.22 × (0, 10) = **(6.1, 2.2)**. So "it" now carries mostly *living*.

</details>

**5. Hide.** What if a word may not be seen? Add $$-\infty$$ to its score $$s_j$$, **before** step 3. Its share becomes 0, and the others are divided by what is left.

Try it: hide "mat".

<details>
<summary>Answer</summary>

The sum is now 7.39 + 1 + 1 = 9.39. "cat" gets 7.39 ÷ 9.39 = **0.79**.

</details>

## Learn from it

**6. The slope.** How does a share change when a score changes?

$$
\frac{\partial a_i}{\partial s_j} = a_i(\delta_{ij} - a_j)
$$

Here $$\delta_{ij}$$ is 1 if $$i = j$$, and 0 otherwise. Show "mat" again, and try it for "cat" and its own score.

<details>
<summary>Answer</summary>

0.61 × (1 − 0.61) = **0.24**. At a share of 0.999 it would be 0.001. Then almost no training signal comes through, and that is the reason for step 2.

</details>

## Know the order

**7. Turn.** How does the score learn the distance? Turn both vectors by their places, and use $$R_m^\top R_n = R_{n-m}$$:

$$
(R_m q) \cdot (R_n k) = q^\top R_{n-m}\, k
$$

Try it with $$q$$ = (2, 1) at place 3, $$k$$ = (1, 3) at place 1, and 30° for each place. For a distance of 2, the score is 5 × cos 60° + 5 × sin 60°.

<details>
<summary>Answer</summary>

5 × 0.5 + 5 × 0.866 = **6.83**. Move both words by 6 places, and nothing changes.

</details>

## Pay the bill

**8. Store.** What does one token leave behind? With ordinary heads, MQA or GQA it is $$2 \times L \times H_{kv} \times d_h \times b$$ bytes.

Try it for Llama 3.1 8B: 32 layers, 8 key/value heads, 128 numbers in each key, 2 bytes.

<details>
<summary>Answer</summary>

2 × 32 × 8 × 128 × 2 = 131,072 bytes, or **128 KiB**. With all 32 heads it would be 512 KiB.

</details>

**9. Never open the note.** A short note $$c$$ holds the key, $$k = cW$$. Must you build every key? No, move the matrix to the query:

$$
q \cdot (cW) = (q\,W^\top) \cdot c
$$

Try it: $$q$$ = (1, 2), $$c$$ = (2, 1), and $$W$$ has the rows (1, 0) and (1, 1).

<details>
<summary>Answer</summary>

Open the note: $$cW$$ = 2 × (1, 0) + 1 × (1, 1) = (3, 1), and the score is 3 + 2 = **5**. Or change the query once: (1, 3), and 1 × 2 + 3 × 1 = **5**.

</details>

## Look at fewer words

**10. Count.** Each word reads itself and all earlier words: $$n(n+1)/2$$ pairs. With a window of $$w \le n$$ words, $$w(w+1)/2 + (n-w)\,w$$ are left.

Try it with 8 words and a window of 3.

<details>
<summary>Answer</summary>

8 × 9 ÷ 2 = **36** pairs. With the window: 6 + 5 × 3 = **21**.

</details>

## Keep one page

**11. Move the brackets.** Without softmax, $$(QK^\top)V = Q(K^\top V)$$. So the past is one matrix, $$S_t = S_{t-1} + v_t k_t^\top$$. If you divide by the total of the scores, you also keep the sum of the keys. Random keys disturb each other, and the error is about $$\sqrt{(n-1)/d}$$.

Try it: 16 facts, and keys of 64 numbers.

<details>
<summary>Answer</summary>

√(15 ÷ 64) = **0.48**. The test on [the delta rule](attention-the-delta-rule.md) measured 0.49.

</details>

**12. Fade and correct.** How do you replace a fact? Fade the memory by $$\alpha$$. Then close a part $$\beta$$ of the gap:

$$
S_t = \alpha_t S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top
$$

Try it with one number. The memory says 4, the new value is 10, and both gates are 0.5.

<details>
<summary>Answer</summary>

Fade: 0.5 × 4 = 2. Correct: 2 + 0.5 × (10 − 2) = **6**.

</details>

## The short proofs

Each of these fits on a few lines. Say the first step, and the rest follows.

| Claim | First step | Full proof |
|---|---|---|
| The spread of a score is √d | The variances of $$d$$ independent products add up | [Scaling](attention-maths-scaling-and-gradients.md#how-far-a-random-sum-spreads) |
| RoPE keeps only the distance | Turning back is the transpose | [Position](attention-maths-position.md) |
| The average is the best shared key | Set the slope of the summed squares to 0 | [Memory](attention-maths-memory-and-compute.md) |
| $$1 + 2 + \dots + n = n(n+1)/2$$ | Write the sum twice, once backwards | [Work](attention-maths-work-and-sparse.md) |
| The delta rule is learning | Take the slope of half the squared gap | [Linear memory](attention-maths-linear-memory.md) |

To look up any other formula, use [the list of all equations](attention-every-equation.md).

**Next:** [the cards](attention-revise-with-cards.md) mix all of it, so that you cannot lean on the order.
<!--PAGE
slug: attention-revise-with-cards
title: "Attention Cards: Remember It Without Notes"
description: "Short questions from every page of the Attention section. What you miss comes back tomorrow, what you know comes back later."
-->
Here are questions from every page of this section. Answer one in your head or aloud, **before** you look. Then be honest: did you know it?

{{SCENE:attn_deck|A card that you knew comes back after 1, 3, 7 and then 21 days. A card that you missed comes back in the same round, and again tomorrow. Your progress stays in this browser only.}}

## Why this works better than reading again

- **Pulling an idea out of your head makes it stronger.** Roediger and Karpicke tested this in 2006. Students read a short text. Some read it again, and others wrote down what they remembered. Five minutes later the rereaders were ahead. A week later, those who had tested themselves remembered more.
- **Breaks help.** A question that comes back just before you forget it costs little time and does much. So the gaps between the visits grow.
- **Mixed questions help.** In a real talk, nobody tells you which page the question comes from.

## When you miss a card

Open the page that is named on the card, and go to its map first. Most often one branch is enough. If a formula is the problem, do its sum in [the chain of twelve formulas](attention-revise-the-maths.md). Then take the next card.

## Ten minutes before an exam or a talk

1. Hide the notes of [the big map](attention-revise-on-one-map.md) and say one sentence for each stage.
2. Write the twelve formulas from memory.
3. Explain the difference between GQA, a window and linear attention in three sentences. They cut three different things: what a word stores, which words are read, and the list itself.

## References

1. H. L. Roediger, J. D. Karpicke. [*Test-Enhanced Learning: Taking Memory Tests Improves Long-Term Retention*](https://doi.org/10.1111/j.1467-9280.2006.01693.x). Psychological Science, 2006.
