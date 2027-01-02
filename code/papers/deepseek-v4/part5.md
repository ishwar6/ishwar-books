---
title: "Heavily Compressed Attention: One Card for 128 Tokens"
description: "The second kind of attention in DeepSeek-V4 presses so hard that a token can read every finished card. With the window, the sink and the turning trick that make both kinds work."
part: 5
covers: "§2.3.2 with equations 20 to 26, Figure 4, §2.3.3 with equation 27, §3.4.3"
date: 2027-01-01
tags: [deepseek, attention, kv-cache, positional-encoding, llm]
---

Some questions need one exact page. "Where is the key?" is such a question.

Other questions need no page at all, but a feeling for the whole year. "Was this a happy summer?" For that, Mira has a second, much smaller box. One card covers 128 pages. There are so few cards that Mira can simply read all that are finished.

This second box is Heavily Compressed Attention, or **HCA**. V4 does not choose a box for each question. Every question goes through all layers, and the kind of each layer is fixed. Only the first two layers of Flash have no box, just the newest tokens in full.

{{FIG:rk5_month|In this picture, the card for 4 pages keeps the key and the card for 128 pages loses it. What a real card keeps is learned.}}

## Press hard, read everything {§2.3.2}

> [!PAPER] · Figure 4 · page 11
> [![The parts of HCA](/img/papers/deepseek-v4/p5-figure4.png)](/img/papers/deepseek-v4/p5-figure4.png)
>
> **What it says:** HCA "performs heavier compression". It too has "a small set of sliding window KV entries to enhance local fine-grained dependencies".
>
> **What it means:**
>
> Compare it with the picture of CSA in [Part 4](part-4-compressed-sparse-attention.md). The whole dashed box with the scorer is gone. There is one press, one window and normal attention.

{{FIG:compare|CSA has many cards and picks. HCA has few cards and reads them all. The numbers are for the last token of a text of a million tokens.}}

V4-Pro starts with two HCA layers. The other 59 layers take turns, beginning with CSA. That makes 30 CSA layers and 31 HCA layers.

A million tokens give $$1{,}048{,}576 / 128 = 8{,}192$$ cards. A token reads only the cards that are finished at its place: token 1 reads none, and the last token reads all. With the window, the last token reads 8,320 entries. That is more than in CSA, but there is no scorer that must look at 262,144 cards.

> [!PAPER] · §2.3.2 · page 12
> [![Equations 20 to 23](/img/papers/deepseek-v4/p5-eq20.png)](/img/papers/deepseek-v4/p5-eq20.png)
>
> **What it says:** HCA "first computes the original KV entries" and their weights. Then a block becomes one entry, "according to the compression weights and learnable positional biases".
>
> **What it means:**
>
> It is the press of Part 4 with two changes. A block has 128 tokens. And the blocks do not overlap, so one set of C and Z is enough.

Equations 20 and 21 make two lists of 512 numbers from each token:

$$
C = H W^{KV}, \qquad Z = H W^{Z}
$$

Equations 22 and 23 press one block. Each of the 512 numbers on the card has its own shares. For number $$r$$ on the card:

$$
S_{j,r} = \frac{e^{Z_{j,r} + B_{j,r}}}{\sum_{k=1}^{128} e^{Z_{k,r} + B_{k,r}}}, \qquad C^{\text{Comp}}_r = \sum_{j=1}^{128} S_{j,r} \, C_{j,r}
$$

| Symbol | Meaning |
|---|---|
| $$H$$ | the tokens as they enter this layer: 7,168 numbers for each token in V4-Pro |
| $$W^{KV}, W^{Z}$$ | two learned matrices, 7,168 × 512 each |
| $$C$$ | what each token offers for the card, 512 numbers |
| $$Z$$ | how loudly it speaks, for each of the 512 numbers |
| $$B$$ | a learned bias for each place in the block and each of the 512 numbers |
| $$S_{j,r}$$ | the share of token $$j$$ in number $$r$$. For each $$r$$, the 128 shares add up to 1 |

A small example: take a block of 128 tokens, and one number on its card. One token has $$e^{Z+B} = 127$$, and the other 127 tokens have 1 each. The sum is 254, so the share of the loud token is $$127 / 254 = 0.5$$. This token gives half of the weight for this one number, and the other 127 share the rest. The other 511 numbers have their own shares.

Does the model prefer the first or the last places of a block? We read the biases $$B$$ of the 20 HCA layers of V4-Flash:

[![Terminal: the weight of each place in a block of 128](/img/papers/deepseek-v4/v4_part5_bias-run.png)](/img/papers/deepseek-v4/v4_part5_bias-run.png)

On average, hardly. A place gets between 0.98 and 1.08 times an equal share, and both ends get a little more. But an average hides the single layers and numbers. In one layer, the first place gets 1.44 times an equal share.

Nine of ten single shares lie between 0.94 and 1.06 times an equal share. The smallest is 0.28, and the largest is 1.96. As in Part 4, this is the picture with $$Z = 0$$. We did not run the model, so we cannot say how much $$Z$$ changes it on real text.

> [!PAPER] · §2.3.2 · page 12
> [![Equations 24 to 26](/img/papers/deepseek-v4/p5-read.png)](/img/papers/deepseek-v4/p5-read.png)
>
> **What it says:** "HCA also employs the shared KV MQA and grouped output projection strategies as CSA does."
>
> **What it means:**
>
> The equations 24 to 26 repeat 13, 18 and 19 of Part 4. The questions are made in two steps, and a card is key and value at once. The only difference is the pile: all finished cards, not the best ones.

$$
c_t^Q = h_t W^{DQ}, \qquad q_t = c_t^Q W^{UQ}, \qquad o_{t,i} = \text{CoreAttn}(q_{t,i}, \, C^{\text{Comp}}, \, C^{\text{Comp}})
$$

Here $$h_t$$ is the asking token, one row of $$H$$. In V4-Pro, the learned matrix $$W^{DQ}$$ shrinks its 7,168 numbers to the 1,536 numbers of $$c_t^Q$$. Then $$W^{UQ}$$ widens them to 65,536. These are cut into 128 questions of 512 numbers, one for each head.

So $$q_{t,i}$$ is the question of head $$i$$, and $$o_{t,i}$$ is its answer.

## Could you do this to any model?

It is tempting. Take a finished model, average its old memory in blocks, and save the space. We tried it with Qwen2.5-0.5B. For each of 48 pieces of Wikipedia, it read 1,921 tokens. Then we changed its memory and gave it the next token.

We measured its guesses for the 64 tokens after that. It always got the true tokens before each guess. We kept the very first entry in every test, because small models often lean on it.

How did we average? For the values, directly. But a key is turned by its position (see RoPE below). So we first undid this turn, then averaged. Then we turned the average to the position of the first token in its block:

[![Terminal: the loss with four kinds of memory](/img/papers/deepseek-v4/v4_part5_pool-run.png)](/img/papers/deepseek-v4/v4_part5_pool-run.png)

{{FIG:pool|Here, averages of old entries hardly help, although we undid the turn of the keys first. Qwen was not trained with them.}}

The **loss** says how surprised the model is by the real next token. Lower is better. If we keep only the first entry and the newest 128 of the old ones, the loss goes up by 0.372. The tokens that we give after this cut all stay in the memory.

Averages of 4 win back 0.0163 of that, or 4.4%, with a standard error of 0.0046. Averages of 128 change nothing that we can measure: less than 0.00001, with a standard error of 0.00016. A **standard error** says how far such an average may be off by chance.

So such an average was a poor card for this model. V4 does not use plain averages. It learns in training how to write its cards, and how to read them.

> [!WARNING] What this test does not show
> It says nothing about the quality of V4. We used a small model, one kind of text and this one way to average. We did not test learned weights or more training, so we cannot say how much they would help. The entries that we kept were also made while the model still saw the whole text.

## The newest 128 tokens {§2.3.3}

> [!PAPER] · §2.3.3 · page 13
> [![Why there is a sliding window](/img/papers/deepseek-v4/p5-window.png)](/img/papers/deepseek-v4/p5-window.png)
>
> **What it says:** a token "cannot access information from other tokens within its own compressed block". And "recent tokens usually possess greater relevance".
>
> **What it means:**
>
> Two reasons for one window. In HCA the first one is serious. A block is finished only after 128 tokens. Until then, up to 127 tokens have no card at all.
>
> More exactly, DeepSeek's code shows a card already to the token that finishes it. Tokens 1 to 127 see no card, and token 128 can read the first one.

The window holds up to 128 tokens in full, the asking token included. A block has the same size, so the unfinished block always fits into it. When a token leaves the window, its card is ready. But a card may lose details.

Let the text grow, and watch the cards and the window:

{{SCENE:pp_v4_month|One HCA layer with its real block size. A card appears when a block of 128 tokens is full, and the window covers the tokens that have no card yet. Pick the token that asks.}}

The second reason is DeepSeek's. Our test above does not check it, because we never compared new tokens with the same number of old ones.

## Keep the numbers calm {§2.3.3}

> [!PAPER] · §2.3.3 · page 12
> [![Normalization of questions and entries](/img/papers/deepseek-v4/p5-norm.png)](/img/papers/deepseek-v4/p5-norm.png)
>
> **What it says:** an extra RMSNorm on questions and entries "avoids exploding attention logits and may improve training stability".
>
> **What it means:**
>
> A **logit** is the raw match between a question and a card. V4's code multiplies them place by place, adds up, and divides the sum by $$\sqrt{512}$$. If the numbers in a question or a card get very large, the match can get very large too. If one match is then far above the others, its card takes almost everything. RMSNorm first brings each list to the same size.

RMSNorm divides a list by its root mean square: square the numbers, take the average, take the root. We leave out two details of the code. It adds a tiny number under the root. And for the entries, it also multiplies by learned factors, but not for the question of each head:

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n} \sum_i x_i^2}}
$$

For $$(3, 4)$$ the average square is $$(9 + 16)/2 = 12.5$$, and its root is 3.536. The result is $$(0.849, 1.131)$$. For $$(30, 40)$$ the result is the same. So only the direction is left, not the size.

## Turn, and turn back {§2.3.3}

How does attention know **where** a token stands? V4 uses RoPE, as most models do. It reads the numbers in pairs, like the hand of a clock, and turns each hand by an angle that grows with the position.

When a question meets a key, only the difference of the two angles matters. So the model feels the distance, not the absolute place. That is good.

But in V4 a card is key **and value**. So the answer, a mix of values, comes out turned as well.

> [!PAPER] · §2.3.3 · page 13
> [![Partial RoPE, and the countermeasure](/img/papers/deepseek-v4/p5-rope.png)](/img/papers/deepseek-v4/p5-rope.png)
>
> **What it says:** without a fix, the outputs "will carry absolute position embeddings". With it, they "will also carry relative position embeddings".
>
> **What it means:**
>
> The fix is simple: turn the answer back by the angle of the token that asked. Then only the distance is left in the turn.
>
> RoPE turns only the last 64 of the 512 numbers. The other 448 are not turned. They can still carry hints about the position, for example from earlier layers.

$$
\underbrace{\theta \, p_{\text{entry}}}_{\text{turned by}} - \underbrace{\theta \, p_{\text{question}}}_{\text{turned back by}} = -\theta \, (p_{\text{question}} - p_{\text{entry}})
$$

Here $$\theta$$ is the angle for one step, and $$p$$ is a position. Which position does a card have, with its 128 tokens? DeepSeek's code takes the first one. So HCA cards stand at 0, 128, 256 and so on.

For small numbers, we take an entry of the window instead. Let $$\theta = 30°$$, with the entry at position 3 and the question at position 5:

$$
30° \times 3 - 30° \times 5 = 90° - 150° = -60°
$$

{{FIG:rope|The entry is turned by 90°. The question stands at 150°. What is left is −60°, two steps back.}}

Now move both by 100 positions, to 103 and 105. The angles are much larger, but the difference is still −60°. So if the two lists stay the same, their match stays the same too. The whole answer can still change, because the text around them is different.

> [!NOTE]
> The paper says "position −i" for this step, but there the letter i already counts the heads. DeepSeek's code uses the position of the asking token, as we do here.

## Permission to look away {§2.3.3}

> [!PAPER] · §2.3.3 · page 13
> [![Equation 27, the attention sink](/img/papers/deepseek-v4/p5-sink.png)](/img/papers/deepseek-v4/p5-sink.png)
>
> **What it says:** the sink lets each head "adjust its total attention scores to be not equal to 1, and even to be near 0".
>
> **What it means:**
>
> In normal attention, the shares of a head always add up to 1. Even if no card fits, the head must take something. A sink is a place for the rest of the attention.

Equation 27 adds one more term under the line:

$$
s_{h,i,j} = \frac{e^{z_{h,i,j}}}{\sum_k e^{z_{h,i,k}} + e^{z'_h}}
$$

| Symbol | Meaning |
|---|---|
| $$z_{h,i,j}$$ | the logit: the match between question $$i$$ of head $$h$$ and entry $$j$$, already divided by $$\sqrt{512}$$ |
| $$z'_h$$ | the sink of head $$h$$, one learned number |
| $$s_{h,i,j}$$ | the share that entry $$j$$ gets |

Take two cards that do not fit, both with a match of 0. Without a sink, each gets $$1/(1+1) = 0.5$$. With a sink of 2, we have $$e^2 \approx 7.39$$, and each card gets $$1/(1 + 1 + 7.39) \approx 0.11$$. Together that is 0.21. The other 0.79 goes nowhere.

{{FIG:rk5_sink|Two cards that do not fit, and a sink of 2. Without the sink they get everything. With it, they get little.}}

Now let one card fit really well, with a match of 6, while the other stays at 0. Here $$e^6 \approx 403$$. The good card gets $$403/(403 + 1 + 7.39) \approx 98.0\%$$. Without the sink it would get 99.8%. So the sink takes only a little from a good match.

But the sink is one number against all entries. With 8,320 entries, all with a match of 0, a sink of 2 gets only 0.09%. To keep a head quiet there, the sink must be much larger, or the matches must be much lower.

## A long text on many GPUs {§3.4.3}

> [!PAPER] · §3.4.3 · page 20
> [![Two problems when a text is split between GPUs](/img/papers/deepseek-v4/p5-parallel.png)](/img/papers/deepseek-v4/p5-parallel.png)
>
> **What it says:** the entries of one block "may straddle the boundary between two neighboring CP ranks". So each rank "sends its last" m entries to the next one.
>
> **What it means:**
>
> In training, a long row of tokens lies in pieces on several GPUs. The processes that work together are numbered, and a **rank** is the number of one process. The paper also calls the process itself a rank. Each one usually has one GPU. A cut can go right through a block, and then no GPU has all the tokens for that card.

The solution has two stages. First, each GPU passes its last entries to its neighbour, 4 for CSA or 128 for HCA. In HCA, the neighbour can then finish the card. Second, all GPUs exchange their finished cards, so each has the full box.

In CSA, a card also needs the 4 tokens of the block before. Say the cut comes after token 7. Card 2 needs the tokens 1 to 8, but the neighbour has only token 8 and gets 4 to 7. The paper does not explain how the tokens 1 to 3 arrive.

The exchange needs lists of equal length, but the GPUs do not have the same number of cards. One row can hold several texts, and each text is pressed alone. Its last tokens make no card if they do not fill a block. So each GPU fills its list with empty places. After the exchange, these are moved to the end (pages 20 and 21).

> [!TAKEAWAYS]
> - HCA makes one card from 128 tokens, without overlap and without a scorer.
> - 1,048,576 tokens give 8,192 cards. Each token reads all cards that are finished at its place.
> - The window of 128 tokens covers the block that is not finished yet.
> - Answers are turned back, so that their turn shows only distances. A sink lets a head give its entries less than 100%.
> - V4 learns its press in training. In our test with Qwen, averages of 4 won back 4.4% of the increase in loss, and averages of 128 nothing measurable.

## Check yourself

<details><summary>Why does HCA need no scorer?</summary>

It has only 8,192 cards for a million tokens. That is few enough to read every finished one.

</details>

<details><summary>What would go wrong in HCA without the window?</summary>

A token could not see the tokens of its own unfinished block. That can be up to 127 tokens, itself included, and they are the nearest ones.

</details>

<details><summary>An entry of the window is at position 10 and the question at 14, with 30° for each step. What angle is left after turning back?</summary>

300° − 420° = −120°, which is four steps back.

</details>

<details><summary>When is the sink useful?</summary>

When no entry fits. If the sink is large against all entries together, the head gives only a weak answer. Then it adds less noise.

</details>

You now know both boxes of cards. Time to weigh them. [Part 6](part-6-the-memory-bill.md) counts the bytes of the cards, the headings and the window, and rebuilds the chart on the first page of the paper.

## The page on one map

{{MAP:part-5-heavily-compressed-attention}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [DeepSeek's code for this section](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/inference) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
