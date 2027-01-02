---
title: "Compressed Sparse Attention: Press, Pick, Read"
description: "How V4 turns every four tokens into one card, picks the best cards out of 262,144, and reads them together with up to 128 recent tokens. With the equations by hand and a small lookup test."
part: 4
covers: "§2.3, §2.3.1 with equations 9 to 19, Figure 3"
date: 2027-01-01
tags: [deepseek, attention, sparse-attention, kv-cache, llm]
---

Mira wants to know where the silver key is. The answer is somewhere in a million pages.

Mira does not read the diary. Mira has a box of cards, one for every four pages. A quick look at the headings is enough to take out a small pile. Only this pile is read with care, together with the pages of the last few days.

Press, pick, read. That is Compressed Sparse Attention, or **CSA**.

## The plan of this room {§2.3}

> [!PAPER] · §2.3 · page 9
> [![CSA presses, then picks. HCA presses much harder.](/img/papers/deepseek-v4/p4-two-steps.png)](/img/papers/deepseek-v4/p4-two-steps.png)
>
> **What it says:** CSA "first compresses the Key-Value (KV) cache of every" m tokens into one entry. Then each token "attends to only" k of these entries.
>
> **What it means:**
>
> There are two savings. Pressing leaves fewer entries to store. Picking makes the reading shorter. V3.2 only picks: it keeps one entry for every token.

> [!PAPER] · Figure 3 · page 9
> [![The parts of CSA](/img/papers/deepseek-v4/p4-figure3.png)](/img/papers/deepseek-v4/p4-figure3.png)
>
> **What it says:** CSA "compresses the number of KV entries" to one m-th, then applies sparse attention. In addition, "a small set of sliding window KV entries is combined with the selected compressed KV entries".
>
> **What it means:**
>
> Start at the lower left, with the tokens of the text. One path goes up through a compressor and makes the cards. A second compressor makes short headings for the scorer, inside the dashed box. A third path goes straight up: the newest tokens, in full.
>
> The green column on the right is the token that asks.

{{FIG:funnel|In one CSA layer of V4-Pro, 1,048,576 tokens become 262,144 cards. A token reads at most 1,152 entries.}}

## Step 1: press four tokens into one card {§2.3.1}

What should stand on a card? A plain average would mix four pages into a grey soup. V4 lets the model decide, and it decides for each number on the card separately.

{{FIG:rk4_perslot|Each line of the card has its own weights. One line may come mostly from page 1, and another mostly from page 3.}}

> [!PAPER] · §2.3.1 · page 10
> [![Equations 9 and 10](/img/papers/deepseek-v4/p4-eq9.png)](/img/papers/deepseek-v4/p4-eq9.png)
>
> **What it says:** each token gives two things, C and Z, made with "trainable parameters".
>
> **What it means:**
>
> C is **what** the token would like to write on the card. Z is **how much** it wants to be heard, for each number. Both come in two versions, a and b. We will see why in a moment.

These are equations 9 and 10:

$$
C^a = H W^{aKV}, \quad C^b = H W^{bKV}, \qquad Z^a = H W^{aZ}, \quad Z^b = H W^{bZ}
$$

| Symbol | Meaning | Size in V4-Pro |
|---|---|---|
| $$H$$ | the tokens, as lists of numbers | 7,168 for each token |
| $$C^a, C^b$$ | what each token offers for the card | 512 for each token |
| $$Z^a, Z^b$$ | how loudly it speaks, for each number | 512 for each token |
| $$W$$ | four learned matrices | 7,168 × 512 each |

Now the pressing itself.

> [!PAPER] · §2.3.1 · page 10
> [![Equations 11 and 12](/img/papers/deepseek-v4/p4-eq12.png)](/img/papers/deepseek-v4/p4-eq12.png)
>
> **What it says:** the softmax "performs normalization across the total of" 2m elements. Neighbouring cards are "overlapped". Even so, the length falls to one m-th.
>
> **What it means:**
>
> A card is made from 8 tokens: the 4 of its own block, and the 4 of the block before. Only the first card has no block before it, so it uses 4 tokens.
>
> So a token works on its own card, and later on the next one. There is still only one card for every 4 tokens.

{{FIG:rk4_overlap|Each token helps with its own card (version a). When the next block is complete, it also helps with that card (version b).}}

The paper does not say why the blocks overlap. A comment in DeepSeek's code says it makes the borders smoother. That fits the picture: one card can combine tokens from both sides of a border. But a long sentence still needs several cards.

In one sentence: turn the loudness into shares that add up to 1, and take the weighted sum. For one number on the card, equations 11 and 12 say:

$$
S_j = \frac{e^{Z_j + B_j}}{\sum_{k} e^{Z_k + B_k}}, \qquad C^{\text{Comp}} = \sum_{j} S_j \, C_j
$$

Both sums run over the 8 tokens. The bias $$B_j$$ is learned in training. It depends only on the place, not on the text. There are two sets: 4 biases in $$B^a$$ for the own block, and 4 in $$B^b$$ for the block before. And each of the 512 numbers has its own 8 biases.

For the first card, the missing block gets $$Z = -\infty$$, so its share is 0. The paper writes all 512 numbers at once, and its sign ⊙ means "number by number".

Let us press by hand. To keep it short, take 4 tokens and one number on the card:

| Token | offers $$C$$ | $$e^{Z + B}$$ | share $$S$$ | part |
|---|---|---|---|---|
| 1 | 4 | 1 | 0.125 | 0.5 |
| 2 | 8 | 1 | 0.125 | 1 |
| 3 | 2 | 2 | 0.25 | 0.5 |
| 4 | 6 | 4 | 0.5 | 3 |

The third column adds up to 8, so the shares are $$1/8$$, $$1/8$$, $$2/8$$ and $$4/8$$. The card gets $$0.5 + 1 + 0.5 + 3 = 5$$. Token 4 speaks the loudest, and it gives 3 of these 5.

We also wrote these equations in a few lines. We compared them with the V4 code in version 5.18.0 of the transformers library, on six small cards with random weights:

[![Terminal: our cards agree with the library, and the tokens of a block change one or two cards](/img/papers/deepseek-v4/v4_part4_sight-run.png)](/img/papers/deepseek-v4/v4_part4_sight-run.png)

The cards agree up to rounding. Then we changed one token at a time in our own version. You can see the overlap: token 5 changes card 2 and card 3, and no other. The last four tokens change only card 6, because there is no card 7 yet.

### Look into the real model

The biases $$B$$ are in the published weights. Does V4-Flash prefer some places in the block? We read the biases of all 21 CSA layers:

[![Terminal: the position biases of V4-Flash](/img/papers/deepseek-v4/v4_part4_bias-run.png)](/img/papers/deepseek-v4/v4_part4_bias-run.png)

{{FIG:bias|The average over 21 layers and 512 numbers. The newest tokens of the block before get a little more.}}

On average, a place gets between 10.9% and 13.8%, and equal would be 12.5%. But an average hides the single numbers on a card. Nine of ten shares lie between 9.7% and 14.6%. The smallest is 0.6%, and the largest is 42.0%. So a few numbers clearly prefer one place.

This is the picture with $$Z = 0$$. In the running model, $$Z$$ and $$C$$ depend on the text, and we did not run it. So we cannot say how much the place matters there.

## Can we find a fact on a card?

We built a tiny attention layer and gave it 64 facts, such as "key 17 has value 5". Each of the 64 keys occurs once. Its value is drawn by chance from 32 equally likely ones, independently of the others. Then we pressed the facts onto cards and asked for one of them. Pure luck gives $$1/32$$, or 3.1%.

[![Terminal: the share of right answers with and without cards](/img/papers/deepseek-v4/v4_part4_cards-run.png)](/img/papers/deepseek-v4/v4_part4_cards-run.png)

{{FIG:cards|With 4 facts on a card, learned weights give almost twice as many right answers as a plain average. With 16 facts, they do not help.}}

Without cards, every answer is right. With 4 facts on a card and a plain average, only 28.5% are. There is a simple reason. In our test, each fact is the sum of a key part and a value part. A plain average of such sums does not keep the pairs. If two keys on a card swap their values, the card stays exactly the same.

So take a perfect reader who knows the right card and its four values, but not which key has which. Two values can be the same, so the best guess is the most frequent one. It is right about 29.5% of the time, a little more than 1 in 4.

Learned weights can break this tie, because each fact can use its own lines on the card. With them, 52.2% of the answers are right. With 16 facts on a card, they do not help: 10.7% against 11.6% for the average.

> [!WARNING] What this test does not show
> We count right answers, not facts on a card. A wrong answer can also come from the reading, or from too little training. Our cards hold 128 numbers, not 512, and do not overlap. Our model has one layer and trained for 1,500 steps. The values are random, and we tested no real text. So do not read these numbers as the loss in V4.

In this small test, pressing had a price. V4 presses every complete block, but beside the cards it also keeps the newest 128 tokens in full. The paper gives the reason: recent tokens usually matter more for the next word.

## Step 2: pick the best cards {§2.3.1}

V4's longest text has 1,048,576 tokens, often called 1M. It still gives 262,144 cards. Reading all of them with 128 heads would be slow. So a small, quick scorer looks at them first. DeepSeek calls it the **lightning indexer**. It comes from V3.2, and [Part 2 of that series](/papers/deepseek-v32/part-2-the-lightning-indexer) explains it slowly.

> [!PAPER] · §2.3.1 · page 10
> [![Equations 13 and 14, the questions of the scorer](/img/papers/deepseek-v4/p4-scorer.png)](/img/papers/deepseek-v4/p4-scorer.png)
>
> **What it says:** CSA uses the DSA strategy to "select top-k compressed KV entries". The questions are made "in a low-rank manner".
>
> **What it means:**
>
> What is new is that the scorer looks at cards, not at tokens. It has its own small cards, with 128 numbers each, pressed in the same way.
>
> "Low-rank" means in two steps, through a narrow middle. That needs fewer weights than one large step.

Equations 13 and 14 make 64 short questions from the token that asks:

$$
c_t^Q = h_t W^{DQ}, \qquad q_t^I = c_t^Q W^{IUQ}
$$

Here $$h_t$$ is the token, with 7,168 numbers in V4-Pro. $$c_t^Q$$ is the narrow middle, with 1,536 numbers. $$q_t^I$$ holds the 64 questions, with 128 numbers each. Equation 15 gives each question a weight, $$w_t^I = h_t W^w$$. These weights can be negative, and they need not add up to 1.

Equation 16 is the score of card $$s$$:

$$
I_{t,s} = \sum_{h=1}^{64} w_{t,h}^I \cdot \text{ReLU}\big(q_{t,h}^I \cdot K_s\big)
$$

| Symbol | Meaning |
|---|---|
| $$K_s$$ | the small card $$s$$ of the scorer |
| $$q_{t,h}^I \cdot K_s$$ | how well question $$h$$ fits the card: multiply place by place, then add |
| $$\text{ReLU}$$ | keeps positive numbers and turns negative ones into 0 |
| $$I_{t,s}$$ | the score of card $$s$$ for token $$t$$ |

By hand, with two numbers on each card. The questions are $$(1, 2)$$ with weight 0.5, and $$(0, 2)$$ with weight 1:

- Card 1 is $$(5, -1)$$. The first question gives $$1 \times 5 + 2 \times (-1) = 3$$. The second gives $$0 \times 5 + 2 \times (-1) = -2$$, and ReLU makes it 0. Score: $$0.5 \times 3 + 1 \times 0 = 1.5$$.
- Card 2 is $$(-1, 1)$$. The questions give 1 and 2. Score: $$0.5 \times 1 + 1 \times 2 = 2.5$$.

> [!PAPER] · §2.3.1 · page 10
> [![Equations 16 and 17, the score and the choice](/img/papers/deepseek-v4/p4-topk.png)](/img/papers/deepseek-v4/p4-topk.png)
>
> **What it says:** "we employ a top-k selector to selectively retain a subset of compressed KV entries".
>
> **What it means:**
>
> Equation 17 is only this: keep the k cards with the highest scores. V4-Pro keeps up to 1,024 and V4-Flash up to 512. If we may keep one card in our example, it is card 2.

## Step 3: read the pile {§2.3.1}

> [!PAPER] · §2.3.1 · page 11
> [![Equation 18 and the shared entry](/img/papers/deepseek-v4/p4-mqa.png)](/img/papers/deepseek-v4/p4-mqa.png)
>
> **What it says:** each compressed entry "serves as both attention key and value".
>
> **What it means:**
>
> Normally, each token leaves a key and a value, often for many heads. In V4 a card is both at once, and all heads read the same card. So a card is only 512 numbers. V4-Pro has 128 of these heads, and V4-Flash has 64.

A **head** is one reader with its own question. Equation 18 makes the questions of all heads from the same narrow middle, $$q_t = c_t^Q W^{UQ}$$. Equation 19 is then normal attention, with the cards as keys and as values:

$$
o_{t,i} = \text{CoreAttn}(\text{query} = q_{t,i}, \; \text{key} = \mathcal{C}_t, \; \text{value} = \mathcal{C}_t)
$$

Here $$\mathcal{C}_t$$ is the pile for token $$t$$, and $$o_{t,i}$$ is the answer for head $$i$$.

For a small example, we leave out two things that [Part 5](part-5-heavily-compressed-attention.md) explains: the window and the attention sink. Take two cards, $$(2, 0)$$ and $$(0, 2)$$, and a question that gives them the matches 1 and 0. The softmax turns these into the shares 0.731 and 0.269. The answer is the mix $$(1.46, 0.54)$$. It lies near the card that fits better.

### The gap at the end

Which cards may a token see? Only finished ones. We count tokens and cards from 1. Then token $$t$$ may use the cards 1 to $$\lfloor t/4 \rfloor$$, where the brackets mean "round down". For token 10 that is $$\lfloor 10/4 \rfloor = 2$$, so it sees two cards, for the tokens 1 to 8. Token 8 completes card 2, and may already use it.

The paper writes $$s < \lfloor t/m \rfloor$$ and counts from 0. DeepSeek's code counts from 0 too, but with $$t + 1$$ above the line. We follow the code.

{{FIG:rk4_see|Token 10 sees two finished cards. Through the window, it also sees the tokens 1 to 10 directly, itself included. Tokens 9 and 10 have no card yet.}}

Token 9 has no card yet. Without help, token 10 could not see its own neighbour. This is one good reason for the window of the newest 128 tokens. Each of them keeps its own entry, next to the cards.

Here are the three steps together, in a small drawing:

{{SCENE:pp_v4_press|One CSA layer in small: 32 tokens become 8 cards, every card gets a score, and the best two are read together with the newest tokens. Pick a step to see it alone.}}

> [!WARNING] A common mistake
> "CSA does not look at most of the text." The scorer rates **every** finished card for every new token. Only the careful reading is limited, to 1,024 cards in Pro and 512 in Flash. So the work still grows with the text, but each card adds very little.

## Step 4: write the answer back {§2.3.1}

> [!PAPER] · §2.3.1 · page 11
> [![The grouped output projection](/img/papers/deepseek-v4/p4-grouped.png)](/img/papers/deepseek-v4/p4-grouped.png)
>
> **What it says:** the output of all heads together is "quite large". So the authors "design a grouped output projection strategy".
>
> **What it means:**
>
> 128 readers with 512 numbers each give 65,536 numbers. They must become 7,168 again. One large matrix for this would be very heavy.

Count the weights for both ways. One step needs

$$
65{,}536 \times 7{,}168 \approx 470 \text{ million}
$$

V4-Pro makes 16 groups of 4,096 numbers. Each group shrinks to 1,024. Then the 16 short results are joined and brought to 7,168:

$$
16 \times 4{,}096 \times 1{,}024 + 16 \times 1{,}024 \times 7{,}168 \approx 67 + 117 = 184 \text{ million}
$$

That is about 2.5 times fewer weights in each of the 61 layers. All tokens share these weights. For each token, the number of multiplications falls by the same factor.

> [!TIP] Try it yourself
> V4-Flash has 64 heads of 512 numbers, 8 groups, 1,024 numbers for each short result, and a width of 4,096. How many weights do both ways need?

<details><summary>The answer</summary>

One step: $$32{,}768 \times 4{,}096 \approx 134$$ million. In groups: $$8 \times 4{,}096 \times 1{,}024 + 8 \times 1{,}024 \times 4{,}096 \approx 67$$ million. That is half.

</details>

> [!TAKEAWAYS]
> - CSA presses every 4 tokens into one card. Each of the 512 numbers has its own weights.
> - From the second card on, a card also takes something from the block before it.
> - A quick scorer rates all cards, and at most 1,024 (Pro) or 512 (Flash) are read.
> - A card is key and value at once, for all heads. The newest 128 tokens stay in full.
> - In our small test with 4 facts on a card, 52.2% of the answers were right with learned weights, and 28.5% with an average. With 16 facts, learned weights did not help.

## Check yourself

<details><summary>From the second card on, a card is made from 8 tokens. Why are there still only a quarter as many cards as tokens?</summary>

Each finished block of 4 tokens makes one card. The first card uses only these 4. Each later card also borrows the 4 tokens of the block before, but this makes no extra card. The whole memory also depends on the size of an entry, the scorer's small cards, the window and the unfinished block. [Part 6](part-6-the-memory-bill.md) estimates it, without the unfinished block.

</details>

<details><summary>Why are there separate weights for each number on the card?</summary>

So different numbers can come from different tokens. With one weight for a whole token, every number on the card would use the same mixture of tokens. With separate weights, one number can come mostly from token 1, and another mostly from token 3.

</details>

<details><summary>Which cards can token 15 see, and how does it see token 14?</summary>

15 divided by 4 is 3, rounded down. So it sees three cards, made from the tokens 1 to 12. Token 14 is in the window of the newest tokens.

</details>

<details><summary>What does CSA add to the sparse attention of V3.2?</summary>

V3.2 picks single tokens, and keeps one small entry for each. CSA first presses four tokens into one card. So the scorer has only a quarter as many entries to rate.

</details>

Four to one is a mild press. What if you press about thirty times harder, and then need no picking at all? That is [Part 5](part-5-heavily-compressed-attention.md).

## The page on one map

{{MAP:part-4-compressed-sparse-attention}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [DeepSeek's code for this section](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/inference) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
