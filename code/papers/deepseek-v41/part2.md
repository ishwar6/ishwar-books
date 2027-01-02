---
title: "The Whole Machine: Forty Floors, Two Halves"
description: "A photo and a question walk through DeepSeek-V4.1-Flash. We count its 552 billion weights from the published settings, and see why pictures need their own fairness rule."
part: 2
covers: "§2 introduction, §2.1, §2.1.1, §4.2.1, Figure 3"
date: 2027-01-02
tags: [deepseek, mixture-of-experts, vision, multimodal, llm]
---

A visitor comes to the archive with a photo and a question: "Which city is this?" The answer is one word. But before it can leave the house, the photo is cut into pieces. Every piece climbs at least 20 floors and meets a few specialists on each.

This page follows the photo. It is a tour of the whole house, with a short stop at each door. The later parts open the doors.

The word **layer** means one floor: one step of calculation. A **token** is a piece of text, and, as we will see, also a piece of a picture.

## Two halves {§2.1}

> [!PAPER] · §2.1 · page 7
> [![40 layers: a 20-layer encoder and a 20-layer decoder](/img/papers/deepseek-v41/p2-overview.png)](/img/papers/deepseek-v41/p2-overview.png)
>
> **What it says:** the model has 40 layers, "organized into a 20-layer causal encoder followed by a 20-layer decoder". It has "552B backbone parameters and 196B Engram parameters, activating 8B parameters per token during prefill and 16B during decode".
>
> **What it means:**
>
> The lower half is called **encoder**. Every token of the input passes it. The upper half is called **decoder**. While the model reads (**prefill**), only the last 128 tokens go on into it. While the model writes (**decode**), each new token passes both halves. "Causal" means that each token may look only at itself and at earlier tokens, never ahead.
>
> Most encoders in older models look in both directions. This one does not. So a text can always grow at its end, and nothing that was computed before becomes wrong.

Each layer does two jobs, one after the other. First **attention**: a token looks at other tokens and takes over what it needs. Then a **mixture of experts**: a few of 385 small networks work on the token alone.

## The drawing of the paper {§Figure 3}

> [!PAPER] · Figure 3 · page 7
> [![Figure 3: the overall architecture](/img/papers/deepseek-v41/p2-figure3.png)](/img/papers/deepseek-v41/p2-figure3.png)
>
> **What it says:** the network is "divided into a causal encoder and a decoder, each with 20 layers". "The first two encoder layers use sliding window attention (SWA)", and the rest use "Compressed Sparse Attention 2 (CSA2)".
>
> **What it means:**
>
> Start at the bottom, where text and pictures come in. Go up through the left box, then through the right one. The brackets say two things: how many tokens share one stored entry, and what the layer does with the memory.
>
> "Full" layers store a memory and choose what to read in it. "Reindex" layers use an old memory and choose again. "Reuse" layers take both from an earlier layer. The signs ×3, ×4 and ×5 mean that a block is repeated.

Here are the same 40 layers in one row, drawn from the published settings:

{{FIG:house|Only four of the 40 layers store a memory of the whole text: 2, 8, 14 and 20.}}

Every layer also keeps a window: one entry for each of the newest 128 tokens. The first two layers have no other memory. [Part 4](part-4-one-memory-for-many-layers.md) explains the orange and green layers.

{{SCENE:pp_v41_house|The 40 floors with their four cabinets. Send a token that is read, and then a token that is written. The first one leaves the house halfway up.}}

## The two big ideas as a pair {§2.1}

> [!PAPER] · §2.1 · page 8
> [![CED and CSA2 address different costs](/img/papers/deepseek-v41/p2-pair.png)](/img/papers/deepseek-v41/p2-pair.png)
>
> **What it says:** CED allows "most prompt tokens to bypass full decoder computation" and "nearly halves prefill computation". CSA2 "shares global KV across layers to reduce cache storage".
>
> **What it means:**
>
> The two names come back in the whole paper. **CED** is the plan with two halves. It saves **work**. **CSA2** is the sharing of cabinets between floors. It saves **room**. [Part 3](part-3-read-with-half-the-model.md) is about the first, [Part 4](part-4-one-memory-for-many-layers.md) about the second.

> [!PAPER] · §2.1 · page 8
> [![The other parts: experts, Single-Pass mHC, Engram, DSpark, FP4](/img/papers/deepseek-v41/p2-parts.png)](/img/papers/deepseek-v41/p2-parts.png)
>
> **What it says:** the authors "retain the shared and fine-grained routed experts", change the shortcut between layers, add "sparsely accessed conditional memory", and "compress the main KV cache to FP4".
>
> **What it means:**
>
> Four more doors, each with its own page:
>
> - the numbers of 4 bits in the memory: [Part 6](part-6-four-bits-for-the-memory.md)
> - the shortcut, mHC: [Part 7](part-7-read-the-stream-once.md)
> - the lookup tables, Engram, and the guesses, DSpark: [Part 8](part-8-look-up-and-guess-ahead.md)

## Counting the weights {§4.2.1}

> [!PAPER] · §4.2.1 · page 22
> [![The number and size of the experts](/img/papers/deepseek-v41/p2-counts.png)](/img/papers/deepseek-v41/p2-counts.png)
>
> **What it says:** each layer with experts has "1 shared expert and 384 routed experts". The inside of an expert has 2,304 numbers, and "6 experts will be activated for each token".
>
> **What it means:**
>
> A **routed** expert is called only for some tokens. The shared one works for each token.

Where do 552 billion weights sit? One expert has three **matrices**, tables with one weight for each pair of an input and an output. Two of them lead from the 5,120 numbers of a token to 2,304 numbers inside the expert. The third leads back. So each has the same size:

$$
\text{one expert} = 3 \times 5{,}120 \times 2{,}304 = 35{,}389{,}440
$$

A layer has 384 experts to choose from and one that always works. So 40 layers hold $$40 \times 385$$ experts. So we add the experts $$e$$, the attention $$a$$ and the router $$r$$, which chooses the experts. Then come two lists $$v$$ of token vectors:

$$
\text{total} \approx 40 \times (385\,e + a + r) + 2v
$$

| Sign | Meaning | Value |
|---|---|---|
| $$e$$ | weights of one expert | 35.4 million |
| $$a$$ | weights of one attention, large matrices only | 126.6 million |
| $$r$$ | weights of one router, $$384 \times 5{,}120$$ | 2.0 million |
| $$v$$ | one vector for each of 129,280 tokens | 661.9 million |

There are two lists of vectors: one turns a token into numbers at the door, and one turns numbers into a token at the exit.

Now the work for one token. Each layer picks only 6 of the 384 experts, and the shared one comes on top. That makes 7:

$$
\text{at work} \approx L \times (7\,e + a + r)
$$

Here $$L$$ is the number of layers that the token passes. For writing, take all 40 and add the exit list: 15.7 billion. For reading, take 20 and no exit: 7.5 billion. At the entrance, a token needs only its own row, so that list does not count.

[![Terminal: the weights of V4.1-Flash, counted](/img/papers/deepseek-v41/v41_part2_count-run.png)](/img/papers/deepseek-v41/v41_part2_count-run.png)

The paper gives 552, 16 and 8 billion. Our script keeps all digits and gets 551, 16 and 8. The small rest is in parts that we left out, such as the shortcuts and the norms.

Two things stand out. The experts hold 98.8% of the main part. (The [lookup tables](part-8-look-up-and-guess-ahead.md) are counted apart.) And a token that is written uses fewer than 3 in 100 of all these weights. That is why such a large model can be fast: most specialists sit still while your token passes.

How did it grow? V4-Flash has 43 layers, 256 experts to choose from in each, and 4,096 numbers for a token. V4.1-Flash has 40, 384 and 5,120. The house got wider, not higher. Each token still visits 6 experts and the shared one.

## The photo at the door {§2.1.1}

> [!PAPER] · §2.1.1 · page 8
> [![From image to tokens](/img/papers/deepseek-v41/p2-pixels.png)](/img/papers/deepseek-v41/p2-pixels.png)
>
> **What it says:** "the vision encoder produces a spatial grid of visual features". A step called pixel-unshuffle joins 3 × 3 neighbours. The results are "inserted at the corresponding image-token positions in the input embedding sequence".
>
> **What it means:**
>
> A **vision encoder** is a separate small network that turns a picture into rows of numbers. Here it cuts the photo into squares of 14 × 14 points, and describes each one. Then 3 × 3 neighbouring squares are put together as one long list. A small network turns this list into one token of 5,120 numbers.
>
> From then on, picture tokens stand in the same row as the words, at the place where the photo was. They climb the same house.

So one picture token covers $$3 \times 14 = 42$$ points in each direction. A photo with height $$H$$ and width $$W$$ gives

$$
\text{picture tokens} = \frac{H}{42} \times \frac{W}{42}
$$

when both sides are multiples of 42 and the picture is neither very small nor very large. The published code first makes small pictures larger, if they have fewer than 295,936 points. Our visitor's photo is 840 points wide and 420 high, 352,800 points, so it stays as it is. That gives $$20 \times 10 = 200$$ tokens. The published code adds a few marks: one after each row, and two around the picture. We leave them out.

{{FIG:rk2_photo|The photo becomes a row of 200 tokens. Not all squares are drawn.}}

> [!PAPER] · §2.1.1 · page 8
> [![DeepSeek-ViT and the factor of nine](/img/papers/deepseek-v41/p2-vit.png)](/img/papers/deepseek-v41/p2-vit.png)
>
> **What it says:** the network can "natively process images at varying resolutions". The joining step reduces "the visual token count by a factor of nine", for pictures "up to approximately 1344 × 1344 pixels".
>
> **What it means:**
>
> The factor is $$3 \times 3 = 9$$. At the limit, $$1344 / 42 = 32$$, so a picture of this size gives about $$32 \times 32 = 1{,}024$$ tokens. Without the joining it would be 9,216. In the published code, a few extra marks count too, so a picture of exactly this size is made a little smaller first.
>
> The network has 32 layers of its own. It tells the place of each square by turning its numbers, once for the row and once for the column. That works for any shape of picture. [Our page on positions](/writings/attention-maths-position) shows the turning for text.

## Fair work for two kinds of tokens {§2.1.1}

A mixture of experts has an old problem. If everybody runs to the same few specialists, these are overloaded and the others learn nothing. V3 solved it with a small **correction** for each expert: too busy, and its correction goes down. [Our page on busy experts](/writings/deepseek-keeping-the-experts-busy) shows the rule.

Pictures make it harder.

> [!PAPER] · §2.1.1 · page 8
> [![Separate corrections for text and pictures](/img/papers/deepseek-v41/p2-balance.png)](/img/papers/deepseek-v41/p2-balance.png)
>
> **What it says:** balancing everything together may "obscure modality-specific imbalance". So the authors keep "separate expert-wise correction biases for text and image tokens". "The original routing scores are retained for weighting the selected expert outputs."
>
> **What it means:**
>
> **Modality** means kind of input: text or picture. Suppose each expert gets the same number of tokens in total. That looks fair. But a few experts may have all the pictures, while the rest have only text. The total hides it.

{{FIG:rk2_desks|The hatched blue squares are pictures, the orange ones are text. The total says "fair". The kinds say something else.}}

The paper describes the rule in words. As a formula, for an expert $$i$$ and a token of kind $$m$$:

$$
\text{choose the 6 experts with the largest } s_i + b_i^{m}
$$

Here $$s_i$$ is how well the expert fits the token, and $$b_i^{m}$$ is the correction of this expert for this kind. After each training step it moves by a small amount $$\gamma$$:

$$
b_i^{m} \leftarrow b_i^{m} + \gamma \cdot \text{sign}\big(\text{average load}^{m} - \text{load}_i^{m}\big)
$$

The **sign** is $$+1$$ if the expert has less work than the average, and $$-1$$ if it has more. In the drawing, every expert has four jobs. A rule that looks only at the sum would do nothing. But expert 1 has all three picture jobs, so its correction for pictures goes down. This form comes from the earlier paper that the authors name. In V4.1, $$m$$ is new.

An example. Two experts compete for the last free place. Expert 5 fits a picture token with 0.60 and has the picture correction $$-0.05$$. Expert 9 has 0.57 and $$+0.01$$. Their sums are 0.55 and 0.58, so expert 9 gets the token.

For its weight in the answer, the 0.57 counts and not the 0.58. The correction decides who works, not how much the answer counts.

We tried both ways of counting in a simulation: one sum for all tokens, or one for each kind. It has 16 experts, each token picks 2, and 9 of 10 tokens are text. Its corrections move in steps of 0.01, ten times larger than in V4.1, so that it is quick:

[![Terminal: load of experts with one set or two sets of corrections](/img/papers/deepseek-v41/v41_part2_balance-run.png)](/img/papers/deepseek-v41/v41_part2_balance-run.png)

{{FIG:crowd|The same picture tokens, two rules. The experts are sorted by their load.}}

With one set for everything, the total is almost perfect: between 1.00 and 1.01 of a fair share. But for pictures alone, one expert has 3.45 times its share, and another has almost none. With two sets, all three counts are nearly even.

> [!WARNING] What this test does not show
> We invented which experts each kind prefers. The simulation shows that the total can hide an imbalance, and that two sets nearly remove it. It does not show how strong the effect was in the real model, or whether its answers got better. The paper gives no numbers for that.

How the vision encoder and the main model were trained is not a topic of this series.

> [!TIP] Try it yourself
> A page of a book is scanned at 1,260 × 840 points. How many picture tokens does it give? How many would it be without the 3 × 3 joining?

<details><summary>The answer</summary>

$$1260/42 = 30$$ and $$840/42 = 20$$, so $$30 \times 20 = 600$$ tokens. Without the joining, it would be nine times as many: 5,400.

</details>

> [!TAKEAWAYS]
> - The model has 40 layers: 20 for reading (encoder) and 20 more for writing (decoder).
> - Only layers 2, 8, 14 and 20 store a memory of the whole text.
> - 98.8% of the weights in the main part are experts. Each token uses 7 of the 385 in a layer.
> - A square of 42 × 42 points becomes one picture token, which stands in one row with the words.
> - Text and picture tokens have separate corrections, so that each expert gets a fair share of both.

## Check yourself

<details><summary>Why does a token that is only read need 8 billion weights and not 16?</summary>

It passes only the lower 20 of the 40 layers. The upper half takes its memory of the text from there. Only the last 128 tokens of a text go higher. Part 3 explains why.

</details>

<details><summary>Every expert has exactly the same total load. Can the balance still be bad?</summary>

Yes. One expert may have most of the pictures and another only text. You see it only if you count the kinds apart.

</details>

<details><summary>Why may the encoder not look ahead?</summary>

Because the text grows. If old tokens depended on later ones, each new token would change the old results, and the stored memory would be worthless.

</details>

The lower half reads, and then most tokens stop. How can a model write with its upper half if most of the text never came up there? [Part 3](part-3-read-with-half-the-model.md) answers this.

## The page on one map

{{MAP:part-2-the-whole-machine}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
