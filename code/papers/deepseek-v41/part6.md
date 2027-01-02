---
title: "Four Bits for the Memory"
description: "The cards of V4.1 are written with numbers that can only have 15 values. We build the format by hand, check the bounds in the paper, and squeeze the memory of a real model."
part: 6
covers: "§2.4.4"
date: 2027-01-02
tags: [deepseek, quantization, kv-cache, number-formats, llm]
---

Fewer cabinets, no photos. There is one saving left: Mira could write smaller.

A card in the archive has 512 numbers on it. Until now, most of them had 8 bits, so each could be one of about 250 values. The new cards use 4 bits. That leaves 15. Imagine a ruler with only 15 marks. You may stretch it or shrink it, but 16 numbers at a time must share the same ruler.

It works if you choose the marks well, and if the reader has practised.

## Why the cards were not smaller before {§2.4.4}

> [!PAPER] · §2.4.4 · page 14
> [![FP4 for the main cache saves storage, not calculation](/img/papers/deepseek-v41/p6-why.png)](/img/papers/deepseek-v41/p6-why.png)
>
> **What it says:** V4 already used 4 bits for its small search keys, with "quantization-aware training". Now the authors "extend QAT to the main KV cache, where FP4 reduces storage rather than accelerates matrix multiplication". They turn the numbers back before use, which "allows us to use a more accurate format".
>
> **What it means:**
>
> To **quantize** is to round numbers to a short list of allowed values. There are two reasons to do it. One is speed: a chip multiplies small numbers faster, but only in formats that the chip knows. The other is room.
>
> Here it is only about room. The numbers are stored with 4 bits, and before the calculation they are written in a longer format again. The lost detail does not come back. But the chip needs no special parts for the short format, so the authors can pick any one they like.

## A number of four bits {§2.4.4}

> [!PAPER] · §2.4.4 · page 14
> [![E2M1 with one E4M3 scale for 16 channels](/img/papers/deepseek-v41/p6-format.png)](/img/papers/deepseek-v41/p6-format.png)
>
> **What it says:** "we select E2M1 with one E4M3 scale per 16 channels", like a format called NVFP4, "but omitting its second-level global scale". The format reaches "up to 448 × 6 = 2688".
>
> **What it means:**
>
> **E2M1** is the name of a tiny number: a sign, 2 bits for the rough size and 1 bit for a fine step. **E4M3** is the same idea with 8 bits. A **channel** is one place in the list of 512. So 16 neighbours share one scale.

With 2 and 1 bits, there are 8 sizes: 0, 0.5, 1, 1.5, 2, 3, 4 and 6. With the sign, that makes 15 different values, because $$+0$$ and $$-0$$ are the same.

{{FIG:ruler|The allowed sizes. A number between two dots moves to the nearer one.}}

These sizes alone would be useless, since a card may hold numbers like 0.02 or 9. So each group of 16 has a **scale** $$k$$:

$$
k = \max\!\Big(2^{-9},\ \text{round}_{\text{E4M3}}\!\Big(\frac{\max_i |x_i|}{6}\Big)\Big), \qquad q_i = \text{round}_{\text{E2M1}}\!\Big(\frac{x_i}{k}\Big), \qquad \hat x_i = k\, q_i
$$

| Sign | Meaning |
|---|---|
| $$x_i$$ | the 16 original numbers |
| $$k$$ | the scale of the group, rounded to 8 bits |
| $$q_i$$ | the stored number of 4 bits |
| $$\hat x_i$$ | what we read back |

Take the number that is furthest from zero, and divide its size by 6. That is the scale. Divide all numbers by this scale, and the largest one lands at 6, the end of the ruler. Rounding the scale moves it a little.

A group of very small numbers would get the scale 0, and nobody can divide by 0. So $$k$$ never falls below $$2^{-9} \approx 0.002$$, the smallest size above zero in the 8-bit format. The paper names the two formats, not this rule. The rule comes from the [published code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/kernel.py).

**An example with 8 numbers.** Take $$0.9,\ -0.3,\ 0.05,\ 2.4,\ -1.1,\ 0.6,\ 0.2,\ -0.7$$. The largest is 2.4, and $$2.4 / 6 = 0.4$$. Near this, the 8-bit format has 0.375 and 0.40625. The second is nearer, so $$k = 0.40625$$. Divide, round, and multiply again:

| Original | 0.9 | −0.3 | 0.05 | 2.4 | −1.1 | 0.6 | 0.2 | −0.7 |
|---|---|---|---|---|---|---|---|---|
| Divided by $$k$$ | 2.22 | −0.74 | 0.12 | 5.91 | −2.71 | 1.48 | 0.49 | −1.72 |
| Stored | 2 | −0.5 | 0 | 6 | −3 | 1.5 | 0.5 | −1.5 |
| Read back | 0.81 | −0.20 | 0 | 2.44 | −1.22 | 0.61 | 0.20 | −0.61 |

The large numbers are nearly right. The small 0.05 is lost. That is the deal.

## The size of a card {§2.4.4}

{{FIG:rk6_bits|Above: one number. Below: a group of 16 with its scale.}}

A card has 512 numbers. They need $$512 \times 4 / 8 = 256$$ bytes. There are $$512 / 16 = 32$$ groups, and each scale takes one byte:

$$
256 + 32 = 288 \text{ bytes}
$$

In V4, a card had 448 numbers of 8 bits, 64 numbers of 16 bits, and 8 bytes for scales and filling. That is $$448 + 128 + 8 = 584$$ bytes. So the new card has about half the size. The small search key has 128 numbers of 4 bits, and one scale for each 32 of them: $$64 + 4 = 68$$ bytes. Together we get the 356 bytes of [Part 4](part-4-one-memory-for-many-layers.md).

{{SCENE:pp_v41_bits|Sixteen numbers as columns. Squeeze them onto the 15 allowed values, then add one very large number and see what happens to its neighbours.}}

## Why a scale for only 16 numbers? {§2.4.4}

One large number forces a large scale on its whole group. The first two marks of the ruler are 0 and 0.5, so everything below 0.25 is rounded to zero. This means: every neighbour smaller than a quarter of the scale is lost. Put 10 in place of 2.4 in our example. The scale becomes 1.625, and three numbers turn to zero in place of one.

{{FIG:rk6_outlier|A drawing with groups of four, not to scale. Real neighbours are lost only if they are much smaller than the large one.}}

With small groups, the damage stays local. But each group needs its own scale, and scales need room. With 16 numbers in a group, the scale adds half a bit to each number: $$8 / 16 = 0.5$$. With 64, it would add only 0.125.

## Why no second scale? {§2.4.4}

The format that the authors started from has another scale for the whole list. They left it out, and a small proof shows why large numbers are no problem.

> [!PAPER] · §2.4.4 · page 14
> [![The numbers in the cache cannot be larger than about 22.6](/img/papers/deepseek-v41/p6-bound.png)](/img/papers/deepseek-v41/p6-bound.png)
>
> **What it says:** after normalization, "the L2 norm of the 512-channel KV latent is at most approximately" the root of 512. "RoPE preserves this norm". So no number can be much larger than about 22.6, and the largest "observed during training is around 10". Leaving out the global scale causes "no measurable decrease in accuracy".
>
> **What it means:**
>
> A second scale is needed if numbers can be extremely large. Here they cannot. Before a card is stored, the list is normalized: its numbers are divided so that their average square is 1.

The steps are short. Call the numbers $$x_1, \dots, x_{512}$$. Normalized means

$$
\frac{1}{512} \sum_{i} x_i^2 = 1 \quad\Rightarrow\quad \sum_i x_i^2 = 512
$$

Suppose one number takes everything and all others are 0. Then its square is 512, and its size is $$\sqrt{512} \approx 22.6$$. No number can be larger than that, before the last two steps.

These two steps could change the sizes. The trained weights of the normalization multiply each number, but the largest of them is about 1. And the position is marked by turning pairs of numbers. Turning keeps the length of a pair, so the sum of squares stays the same.

Compare with what the format can hold: the largest scale, 448, times the largest stored size, 6. That is $$2{,}688$$, more than 100 times as much as 22.6. There is room enough. This proves only that large numbers fit. Small ones can still become zero. That the model is not worse without the second scale is a measurement of the authors.

## Practice before the exam {§2.4.4}

> [!PAPER] · §2.4.4 · page 14
> [![Trained with rounding, after the rotation, and not for windows](/img/papers/deepseek-v41/p6-train.png)](/img/papers/deepseek-v41/p6-train.png)
>
> **What it says:** QAT comes "during post-training". The authors "quantize the cache after RoPE", since doing it before "yields only a marginal accuracy improvement" and costs time in writing. The windows stay at 8 bits: "We retain FP8 for the SWA KV cache due to its sensitivity to quantization."
>
> **What it means:**
>
> **Quantization-aware training**, QAT, means: round the numbers already in training, so that the model learns to live with it. But rounding is a staircase: it has no useful slope to learn from. V4 had a simple way out for its weights. It rounds on the way forward, and on the way back it acts as if nothing was rounded. This is the **straight-through** trick. The V4.1 paper does not say how it does it for the memory.
>
> **RoPE** is the turning that marks positions. If you store the card after the turning, you can use it at once. If you store it before, you must turn it again at every use.

And the windows? The paper found them sensitive to rounding. They also do not grow with the text, so for a long text there is little to gain.

## We squeeze a real memory

How much does this rounding hurt a model that did **not** practise? We took a small open model with half a billion weights, Qwen2.5-0.5B. It reads 512 tokens, and we squeeze its stored memory. Of the next 128 tokens, it gets the first one and must predict the other 127.

[![Terminal: one group by hand, and the loss of a real model with four formats](/img/papers/deepseek-v41/v41_part6_fp4-run.png)](/img/papers/deepseek-v41/v41_part6_fp4-run.png)

The **loss** says how surprised the model is by the true next token, so smaller is better. In full precision, it is 2.474. With 8 bits it is only 0.008 higher. With the 4-bit format of the paper, it is 0.074 higher. The 7.6% in the table is something else: how much the stored numbers themselves have changed. If 64 numbers share a scale, the extra loss is a little larger, 0.093.

The last line is the 4-bit format that many chips know. It has one scale for 32 numbers, and this scale must be a power of two. It costs 0.602, eight times as much. So the choice of the format matters. The authors could choose freely because the chip does not have to multiply the stored numbers.

But even the good format costs something in a model that never practised. That is why V4.1 trains with it.

{{FIG:loss|Extra loss compared with a memory in full precision. The blue bar is the format of the paper.}}

> [!WARNING] What this test does not show
> This is another model, and it was not trained with rounding. Its memory also looks different: in each layer, 2 keys and 2 values of 64 numbers for a token. So the test shows how the formats compare, and that a model without practice pays a price. It does not show the loss of V4.1, which trained with its format.

> [!TIP] Try it yourself
> A list has 1,024 normalized numbers. How large can one of them be at most? And how many bytes does the list need in the format of the paper?

<details><summary>The answer</summary>

At most $$\sqrt{1{,}024} = 32$$. Bytes: $$1{,}024 / 2 = 512$$ for the numbers, and $$1{,}024 / 16 = 64$$ for the scales. Together 576.

</details>

> [!TAKEAWAYS]
> - A 4-bit number in this format has 8 sizes and a sign: 15 values.
> - Each group of 16 numbers has its own scale of 8 bits. So a card needs 288 bytes in place of 584.
> - Small groups keep the damage of one large number local.
> - Normalized lists of 512 cannot hold a number much larger than 22.6. The format reaches 2,688, so large numbers need no second scale.
> - The rounding happens already in training. Windows keep 8 bits.

## Check yourself

<details><summary>Why can the authors use a format that some chips cannot calculate with?</summary>

The numbers are only stored in it. Before the calculation, they are turned back into a format that the chip can multiply.

</details>

<details><summary>A group has the numbers 12 and 0.3 and fourteen others near 0.3. What happens to the small ones?</summary>

The scale is $$12 / 6 = 2$$. So 0.3 becomes 0.15 before rounding, and the nearest allowed size is 0. All small numbers of the group are lost.

</details>

<details><summary>Why does turning a pair of numbers not make the largest possible number larger?</summary>

A turn can make (3, 4) into (5, 0). One number grew, but the squares still add up to 25. So the sum over all 512 numbers stays what it was, about 512 at most, and no single square can be larger.

</details>

The memory is done: shared, without photos, in small writing. Next comes the path between the layers, where V4.1 saves every second trip to the shelf. [Part 7](part-7-read-the-stream-once.md) counts the trips.

## The page on one map

{{MAP:part-6-four-bits-for-the-memory}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
