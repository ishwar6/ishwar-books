---
title: "The Big Idea: One Memory, Many Readers"
description: "The first pages of the paper in its own words: a larger model whose memory of a text is four times smaller. We rebuild its main chart and read its second one dot by dot."
part: 1
covers: "Title, Abstract, Figures 1 and 2, §1"
date: 2027-01-02
tags: [deepseek, kv-cache, long-context, mixture-of-experts, llm]
---

The archive house has 40 floors. In the old house, almost every floor had its own cabinet about the same book. Carrying a book in meant filling dozens of cabinets.

In the new house there are four. Nearly all other floors walk to the nearest cabinet below them. Only for the newest lines of the book does each floor still keep notes of its own. The book is described less often, and yet the house answers better than before.

That is DeepSeek-V4.1-Flash, and a floor is one **layer** of the model. This page shows the idea in the paper's own words. Each box holds a piece of the paper, and then what it means.

## The title {§Title}

> [!PAPER] · Title · page 1
> [![The title of the paper](/img/papers/deepseek-v41/p1-title.png)](/img/papers/deepseek-v41/p1-title.png)
>
> **What it says:** "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression"
>
> **What it means:**
>
> A **token** is a piece of text, often a word or a part of one. While a model reads, it stores numbers for each token, called keys and values. Later tokens can look them up, so the whole old text need not be read again. This memory is the **KV cache**.
>
> "Compression" means to keep it in fewer bytes. So the title does not promise a cleverer model. It promises a model that needs less room.

## The problem {§Abstract}

> [!PAPER] · Abstract · page 1
> [![Agents read much, reading is expensive, and caches are large](/img/papers/deepseek-v41/p1-problem.png)](/img/papers/deepseek-v41/p1-problem.png)
>
> **What it says:** work has become "increasingly input-heavy". Reading, called prefill, "remains computationally expensive", and "large KV caches continue to strain HBM and SSD capacity".
>
> **What it means:**
>
> "Input-heavy" means that the model reads far more than it writes. An agent opens files, pages and tool results, and answers with a few lines. HBM is the fast memory on the GPU, and SSD is the disk. [The Background page](background-the-road-to-v4-1.md) counts such a session.

There are three costs: the work of reading, the room for the memory, and the time to move it. V4.1 works on all three: it calculates less, stores less, and so has less to move.

## The model in four numbers {§Abstract}

> [!PAPER] · Abstract · page 1
> [![552B weights, a million tokens, 16B active for writing and 8B for reading](/img/papers/deepseek-v41/p1-model.png)](/img/papers/deepseek-v41/p1-model.png)
>
> **What it says:** the model has "552B backbone parameters" and contexts "of up to one million tokens". It "activates 16B parameters per token during decode but only 8B parameters during prefill".
>
> **What it means:**
>
> **Parameters**, or weights, are the trained numbers of a model. B is a billion. The model is a **mixture of experts**: it has many groups of weights, and each token uses only a few. So 552 billion are there, and 16 billion work on a token. "Backbone" means the main part. Beside it stand [tables with another 196 billion](part-8-look-up-and-guess-ahead.md).
>
> The new part is the second number. While the model reads (**prefill**), only 8 billion work. While it writes (**decode**), it is 16 billion. Most tokens of a long text pass only half of the floors. The last 128 tokens also pass the other half. The upper half still knows the whole text, because it uses a cabinet that the lower half has filled.

V4-Flash had 284 billion weights and 13 billion at work. So the main part of V4.1-Flash is almost twice as large. A usual design would also have a larger memory. Here it got smaller.

## Smaller in two places {§Abstract}

> [!PAPER] · Abstract · page 1
> [![890 bytes per token on the GPU, and one eighth on disk](/img/papers/deepseek-v41/p1-bytes.png)](/img/papers/deepseek-v41/p1-bytes.png)
>
> **What it says:** "cross-layer KV cache reuse" and "FP4 KV caching" reduce the global cache to "890 bytes per token, roughly 1/4" of V4-Flash. With "SWA Bounded Replay", the persistent cache falls to "roughly 1/8".
>
> **What it means:**
>
> "Cross-layer reuse" is the shared cabinet. "FP4" is a number with only 4 bits. Both make the **global** cache smaller, the one that grows with the text and lies on the GPU.
>
> The **persistent** cache is the long-lived copy, for a text that may come back. There, V4.1 also leaves out a part that V4 stored: the **windows**, the notes of each layer about the newest 128 tokens. V4 saved a copy of them at each question and each answer. V4.1 computes them again, quickly and nearly the same.

Where do a quarter and an eighth come from? Start on the GPU. The idea in one sentence: if a text has $$N$$ tokens and each leaves $$b$$ bytes, the memory is

$$
\text{memory} = b \times N
$$

With 890 bytes and 1,048,576 tokens, that is 933 million bytes, or 0.93 GB. A server cannot change $$N$$, because the visitor brings the text. It can only change $$b$$.

Our script rebuilds $$b$$ for four generations from the published settings:

[![Terminal: bytes per token of four models, and how many texts fit in 40 GB](/img/papers/deepseek-v41/v41_part1_room-run.png)](/img/papers/deepseek-v41/v41_part1_room-run.png)

We also asked what each of the two cuts gives alone. In V4.1, three lists have one entry for two tokens, and one list has an entry for each. So two tokens leave five entries. With the number formats of V4, an entry has 652 bytes. That would be $$5 \times 652 / 2 = 1{,}630$$ bytes for a token. With the new formats it has 356, and $$5 \times 356 / 2 = 890$$.

 So the new plan of lists gives a factor of about 2.2, and smaller numbers give about 1.8. The plan contains more than sharing: V4.1 also presses the text less. Sharing alone is counted in [Part 4](part-4-one-memory-for-many-layers.md). Together:

$$
\frac{3{,}514}{1{,}630} \times \frac{1{,}630}{890} \approx 2.16 \times 1.83 \approx 3.95
$$

{{FIG:rk1_steps|Two cuts, one after the other. The step in the middle is our own count. Such a model does not exist.}}

Now the disk. In V4, by the paper, about half of it was global memory and about half was windows of recent text. Call each half $$\tfrac12$$. V4.1 stores no windows there, and its global memory is a quarter:

$$
\frac12 \times \frac14 = \frac18
$$

{{FIG:rk1_disk|In V4.1, the windows are not kept on disk. What is left shrinks to a quarter.}}

[Part 5](part-5-only-the-last-128.md) explains how the model lives without the stored windows.

## The chart of page 1 {§Figure 1}

> [!PAPER] · Figure 1 · page 1
> [![Figure 1: test scores on the left, bytes per token on the right](/img/papers/deepseek-v41/p1-figure1.png)](/img/papers/deepseek-v41/p1-figure1.png)
>
> **What it says:** the cache for each token shows "approximately 4-fold and 437-fold reductions" against V4-Flash and the first model.
>
> **What it means:**
>
> Read the right side from top to bottom. The bars soon become too short to see. The first model, from November 2023, left 389,120 bytes for each token. That is a small book for every token. Now it is 890 bytes, about as much as one long paragraph of plain text.
>
> The left side shows four tests for agents. V4.1-Flash has the highest bar in three of them. In Terminal-Bench 3.0 it has 30.0, and two closed models are ahead with 43.3 and 34.4.

Our script gives the same four numbers, and $$389{,}120 / 890 \approx 437$$. The last column of our output turns this into something a server feels. Suppose 40 GB of a GPU are free, and every visitor brings 1,048,576 tokens. Then V4-Flash has room for 10 of them, and V4.1-Flash for 42.

> [!WARNING] What this count does not show
> We count packed bytes of the global memory only. A real server also needs room for the windows, for its bookkeeping and for the weights. The 40 GB are our example.

## The work for one more token {§Figure 2}

A small memory would be little help if the model had to work harder to use it. The second figure of the paper is about that.

> [!PAPER] · Figure 2 · page 5
> [![Figure 2: work per written token against the length of the text](/img/papers/deepseek-v41/p1-figure2.png)](/img/papers/deepseek-v41/p1-figure2.png)
>
> **What it says:** the work is counted "by weighting BF16, FP8, and FP4 operations by 1, 0.5, and 0.25". V4.1-Flash "maintains nearly constant Decode FLOPs as context length increases".
>
> **What it means:**
>
> **FLOPs** are small calculations, such as one multiplication. Some use numbers with 16 bits, some with 8 and some with 4. Many chips can do more of the small ones at once. So the authors count each with a weight, like coins of different value. A **GFLOP** is a billion of them. This is a count of work, not a measured time.

As a formula, with $$n$$ for how many calculations of each kind one token needs:

$$
F = 1 \cdot n_{16} + \tfrac12 \cdot n_{8} + \tfrac14 \cdot n_{4}
$$

With 10 calculations of 16 bits, 20 of 8 bits and 40 of 4 bits, this gives $$10 + 10 + 10 = 30$$. Seventy calculations count as 30.

> [!PAPER] · §1 · page 5
> [![256 times more text, one quarter more work](/img/papers/deepseek-v41/p1-quarter.png)](/img/papers/deepseek-v41/p1-quarter.png)
>
> **What it says:** making the context longer "256-fold, from 4K to 1M, increases its Decode FLOPs by only 1/4".
>
> **What it means:**
>
> A model with ordinary attention compares each new token with all old ones. So with 256 times more text, this part of the work is 256 times larger. In V4.1 a layer looks at no more than 512 chosen entries and its window of 128 tokens, however long the text is. Only the choosing still grows with the text.

We checked this on the figure itself. It is a picture, so we measured where the two blue lines stand, dot by dot:

[![Terminal: readings of two curves of Figure 2](/img/papers/deepseek-v41/v41_part1_flops-run.png)](/img/papers/deepseek-v41/v41_part1_flops-run.png)

{{FIG:flops|Our readings of Figure 2, with equal steps from zero on the left side. Along the bottom, each step is still a multiplication. For short texts the older model does less work.}}

The line of V4.1-Flash goes from 20.0 to 25.6, so about 1.28 times. That is 28% more, close to the "1/4" of the paper. The line of V4-Flash goes up 3.7 times.

The drawing shows something that the text does not say. Up to about 64K tokens, V4-Flash needs **less** work for each written token. V4.1-Flash is the larger model, and for a short text that counts more. The lines cross somewhere between 64K and 128K. The design pays off for long texts, and that is what it was made for.

## Three levers {§1}

> [!PAPER] · §1 · page 4
> [![Architecture, precision and deployment](/img/papers/deepseek-v41/p1-levers.png)](/img/papers/deepseek-v41/p1-levers.png)
>
> **What it says:** the compression comes from "model architecture, cache precision, and deployment strategy". The authors focus on "simplifying the global branch while largely preserving the local attention design".
>
> **What it means:**
>
> Architecture is how the model is built, precision is how many bits a number gets, and deployment is how it runs on the servers. Nearly every layer looks at a text in two ways. Close up, it sees the newest 128 tokens. Far away, it sees a few chosen entries of the whole text. V4.1 leaves the close look almost as it was. It saves on the far look, and it stops storing the close one on disk.

{{FIG:parts|The plan of V4.1 as four questions, and where this series answers them.}}

The paper has more: [a cheaper shortcut between layers](part-7-read-the-stream-once.md), [tables that the model looks things up in](part-8-look-up-and-guess-ahead.md), and [a dial for how long it thinks](part-12-a-dial-for-thinking.md). But the memory is the heart of it.

> [!TIP] Try it yourself
> A model leaves 1,200 bytes for each token. You let pairs of layers share a memory, and you store each number with half of the bits. How many bytes are left, if nothing else is stored?

<details><summary>The answer</summary>

$$1{,}200 \times \tfrac12 \times \tfrac12 = 300$$ bytes. The two cuts multiply, because one changes how many lists are stored and the other how large each list is.

</details>

> [!TAKEAWAYS]
> - V4.1-Flash has 552 billion weights in its main part. 16 billion work on a token that it writes, and 8 billion on a token that it reads.
> - The global memory is 890 bytes for each token: about 4 times less than V4-Flash and 437 times less than the model of 2023.
> - By our count, the new plan of lists gives a factor of 2.2 and 4-bit numbers give 1.8.
> - On disk, the windows are not stored either. That leaves about one eighth.
> - A text that is 256 times longer needs only about a quarter more work for each written token.
> - For texts below about 64K tokens, the smaller V4-Flash does less work for each token.

## Check yourself

<details><summary>Why can a server not simply buy more GPU memory?</summary>

It can, but every visitor brings a whole text. Suppose each text needs 50 GB and 100 GB are free. Then there is room for two. Cutting the bytes helps every visitor at once.

</details>

<details><summary>For a text of 16K tokens, does Figure 2 tell you which model reads it with less work?</summary>

No. It shows the work for **writing** one more token. There, V4-Flash needs less at this length. Reading is a different calculation. [Part 3](part-3-read-with-half-the-model.md) compares V4.1 with a model that reads with all its 40 layers, but not with V4-Flash.

</details>

<details><summary>Does 1/8 on disk mean that each stored text is exactly eight times smaller?</summary>

No. It is a rounded number for DeepSeek's service as a whole. A text with many short steps had more windows on disk, so it gains more.

</details>

Before we open the cabinets, we should know the house. [Part 2](part-2-the-whole-machine.md) walks through all 40 floors and counts the weights.

## The page on one map

{{MAP:part-1-the-big-idea}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
