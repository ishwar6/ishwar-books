---
title: "The Road to V4.1"
label: Background
order: 0
description: "An assistant that works for hours reads far more than it writes. This page shows where its memory lives, what V4 left open, and two older ideas that V4.1 builds on."
covers: "§1, first half"
date: 2027-01-02
tags: [deepseek, kv-cache, agents, long-context, llm]
---

Mira runs an archive. Once, visitors came with one short question. Now a new kind of visitor comes: an assistant that stays all day. It asks for a file, reads it, writes one line, and asks for the next file.

By the evening it has read a whole shelf and written half a page. Each time it comes back to the desk, everything that it read before must be there again.

This is how an **agent** uses a language model. DeepSeek-V4.1-Flash was built for this visitor. You can read this page first, or come back to it later.

Four words will help:

- A **token** is a piece of text, often a word or a part of one.
- The **context** is all the text that the model can see at one moment.
- The **KV cache** is the model's memory of this text. For each earlier token it stores **keys**, by which it is found, and **values**, which are then used. So the whole old text need not be read again. One stored piece is called an **entry**.
- **Prefill** is the work of reading. **Decode** is the work of writing, one token after the other.

## A visitor who reads all day {§1}

> [!PAPER] · §1 · page 4
> [![Long-horizon agents need storage, reuse and transfer of large caches](/img/papers/deepseek-v41/pb-agents.png)](/img/papers/deepseek-v41/pb-agents.png)
>
> **What it says:** agents need "not only efficient long-sequence processing, but also the persistent storage, reuse, and transfer of large KV caches". Because computing got cheaper, "persistent storage and data movement" are now "increasingly prominent bottlenecks".
>
> **What it means:**
>
> A bottleneck is the narrowest place, the one that slows down everything else. V3.2 and V4 made the calculation much cheaper for long texts. It still counts. But now the memory counts more and more: it must be kept, found again and carried around.

How one-sided is such a session? We wrote one and counted it. Our script plays an assistant that looks for an error in a part of Python's own library. In the first step it gets a question and asks for a file. In each of the next 12 steps, one real file arrives. So each thing that was written or read is old text one step later.

We count with DeepSeek's own table of tokens. No model runs here.

[![Terminal: new, old and written tokens in each of 13 steps](/img/papers/deepseek-v41/v41_partb_session-run.png)](/img/papers/deepseek-v41/v41_partb_session-run.png)

{{FIG:steps|The blue part is new in each step. The other part was read before. It only grows.}}

The model writes 389 tokens in total. It reads 41,659 new ones: 107 for each token that it writes.

Now look at the old text. In step 13 there are 40,541 old tokens in front of the last file. A model that saved nothing between the steps would have to read them again, and it would do so in every step. Write $$n_i$$ for the new tokens of step $$i$$ and $$w_i$$ for the tokens that it writes. Then step $$i$$ must read everything up to that point:

$$
\text{read in step } i = n_i + \sum_{j < i} (n_j + w_j)
$$

The sum is the old part. A tiny case: three steps, each with 10 new tokens and 1 written. They read 10, then $$10 + 11 = 21$$, then $$10 + 22 = 32$$. That is 63 tokens in place of 30.

In our session, the old parts of all 13 steps add up to 218,567 tokens. With nothing saved between the steps, the model reads $$41{,}659 + 218{,}567 = 260{,}226$$ tokens. That is 669 for each token that it writes. With a perfect memory, it is 107. The memory is worth a lot, and that is why a server wants to keep it.

> [!WARNING] What this count does not show
> We chose the files and the 13 steps. Real sessions are longer or shorter, and some write much more. The pattern is the point: new text comes in large pieces, and old text comes back each time.

## Three places for a memory {§1}

A server cannot keep the memories of all its visitors in one place. Fast memory is small, and large memory is slow.

{{FIG:rkb_places|The same memory moves between three places. Each step down is larger and slower.}}

> [!PAPER] · §1 · page 4
> [![Global KV dominates, and each place has its own limit](/img/papers/deepseek-v41/pb-places.png)](/img/papers/deepseek-v41/pb-places.png)
>
> **What it says:** for long texts, "global KV therefore dominates the runtime KV footprint, which is constrained by HBM capacity". Some of it is "persisted for prefix reuse" and is "constrained by SSD and host memory capacity".
>
> **What it means:**
>
> **HBM** is the fast memory on the GPU. **Host memory** is the main memory of the machine around it. **SSD** is its disk. While the model works on a text, the memory must be in HBM. Between two steps it may wait on disk, so that the GPU can serve somebody else.
>
> The paper also names two kinds of memory. The **global** kind covers the whole text and grows with it. The other kind covers only a **window** of the newest 128 tokens, in full detail. It has a fixed size. The paper writes SWA for it, short for sliding-window attention.

So there are two bills, and this series keeps them apart:

1. What a running text needs on the GPU. For a long text, this is nearly all global memory.
2. What the server keeps of a waiting text, in main memory or on disk.

The second one has a surprise. For the running text, the window is tiny: 128 tokens of a million. On disk, V4 stored a copy of the window at two places in each step: after the question and after the answer. With many short steps, this adds up. The paper says that the windows took [nearly half of V4's stored memory](part-5-only-the-last-128.md).

## What V4 left open

V4 had already cut the global memory. It presses several tokens together: one kind of layer stores one entry for every 4 tokens, another kind one for every 128. [The V4 series](/papers/deepseek-v4) explains both.

But almost every layer still keeps its own entries. In V4-Flash, 41 of 43 layers do. Together they store 3,514 bytes for each token. 3,423 of these belong to the 21 layers with an entry for every 4 tokens. The others store only one entry where these store 32. [This count](/writings/deepseek-6-v4-and-v4-1) has all the steps.

Think of a house with 43 floors, and a cabinet on nearly every floor. All the cabinets describe the same text. Does each floor need its own?

{{FIG:rkb_house|Not all floors are drawn. In V4.1-Flash, a floor without a cabinet uses the last one below it. Only the two lowest floors have none to use. Each floor also keeps its own small window, which is not drawn.}}

## Two older ideas

Others had asked the same question before. Two papers from May 2024 point to the two cuts that V4.1 makes.

> [!PAPER] Brandon et al. (2024), Cross-Layer Attention · Abstract · page 1
> [![Sharing keys and values between neighbouring layers](/img/papers/deepseek-v41/pb-cla.png)](/img/papers/deepseek-v41/pb-cla.png)
>
> **What it says:** by "sharing key and value heads between adjacent layers", the authors "reduce the size of the KV cache by another 2×" with "nearly the same accuracy".
>
> **What it means:**
>
> Two neighbouring floors use one cabinet. Each floor still asks its own question, but both look into the same drawer. If pairs of layers share, half of the cabinets are gone. V4.1 goes further: in its upper half, 20 layers share one. [Part 4](part-4-one-memory-for-many-layers.md) is about this cut.

> [!PAPER] Sun et al. (2024), You Only Cache Once · Abstract · page 1
> [![A model that fills its cache once, in its lower half](/img/papers/deepseek-v41/pb-yoco.png)](/img/papers/deepseek-v41/pb-yoco.png)
>
> **What it says:** the model "only caches key-value pairs once", and this "enables prefilling to early exit without changing the final output".
>
> **What it means:**
>
> Here the lower half of the model fills the one cabinet, and the upper half only looks into it. This gives a second gift. To read a long text, you need only the lower half, because nothing of the upper half will be stored. The reading stops halfway up. V4.1 does this for its global memory, and sends only the last 128 tokens higher. [Part 3](part-3-read-with-half-the-model.md) is about this cut.

Ideas like these often work in small tests and then fail in a large model. V4.1-Flash is a test at full size: 552 billion weights in its main part, texts of up to a million tokens, and a public service.

## Where V4.1 stands

The first page of the paper draws the whole road as four numbers. They count the bytes of global memory for each token:

| Model | Date in the paper | Bytes for each token | What changed |
|---|---|---|---|
| The 67B model, "V1" | 2023.11 | 389,120 | the usual design, in every layer |
| V3.2 | 2025.12 | 48,068 | a pressed entry in each layer, and smaller numbers |
| V4-Flash | 2026.04 | 3,514 | one entry for several tokens |
| V4.1-Flash | 2026.09 | 890 | one memory for several layers, and numbers of 4 bits |

The last column is our summary. Look at the order of the cuts. First the entries got smaller. Then there were fewer of them along the text. Now there are fewer along the layers. These are three different directions, so their savings multiply. 

V4.1 even gives back a part of the second cut, and wins more with the third.

> [!TAKEAWAYS]
> - An agent reads far more than it writes. In our counted session, it was 107 new tokens for each written one.
> - Without a saved memory, every step would read the whole session again: 669 tokens for each written one.
> - The global memory grows with the text. The window of 128 tokens does not, but on disk V4 stored many copies of it.
> - In V4-Flash, 41 of 43 layers keep their own global memory.
> - Two older ideas show the way: neighbouring layers can share a memory, and reading can stop halfway up.

## Check yourself

<details><summary>What does a server save, and what must it still do, if it keeps the memory of the old text?</summary>

It loads the saved results in place of reading the text again. That costs storage and transport, but much less calculation. The new tokens still look into the old entries.

</details>

<details><summary>Four steps, each with 100 new tokens and 10 written ones. How many tokens does a model read if it saves nothing between the steps?</summary>

$$100 + 210 + 320 + 430 = 1{,}060$$. With a saved memory it reads 400 new ones.

</details>

<details><summary>Why does a window of fixed size fill the disk?</summary>

One window is small. But V4 stored two copies in each step. Take 10,000 tokens of text. In 10 steps, that gives 20 copies. In 50 short steps, it gives 100.

</details>

Next comes the paper itself. [Part 1](part-1-the-big-idea.md) opens its first page.

## The page on one map

{{MAP:background-the-road-to-v4-1}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
