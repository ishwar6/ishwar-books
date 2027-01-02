---
title: "One Memory for Many Layers"
description: "In V4, 41 layers keep their own list about the text. In V4.1, four layers keep one, and 34 others borrow it. We count the bytes and try the sharing on a small model."
part: 4
covers: "§2.3 introduction, §2.3.1, §4.2.1, Figure 4"
date: 2027-01-02
tags: [deepseek, kv-cache, sparse-attention, long-context, llm]
---

Every evening, each floor of the old house wrote its own set of cards about the harbour book. Floor 7 had cards, floor 8 had cards, floor 9 had cards. Mira put three of them side by side. They were not the same, but they were about the same pages.

"What if floor 9 just walks down to floor 8?" she asked.

This is the second big idea of V4.1. It sounds almost too simple. The work is in the details: who writes, who walks, and what each floor still does alone.

Each floor stands for a layer. A card is one **entry**: a row of numbers about one or more tokens. A whole set of cards is a **list**. An entry is used as key and as value at once. A key says "look here if you search for this", and a value says what to take over.

## Three sides of a block {§2.3}

> [!PAPER] · §2.3 · page 9
> [![Three multiplicative dimensions: entry size, sequence, layers](/img/papers/deepseek-v41/p4-three.png)](/img/papers/deepseek-v41/p4-three.png)
>
> **What it says:** the costs "can be reduced along three multiplicative dimensions". They are "the entry size", "the sequence dimension", where several tokens "are compressed into one entry", and "the layer dimension, where some layers reuse the caches".
>
> **What it means:**
>
> Think of the memory as a block. One side is how large an entry is. One is how many entries a list has. One is how many layers keep a list. "Multiplicative" means: the size is the product of the three sides. So if you halve two of them, a quarter is left.

{{FIG:rk4_block|The memory of a text as a block. V4 cut it along the text. V4.1 cuts the other two sides.}}

Our lists are not all equally long, so we add them one by one. As a formula, for the bytes of global memory that each token leaves:

$$
b = \sum_{\text{layers } l \text{ with a list}} \frac{e}{m_l}
$$

| Sign | Meaning |
|---|---|
| $$e$$ | bytes of one entry, with the small key for finding it |
| $$m_l$$ | how many tokens share one entry in layer $$l$$ |
| the sum | over the layers that keep a list |

**Where it comes from.** A long text of $$N$$ tokens gives $$N / m_l$$ entries in layer $$l$$, each of $$e$$ bytes. (A last group that is not full yet has no entry. In a long text, this hardly matters.) Add the layers and divide by $$N$$. The length of the text drops out.

**A small example.** A model has 12 layers with a list each, entries of 100 bytes, and one entry for each token. That is $$12 \times 100 = 1{,}200$$ bytes. Press two tokens into one entry: 600. Let groups of three layers share a list: $$4 \times 50 = 200$$. Two small cuts, and a sixth is left.

> [!PAPER] · §2.3 · page 10
> [![CSA2 uses the three dimensions jointly](/img/papers/deepseek-v41/p4-all.png)](/img/papers/deepseek-v41/p4-all.png)
>
> **What it says:** CSA2 "shares main KV and indexer K across layers and allows layers to reuse Top-K indices, with cache sharing and index reuse decoupled".
>
> **What it means:**
>
> **Main KV** is the list. **Indexer K** is a small key for each entry, which helps to find it. **Top-K indices** are a choice: the numbers of up to 512 entries that seem useful for the current question.
>
> So a layer can borrow two different things: a list, or also a choice. "Decoupled" means that it can borrow the first without the second.

How the choice is made is not a topic of this series. Here it is a box that returns up to 512 numbers. Close to it is [our page on V3.2](/writings/deepseek-5-sparse-attention-and-v3-2), which explains an older way to choose.

## Three kinds of layers {§2.3.1}

> [!PAPER] · Figure 4 · page 10
> [![Figure 4: Full, Reindex and Reuse Mode](/img/papers/deepseek-v41/p4-figure4.png)](/img/papers/deepseek-v41/p4-figure4.png)
>
> **What it says:** green blocks are "quantities computed in the current layer". Yellow blocks are "reused from the most recent Full Mode layer". Red blocks are "Top-K indices reused" from an earlier choice. "All three modes compute main Q and SWA KV in the current layer."
>
> **What it means:**
>
> Read each box from the bottom. What a layer makes itself is inside. What it borrows comes in from below.
>
> There are two questions. **Indexer Q** helps to choose entries, and only Full and Reindex layers ask it. **Main Q** decides how much weight each chosen entry gets. Every layer makes its own main Q, and keeps its own window of 128 tokens (SWA KV). Only the far memory is shared.

{{FIG:rk4_modes|The same three boxes, reduced to two decisions. The two SWA-only layers at the bottom of the house are not in this drawing.}}

- **Full.** The layer writes a new list and makes a new choice.
- **Reindex.** The layer takes the old list and makes a new choice in it.
- **Reuse.** The layer takes the old list and the old choice.

> [!PAPER] · §2.3.1 · page 11
> [![Reuse Mode, and what sharing saves](/img/papers/deepseek-v41/p4-modes.png)](/img/papers/deepseek-v41/p4-modes.png)
>
> **What it says:** a Reuse layer takes "the most recent available main KV and the latest Top-K indices" and works "without computing indexer Q or evaluating index scores". Sharing the list "reduces cache storage".
>
> **What it means:**
>
> The two kinds of borrowing save different things. Borrowing a list saves **room**. Borrowing a choice saves **work**. A Reindex layer need not make or store a list, but it chooses anew. It exists because one old choice should not serve too many layers: higher up, other parts of the text may matter.

Does a Reuse layer then do anything new? Yes. It has the same 512 entries in front of it, but it asks its own question about them. Two people can read the same page and take different things from it.

{{SCENE:pp_v41_cabinets|The 40 layers and their lists. Switch from "each layer has its own list" to the plan of V4.1, and follow one layer on its way to the nearest list below.}}

## The plan of the house {§4.2.1}

> [!PAPER] · §4.2.1 · page 22
> [![Three groups of six layers, five groups of four](/img/papers/deepseek-v41/p4-groups.png)](/img/papers/deepseek-v41/p4-groups.png)
>
> **What it says:** the encoder layers with CSA2 form "three identically configured groups of six layers". In each, "the first layer operates in Full Mode". The decoder has "five groups of four layers". Only the first group starts with Full, and the others start with Reindex.
>
> **What it means:**
>
> - Layers 0 and 1: window only.
> - Layers 2, 8 and 14: each writes a list, with one entry for **two** tokens. The five layers above it share the list and the choice.
> - Layer 20: writes one list, with an entry for **every** token. All 20 upper layers share it. Layers 24, 28, 32 and 36 choose again.

That is 4 lists, $$4 + 4 = 8$$ choices, and $$40 - 2 - 8 = 30$$ layers that borrow both.

The upper half gets the finest list ([Part 3](part-3-read-with-half-the-model.md) shows how it is made). Its list comes from the state after the lower half, and it must serve 20 layers. The authors do not press tokens together here. They do not say why.

## Simpler cards {§2.3}

> [!PAPER] · §2.3 · page 10
> [![The compressor and the indexer key are simpler than in V4](/img/papers/deepseek-v41/p4-press.png)](/img/papers/deepseek-v41/p4-press.png)
>
> **What it says:** in V4, an entry for $$m$$ tokens was made from $$2m$$ tokens, "with overlapping source entries for adjacent compressed entries". CSA2 "removes this overlap and absolute positional embedding". The small key is now made "by projecting main KV entries".
>
> **What it means:**
>
> This is about the finer lists of V4, with 4 tokens in an entry. There, each card was also about the tokens of the card before it. Now every token belongs to exactly one card. And the small key for finding a card is made from the card itself, not from the original text. Both changes remove steps.

Pressing two tokens into one entry is a weighted average, number by number. Let $$c_1, c_2$$ be the entries of the two tokens. Let $$z_1, z_2$$ be two numbers, also made from the tokens, that say how much each should count:

$$
\text{card} = \frac{e^{z_1} c_1 + e^{z_2} c_2}{e^{z_1} + e^{z_2}}
$$

This is the form of the V4 paper, without the part about positions. Each of the 512 numbers has its own pair of weights.

Take one of these numbers. Token 1 has 4 and token 2 has 8. Let $$z_1 = 0$$ and $$z_2 = 1.1$$. Then the weights are $$e^0 = 1$$ and $$e^{1.1} \approx 3$$. (This $$e$$ is the number 2.718, not the bytes of an entry.) So the card gets $$(1 \times 4 + 3 \times 8) / 4 = 7$$. The second token counts three times as much.

## The sum: 890 bytes

One entry has 288 bytes ([Part 6](part-6-four-bits-for-the-memory.md) shows why), and its small key 68. Together that is $$e = 356$$. Three lists have an entry for two tokens, one has an entry for each:

$$
b = 356 \times \Big(\frac12 + \frac12 + \frac12 + 1\Big) = 356 \times 2.5 = 890
$$

That is the number on page 1 of the paper. What would it be without sharing? Give each of the 38 layers its own list. The 18 lower ones leave $$18 / 2 = 9$$ entries for each token, and the 20 upper ones leave 20. That is $$29 \times 356 = 10{,}324$$ bytes:

[![Terminal: bytes per token with and without sharing](/img/papers/deepseek-v41/v41_part4_share-run.png)](/img/papers/deepseek-v41/v41_part4_share-run.png)

The table shows averages for a long text. V4-Flash has two kinds of entries. The 652 bytes are for those with a small key. The others, one for 128 tokens, have no key and take 584 bytes.

{{FIG:ladder|The middle bar is our own count. A list of V4.1 has more entries for each token than a list of V4. Sharing makes the sum small again.}}

The middle bar is a surprise. Without sharing, V4.1 would need about three times as much room as V4-Flash. V4 pressed 4 or even 128 tokens into an entry. V4.1 presses only 2, or none. So it gives up part of V4's cut along the text, and gains much more by sharing between layers.

## Does sharing hurt?

The paper does not show a test with and without sharing. So we made a small one. Three models have 8 layers and differ only in who keeps a list. One has 7 lists, one has 2 lists that the layers share, and one has no list, only windows of 16 letters.

First they learned ordinary text, letter by letter (strictly, byte by byte). The **loss** says how surprised a model is by the true next letter. All three were nearly the same: 1.425, 1.436 and 1.435.

That says little about sharing. A window has the current letter and 15 older ones. So through 8 layers, $$8 \times 15 = 120$$ letters back can be reached. For guessing the next letter of an ordinary text, that is almost enough.

So we made a test in which only a list can help. A piece of 96 letters comes, then 64 letters from another place, then the first piece again. A model with a good memory can copy the second copy from the first. The first copy is 160 letters away, too far for the windows.

We trained all three for 6,000 steps more. In each step, half of the texts were of this kind and half were ordinary. Then we asked for each letter of the repeated piece, always with the true letters before it:

[![Terminal: three small models and a text that comes twice](/img/papers/deepseek-v41/v41_part4_recall-run.png)](/img/papers/deepseek-v41/v41_part4_recall-run.png)

{{FIG:toy|How many letters of the repeated piece each model gets right, while it learns. Without a list, nothing far away can be found.}}

Both models with lists learn to copy: 99.7% of the letters are right at the end. We do not count the first 9 letters of the repeated piece, which a model needs to notice the repetition. The model without a list ends at 61.7%. For it, the second copy is no easier than the first.

And 2 shared lists do as well as 7 own ones. In the first 1,000 steps, the model with shared lists is a little behind. After that, the two curves lie on each other.

So in this test, several layers could find something far back in one shared list. In all three models, every layer asked its own question.

> [!WARNING] What this test does not show
> Our model has 1.5 million weights and reads short texts. Each question reads the whole list, so a wrong choice of entries cannot happen. We ran the memory test once for each version. It shows that several layers can work from one list. It cannot tell how much sharing costs in a model of the size of V4.1.

> [!TIP] Try it yourself
> Someone wants to save even more and lets layers 2 to 19 share one list with entries for two tokens. Layer 20 stays as it is. How many bytes does each token leave?

<details><summary>The answer</summary>

$$356 \times (\tfrac12 + 1) = 534$$ bytes. That is 40% less than 890. The paper does not say whether the authors tried this.

</details>

> [!TAKEAWAYS]
> - The memory is a product of three sides: size of an entry, entries along the text, and layers with a list.
> - V4.1 has 4 lists for 40 layers. Every layer still asks its own question and keeps its own window.
> - Borrowing a list saves room. Borrowing a choice saves work.
> - Without sharing, V4.1 would need 11.6 times as much room, by our count.
> - Cards are simpler than in V4: no overlap, and the small key is made from the card.

## Check yourself

<details><summary>What does a Reindex layer compute that a Reuse layer does not?</summary>

A new choice of 512 entries in the shared list. Both borrow the list, and both ask their own question.

</details>

<details><summary>Why do two layers with the same list and the same choice give different results?</summary>

Their questions differ, because each comes from the state at that layer. Also, each layer has its own window and its own experts.

</details>

<details><summary>A list with an entry for two tokens costs how much, compared with one for every token?</summary>

Half. Three such lists cost 1.5 units of 356 bytes, and the single full list costs 1.

</details>

The far memory is now small. But each layer still has its own window, and V4 kept many copies of these on disk. [Part 5](part-5-only-the-last-128.md) throws them away.

## The page on one map

{{MAP:part-4-one-memory-for-many-layers}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
