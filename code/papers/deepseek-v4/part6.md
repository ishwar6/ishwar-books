---
title: "The Memory Bill: Count Every Byte"
description: "We weigh one stored card of DeepSeek-V4 byte by byte, rebuild the memory chart from the first page of the paper, and see how the cards are kept on disk."
part: 6
covers: "§2.3.4, Figure 1 (right), §3.5 with Figure 6"
date: 2027-01-01
tags: [deepseek, kv-cache, quantization, inference, llm]
---

How much does a memory weigh? For one stored card of V4, we can count every byte.

One card takes **584 bytes**. That is about 100 words of plain text. From this number we can estimate the memory of a whole text, even the chart on the first page of the paper.

This is the packed size. A real server needs more: for the tokens that the next card needs, for empty space between blocks, and for its own bookkeeping.

Mira has to know it too. The desk is small, the cabinet has a fixed width, and the cellar is cheap but slow.

## Weigh one card {§2.3.4}

> [!PAPER] · §2.3.4 · page 13
> [![Formats: BF16 for positions, FP8 for the rest](/img/papers/deepseek-v4/p6-format.png)](/img/papers/deepseek-v4/p6-format.png)
>
> **What it says:** "BF16 precision is used" for the position numbers, and "FP8 precision is applied to the remaining dimensions". This makes the cache smaller "by nearly half compared with pure BF16 storage".
>
> **What it means:**
>
> BF16 and FP8 are ways to write a number with 16 or 8 bits, so with 2 bytes or 1. A card has 512 numbers. The 64 that carry the position need more care and get 2 bytes. The other 448 get 1 byte.

An FP8 number covers only a small range. So each group of 64 gets its own **scale**, a factor of 1 byte. The 448 numbers make 7 groups, so 7 scales. One empty byte fills them up to 8, as [DeepSeek's notes on its attention code](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7) say. Now add up:

$$
448 \times 1 + 64 \times 2 + 7 + 1 = 584 \text{ bytes}
$$

{{FIG:rk6_card|One card, or one token in the window. Most of it is content with 8 bits for each number.}}

In BF16 alone, a card would take $$512 \times 2 = 1{,}024$$ bytes. So 584 is 57% of that: "nearly half" is saved, as the paper says.

The scorer of CSA has its own small cards, its **headings**. They have 128 numbers of 4 bits, which is 64 bytes. Here each group of 32 numbers has a scale of 1 byte, so 4 bytes more. Together that is 68 bytes.

## From one card to one token

A CSA layer makes one card and one heading for every 4 new tokens. An HCA layer makes one card for every 128. So the memory grows in steps, and we count the average for one token. The idea in one sentence: add up, over all layers, the bytes of a card divided by the new tokens it needs.

$$
b = n_{\text{CSA}} \cdot \frac{584 + 68}{4} + n_{\text{HCA}} \cdot \frac{584}{128}
$$

| Symbol | Meaning | V4-Pro | V4-Flash |
|---|---|---|---|
| $$n_{\text{CSA}}$$ | layers with one card per 4 tokens | 30 | 21 |
| $$n_{\text{HCA}}$$ | layers with one card per 128 tokens | 31 | 20 |
| $$b$$ | bytes of cards and headings for each token, on average | 5,031 | 3,514 |

Flash has 43 layers, but only 41 are in the table. Its first two layers have only the window of the newest 128 tokens. They make no cards, so they add nothing here.

This formula is ours. It puts together the paper's settings and the formats in DeepSeek's code. For V4-Pro:

$$
30 \times 163 + 31 \times 4.5625 = 4{,}890 + 141.4375 = 5{,}031.4375 \text{ bytes}
$$

{{FIG:where|Almost everything comes from the CSA layers. The 31 HCA layers are nearly free.}}

Look at the last bar. More than half of the layers of V4-Pro use only 141 of 5,031 bytes. So HCA layers save a lot of memory. The order of the layers does not matter for this sum, only how many there are of each kind.

## Rebuild the chart of page 1 {§Figure 1}

V3.2 keeps one entry for each token in each of its 61 layers. Its numbers are packed in another way:

- The entry has 512 numbers of 1 byte, 4 scales of 4 bytes, and 64 numbers of 2 bytes. That is $$512 + 16 + 128 = 656$$ bytes.
- The entry for the scorer has 128 numbers of 1 byte and a scale of 4 bytes. That is 132 bytes.

Together that is 788 bytes, and $$61 \times 788 = 48{,}068$$ bytes for each token. A script builds these packed entries as small arrays, asks for their size, and multiplies:

[![Terminal: bytes per token and gigabytes at a million tokens](/img/papers/deepseek-v4/v4_part6_bytes-run.png)](/img/papers/deepseek-v4/v4_part6_bytes-run.png)

{{FIG:chart|Our estimate, drawn like the lower right chart of Figure 1. The line of V3.2 goes on far beyond the 128K tokens that it supports.}}

Take the longest text, 1,048,576 tokens, and add the window to the cards. Then V4-Pro needs 5.28 GB and V4-Flash 3.69 GB. For V3.2 we get 50.40 GB. That number is only for comparison, because V3.2 supports 128K tokens, which means 131,072. [Its settings file](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) lists 163,840 positions, also far fewer.

So our estimates are 9.545 and 13.666 times smaller. Rounded, these are the 9.5 and 13.7 that the paper prints. The paper calls its own numbers estimates too.

As blocks of one GB, the three caches look like this:

{{SCENE:pp_v4_bill|The cache of one text in three models, drawn to one scale. Pick a longer text: the pile of V3.2 grows much faster than the two of V4.}}

The upper chart, about the **work** for one token, we did not rebuild. It depends on how DeepSeek counts operations of different sizes, and the paper does not give the formula.

> [!PAPER] · §2.3.4 · page 13
> [![About 2% of a common configuration](/img/papers/deepseek-v4/p6-gqa.png)](/img/papers/deepseek-v4/p6-gqa.png)
>
> **What it says:** compared with "BF16 GQA8", a common kind of attention, the cache falls to "approximately 2%" in "the 1M-context setting".
>
> **What it means:**
>
> In GQA8, 8 groups of heads store a key and a value of 128 numbers each, with 2 bytes for each number. That is $$8 \times 2 \times 128 \times 2 = 4{,}096$$ bytes in each layer. V4-Pro has 61 layers, so such a model would store 249,856 bytes for each token. At 1,048,576 tokens that is 262 GB, and $$5.28 / 262$$ is 2.0%.
>
> For a short text the share is larger, because the window has a fixed size. At 128 tokens it is about 16%.

> [!WARNING] A common mistake
> "The cache is 10 times smaller, so V4-Pro is 10 times cheaper to run." The cache is one cost of many. The weights still take 865 GB on disk, and the experts must still work for each token.

> [!TIP] Try it yourself
> Suppose V4-Pro used only CSA layers, 61 of them. How many bytes of cards and headings would one token leave, on average?

<details><summary>The answer</summary>

$$61 \times 163 = 9{,}943$$ bytes, almost twice as much. The HCA layers halve the bill.

</details>

## A tray and a cabinet {§3.5.1}

Serving many users at once needs order in the memory. Many systems cut it into blocks, and every block holds the same number of entries. V4 does not fit into this pattern. In the same stretch of text, a CSA layer makes 32 cards and an HCA layer makes one. And the window follows other rules: its old entries are written over.

> [!PAPER] · Figure 6 · page 22
> [![The layout of the cache in two parts](/img/papers/deepseek-v4/p6-figure6.png)](/img/papers/deepseek-v4/p6-figure6.png)
>
> **What it says:** there are "two primary components: a classical KV cache for CSA/HCA, and a state cache for SWA and unready-for-compression tokens".
>
> **What it means:**
>
> SWA is the window of the newest tokens. The **state cache** is a tray: it has a fixed size, and each request gets one. It also holds what the next card needs. In HCA that is the unfinished block, up to 127 tokens. In CSA it is up to 3 unfinished tokens and the 4 tokens before them, because each card also draws on the block before.
>
> The **KV cache** is a cabinet. It gets a new drawer for every 128 tokens, or for a multiple of 128. A finished card never changes.

{{FIG:rk6_cabinet|The tray holds the window and what the next card needs. The cabinet holds finished cards. The numbers on a drawer are for one layer: 32 cards in CSA, or 1 in HCA.}}

Why 128 tokens for a drawer? A drawer should hold only whole cards, of both kinds. So its size must be a multiple of 4 and of 128. DeepSeek may use any such number. The smallest one is called the least common multiple, lcm:

$$
\text{lcm}(4, 128) = 128, \qquad k_1 = \frac{128}{4} = 32, \qquad k_2 = \frac{128}{128} = 1
$$

Here $$k_1$$ is the number of cards in a drawer for each CSA layer, and $$k_2$$ for each HCA layer. All layers of V4-Pro together put $$30 \times 32 = 960$$ CSA cards, 960 headings and 31 HCA cards into it. With 4 and 6 tokens on a card, the drawer would need 12 tokens, for 3 and 2 cards.

The tray stays small. For V4-Pro the window takes $$61 \times 128 \times 584$$ bytes, about 4.6 MB. It does not grow with the text. What the next card needs comes on top, but that is never more than 127 tokens in a layer.

## The cellar: cards on disk {§3.5.2}

Many requests begin with the same text. Think of an agent that sends its whole history again at every step. It would be a waste to read it again each time.

> [!PAPER] · §3.5.2 · page 23
> [![Cards go to disk](/img/papers/deepseek-v4/p6-disk.png)](/img/papers/deepseek-v4/p6-disk.png)
>
> **What it says:** V4 uses "an on-disk KV cache storage mechanism to eliminate repeated prefilling for shared-prefix requests".
>
> **What it means:**
>
> A **prefix** is the first part of a text. **Prefilling** is the work of reading it. Say a new request begins with 100,000 tokens that were saved before. If they are still on disk, V4 fetches their finished cards.
>
> Here $$100{,}000 = 781 \times 128 + 32$$. So the last 32 tokens have no HCA card yet and must be read again. The window may need more work, as we will see. [DeepSeek's rules](https://api-docs.deepseek.com/guides/kv_cache/) ask for a full match with a saved beginning.
>
> This cache is the reason for the cheap "cached input" in the [price list](background-the-road-to-v4.md).

The cards are easy: store them all. The window is harder.

> [!PAPER] · §3.5.2 · page 23
> [![Three ways to store the window](/img/papers/deepseek-v4/p6-three.png)](/img/papers/deepseek-v4/p6-three.png)
>
> **What it says:** the window entries, if kept for every token, are "approximately 8 times larger" than the cards. There are "three distinct strategies": "Full SWA Caching", "Periodic Checkpointing" and "Zero SWA Caching".
>
> **What it means:**
>
> A new request may branch off at any place in the old text. To restore the window there, V4 needs the last 128 entries of the shared part, or all of them if it is shorter. The next token then takes one of the 128 places itself. So you must keep all entries, or some of them, or compute them again.

Check the "8 times" first. Window entries for every token would take $$61 \times 584 = 35{,}624$$ bytes. The cards without headings take 4,521. That is 7.9 times.

The third way keeps no window entries, and yet it works. Why? The cards are still on disk, and they cover everything old. Apart from them, the entry of a token depends only on the last 128 tokens of the layer below. So it is enough to go back 128 tokens for each layer:

$$
128 \times 61 = 7{,}808 \text{ tokens}
$$

Read only these again, with the stored cards, and the window is right. For a text of a million tokens, that is less than 1%. If the saved text is shorter than 7,808 tokens, read all of it.

We checked the window part of this rule in small random networks. They have a window but no cards. How far back must we start, so that the last window comes out the same, up to rounding?

[![Terminal: how far back to start, and three ways to store the window](/img/papers/deepseek-v4/v4_part6_disk-run.png)](/img/papers/deepseek-v4/v4_part6_disk-run.png)

The rule is safe here. It even goes back a few tokens more than needed, one for each layer after the first. The reason: a window of $$W$$ tokens includes the token itself, so each further layer reaches back only $$W - 1$$. That is 7 or 15 tokens in our networks, and 127 in V4.

{{FIG:tradeoff|Only the cost of the window. The cards come on top, about 1.01 GB in every row. Our count for V4-Pro, with visitors who stop at random places.}}

The lower half of our output compares the ways for a text of 200,000 tokens. Keeping every window entry takes 7.12 GB more. Yet each visitor reads at most 128 of the 200,000 places, or 0.064%. All 100,000 visitors together do touch almost every place.

Now keep a copy of the window every 8,192 tokens. That makes 24 copies of 4.56 MB, so only 0.11 GB. A visitor who shares $$h$$ tokens takes the last copy at or before that place, and reads the rest again. If there is no copy yet, it starts at the beginning. Either way it reads the remainder of $$h / 8{,}192$$, on average about 4,060 tokens. Exactly at a copy, that is 0.

This restores the window only. To go on with CSA cards, the model also needs what the last 4 tokens prepared for the next card. If that was not saved, it must be computed again.

Look at the row with 32,768. It needs more reading than no copy at all. A clever system would then use the third way, which never reads more than 7,808. DeepSeek built all three ways, and chooses "the most suitable strategy" for each deployment. The paper does not say which one serves its API.

> [!WARNING] What this test does not show
> We count bytes and tokens, not seconds. Our visitors stop at random places. Real agents mostly continue at the end, so their numbers would be different.

> [!TAKEAWAYS]
> - One card has 584 bytes: 448 numbers with 1 byte, 64 with 2 bytes, 7 scales and 1 empty byte.
> - On average, a token adds about 5,031 bytes of cards and headings in V4-Pro, and 3,514 in V4-Flash. In V3.2 it was 48,068.
> - With the window added, at 1,048,576 tokens, this gives the 9.5 and 13.7 times of Figure 1.
> - Finished cards lie in drawers for 128 tokens, or a multiple of it. The window and what the next card needs lie in a tray of fixed size.
> - On disk, the cards are all kept. The window can be kept, kept in part, or computed again.

## Check yourself

<details><summary>Why do the position numbers get 16 bits and the others only 8?</summary>

The paper does not explain it. A comment in DeepSeek's code says "for positional precision". Rounding a turned pair of numbers can change its angle a little. Attention uses this angle to feel the distance between two tokens.

</details>

<details><summary>V4-Pro has more HCA layers than CSA layers. Why do they hardly count in the bill?</summary>

One HCA card serves 128 tokens, so a token pays only 4.6 bytes for it. In a CSA layer it pays 163, for a quarter of a card and of a heading.

</details>

<details><summary>Why is the tray not stored in the cabinet too?</summary>

The cabinet only grows with the text, and its finished cards never change. The tray is written over all the time and has the same size for every text.

</details>

<details><summary>Flash has 43 layers. No window entries are stored. How many tokens are enough to read again?</summary>

$$43 \times 128 = 5{,}504$$ tokens, or the whole saved text if it is shorter.

</details>

That closes the archive. The next question is how such a model learns. [Part 7](part-7-the-muon-optimizer.md) looks at the rule that changes the weights after each step.

## The page on one map

{{MAP:part-6-the-memory-bill}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [DeepSeek's attention code, in the version for V4](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
