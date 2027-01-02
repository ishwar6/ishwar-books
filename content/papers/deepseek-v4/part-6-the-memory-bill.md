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

<figure class="fig sketch"><svg viewBox="0 0 600 250" role="img" aria-label="One card in bytes: 448 bytes of content, 128 bytes of position, 7 scales of 1 byte and 1 empty byte. Together 584."><text class="sk-t sk-b" x="300" y="32" font-size="23" text-anchor="middle">one card: 584 bytes</text><path class="sk-f3" d="M32 56L408 56Q420 56 420 68L420 118Q420 130 408 130L32 130Q20 130 20 118L20 68Q20 56 32 56Z"/><path class="sk-l3" d="M30.7 55.2 C108.4 57.8, 182.5 57.7, 407 55.2 M31.6 55.9 C162.8 58.7, 295.2 58.7, 408 55.5 M408 56 C415.1 54.6, 419.7 59.7, 420.5 69.7 M408.7 56.6 C418.4 55.5, 420.5 59.7, 420.7 70.2 M420 69.9 C420.7 85.3, 421.3 99.1, 419.6 120 M419.3 68.1 C418.9 81.9, 420.2 94.1, 420.4 118.9 M420 118 C418.6 125.7, 415.1 129.9, 406.7 132.2 M421.3 118.6 C418.9 124.7, 413.5 131, 405.7 127.7 M408.1 129.7 C271.4 132.3, 132.5 131.3, 33.3 130.8 M407.4 130.6 C317.2 129.1, 225.6 129.3, 32.6 129.9 M32 130 C25.6 131.8, 22 125.5, 18.3 116.6 M33.5 128.3 C24.5 132.1, 19 127.1, 22.3 119.2 M19.6 119.7 C22.1 99.7, 21.7 86.7, 20.4 69.3 M19.5 116.9 C19.2 98.7, 19.7 81.3, 20.3 68.6 M20 68 C20.7 61.7, 24.5 54.4, 33.3 54 M20.8 69.6 C21.5 59.3, 24.8 56.8, 33.6 57.7 M32 56 C32 56, 32 56, 32 56 M32 56 C32 56, 32 56, 32 56"/><text class="sk-t sk-b" x="220" y="86.7" font-size="21" text-anchor="middle">448 bytes</text><text class="sk-t" x="220" y="113.6" font-size="21" text-anchor="middle">content, 8 bits each</text><path class="sk-f4" d="M440 56L534 56Q546 56 546 68L546 118Q546 130 534 130L440 130Q428 130 428 118L428 68Q428 56 440 56Z"/><path class="sk-l4" d="M440.9 57.9 C458.2 54.5, 479.3 55.4, 533.6 57.3 M439.8 55 C475.4 54.9, 509.4 56.5, 534.4 54.9 M534 56 C543.8 54.1, 546 58.7, 546.9 66.5 M533.8 56.4 C540.8 57.2, 544.8 60.7, 547.1 69.4 M546.3 66.1 C544.7 80.5, 546 92.4, 544 120 M546.3 68.3 C546.2 79.4, 545.4 89.1, 545 117.9 M546 118 C546.7 124, 540.6 132.1, 532.8 129.7 M547.1 116.5 C547.3 126.3, 541.7 130.1, 533.9 132 M532.6 130.4 C497.7 129.5, 460.1 131.3, 442.2 131.7 M534.6 131 C508.6 130.5, 481.1 130, 440 129.9 M440 130 C434.1 129.9, 430 123.9, 429.5 116.1 M438.3 128.4 C432.9 131.3, 427.9 126.9, 426.6 116.8 M426.6 116.5 C427.9 104.2, 428.7 88, 428.8 69.8 M428.2 117.5 C427.9 103.6, 427.2 90.1, 427.9 67.2 M428 68 C429.1 57.8, 433.6 55.1, 438.6 55.9 M429.2 68.9 C429.4 58.1, 431.1 54.4, 440 55.5 M440 56 C440 56, 440 56, 440 56 M440 56 C440 56, 440 56, 440 56"/><text class="sk-t sk-b" x="487" y="99.8" font-size="20" text-anchor="middle">128 bytes</text><path class="sk-f2" d="M566 56L566 56Q578 56 578 68L578 118Q578 130 566 130L566 130Q554 130 554 118L554 68Q554 56 566 56Z"/><path class="sk-l2" d="M566 56 C566 56, 566 56, 566 56 M566 56 C566 56, 566 56, 566 56 M566 56 C574.1 58, 578.3 62.1, 579.3 67.7 M565 56.1 C574.2 53.9, 580.1 61.7, 579.6 68.7 M578.6 66.7 C579.1 85.7, 576.7 105.7, 578.8 120 M577 68.5 C578.1 87, 577.6 106.3, 577.9 116.9 M578 118 C576.3 126.8, 572.2 129.8, 564.9 131.6 M579 118.8 C576.6 127.9, 575.9 129.2, 568.1 131.3 M566 130 C566 130, 566 130, 566 130 M566 130 C566 130, 566 130, 566 130 M566 130 C556.3 128, 556 126.6, 554.4 120 M565.4 128.4 C559.4 130.5, 554.8 126.7, 554.1 119.5 M555.9 117.7 C551.7 104.3, 553.7 93.7, 555.2 65.9 M554.9 118.2 C554.5 98.5, 554.8 79, 553.5 68.1 M554 68 C555.5 58.4, 556.2 55.8, 566.4 57.8 M555.7 68.2 C555.2 62, 560.5 57.1, 564.4 58.2 M566 56 C566 56, 566 56, 566 56 M566 56 C566 56, 566 56, 566 56"/><text class="sk-t sk-c4" x="486" y="158" font-size="20" text-anchor="middle">position,</text><text class="sk-t sk-c4" x="486" y="184" font-size="20" text-anchor="middle">16 bits each</text><path class="sk-l2" d="M564.4 221.6 C563.9 206.6, 565.6 188.4, 563.9 138.1 M566.6 221.6 C564.5 202.7, 565 184.7, 565.1 136.6"/><path class="sk-l2" d="M566.6 135.5 C567.6 138.5, 569.5 140.8, 572.4 147.3 M566.3 136.4 C567.9 139, 569.5 141.5, 572.6 147.2"/><path class="sk-l2" d="M566.1 136.6 C563.9 138.2, 563 140.9, 559.5 146.6 M565.7 136.1 C564.4 139.2, 562.6 141.7, 559.3 147.2"/><text class="sk-t sk-c2" x="440" y="236" font-size="20" text-anchor="middle">7 scales + 1 empty byte</text></svg><figcaption>One card, or one token in the window. Most of it is content with 8 bits for each number.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 196" role="img" aria-label="Cards of the CSA layers 4,380 bytes, headings for the scorer 510, cards of the HCA layers 141."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Where the 5,031 bytes for each token of V4-Pro come from</text><text class="t-note" x="208.0" y="68.0" text-anchor="end">30 CSA layers, cards</text><path class="s1" d="M220,48H610.2Q614.2,48 614.2,52V74Q614.2,78 610.2,78H220Z"/><text class="t-strong" x="624.2" y="69.0" text-anchor="start">4,380</text><text class="t-note" x="208.0" y="114.0" text-anchor="end">30 CSA layers, headings</text><path class="s3" d="M220,94H261.9Q265.9,94 265.9,98V120Q265.9,124 261.9,124H220Z"/><text class="t-strong" x="275.9" y="115.0" text-anchor="start">510</text><text class="t-note" x="208.0" y="160.0" text-anchor="end">31 HCA layers, cards</text><path class="s2" d="M220,140H228.729375Q232.729375,140 232.729375,144V166Q232.729375,170 228.729375,170H220Z"/><text class="t-strong" x="242.7" y="161.0" text-anchor="start">141</text></svg><figcaption>Almost everything comes from the CSA layers. The 31 HCA layers are nearly free.</figcaption></figure>

Look at the last bar. More than half of the layers of V4-Pro use only 141 of 5,031 bytes. So HCA layers save a lot of memory. The order of the layers does not matter for this sum, only how many there are of each kind.

## Rebuild the chart of page 1 {§Figure 1}

V3.2 keeps one entry for each token in each of its 61 layers. Its numbers are packed in another way:

- The entry has 512 numbers of 1 byte, 4 scales of 4 bytes, and 64 numbers of 2 bytes. That is $$512 + 16 + 128 = 656$$ bytes.
- The entry for the scorer has 128 numbers of 1 byte and a scale of 4 bytes. That is 132 bytes.

Together that is 788 bytes, and $$61 \times 788 = 48{,}068$$ bytes for each token. A script builds these packed entries as small arrays, asks for their size, and multiplies:

[![Terminal: bytes per token and gigabytes at a million tokens](/img/papers/deepseek-v4/v4_part6_bytes-run.png)](/img/papers/deepseek-v4/v4_part6_bytes-run.png)

<figure class="fig"><svg viewBox="0 0 720 340" role="img" aria-label="Estimated memory in gigabytes against the length of the text, window included. At 1,048,576 tokens V3.2 would reach 50.4, but it supports only 128K tokens (131,072). V4-Pro reaches 5.3 and V4-Flash 3.7."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="290.0" x2="570" y2="290.0"/><text class="t-tick" x="56.0" y="294.0" text-anchor="end">0</text><line class="grid" x1="64" y1="240.0" x2="570" y2="240.0"/><text class="t-tick" x="56.0" y="244.0" text-anchor="end">10</text><line class="grid" x1="64" y1="190.0" x2="570" y2="190.0"/><text class="t-tick" x="56.0" y="194.0" text-anchor="end">20</text><line class="grid" x1="64" y1="140.0" x2="570" y2="140.0"/><text class="t-tick" x="56.0" y="144.0" text-anchor="end">30</text><line class="grid" x1="64" y1="90.0" x2="570" y2="90.0"/><text class="t-tick" x="56.0" y="94.0" text-anchor="end">40</text><line class="grid" x1="64" y1="40.0" x2="570" y2="40.0"/><text class="t-tick" x="56.0" y="44.0" text-anchor="end">50</text><text class="t-tick" x="64.0" y="310.0" text-anchor="middle">0</text><text class="t-tick" x="190.5" y="310.0" text-anchor="middle">256</text><text class="t-tick" x="317.0" y="310.0" text-anchor="middle">512</text><text class="t-tick" x="443.5" y="310.0" text-anchor="middle">768</text><text class="t-tick" x="570.0" y="310.0" text-anchor="middle">1,024</text><line class="axis" x1="64" y1="290" x2="570" y2="290"/><polyline class="l2" points="64.0,290.0 190.5,227.0 317.0,164.0 443.5,101.0 570.0,38.0"/><g class="mark"><title>V3.2, 0: 0</title><circle class="s2 ring" cx="64.0" cy="290.0" r="5"/></g><g class="mark"><title>V3.2, 256: 12.6</title><circle class="s2 ring" cx="190.5" cy="227.0" r="5"/></g><g class="mark"><title>V3.2, 512: 25.2</title><circle class="s2 ring" cx="317.0" cy="164.0" r="5"/></g><g class="mark"><title>V3.2, 768: 37.8</title><circle class="s2 ring" cx="443.5" cy="101.0" r="5"/></g><g class="mark"><title>V3.2, 1,024: 50.4</title><circle class="s2 ring" cx="570.0" cy="38.0" r="5"/></g><polyline class="l1" points="64.0,290.0 190.5,283.4 317.0,276.8 443.5,270.2 570.0,263.6"/><g class="mark"><title>V4-Pro, 0: 0</title><circle class="s1 ring" cx="64.0" cy="290.0" r="5"/></g><g class="mark"><title>V4-Pro, 256: 1.3</title><circle class="s1 ring" cx="190.5" cy="283.4" r="5"/></g><g class="mark"><title>V4-Pro, 512: 2.6</title><circle class="s1 ring" cx="317.0" cy="276.8" r="5"/></g><g class="mark"><title>V4-Pro, 768: 4.0</title><circle class="s1 ring" cx="443.5" cy="270.2" r="5"/></g><g class="mark"><title>V4-Pro, 1,024: 5.3</title><circle class="s1 ring" cx="570.0" cy="263.6" r="5"/></g><polyline class="l3" points="64.0,290.0 190.5,285.4 317.0,280.8 443.5,276.2 570.0,271.6"/><g class="mark"><title>V4-Flash, 0: 0</title><circle class="s3 ring" cx="64.0" cy="290.0" r="5"/></g><g class="mark"><title>V4-Flash, 256: 0.9</title><circle class="s3 ring" cx="190.5" cy="285.4" r="5"/></g><g class="mark"><title>V4-Flash, 512: 1.8</title><circle class="s3 ring" cx="317.0" cy="280.8" r="5"/></g><g class="mark"><title>V4-Flash, 768: 2.8</title><circle class="s3 ring" cx="443.5" cy="276.2" r="5"/></g><g class="mark"><title>V4-Flash, 1,024: 3.7</title><circle class="s3 ring" cx="570.0" cy="271.6" r="5"/></g><line class="grid" x1="576.0" y1="38.0" x2="586.0" y2="38.0"/><rect class="s2" x="590.0" y="33.0" width="10" height="10" rx="2"/><text class="t-note" x="606.0" y="42.0" text-anchor="start">V3.2: 50.4</text><line class="grid" x1="576.0" y1="263.6" x2="586.0" y2="263.6"/><rect class="s1" x="590.0" y="258.6" width="10" height="10" rx="2"/><text class="t-note" x="606.0" y="267.6" text-anchor="start">V4-Pro: 5.3</text><line class="grid" x1="576.0" y1="271.6" x2="586.0" y2="280.6"/><rect class="s3" x="590.0" y="275.6" width="10" height="10" rx="2"/><text class="t-note" x="606.0" y="284.6" text-anchor="start">V4-Flash: 3.7</text><text class="t-tick" x="317.0" y="330.0" text-anchor="middle">tokens in the text, in thousands (1,024 each)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">gigabytes</text></svg><figcaption>Our estimate, drawn like the lower right chart of Figure 1. The line of V3.2 goes on far beyond the 128K tokens that it supports.</figcaption></figure>

Take the longest text, 1,048,576 tokens, and add the window to the cards. Then V4-Pro needs 5.28 GB and V4-Flash 3.69 GB. For V3.2 we get 50.40 GB. That number is only for comparison, because V3.2 supports 128K tokens, which means 131,072. [Its settings file](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) lists 163,840 positions, also far fewer.

So our estimates are 9.545 and 13.666 times smaller. Rounded, these are the 9.5 and 13.7 that the paper prints. The paper calls its own numbers estimates too.

As blocks of one GB, the three caches look like this:

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_v4_bill"></div><figcaption>The cache of one text in three models, drawn to one scale. Pick a longer text: the pile of V3.2 grows much faster than the two of V4.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 372" role="img" aria-label="Two places. A small tray of fixed size for each visitor holds the newest tokens and what the next card needs: the unfinished block and, in CSA, the 4 tokens before it. A cabinet that grows holds the finished cards. Each drawer is for 128 tokens, with 32 cards for each CSA layer and 1 card for each HCA layer."><text class="sk-t sk-c1 sk-b" x="140" y="34" font-size="23" text-anchor="middle">the tray</text><text class="sk-t sk-c3 sk-b" x="440" y="34" font-size="23" text-anchor="middle">the cabinet</text><path class="sk-l0 sk-dash" d="M274.5 13.1 C277.9 82.5, 276.6 150.7, 274.9 355.1 M275.6 13.9 C276.5 133.3, 277.6 252.8, 276 355.5"/><path class="sk-f1" d="M42 58L238 58Q250 58 250 70L250 138Q250 150 238 150L42 150Q30 150 30 138L30 70Q30 58 42 58Z"/><path class="sk-l1" d="M42.9 59.9 C80.6 55.6, 122.1 56.6, 237.6 59.3 M41.8 57 C115.2 56.3, 187 57.9, 238.4 56.9 M238 58 C247.8 56.1, 250 60.7, 250.9 68.5 M237.8 58.4 C244.8 59.2, 248.8 62.7, 251.1 71.4 M250.3 68.1 C248.8 86.8, 250.1 102.9, 248 140 M250.3 70.3 C250.2 85.4, 249.5 99.1, 249 137.9 M250 138 C250.7 144, 244.6 152.1, 236.8 149.7 M251.1 136.5 C251.3 146.3, 245.7 150.1, 237.9 152 M236.6 150.4 C162 149.1, 84.8 150.9, 44.2 151.7 M238.6 151 C184.4 150.2, 128.6 149.7, 42 149.9 M42 150 C36.1 149.9, 32 143.9, 31.5 136.1 M40.3 148.4 C34.9 151.3, 29.9 146.9, 28.6 136.8 M28.6 136.5 C29.8 118.9, 30.6 97.4, 30.8 71.8 M30.2 137.5 C29.8 118.6, 29.1 100.1, 29.9 69.2 M30 70 C31.1 59.8, 35.6 57.1, 40.6 57.9 M31.2 70.9 C31.4 60.1, 33.1 56.4, 42 57.5 M42 58 C42 58, 42 58, 42 58 M42 58 C42 58, 42 58, 42 58"/><text class="sk-t" x="140" y="98" font-size="20" text-anchor="middle">newest 128</text><text class="sk-t" x="140" y="123.6" font-size="20" text-anchor="middle">tokens, in full</text><path class="sk-f2" d="M42 166L238 166Q250 166 250 178L250 246Q250 258 238 258L42 258Q30 258 30 246L30 178Q30 166 42 166Z"/><path class="sk-l2" d="M41.7 166.7 C82.4 164.8, 119.3 166.9, 238.9 165.5 M42.2 166.4 C118.8 165.6, 196.6 166.5, 238.9 166.9 M238 166 C246.1 168, 250.3 172.1, 251.3 177.7 M237 166.1 C246.2 163.9, 252.1 171.7, 251.6 178.7 M250.6 176.7 C251.3 202.3, 248.9 228.9, 250.8 248 M249 178.5 C249.9 203.7, 249.3 229.7, 249.9 244.9 M250 246 C248.3 254.8, 244.2 257.8, 236.9 259.6 M251 246.8 C248.6 255.9, 247.9 257.2, 240.1 259.3 M239.5 259.3 C195.8 259.1, 154.7 260, 44.2 255.8 M238 259 C177.8 257.1, 116.7 257.9, 41.1 258.1 M42 258 C32.3 256, 32 254.6, 30.4 248 M41.4 256.4 C35.4 258.5, 30.8 254.7, 30.1 247.5 M31.9 245.7 C27.5 227.7, 29.5 212.5, 31.2 175.9 M30.9 246.2 C30.5 219.4, 30.8 193, 29.5 178.1 M30 178 C31.5 168.4, 32.2 165.8, 42.4 167.8 M31.7 178.2 C31.2 172, 36.5 167.1, 40.4 168.2 M42 166 C42 166, 42 166, 42 166 M42 166 C42 166, 42 166, 42 166"/><text class="sk-t" x="140" y="206" font-size="20" text-anchor="middle">unfinished block</text><text class="sk-t" x="140" y="231.6" font-size="20" text-anchor="middle">(CSA: + 4 before)</text><text class="sk-t" x="140" y="300" font-size="21" text-anchor="middle">fixed size</text><text class="sk-t" x="140" y="330" font-size="20" text-anchor="middle">one for each visitor</text><path class="sk-f3" d="M312 58L570 58Q576 58 576 64L576 110Q576 116 570 116L312 116Q306 116 306 110L306 64Q306 58 312 58Z"/><path class="sk-l3" d="M310.7 57.7 C362.6 62.1, 415.6 61.3, 568.3 59.7 M312.5 57.7 C366.6 59.1, 422.1 59.4, 569.3 58.5 M570 58 C572.4 59.5, 576.6 61.1, 577.7 64.8 M568.1 57.9 C575.7 57.6, 576.4 57.7, 578 63.9 M576.9 63.2 C573.8 75.6, 576.5 92.6, 575.1 112 M576 64.6 C575.2 79.2, 577 94.7, 576.7 110.2 M576 110 C576.3 113.2, 576.1 118, 569 115 M576.9 108.7 C576.9 112.5, 573 114.2, 569.2 116.7 M569.9 117.7 C508.1 114.2, 448.8 114.3, 313.7 114.7 M569.5 116.8 C481.6 116.1, 391.6 116, 312.2 116.2 M312 116 C306.8 116.4, 307.9 113, 305.2 111.5 M312.6 114.5 C309.8 115.7, 307.8 114.5, 307.5 109.2 M306.9 110.8 C307.2 101.6, 306 88.7, 307.6 62.4 M305.4 110.8 C307.1 96.5, 306.3 82.3, 305 65 M306 64 C308 59, 307.2 58.5, 314.2 57.3 M308.1 63.5 C307.1 60.8, 308.8 56.7, 313.9 57.9 M312 58 C312 58, 312 58, 312 58 M312 58 C312 58, 312 58, 312 58"/><text class="sk-t sk-b" x="441" y="82" font-size="20" text-anchor="middle">drawer 1: 128 tokens</text><text class="sk-t" x="441" y="106" font-size="20" text-anchor="middle">32 cards (CSA) or 1 (HCA)</text><path class="sk-f3" d="M312 130L570 130Q576 130 576 136L576 182Q576 188 570 188L312 188Q306 188 306 182L306 136Q306 130 312 130Z"/><path class="sk-l3" d="M313.3 128.8 C364 130.1, 416.9 130.2, 569.4 130.3 M312.8 130.8 C373.3 128.8, 434 128.6, 569.7 130.2 M570 130 C575.1 131, 576.8 132.1, 578 138 M571.7 129.7 C572 131.3, 574.6 130.7, 578.5 135.1 M577.2 135.8 C576.2 147.5, 575.2 158.5, 577.9 183.9 M577 136.8 C576.4 148.9, 576.3 162.1, 575.3 181.2 M576 182 C573.9 188, 575.7 187.8, 569.2 188.9 M576.7 183 C574.3 186.1, 575.1 190.4, 571.4 188 M568.7 186.9 C501.3 192.1, 437.2 191.4, 313.7 187.1 M570.7 188.8 C471.1 189, 373.4 188.2, 311.5 188.3 M312 188 C307.4 186.5, 307.9 187.7, 304 182.9 M313.7 186.6 C310.2 186.9, 303.7 186.3, 303.8 183.8 M305.9 184 C305.1 164.4, 305 147.7, 308 134.9 M306.2 181.2 C305.6 173, 305.7 162.5, 306.8 135.7 M306 136 C304 131.5, 308.2 131.2, 311.5 131.2 M304.1 134.8 C306.9 131.6, 307.1 131.3, 312.3 127.7 M312 130 C312 130, 312 130, 312 130 M312 130 C312 130, 312 130, 312 130"/><text class="sk-t sk-b" x="441" y="154" font-size="20" text-anchor="middle">drawer 2: 128 tokens</text><text class="sk-t" x="441" y="178" font-size="20" text-anchor="middle">32 cards (CSA) or 1 (HCA)</text><path class="sk-f3" d="M312 202L570 202Q576 202 576 208L576 254Q576 260 570 260L312 260Q306 260 306 254L306 208Q306 202 312 202Z"/><path class="sk-l3" d="M312.3 203.4 C362 203.5, 414.6 204.6, 570.4 200.9 M311.3 202.2 C378.3 202.2, 444.2 201.4, 570 202 M570 202 C573.4 202.5, 577.1 203.1, 574 206.8 M570.8 201.4 C573.5 200, 578 203.8, 573.9 206.3 M577.5 208.4 C574.2 224.2, 573.9 242.8, 576.3 255.9 M575.8 209 C576.5 218.7, 576.5 229.4, 576.2 254.4 M576 254 C575.9 258.4, 575.2 262, 569.3 258.4 M576.6 252.9 C576.6 259.7, 572.3 261.4, 568.5 259.3 M571 259.6 C498.1 260.9, 425.6 259.5, 313.7 259.5 M570.3 260.8 C513.9 260.1, 458.3 260.4, 312.5 260.4 M312 260 C307.9 260.9, 307.9 258.1, 307.2 254.4 M310.5 258.6 C305.6 258.1, 304.6 258.1, 305.2 253.5 M304.9 252.8 C307.3 236.3, 304.1 220.6, 303.9 207.4 M306.9 253.9 C305 240.3, 306.1 224.2, 306.4 208.5 M306 208 C304.4 204.1, 309.3 203.9, 313.3 200.7 M304.6 206 C306.8 202.4, 310.5 200.9, 310.7 202.4 M312 202 C312 202, 312 202, 312 202 M312 202 C312 202, 312 202, 312 202"/><text class="sk-t sk-b" x="441" y="226" font-size="20" text-anchor="middle">drawer 3: 128 tokens</text><text class="sk-t" x="441" y="250" font-size="20" text-anchor="middle">32 cards (CSA) or 1 (HCA)</text><text class="sk-t" x="440" y="300" font-size="21" text-anchor="middle">grows with the text</text><text class="sk-t" x="440" y="330" font-size="20" text-anchor="middle">and can go to disk</text></svg><figcaption>The tray holds the window and what the next card needs. The cabinet holds finished cards. The numbers on a drawer are for one layer: 32 cards in CSA, or 1 in HCA.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 296" role="img" aria-label="The cost of the window only, without the cards. Every entry: 7.12 gigabytes and no reading again. A copy every 2,048 tokens: 0.44 and 1,022 tokens on average. Every 8,192: 0.11 and 4,060. Every 32,768: 0.03 and 16,173. No window entry: 0 and 7,656."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Three ways to store the window: V4-Pro, a saved text of 200,000 tokens</text><text class="t-strong" x="220.0" y="58.0" text-anchor="start">more disk, for the window</text><text class="t-strong" x="470.0" y="58.0" text-anchor="start">tokens to read again (average)</text><text class="t-note" x="200.0" y="92.0" text-anchor="end">keep every window entry</text><path class="s1" d="M220,74H372.74559999999997Q376.74559999999997,74 376.74559999999997,78V96Q376.74559999999997,100 372.74559999999997,100H220Z"/><text class="t-note" x="386.7" y="92.0" text-anchor="start">7.12 GB</text><path class="s2" d="M470,74H470Q472,74 472,76V98Q472,100 470,100H470Z"/><text class="t-note" x="480.0" y="92.0" text-anchor="start">0</text><text class="t-note" x="200.0" y="134.0" text-anchor="end">a copy every 2,048</text><path class="s1" d="M220,116H225.730766848Q229.730766848,116 229.730766848,120V138Q229.730766848,142 225.730766848,142H220Z"/><text class="t-note" x="239.7" y="134.0" text-anchor="start">0.44 GB</text><path class="s2" d="M470,116H476.728253935Q480.728253935,116 480.728253935,120V138Q480.728253935,142 476.728253935,142H470Z"/><text class="t-note" x="490.7" y="134.0" text-anchor="start">1,022</text><text class="t-note" x="200.0" y="176.0" text-anchor="end">a copy every 8,192</text><path class="s1" d="M220,158H220.0Q222.407612416,158 222.407612416,160.407612416V181.592387584Q222.407612416,184 220.0,184H220Z"/><text class="t-note" x="232.4" y="176.0" text-anchor="start">0.11 GB</text><path class="s2" d="M470,158H508.63201841499995Q512.632018415,158 512.632018415,162V180Q512.632018415,184 508.63201841499995,184H470Z"/><text class="t-note" x="522.6" y="176.0" text-anchor="start">4,060</text><text class="t-note" x="200.0" y="218.0" text-anchor="end">a copy every 32,768</text><path class="s1" d="M220,200H220Q222,200 222,202V224Q222,226 220,226H220Z"/><text class="t-note" x="230.6" y="218.0" text-anchor="start">0.03 GB</text><path class="s2" d="M470,200H635.821297135Q639.821297135,200 639.821297135,204V222Q639.821297135,226 635.821297135,226H470Z"/><text class="t-note" x="649.8" y="218.0" text-anchor="start">16,173</text><text class="t-note" x="200.0" y="260.0" text-anchor="end">keep no window entry</text><path class="s1" d="M220,242H220Q222,242 222,244V266Q222,268 220,268H220Z"/><text class="t-note" x="230.0" y="260.0" text-anchor="start">0.00 GB</text><path class="s2" d="M470,242H546.38325967Q550.38325967,242 550.38325967,246V264Q550.38325967,268 546.38325967,268H470Z"/><text class="t-note" x="560.4" y="260.0" text-anchor="start">7,656</text></svg><figcaption>Only the cost of the window. The cards come on top, about 1.01 GB in every row. Our count for V4-Pro, with visitors who stop at random places.</figcaption></figure>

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

<figure class="fig sketch mm"><svg viewBox="0 0 600 608" role="group" aria-label="Mind map: The bill"><path class="sk-f0" d="M264 276.5L336 276.5Q352 276.5 352 292.5L352 315.5Q352 331.5 336 331.5L264 331.5Q248 331.5 248 315.5L248 292.5Q248 276.5 264 276.5Z"/><path class="sk-l0" d="M262.4 276.9 C276.8 276.8, 291.1 275.5, 334.4 275 M265.1 277 C289.6 276.9, 315.7 277.3, 336.1 277.4 M336 276.5 C346.4 274.4, 350.1 280.4, 351.9 292.8 M337 274.8 C348.2 278.1, 350.4 281.7, 352.1 292 M350.6 291.4 C353.1 299.3, 352.1 301.2, 353 317.3 M352.4 292.2 C351.8 301.2, 352.7 311.7, 352 315.4 M352 315.5 C353.1 327.2, 345.6 331.2, 335.9 330.5 M351.9 317.1 C354.4 325.9, 345.7 333.3, 335.4 332.4 M333.9 330.9 C323.4 332.1, 308.3 330.4, 266.1 333.3 M335.4 332.4 C308.5 331.1, 281.1 331.5, 264.2 332.6 M264 331.5 C251.5 331.5, 249.7 326.8, 247.7 313.4 M263.9 330.5 C253.1 330.8, 246.2 325.2, 249.2 313.3 M246.3 315.8 C248.6 309.6, 247 297.8, 247.8 294.4 M248 316.3 C247.7 310, 247.3 302.2, 248.4 293 M248 292.5 C248.5 280.3, 255.3 277.6, 265.3 275.9 M248.7 291.4 C248.1 279.4, 252.4 278.5, 264.9 275.7 M264 276.5 C264 276.5, 264 276.5, 264 276.5 M264 276.5 C264 276.5, 264 276.5, 264 276.5"/><text class="sk-t sk-b" x="300" y="310.6" font-size="19.5" text-anchor="middle">The bill</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="180.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 290.3C242 290.3 242 28.5 236 28.5"/><path class="sk-l3" d="M248 291.9C242 291.9 242 30.1 236 30.1"/><path class="sk-f3" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l3" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">One card</text><g class="mm-n"><path class="sk-l3" d="M7.9 54.9 C7 76.4, 9.2 101.6, 6.6 175.3 M6.8 52 C6.2 97.3, 5.3 143.8, 7.4 172.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">448 + 128 + 7 + 1 =</text><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">584 bytes</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">in 16 bits only: 1,024</text><text class="sk-t" x="20" y="171" font-size="19.5" text-anchor="start">a heading: 68 bytes</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="214.0" width="234" height="180.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 304.0C242 304.0 242 247.0 236 247.0"/><path class="sk-l1" d="M248 305.6C242 305.6 242 248.6 236 248.6"/><path class="sk-f1" d="M11 214L223 214Q233 214 233 224L233 270Q233 280 223 280L11 280Q1 280 1 270L1 224Q1 214 11 214Z"/><path class="sk-l1" d="M10.7 214.7 C54.5 213, 94.8 214.8, 223.8 213.5 M11.2 214.4 C94.1 213.6, 178 214.5, 223.8 214.8 M223 214 C229.8 216, 233.3 219.4, 234.3 223.7 M222 214.1 C229.9 211.9, 235.1 219.1, 234.6 224.7 M233.6 222.7 C234 240.2, 231.7 258.8, 233.8 272 M232 224.5 C233.2 241.5, 232.6 259.3, 232.9 268.9 M233 270 C231.3 277.5, 227.8 279.8, 221.9 281.6 M234 270.8 C231.6 278.6, 231.5 279.2, 225.1 281.3 M224.3 281.1 C177.5 281.1, 132.9 281.9, 12.9 278.1 M223 280.9 C157.7 279.2, 91.6 279.9, 10.2 280.1 M11 280 C2.6 278, 3 277.3, 1.4 272 M10.4 278.4 C5.7 280.5, 1.8 277.4, 1.1 271.5 M2.9 269.7 C-1.2 257.3, 0.8 247.7, 2.2 221.9 M1.9 270.2 C1.5 252, 1.8 234.2, 0.5 224.1 M1 224 C2.5 215.7, 2.5 213.8, 11.4 215.8 M2.7 224.2 C2.2 219.3, 6.8 215.1, 9.4 216.2 M11 214 C11 214, 11 214, 11 214 M11 214 C11 214, 11 214, 11 214"/><text class="sk-t sk-b" x="117" y="241.2" font-size="19.5" text-anchor="middle">One token, on</text><text class="sk-t sk-b" x="117" y="266.1" font-size="19.5" text-anchor="middle">average</text><g class="mm-n"><path class="sk-l1" d="M5.4 283.6 C6.6 305, 8.3 323.2, 4.9 382.1 M7.6 283.6 C7.2 303.5, 7.8 324.4, 6.1 380.6"/><text class="sk-t" x="20" y="309" font-size="19.5" text-anchor="start">V4-Pro: 5,031 bytes</text><text class="sk-t" x="20" y="343" font-size="19.5" text-anchor="start">V4-Flash: 3,514 bytes</text><text class="sk-t" x="20" y="377" font-size="19.5" text-anchor="start">V3.2: 48,068 bytes</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="420.0" width="234" height="180.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 317.8C242 317.8 242 440.5 236 440.5"/><path class="sk-l2" d="M248 319.4C242 319.4 242 442.1 236 442.1"/><path class="sk-f2" d="M11 420L223 420Q233 420 233 430L233 451Q233 461 223 461L11 461Q1 461 1 451L1 430Q1 420 11 420Z"/><path class="sk-l2" d="M12.4 418.6 C53.9 420.2, 97.6 420.4, 222.3 420.3 M11.8 420.9 C61.6 419.1, 111.5 418.8, 222.6 420.3 M223 420 C230.8 421, 233.8 423.4, 235 432 M224.7 419.7 C227.7 421.3, 231.6 422.1, 235.5 429.1 M234.2 429.8 C233.4 435.8, 232.5 441.1, 234.9 452.9 M234 430.8 C233.2 436, 233 442.1, 232.3 450.2 M233 451 C230.9 459.7, 231.3 460.8, 222.2 461.9 M233.7 452 C231.3 457.8, 230.8 463.4, 224.4 461 M221.6 459.8 C166.1 464.9, 114.2 464.2, 12.9 460 M223.8 461.8 C141.5 462, 61.4 461.2, 10.4 461.3 M11 461 C3.7 459.5, 2.9 459.4, -1 451.9 M12.7 459.6 C6.6 459.9, -1.3 458, -1.2 452.8 M0.9 453 C0 442.8, 0 435.6, 3 428.9 M1.2 450.2 C0.3 447.3, 0.5 442, 1.8 429.7 M1 430 C-1 422.8, 4.6 421.2, 10.5 421.2 M-0.9 428.8 C1.9 423, 3.4 421.3, 11.3 417.7 M11 420 C11 420, 11 420, 11 420 M11 420 C11 420, 11 420, 11 420"/><text class="sk-t sk-b" x="117" y="447.1" font-size="19.5" text-anchor="middle">A million tokens</text><g class="mm-n"><path class="sk-l2" d="M7.3 466.7 C3.4 489.2, 4.7 514.8, 7.5 584.6 M6.1 465.2 C7.7 496.8, 7.5 526.9, 7 586"/><text class="sk-t" x="20" y="490" font-size="19.5" text-anchor="start">V3.2: 50.4 GB, if it</text><text class="sk-t" x="20" y="515" font-size="19.5" text-anchor="start">could</text><text class="sk-t" x="20" y="549" font-size="19.5" text-anchor="start">V4-Pro: 5.3 GB</text><text class="sk-t" x="20" y="583" font-size="19.5" text-anchor="start">V4-Flash: 3.7 GB</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="66.0" width="234" height="205.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 297.1C358 297.1 358 86.5 364 86.5"/><path class="sk-l4" d="M352 298.7C358 298.7 358 88.1 364 88.1"/><path class="sk-f4" d="M377 66L589 66Q599 66 599 76L599 97Q599 107 589 107L377 107Q367 107 367 97L367 76Q367 66 377 66Z"/><path class="sk-l4" d="M376.2 66.5 C419.3 63.6, 462.5 65.9, 590.6 67.1 M376.6 65.5 C435.6 67.5, 493.8 66.2, 589.4 65.8 M589 66 C597.8 66, 600.4 67.4, 597.4 76 M589 65.2 C596.6 65.7, 599.2 70.1, 597.3 73.6 M600.8 77 C599.7 80.5, 600.2 85.9, 597.7 98.9 M599.8 75 C598.3 84, 598.5 92, 600 96.4 M599 97 C600.9 102.4, 596.4 106.8, 588.4 107.3 M599.5 98.2 C596.9 101.9, 596.1 107.5, 589.7 105.6 M588.7 107.3 C524.6 105, 457.6 106.6, 378.9 106.8 M588.7 107.8 C535.6 108, 483.8 107.5, 376.7 107.5 M377 107 C370.8 106, 368.8 102.1, 367 96.9 M376.6 105.7 C368.4 109.4, 366.5 103.5, 367.7 99.2 M364.9 97 C366.4 91.2, 368.7 84.1, 365.3 75.9 M366.4 97.5 C366.8 91.4, 366.8 86.9, 366.9 75.2 M367 76 C365.8 70, 368.2 64.2, 375.6 66.6 M366 77.7 C367.7 71.7, 371.1 67.6, 379.2 64.2 M377 66 C377 66, 377 66, 377 66 M377 66 C377 66, 377 66, 377 66"/><text class="sk-t sk-b" x="483" y="93.1" font-size="19.5" text-anchor="middle">Two places</text><g class="mm-n"><path class="sk-l4" d="M370.8 110.4 C373.5 138.3, 369.8 171.4, 371.8 256.4 M372.9 111.8 C371.7 155.1, 372.9 198.7, 374 256.5"/><text class="sk-t" x="386" y="136" font-size="19.5" text-anchor="start">a tray of fixed size</text><text class="sk-t" x="386" y="170" font-size="19.5" text-anchor="start">a cabinet with</text><text class="sk-t" x="386" y="195" font-size="19.5" text-anchor="start">drawers</text><text class="sk-t" x="386" y="229" font-size="19.5" text-anchor="start">smallest drawer: 128</text><text class="sk-t" x="386" y="254" font-size="19.5" text-anchor="start">tokens</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="337.0" width="234" height="205.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 310.9C358 310.9 358 357.5 364 357.5"/><path class="sk-l0" d="M352 312.5C358 312.5 358 359.1 364 359.1"/><path class="sk-f0" d="M377 337L589 337Q599 337 599 347L599 368Q599 378 589 378L377 378Q367 378 367 368L367 347Q367 337 377 337Z"/><path class="sk-l0" d="M377.8 335.5 C418.6 340.8, 461.4 337.5, 589.1 338.8 M377.3 337 C445.5 336, 512.1 335.5, 588.3 336.3 M589 337 C594.4 336, 600.9 340.9, 598.2 345 M587.3 335.7 C594.4 335.1, 600.8 338.1, 598.2 348.1 M597 349.2 C599.9 354.5, 597.4 360.1, 598.8 369.8 M599.6 346.3 C599.6 352.8, 600.2 358.5, 599.5 367.7 M599 368 C600.5 374.6, 595.5 377.7, 588.7 377.7 M599.2 369.4 C596.6 376.2, 595.4 376.6, 589.1 380.2 M589.8 379.8 C513.2 374.9, 438.9 375, 378.9 378.7 M589.6 378.8 C521.4 378.9, 453.6 378.8, 376.9 378.7 M377 378 C371.8 377.5, 368.8 374.2, 369.1 366.9 M379 376.9 C369.2 378.8, 368.4 374.1, 365.4 370.5 M367.3 366 C367.3 364.6, 367.7 357.6, 366.1 347.9 M367.8 367.5 C367.9 362.7, 367.6 356.8, 366.1 347.9 M367 347 C366.6 342.1, 370.2 336.7, 379.1 337 M366.8 347.3 C367.4 340.3, 372.8 338.8, 376 335.7 M377 337 C377 337, 377 337, 377 337 M377 337 C377 337, 377 337, 377 337"/><text class="sk-t sk-b" x="483" y="364.1" font-size="19.5" text-anchor="middle">On disk</text><g class="mm-n"><path class="sk-l0" d="M372.7 383.6 C373.4 411.9, 373.6 438.6, 374.4 528.3 M373.7 381.2 C371.8 431.9, 372.2 482.8, 372.7 526.9"/><text class="sk-t" x="386" y="407" font-size="19.5" text-anchor="start">cards: store them all</text><text class="sk-t" x="386" y="441" font-size="19.5" text-anchor="start">window: all, some or</text><text class="sk-t" x="386" y="466" font-size="19.5" text-anchor="start">none</text><text class="sk-t" x="386" y="500" font-size="19.5" text-anchor="start">none: 61 × 128</text><text class="sk-t" x="386" y="525" font-size="19.5" text-anchor="start">tokens are enough</text></g></g></svg><figcaption>The whole page: count the bytes of one card, multiply, add the window, and the paper's chart comes out.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [DeepSeek's attention code, in the version for V4](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
