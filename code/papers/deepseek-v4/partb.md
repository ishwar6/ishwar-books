---
title: "The Road to V4"
label: Background
order: 0
description: "V3.2 learned to read only the tokens that matter, but it still had to keep all of them. This page tells how that led to V4: the dates, the settings files, the prices and what came after."
covers: "§1, and the releases before and after the paper"
date: 2027-01-01
tags: [deepseek, long-context, kv-cache, history, llm]
---

Mira keeps a diary. After many years it has a million pages. Each evening she writes one more, and first she checks what she wrote before.

She has learned to read only the few pages that matter. But all million pages still lie on her desk, and the desk is full.

That was the state of DeepSeek's models at the end of 2025. V3.2 read little and kept everything. V4 is about the desk.

You can read this page first, or come back to it later. Four words will help:

- A **token** is a piece of text, often a word or a part of one.
- The **context** is all the text that the model can see at one moment.
- The **KV cache** is the model's working memory. It keeps records of the earlier text, so that later tokens can use them again. In many models, a record is a **key**, which says what a token is about, and a **value**, the information to pass on.
- An **open model** is one whose trained numbers, the **weights**, anyone can download.

## What was still missing {§1}

> [!PAPER] · §1 · page 4
> [![The cost of attention is the bottleneck for very long contexts](/img/papers/deepseek-v4/pb-barrier.png)](/img/papers/deepseek-v4/pb-barrier.png)
>
> **What it says:** scaling is "fundamentally constrained by the quadratic computational complexity" of attention, "a prohibitive bottleneck for ultra-long contexts".
>
> **What it means:**
>
> Attention compares each token with the earlier ones. "Quadratic" is about a whole text: twice the length needs about four times as many comparisons. If the earlier results are kept, one more token needs only about twice as many.
>
> Two kinds of task suffer: a model that thinks for a long time, and an agent that reads many files.

V3.2 had already attacked the reading. For each new token, a small scorer in each layer looks over all tokens so far, the new one included. It picks at most 2,048, and only those get the full treatment. [The V3.2 series](/papers/deepseek-v32) tells that story.

But V3.2 must still keep a record of **every** token, because any of them may be picked later. The record is already pressed: one short list of numbers for all attention heads, the position, and a key for the scorer.

[Our count](/writings/deepseek-6-v4-and-v4-1) uses its settings and DeepSeek's packed number formats. It gives 48,068 bytes for each token, in all 61 layers together. V3.2 was not made for a million tokens. If we stretch the same design to 1,048,576 tokens, it needs about 50 GB. That is more than half of a large GPU with 80 GB, for one conversation.

{{FIG:rkb_diary|V3.2 keeps every page and reads a few in full. V4 keeps short cards, and beside them only the newest pages in full.}}

## The road, stop by stop

{{FIG:rkb_road|Six stops in ten months. The dates come from DeepSeek's release notes and from arXiv.}}

**V3.2, 1 December 2025.** [The last model](https://api-docs.deepseek.com/news/news251201) of the V3 family. In DeepSeek's service it could see 128K tokens, which means 131,072. Its settings file lists 163,840 positions.

**The mHC paper, 31 December 2025.** [A separate paper](https://arxiv.org/abs/2512.24880) on the shortcuts that carry information past each layer. V4 uses it, and [Part 3](part-3-safer-shortcuts.md) explains it.

**V4 preview, 24 April 2026.** [Two models](https://api-docs.deepseek.com/news/news260424), Pro and Flash, both with a context of one million tokens. The paper carries the date 26 April.

**The final V4 models.** V4-Flash followed on [31 July](https://api-docs.deepseek.com/updates) and V4-Pro on [13 August 2026](https://api-docs.deepseek.com/news/news260813).

> [!PAPER] · §1 · page 4
> [![The paper describes preview versions](/img/papers/deepseek-v4/pb-preview.png)](/img/papers/deepseek-v4/pb-preview.png)
>
> **What it says:** "to break the efficiency barrier in ultra-long contexts", the authors made the V4 series, "including the preview versions" of Pro and Flash.
>
> **What it means:**
>
> The V4 scores in this paper belong to the preview models of April and their base models. The paper is older than the final releases, which have better agent skills and other scores.
>
> The final models keep the main structure. Their files also hold DSpark, an extra module that proposes tokens to make writing faster. Keep this in mind when you compare numbers from the web.

## What changed, in the settings files

> [!PAPER] · §1 · page 4
> [![What V4 keeps from V3 and what is new](/img/papers/deepseek-v4/pb-changes.png)](/img/papers/deepseek-v4/pb-changes.png)
>
> **What it says:** V4 models "retain the DeepSeekMoE framework". New are a "hybrid attention mechanism", "Manifold-Constrained Hyper-Connections (mHC)" and the "Muon" optimizer.
>
> **What it means:**
>
> The mixture of experts stays: many groups of weights, of which each token uses a few. Three parts are new. One changes how the model looks back, one how information travels up through the layers, and one how the model learns.

Each of these three DeepSeek models comes with a file, `config.json`, that lists its sizes. We read them side by side:

[![Terminal: the settings of V3.2, V4-Flash and V4-Pro side by side](/img/papers/deepseek-v4/v4_partb_configs-run.png)](/img/papers/deepseek-v4/v4_partb_configs-run.png)

Look at the last three lines. In V4-Pro, 30 layers make one stored entry every 4 tokens. They are called **CSA** layers. The other 31, the **HCA** layers, make one entry every 128 tokens. Those are Mira's cards.

The line "recent tokens kept in full" is the newest part of the diary. Every layer of V4 reads up to 128 recent tokens in this way.

The line "entries picked, at most" is about picking. The limit is for one new token in one layer, so another layer can pick others. V3.2 picks up to 2,048 tokens. A CSA layer picks up to 1,024 cards in V4-Pro, and up to 512 in V4-Flash. An HCA layer does not pick: it reads all its cards, because they are few.

"Chosen experts" leaves out one more expert, the shared one, which works on every token.

> [!WARNING] A common mistake
> "V4 is V3.2 with a longer context." No. V3.2 was made from an older model with one new part and more training. V4 was trained from the start: Flash on 32 trillion tokens and Pro on 33 trillion. Both began their training without the step that picks. It came in later.

## How much smaller? {§1}

> [!PAPER] · §1 · page 5
> [![The estimated work and memory at one million tokens](/img/papers/deepseek-v4/pb-estimated.png)](/img/papers/deepseek-v4/pb-estimated.png)
>
> **What it says:** With a context of one million tokens, V4-Pro needs "only 27% of the single-token FLOPs (measured in equivalent FP8 FLOPs)", and "10% of the KV cache size relative to DeepSeek-V3.2".
>
> **What it means:**
>
> FLOPs count the arithmetic for one more token. "Equivalent FP8" means that steps with other number formats are converted to one common unit, steps with 8-bit numbers. So 27% is not a measured time.
>
> Note the word "estimated" in the text. V3.2 was not made for a million tokens, so this compares two designs on paper, not two test runs. [Part 6](part-6-the-memory-bill.md) rebuilds the memory half of this claim from the settings and the number formats.

## What happened to the price

Our example agent sends its whole conversation again at every step. DeepSeek stores the beginnings of earlier requests. If a request starts with a stored piece, that piece is a **cache hit** and costs less. A hit is likely for a repeat, but not certain. So there are three prices, and the bill is a simple sum:

$$
B = h \, p_h + m \, p_m + o \, p_o
$$

| Symbol | Meaning | Our example day |
|---|---|---|
| $$h$$ | millions of input tokens that hit the cache | 18 |
| $$m$$ | millions of input tokens that miss the cache | 2 |
| $$o$$ | millions of written tokens | 1 |
| $$p_h, p_m, p_o$$ | the three prices, in dollars for a million tokens | see below |
| $$B$$ | the bill, in dollars | |

The rule is DeepSeek's own: [the cost](https://api-docs.deepseek.com/quick_start/pricing) is the number of tokens times the price. The day is our invention, the same one as in the V3.2 series, and so is the share of hits. Take [the prices of 24 April](https://web.archive.org/web/20260425165822/https://api-docs.deepseek.com/quick_start/pricing) for V4-Flash:

$$
18 \times 0.028 + 2 \times 0.14 + 1 \times 0.28 = 0.504 + 0.28 + 0.28 = 1.064
$$

On V3.2, the same day costs $1.484. Two days after the release of V4, DeepSeek cut [its price of cached input](https://web.archive.org/web/20260501050639/https://api-docs.deepseek.com/quick_start/pricing) to a tenth. On V4-Flash, our day then costs about $0.61.

{{FIG:prices|The same day at five prices. The cut of the cache price matters a lot for an agent, because we assume that 18 of its 20 million input tokens hit the cache.}}

V4-Pro is another story. At its list price, the day costs $9.57, or $7.22 after the cache cut. It is a much larger model, with 49 billion active weights against 13. These are list prices. On 25 April, DeepSeek [announced a discount](https://t.me/s/deepseek_ai?before=81) of 75% on V4-Pro. With it, our day after the cache cut costs about $1.81.

> [!NOTE]
> A price is a decision, not a measurement. It can hint that cached tokens became cheap to keep, but it cannot prove it. Prices also changed again in August 2026.

[![Terminal: three prices and the cost of our day for five cases](/img/papers/deepseek-v4/v4_partb_prices-run.png)](/img/papers/deepseek-v4/v4_partb_prices-run.png)

> [!TIP] Try it yourself
> Take a chat user with 1 million input tokens, 1 million written tokens and no cache hits. What is the bill on V3.2 and on V4-Flash?

<details><summary>The answer</summary>

On V3.2: $0.28 + $0.42 = $0.70. On V4-Flash: $0.14 + $0.28 = $0.42.

</details>

## What others found

In April 2026, CAISI tested V4-Pro. This is an office of the US government that evaluates AI models. [Its report](https://www.nist.gov/news-events/news/2026/05/caisi-evaluation-deepseek-v4-pro) says two things that belong together:

- V4-Pro was the most capable Chinese model that it had tested.
- It was about 8 months behind the best models from the US.

The paper itself suggests "approximately 3 to 6 months" for reasoning, without a calculation. Why the difference? CAISI used other tests, which it had chosen before it saw the results. It notes that V4 scores better on the tests in DeepSeek's report than on its own. Neither number is "the" distance. They measure different things.

## What came after

> [!PAPER] DeepSeek-V4.1-Flash (2026) · abstract · page 1
> [![V4.1-Flash: 890 bytes of global KV cache for each token, without the window of recent tokens](/img/papers/deepseek-v4/pb-v41.png)](/img/papers/deepseek-v4/pb-v41.png)
>
> **What it says:** the designs of the next model reduce "its global KV cache footprint" to "890 bytes per token".
>
> **What it means:**
>
> "Global" means the entries for the whole text. The window of recent tokens comes on top, in every layer, and does not grow with the text.
>
> By our count, the same part of V4-Flash takes about 3,514 bytes for each token, and V3.2 needed 48,068. So the desk became tidy in two steps. V4 made the cards. In V4.1-Flash only four layers make them, other layers use them again, and the numbers are stored in 4 bits.

V4.1-Flash came on [10 September 2026](https://api-docs.deepseek.com/news/news260910) and replaced V4-Flash in DeepSeek's service. You can still download the V4 models. The ideas of this paper live on in the next one, so they are worth your time. Our page on [V4 and V4.1](/writings/deepseek-6-v4-and-v4-1) compares the two designs.

> [!TAKEAWAYS]
> - V3.2 made reading cheap, but it still stored a record of every token. Stretched to a million tokens, that is about 50 GB.
> - Most layers of V4 store one short entry every 4 or 128 tokens. All layers also keep the newest 128 tokens in full.
> - It keeps the mixture of experts, and adds new shortcuts (mHC) and a new optimizer (Muon).
> - The paper describes the preview of April 2026. The final models came in July and August.
> - Our example day fell from $1.48 on V3.2 to $1.06 on V4-Flash, and to $0.61 after the cache cut.

## Check yourself

<details><summary>In each layer, V3.2 read at most 2,048 tokens in full. Why was its memory still full?</summary>

Any earlier token may be picked at a later step, or in another layer. So the model must keep a record of all of them.

</details>

<details><summary>A CSA layer of V4-Flash picks up to 512 entries, a layer of V3.2 up to 2,048 tokens. Does V4-Flash see four times less text?</summary>

No. There is one entry every 4 tokens, and each entry after the first also draws on the 4 tokens before. So the first 512 entries cover 2,048 tokens, and any later 512 in a row cover 2,052. Entries that lie apart cover up to 4,096. HCA layers read all their cards, and every layer reads the recent tokens.

</details>

<details><summary>Someone quotes a V4-Pro score that is not in the paper. What should you ask?</summary>

Which V4-Pro? The paper tests the preview of April 2026. The final release of August keeps the main structure, adds a module for faster writing, and has other scores.

</details>

Now you know why the paper exists. [Part 1](part-1-the-big-idea.md) opens it and looks at the whole idea at once.

## The page on one map

{{MAP:background-the-road-to-v4}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [DeepSeek's release note](https://api-docs.deepseek.com/news/news260424) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
