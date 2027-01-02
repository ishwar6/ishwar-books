---
title: "Only the Last 128: Windows Without a Disk"
description: "V4 kept copies of its windows on disk for days. They were nearly half of its stored memory. V4.1 throws them away and reads 128 tokens again. We measure what that costs on a small model."
part: 5
covers: "§3.2.1, §3.2.2"
date: 2027-01-02
tags: [deepseek, kv-cache, sliding-window, prefix-caching, llm]
---

When a visitor leaves for lunch, Mira puts two things in the cellar. One is the set of cards about the whole book. The other is a stack of photos: the last page, seen from each of the 43 floors, in full detail.

After lunch the visitor comes back, and the photos save time. But after three days? The cards are still useful. Any visitor who begins with the same pages can use them. The photos help only somebody who goes on from exactly this spot, and that is rare by then. And yet they fill half of the cellar.

This page is about throwing the photos away, and about what to do when one is needed after all.

## Two kinds of memory on one disk {§3.2.1}

Each layer of the model has a **window**: one entry for each of the newest 128 tokens. Nearly all layers also use a far memory of the whole text, called **global**. To continue a text, the model needs both.

> [!PAPER] · §3.2.1 · page 19
> [![Windows take nearly half of the persistent cache in V4](/img/papers/deepseek-v41/p5-half.png)](/img/papers/deepseek-v41/p5-half.png)
>
> **What it says:** in V4, the windows take "nearly half of the persistent KV cache capacity". They are stored "at two specific points", the end of the prompt and the end of the output. The cost is high "especially in multi-turn conversations with short turns".
>
> **What it means:**
>
> The **persistent cache** is the store on disk for texts that may come back. The global memory of a text is stored once and grows with it. A window belongs to one place in the text. It is only useful for somebody who continues from exactly this place. So V4 stored a new pair at every turn.

Why would something so small fill half of a disk? We counted. Assume that a window entry takes 584 bytes, as a global entry does in V4. Then one copy of all windows is

$$
43 \text{ layers} \times 128 \text{ tokens} \times 584 \text{ bytes} \approx 3.2 \text{ MB}
$$

The global memory has 3,514 bytes for each token. And $$3{,}214{,}336 / 3{,}514 \approx 915$$. So one copy takes as much room as the global memory of 915 tokens, and each turn stores two.

[![Terminal: what one turn adds to the disk](/img/papers/deepseek-v41/v41_part5_cost-run.png)](/img/papers/deepseek-v41/v41_part5_cost-run.png)

{{FIG:turns|Each bar is one turn. With about 1,800 new tokens, the windows take half.}}

With 1,000 new tokens in a turn, the windows take 65%. The size of 584 bytes is our assumption, but the picture fits what the paper says: many short turns fill the disk with windows.

## Useful for minutes, kept for days {§3.2.1}

> [!PAPER] · §3.2.1 · page 19
> [![Windows are reused within minutes and then dead](/img/papers/deepseek-v41/p5-dead.png)](/img/papers/deepseek-v41/p5-dead.png)
>
> **What it says:** storing them is "both costly and ineffective". Global memory has "long-tail reuse". A window is used "only within a narrow, minute-scale window inside an active session" and "becomes dead once the session ends or the next turn begins".
>
> **What it means:**
>
> "Long-tail" means: now and then somebody needs it, even after days. Many sessions begin with the same long document. They share its global memory. But the next turn of a session mostly comes after a few minutes or never, and it makes the old window useless.

{{FIG:rk5_life|The same disk, two very different lives.}}

> [!PAPER] · §3.2.1 · page 19
> [![Windows move to a small, fast pool in main memory](/img/papers/deepseek-v41/p5-pool.png)](/img/papers/deepseek-v41/p5-pool.png)
>
> **What it says:** the windows now live in a pool made from "10% of the host DRAM on each machine", with a "short TTL (only minutes)". Global memory stays "at least 72 hours". Only the lower 20 layers keep windows there. The upper 20 never do.
>
> **What it means:**
>
> **Host DRAM** is the main memory of the machine. **TTL** is "time to live": after this time, an item is removed. The pool is small, but its places are free again after minutes. So, the authors say, it serves the "vast majority" of the sessions that are active at one moment.

Now the saving from [Part 1](part-1-the-big-idea.md) is complete. Let $$s$$ be the share of the windows in the old stored memory. They disappear, and the rest shrinks to a quarter:

$$
\frac{\text{new size}}{\text{old size}} \approx (1 - s) \times \frac14
$$

> [!PAPER] · §3.2.1 · page 19
> [![Two factors multiply to one eighth](/img/papers/deepseek-v41/p5-eighth.png)](/img/papers/deepseek-v41/p5-eighth.png)
>
> **What it says:** "V4.1 reduces the persistent KV cache footprint to 1/8 of that of V4". It "no longer stores SWA KV, which almost halves its size", and the global part shrinks to a quarter.
>
> **What it means:**
>
> With $$s = \tfrac12$$, the formula gives exactly $$\tfrac18$$. "Almost" half means that $$s$$ is a little smaller. With $$s = 0.45$$, for example, it gives 0.1375, a bit more than an eighth.

## When a window is missing {§3.2.2}

A pool with a time limit loses things. A visitor comes back after an hour. The cards are on disk, but the window is gone. What now?

The window can be computed again from the text. But each layer's window depends on the window of the layer below. So each step down reaches one window further back. [Part 3](part-3-read-with-half-the-model.md) drew this staircase. To get all 40 layers exactly right, the model must read the last

$$
L \times n_{\text{win}} = 40 \times 128 = 5{,}120
$$

tokens again. (That is the paper's count, and it is a little generous. A token also sees itself, so each step down adds only 127 tokens: $$128 + 39 \times 127 = 5{,}081$$ are enough.) The paper says that this cost "proved prohibitive" in practice. So the authors stop being exact.

> [!PAPER] · §3.2.2 · page 20
> [![Bounded replay: only the last window is replayed](/img/papers/deepseek-v41/p5-formula.png)](/img/papers/deepseek-v41/p5-formula.png)
>
> **What it says:** dependencies "accumulate across layers". Bounded replay "replays only the most recent" 128 tokens and "truncates SWA to the replay segment, accepting approximate states".
>
> **What it means:**
>
> **Replay** means to read old tokens again. Only 128 are read, and no staircase is built. Near the start of this piece, a token cannot see its full window, because the tokens before it were not read. It works with what is there.

As a formula: the replay starts at place $$s$$, and the window has $$W$$ places. A token at place $$i$$ sees the window entries from

$$
\max(s,\; i - W + 1) \quad \text{to} \quad i
$$

**Where it comes from.** Normally, a window of $$W$$ places ends at $$i$$ and starts at $$i - W + 1$$. But the windows hold nothing before $$s$$ now. (The global memory still covers the older text.) So the start is the later one of the two.

**A small example.** Let $$W = 4$$ and $$s = 100$$. For $$i = 101$$, the full window would start at 98. It starts at 100, and the token sees 2 places.

Then new text follows. For $$i = 105$$, the window starts at $$\max(100, 102) = 102$$. That is the full window of 4.

{{FIG:rk5_cut|With a real window of 128, only the first 127 places of the replay see less than a full window.}}

So is every token after that exact? No. Token 105 has a full window, but it looks at token 102. And that one saw only 3 places in the layer below. Small errors travel upwards. How large they are can only be measured.

## Two places for the same trick {§3.2.2}

> [!PAPER] · §3.2.2 · page 20
> [![Encoder replay: rebuild only the windows](/img/papers/deepseek-v41/p5-encoder.png)](/img/papers/deepseek-v41/p5-encoder.png)
>
> **What it says:** in the lower half, the replayed tokens "regenerate only SWA KV, reusing the cached global KV without recomputation or overwriting". The results are "not mathematically identical" for different starting points, but this "barely compromises response quality".
>
> **What it means:**
>
> The global memory on disk was made when these tokens were read for the first time. The replayed tokens may use it, but they must not write into it. Only the new text writes new global entries.
>
> There is a small price: the same question after the same text may be computed from slightly different numbers, depending on where the replay began.

{{FIG:rk5_replay|Three pieces of text with three different jobs.}}

> [!PAPER] · §3.2.2 · page 20
> [![Decoder replay: the last 128 tokens of each prompt](/img/papers/deepseek-v41/p5-decoder.png)](/img/papers/deepseek-v41/p5-decoder.png)
>
> **What it says:** "The only obstacle to ending prefill at the encoder is decoder SWA KV". So "at every prefill" the last 128 tokens of the prompt also go through the upper half. This is the reading of a prompt, called **prefill**. Each upper layer already has its global memory, and lacks only its window (**SWA KV**). The result is used for writing, "not for prefix caching".
>
> **What it means:**
>
> The lower half needs the trick only if a window was lost. The upper half needs it **every time**, because its windows are never stored for a later turn. That is the short way of Part 3: 128 tokens in place of 2,560.

{{SCENE:pp_v41_replay|Six layers and a window of four, to keep the picture small. Compare the exact staircase with the bounded band, and look at which tokens see a cut window.}}

> [!PAPER] · §3.2.2 · page 20
> [![The model is trained with the same replay](/img/papers/deepseek-v41/p5-trained.png)](/img/papers/deepseek-v41/p5-trained.png)
>
> **What it says:** the rebuilt windows are "not mathematically equivalent", but the effect is "negligible". The authors also "simulate the same replay during post-training for train-aware adaptation".
>
> **What it means:**
>
> If the model meets cut windows only in service, they are a surprise. If it meets them during training, it learns to work with them. The paper gives no table for this test. So we have the authors' word, and no number.

## How close is close?

We tried it on the small model of [Part 4](part-4-one-memory-for-many-layers.md), with 8 layers and a window of 16. It reads bytes. An English letter or a space is one byte, and a rare sign such as é takes two or more. A text of 160 bytes is old: its global memory is saved, its windows are lost. 32 new bytes follow and complete the prompt. Then the model predicts the next 32 bytes, one after the other.

We vary how many bytes are replayed. At 16, the lower half reads the last 16 old bytes again, and the upper half reads the last 16 bytes of the prompt.

[![Terminal: loss for different replay lengths](/img/papers/deepseek-v41/v41_part5_replay-run.png)](/img/papers/deepseek-v41/v41_part5_replay-run.png)

The **loss** says how surprised the model is by the true next byte, so smaller is better. With nothing lost, it is 1.4426. With a replay of 0, the lower half reads no old byte again, and the upper half reads only the last byte of the prompt. Then the loss is 0.0263 worse. We always shorten both replays together, so this test cannot say which one hurts more.

With one full window of 16, the extra loss is below 0.0001. Then the first choice of the model changes in one of 65,536 places. With 64 bytes, four windows, no probability moves by more than a millionth.

The last column tells the other half of the story. With one window, some single probability still moved by as much as 0.17. So the results are **not** the same, but the average loss hardly notices.

{{FIG:curve|Extra loss against a model that lost nothing. The value 16 is one window, the choice of the paper. The value 64 is four windows.}}

> [!WARNING] What this test does not show
> Our model has 4 layers in each half, V4.1 has 20. In a taller house, errors have more floors to grow. Also, our model was not trained with cut windows, and V4.1 was. So the two cases differ in both directions, and our number is not a forecast for V4.1.

> [!TIP] Try it yourself
> A model has 30 layers and a window of 64. How many tokens does an exact rebuild need, counted as in the paper, and how many a bounded one? In the bounded one, which place is the first with a full window, if the replay starts at place 1,000?

<details><summary>The answer</summary>

Exact: $$30 \times 64 = 1{,}920$$. Bounded: 64. The first full window is at $$i - 64 + 1 = 1{,}000$$, so $$i = 1{,}063$$. That is the last replayed token.

</details>

> [!TAKEAWAYS]
> - Global memory is useful for days, a window only for minutes. V4 kept both on disk for days.
> - V4.1 keeps windows in main memory for a few minutes. Together with the smaller global memory, the disk needs about one eighth.
> - The paper counts 5,120 tokens for an exact rebuild of the windows. A bounded one reads 128 and accepts states that are not exact.
> - The lower half uses the trick when a window is lost, the upper half at every prompt.
> - Saved global memory is never written over by a replay.

## Check yourself

<details><summary>Why must replayed tokens not write global entries?</summary>

Their states come from cut windows. Other answers may already build on the stored entries, so these must stay as they are. New entries from cut windows would also differ a little each time. The stored ones are not always perfect themselves: some may come from a text that followed an earlier replay.

</details>

<details><summary>Why are windows a problem for short turns and not for long ones?</summary>

The two copies have a fixed size. A long turn adds much global memory, so the copies are a small part. A short turn adds little, and the copies dominate.

</details>

<details><summary>The disk was 40% windows. What share is left with the new design?</summary>

$$(1 - 0.4) \times \tfrac14 = 0.15$$, so 15%.

</details>

The cabinets are fewer, and the photos are gone. One more cut is left: the cards themselves. [Part 6](part-6-four-bits-for-the-memory.md) writes them in very small letters.

## The page on one map

{{MAP:part-5-only-the-last-128}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
