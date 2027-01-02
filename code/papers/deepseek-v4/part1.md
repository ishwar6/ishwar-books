---
title: "The Big Idea: Small Cards for a Long Memory"
description: "What DeepSeek-V4 set out to do, in the paper's own words, and a test on a small real model: how fast does its memory fill up?"
part: 1
covers: "Title, Abstract, Figure 1, §1"
date: 2027-01-01
tags: [deepseek, long-context, kv-cache, mixture-of-experts, llm]
---

Mira's diary has a million pages. To write today's page she must know the old ones, but she cannot keep them all on her desk.

So she makes cards, all of the same size: one kind for every four pages, and another for a whole season. Beside the cards, only the pages of this week stay on the desk in full.

DeepSeek-V4 remembers a long text in the same way. This page shows the idea in the paper's own words. Each box below holds a piece of the real paper, and then what it means.

## The title {§Title}

> [!PAPER] · Title · page 1
> [![The title of the paper](/img/papers/deepseek-v4/p1-title.png)](/img/papers/deepseek-v4/p1-title.png)
>
> **What it says:** "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence"
>
> **What it means:**
>
> A million tokens is about 700,000 English words, by [our count](part-2-the-whole-machine.md) with the tokenizer of V4. That is about seven long novels. "Efficient" is the important word. Other models could already take in a million tokens. The question is what it costs.

## Five words that you need

> [!DEFINITION] Token and context
> A **token** is a piece of text, often a word or part of one. The **context** is all the text that the model can see at one moment.

> [!DEFINITION] Weights, or parameters
> The numbers inside a model. Training sets their values. More weights can hold more knowledge, and need more memory.

> [!DEFINITION] Mixture of experts (MoE)
> A model with many groups of weights, called **experts**. Each token uses only a few of them.

> [!DEFINITION] KV cache
> The model's working memory. It saves the results of earlier tokens that attention needs, sometimes in a shorter form, so that later tokens can use them again. Each new token still compares itself with them.

> [!DEFINITION] FLOPs
> The number of small calculations, such as one multiplication or one addition.

## Two models {§Abstract}

> [!PAPER] · Abstract · page 1
> [![Two models with 1.6T and 284B parameters](/img/papers/deepseek-v4/p1-two-models.png)](/img/papers/deepseek-v4/p1-two-models.png)
>
> **What it says:** Pro has "1.6T parameters (49B activated)" and Flash has "284B parameters (13B activated)". Both support "a context length of one million tokens".
>
> **What it means:**
>
> T stands for a thousand billion, and B for a billion. "Activated" counts the weights that work on one token. For Pro that is 49 of 1,600 billion, about 3%.

{{FIG:rk1_active|A mixture of experts is large in total and small at work. For each token, only about 3% of V4-Pro is busy.}}

So Pro can know a lot and still be fairly quick. Flash is the small sister: 13 of 284 billion, about 4.6%. [Part 2](part-2-the-whole-machine.md) counts these numbers from the settings.

## Three new parts {§Abstract}

> [!PAPER] · Abstract · page 1
> [![The three key upgrades](/img/papers/deepseek-v4/p1-three-upgrades.png)](/img/papers/deepseek-v4/p1-three-upgrades.png)
>
> **What it says:** The upgrades are "a hybrid attention architecture", connections "that enhance conventional residual connections", and "the Muon optimizer".
>
> **What it means:**
>
> - **Hybrid attention** is the card system. Two kinds of layer make two kinds of card.
> - **mHC** is about the shortcuts that carry information past each layer. Pro has 61 layers and Flash has 43. Over so many layers, free shortcuts can make an error larger and larger. mHC puts a limit on that.
> - **Muon** is an optimizer: it decides how the weights change after each training step. It handles most weights. An older optimizer, AdamW, handles the rest, such as the first and the last table of the model.

{{FIG:map|Each row is one question, the paper's answer, and the parts of this series that explain it.}}

Let us look at the first row more closely, because it gives the paper its name.

## Watch a memory fill up

Start with a model that has ordinary attention. When it writes, it looks back at every earlier token. For each of them, each layer stores a **key**, which says what the token is about, and a **value**, the information to pass on. Nothing is thrown away. So the KV cache is a simple product:

$$
\text{memory} = b \times N
$$

Here $$N$$ is the number of tokens so far, and $$b$$ is the number of bytes that one token leaves behind in all layers together. If one token leaves 32 bytes, 10 tokens leave $$32 \times 10 = 320$$ bytes.

We tested this on a small open model, Qwen2.5-0.5B. It has 24 layers. Each has 14 attention heads that ask, and each head works with $$896 / 14 = 64$$ numbers. From all 896 numbers of a token, a layer computes 2 keys and 2 values, each with 64 numbers. Seven heads share one pair. We ran the model with 16-bit numbers, which take 2 bytes each:

$$
b = 24 \times (2 + 2) \times 64 \times 2 = 12{,}288 \text{ bytes}
$$

Then we gave it longer and longer pieces of Wikipedia. We added up the bytes of all the keys and values in its cache:

[![Terminal: memory and time for 1,024 to 16,384 tokens](/img/papers/deepseek-v4/v4_part1_memory-run.png)](/img/papers/deepseek-v4/v4_part1_memory-run.png)

{{FIG:memory|In this model, twice the text takes twice the cache. The line is straight because each token leaves the same number of bytes.}}

The result fits the formula: 12,288 bytes for each token, at every length. This is only the cache. The weights and the scratch space for the calculation come on top.

Now draw the line on to a million tokens. In computing, "1M" often means $$1{,}024 \times 1{,}024 = 1{,}048{,}576$$, and V4's settings use this number too. At that length, the cache of this tiny model would take 12.9 GB. Its weights take 1.0 GB. The notes would be 13 times larger than the brain.

The last column is the time in which the layers work through one more token that we supply. The step that predicts the next token is not in it. The times are 12.2, 12.8, 15.9, 15.0 and 16.9 thousandths of a second. So they mostly grow with the text. We did not measure which part of the work takes the time.

> [!WARNING] What this test does not show
> We measured up to 16,384 tokens. The value for a million is a straight line on paper, and this model was never trained for such a length.

> [!TIP] Try it yourself
> A model leaves 50 bytes for each token. You press every 4 tokens into one entry of 50 bytes. How much memory do 1,000 tokens need, before and after?

<details><summary>The answer</summary>

Before: $$50 \times 1{,}000 = 50{,}000$$ bytes. After: there are 250 entries, so $$50 \times 250 = 12{,}500$$ bytes, a quarter.

</details>

## The idea: cards for a long text

That answer shows the idea of V4. Take one layer. If it makes one card every $$m$$ tokens, and a card takes $$s$$ bytes, the cards of $$N$$ tokens take:

$$
\text{memory of the cards} = s \times \left\lfloor \frac{N}{m} \right\rfloor
$$

The brackets mean "round down", because only a complete group gives a card. The whole model is a longer sum. Its layers have different cards, and the recent tokens need space too. [Part 6](part-6-the-memory-bill.md) adds these up. Unfinished groups and the server itself need some more.

{{FIG:rk1_cards|Two kinds of layer, each with its own cards. One makes a card every 4 tokens, the other every 128. Both also keep the newest tokens in full.}}

V4 uses two kinds of card, in different layers. Both hold 512 numbers, but they stand for different amounts of text. For each card, CSA also stores a short key of 128 numbers, to choose by:

| Layer type | One new card every | How it reads its cards |
|---|---|---|
| **CSA**, Compressed Sparse Attention | 4 tokens | compares the short keys of all finished cards, then reads only the best cards |
| **HCA**, Heavily Compressed Attention | 128 tokens | reads all of them, because there are few |

Neighbouring CSA cards overlap. After the first one, each card is made from 8 tokens: its own 4 and the 4 before. HCA cards do not overlap.

Both kinds of layer also keep the last 128 tokens in full, beside the cards. Why? A card loses detail. The word that you read a second ago often matters most, and it matters exactly.

Watch one layer of each kind while a text grows:

{{SCENE:pp_v4_grow|One layer stores an entry for every token, or cards and the newest 128 tokens. One box is one entry. Pick a length and compare how the three coils grow.}}

Cards have a price, of course. A card is not a written summary. It is a short list of numbers, always of the same length, so some detail is lost. In training, the model must **learn** what to put on a card. Parts [4](part-4-compressed-sparse-attention.md) and [5](part-5-heavily-compressed-attention.md) show how.

## The claim {§Abstract}

> [!PAPER] · Abstract · page 1
> [![V4-Pro needs 27% of the FLOPs and 10% of the KV cache of V3.2](/img/papers/deepseek-v4/p1-efficient.png)](/img/papers/deepseek-v4/p1-efficient.png)
>
> **What it says:** At one million tokens, V4-Pro "requires only 27% of single-token inference FLOPs and 10% of KV cache compared with DeepSeek-V3.2".
>
> **What it means:**
>
> "Single-token FLOPs" means the arithmetic for one more token, not the time. The paper counts it in steps with 8-bit numbers, and converts other number formats to that unit. V4-Pro has more active weights than V3.2, 49 against 37 billion. Even so, it needs about a quarter of the arithmetic in this unit, because looking back became so much cheaper. The 10% is about the KV cache only, not about the weights.
>
> This is an estimate for very long texts. V3.2 itself supports 128K tokens, which means 131,072, so its value at a million is calculated, not run.

## Figure 1, read slowly {§Figure 1}

> [!PAPER] · Figure 1 · page 1
> [![Benchmark bars on the left, work and memory against length on the right](/img/papers/deepseek-v4/p1-figure1.png)](/img/papers/deepseek-v4/p1-figure1.png)
>
> **What it says:** "Left: benchmark performance of DeepSeek-V4-Pro-Max and its counterparts. Right: inference FLOPs and KV cache size of DeepSeek-V4 series and DeepSeek-V3.2."
>
> **What it means:**
>
> Start at the lower right. The dashed line is the KV cache of V3.2, drawn far beyond its real limit. At a million tokens it reaches about 50 GB. The lines of V4 stay near the floor: 9.5 times smaller for Pro, 13.7 times for Flash.
>
> Above it is the arithmetic for one token, in the same 8-bit unit: 3.7 times lower for Pro, 9.8 times for Flash. Look at the left end of those lines. At the very first tokens, Pro needs slightly more than V3.2. Then V3.2 quickly overtakes it. Flash starts below both, because it is a smaller model.
>
> Now the bars. V4-Pro-Max wins in two of the seven groups, Apex Shortlist (90.2) and Codeforces (a rating of 3206). In the others a closed model leads. In SimpleQA Verified, which asks for plain facts, V4-Pro-Max has 57.9% and Gemini 3.1 Pro, at its setting High, 75.6%.

"27%" and "3.7 times lower" are the same statement: $$1 / 0.27 \approx 3.7$$. [Part 6](part-6-the-memory-bill.md) rebuilds the memory lines from the settings and the number formats.

## Making it run, and making it good {§1}

Two more boxes complete the tour. The first is about machines.

> [!PAPER] · §1 · page 4
> [![Five groups of infrastructure work](/img/papers/deepseek-v4/p1-infra.png)](/img/papers/deepseek-v4/p1-infra.png)
>
> **What it says:** "we introduce several infrastructure optimizations", among them kernels for "bitwise reproducibility", "on-disk storage strategies" and "FP4 quantization-aware training".
>
> **What it means:**
>
> A kernel is a small program that runs on a GPU. New kinds of attention need new ones. "Bitwise" means that the same input gives the same result, down to the last bit. FP4 means numbers of 4 bits. Parts [6](part-6-the-memory-bill.md), [8](part-8-the-engine-room.md) and [12](part-12-small-numbers-and-interruptions.md) open these boxes.

The second is about school.

> [!PAPER] · §1 · page 5
> [![Post-training in two stages](/img/papers/deepseek-v4/p1-post.png)](/img/papers/deepseek-v4/p1-post.png)
>
> **What it says:** a "two-stage paradigm". For each field "a separate expert model is trained". Then "the unified model acts as the student".
>
> **What it means:**
>
> First DeepSeek raises several specialists: one for maths, one for code, one for work with tools, and so on. Then one student learns from all of them. [Part 11](part-11-one-student-many-teachers.md) shows how.
>
> Do not mix up two meanings of "expert". Here it is a whole model. In "mixture of experts" it is a small group of weights inside one model.

## How good is it, by its own account? {§1}

> [!PAPER] · §1 · page 5
> [![Knowledge: ahead of open models, behind the best closed one](/img/papers/deepseek-v4/p1-knowledge.png)](/img/papers/deepseek-v4/p1-knowledge.png)
>
> **What it says:** V4-Pro-Max "significantly outperforms leading open-source models" on questions about facts, "despite still trailing" Gemini 3.1 Pro.
>
> **What it means:**
>
> "Max" is not another model. It is the same V4-Pro at the highest setting for effort. It tends to think longer and more thoroughly, but the length depends on the question. [Part 10](part-10-specialists-and-habits.md) explains the three settings.

> [!PAPER] · §1 · page 5
> [![Reasoning: about 3 to 6 months behind](/img/papers/deepseek-v4/p1-reasoning.png)](/img/papers/deepseek-v4/p1-reasoning.png)
>
> **What it says:** it "falls marginally short of GPT-5.4 and Gemini-3.1-Pro", "suggesting a developmental trajectory that trails" the best "by approximately 3 to 6 months".
>
> **What it means:**
>
> The months are the authors' own judgment. The paper shows no calculation for them. The same lines compare V4 with GPT-5.2 and Gemini 3.0 Pro. We found no table in the paper with their scores in these tests, so you cannot check that part here.

> [!PAPER] · §1 · page 6
> [![Agents, long context, and Pro against Flash](/img/papers/deepseek-v4/p1-agent.png)](/img/papers/deepseek-v4/p1-agent.png)
>
> **What it says:** On public tests for agents, V4-Pro-Max is "on par with leading open-source models" but "slightly worse than frontier closed models". Flash "achieves comparable results on reasoning tasks when allocated a larger thinking budget".
>
> **What it means:**
>
> An agent is a model that works in steps and uses tools. The last point is useful in practice. With more thinking, the small model comes close to the large one in several reasoning tests.
>
> In the thinking modes, the scores for facts rise too, but less. In SimpleQA Verified, Flash rises from 23.1% without thinking to 34.1% at Max. Pro at Max has 57.9%, so Flash still trails by 23.8 points.

These are the authors' own tests. Parts [13](part-13-results.md) and [14](part-14-real-work-and-limits.md) read the full tables with care.

> [!TAKEAWAYS]
> - V4-Pro has 1.6T weights and uses 49B for each token. V4-Flash has 284B and uses 13B.
> - With ordinary attention, the KV cache grows in a straight line with the text. Our small model left 12,288 bytes for each token.
> - All 61 layers of Pro and 41 of the 43 layers of Flash make one card every 4 or every 128 tokens. Every layer also keeps the last 128 tokens in full.
> - At a million tokens, the paper estimates that V4-Pro needs 27% of the arithmetic of V3.2 for one more token, counted in 8-bit steps. Its KV cache is 10% as large.
> - By its own tests it leads the open models in most tests and trails the best closed ones.

## Check yourself

<details><summary>Why is the memory line of our small model straight and not curved?</summary>

In this model, each new token leaves the same number of bytes, however long the text already is.

</details>

<details><summary>Why does V4 not press everything 128 to 1?</summary>

Detail would be lost. Some layers make a finer card every 4 tokens, and all layers keep the newest tokens in full.

</details>

<details><summary>You ask a question of 50 tokens. Will V4-Pro need only 27% of the arithmetic of V3.2?</summary>

No. The 27% is for a context of a million tokens. With a short text, looking back is only a small part of the work, so the two models lie much closer together. Figure 1 gives no exact number for 50 tokens.

</details>

<details><summary>What is the difference between V4-Pro and V4-Pro-Max?</summary>

The weights are the same. Max is the highest setting for effort, so the model usually thinks longer. How long depends on the question.

</details>

Before we open the cards, we need the floor plan. [Part 2](part-2-the-whole-machine.md) walks through the whole machine, and counts its 1.6 trillion weights.

## The page on one map

{{MAP:part-1-the-big-idea}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [the models](https://huggingface.co/collections/deepseek-ai/deepseek-v4) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
