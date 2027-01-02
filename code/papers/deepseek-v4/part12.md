---
title: "Small Numbers and Pulled Plugs"
description: "Weights with 4 bits that fit into 8 bits without loss, and why a fresh answer after every stop favours short ones. Two small tests, with real weights and 200,000 simulated answers."
part: 12
covers: "§5.2.1, §5.2.3, §5.2.4, §5.2.5"
date: 2027-01-01
tags: [deepseek, quantization, fp4, reinforcement-learning, sandbox, llm]
---

A writer works by candlelight, and now and then the wind blows out the candle. After each dark moment, the writer begins a new story. A year later, somebody counts the finished stories. Most of them are short.

Did the writer love short stories? No. The long ones rarely got finished.

The same thing can happen to a language model. This page is about rough conditions: numbers with few bits, and machines that stop without warning.

## Weights with four bits {§5.2.1}

With 4 bits you can write 16 different things. In the format FP4, these are a sign and eight sizes: 0, 0.5, 1, 1.5, 2, 3, 4 and 6.

{{FIG:rk12_ruler|A fine ruler and a rough one. Every weight must go to the nearest mark.}}

That is very rough. So each strip of 32 weights also gets its own **scale**, a power of two.

**By hand.** Take four weights: 0.9, −0.31, 0.12 and 0.05. We take the smallest power of two that brings every size down to 6 or less. The largest weight needs at least $$0.9 / 6 = 0.15$$. Since $$1/8$$ is too small, the scale is $$1/4$$.

| Weight | Divided by the scale | Nearest mark | Back again |
|---|---|---|---|
| 0.9 | 3.6 | 4 | 1.0 |
| −0.31 | −1.24 | −1 | −0.25 |
| 0.12 | 0.48 | 0.5 | 0.125 |
| 0.05 | 0.2 | 0 | 0 |

The large weights come back roughly right. The smallest one is lost. This rule for the scale is our choice, and others are possible.

> [!PAPER] · §5.2.1 · page 33
> [![FP4 during training](/img/papers/deepseek-v4/p12-fp4.png)](/img/papers/deepseek-v4/p12-fp4.png)
>
> **What it says:** the model learns "to adapt to the precision degradation". FP4 is used for the "MoE expert weights, which are a major source of GPU memory occupancy", and for one part of CSA.
>
> **What it means:**
>
> Rounding a finished model can make it worse. So V4 meets the rounding already in the last stage of training, and can adapt to it. This is called quantization-aware training.
>
> In CSA, a question is compared with the headings of the cards. This comparison also runs in FP4. The scores that come out are cut from 32 to 16 bits. The paper reports that picking the best scores becomes twice as fast. We read its 99.7% like this: so many of the cards that the finer scores would pick are still picked.

## From 4 bits to 8, without loss {§5.2.1}

There is a practical problem. DeepSeek's training programs work with 8 bits, in the format FP8 (here the kind called E4M3). Must they all be written again?

> [!PAPER] · §5.2.1 · page 33
> [![FP4 to FP8 is lossless](/img/papers/deepseek-v4/p12-lossless.png)](/img/papers/deepseek-v4/p12-lossless.png)
>
> **What it says:** "our FP4-to-FP8 dequantization is lossless", as long as the scales in one block do not differ by more than "a certain threshold".
>
> **What it means:**
>
> This is about the weights of the routed experts. The optimizer keeps a fine copy of each one, with 32 bits. For the computation, this copy is rounded to FP4 and then written in FP8. If the second step changes nothing, the old programs can stay.

Each of the eight sizes of FP4 also exists in FP8. But that is not enough. In FP8, a whole block of 128 × 128 weights shares one scale, and its FP4 strips have different scales. So one FP8 scale must fit all strips at once.

The paper does not give the limit, so we worked it out. The largest number in this FP8 is 448, and the smallest above zero is $$2^{-9} \approx 0.002$$.

- The largest FP4 number is 6. We can double it six times: $$6 \times 2^6 = 384$$. Once more would be 768, and that is too large.
- The smallest above zero is 0.5. We can halve it eight times: $$0.5 \times 2^{-8} = 2^{-9}$$.

Now choose the FP8 scale so that the strip with the largest scale is doubled six times. The strip with the smallest scale may then be halved up to eight times. Between the two lie $$6 + 8 = 14$$ doublings. So the largest scale may be up to $$2^{14} = 16{,}384$$ times the smallest, whatever the weights are. One more condition: the new FP8 scale, the largest strip scale divided by 64, must itself fit into its format. [DeepSeek's published converter](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/convert.py) uses the same six doublings.

Our script checked each number in between, and then looked at real weights:

[![Terminal: the limit, and the real weights of a small model](/img/papers/deepseek-v4/v4_part12_fp4-run.png)](/img/papers/deepseek-v4/v4_part12_fp4-run.png)

We took the feed-forward matrices of Qwen2.5-0.5B, 19,152 blocks. In no block is the largest scale more than 64 times the smallest. That is far inside the limit. Every rounded weight came through the step from FP4 to FP8 exactly.

Be careful with the word "lossless". Only the way from FP4 to FP8 is free. The step before, from the published 16-bit weights to FP4, has an error of 12% in our test. This is a typical size: the root of the mean squared error, divided by the root of the mean squared weight. It does not say how much worse the answers get.

> [!WARNING] What this test does not show
> We rounded the weights of another model with our own rule, and we did not test its answers. The paper says that the weights of V4 meet the condition. We did not check those.

> [!PAPER] · §5.2.1 · page 34
> [![The same numbers in training and in use](/img/papers/deepseek-v4/p12-native.png)](/img/papers/deepseek-v4/p12-native.png)
>
> **What it says:** when the model writes answers for training, it uses "native FP4 quantized weights". So it is "fully consistent with online deployment".
>
> **What it means:**
>
> When the model practises, its weights have the same 4-bit format as the ones that you meet later. So the format brings no surprise on the day it goes online. The weights themselves still change during training.

## When somebody pulls the plug {§5.2.3}

In a big cluster, jobs are stopped all the time. A more urgent job needs the GPUs, or a chip breaks. In the middle of an answer, the machine is gone. What now?

> [!PAPER] · §5.2.3 · page 34
> [![Starting again with a fresh answer favours short answers](/img/papers/deepseek-v4/p12-bias.png)](/img/papers/deepseek-v4/p12-bias.png)
>
> **What it says:** it is "mathematically incorrect to regenerate unfinished requests from scratch". The reason: "shorter responses are more likely to survive interruption".
>
> **What it means:**
>
> This is our writer with the candle. Nobody chose short answers. They only got finished more often. So the training data holds too many of them, and the model can learn to be brief.

**By hand.** A model writes a short answer or a long one, half and half. A short answer is finished before the next stop in 90% of cases, a long one in 50%. After a stop, the model starts again with a new answer. What share is short in the end?

$$
\frac{0.5 \times 0.9}{0.5 \times 0.9 + 0.5 \times 0.5} = \frac{0.45}{0.70} \approx 64\%
$$

It was 50% before. Nothing about the model has changed, only the stops.

Play it with 200 answers:

{{SCENE:pp_v4_stops|Half of 200 answers are short and half are long. A stop hits the long ones more often. Compare new answers after each stop with a log that lets the old ones go on.}}

Now for any length. Suppose that a stop is equally likely at every moment. It does not matter when the last stop came, or how long the answer is. On average there are $$h$$ stops per token. The waiting time for a stop then follows an exponential distribution, and an answer of $$L$$ tokens survives with the chance $$e^{-hL}$$.

Take one question, and let $$p(L)$$ be the share of its answers that should have this length. Multiply each share by its chance, and divide by the sum, so that all shares add up to one:

$$
p_{\text{seen}}(L) = \frac{p(L) \, e^{-hL}}{\sum_{\ell} p(\ell) \, e^{-h\ell}}
$$

The longer the answer, the more it is pushed down. For several different questions, use the formula for each one alone. Here is the cure:

> [!PAPER] · §5.2.3 · page 34
> [![The write-ahead log](/img/papers/deepseek-v4/p12-log.png)](/img/papers/deepseek-v4/p12-log.png)
>
> **What it says:** V4 has "a token-granular Write-Ahead Log" for each request. For each new token, "we immediately append it".
>
> **What it means:**
>
> The log is a diary with one entry for each token. In a planned stop, the system also saves the KV cache, the working memory of the model. Later it goes on with the next token. If a machine breaks and the KV cache is lost, the model reads the tokens of the diary again and rebuilds it. That costs work, but no token is chosen a second time.

{{FIG:rk12_log|With a log, the next word follows. If a fresh text is begun instead, a short one has better chances.}}

We simulated 200,000 answers of at most 8,000 tokens. A stop comes every 2,000 tokens on average:

[![Terminal: three ways to go on after a stop](/img/papers/deepseek-v4/v4_part12_plug-run.png)](/img/papers/deepseek-v4/v4_part12_plug-run.png)

{{FIG:lengths|Each point is a range of 500 tokens. Fresh answers after a stop raise the share of short answers and thin out the long ones. The last point also holds the answers that we cut at 8,000.}}

- **Start again with a new answer:** the mean length falls from 1,365 to 941 tokens. Answers with more than 3,000 tokens fall from 8.4% to 1.9%.
- **Start again with the same dice** (the same random seed): the lengths are right, because the same answer comes again. But the machine computes 3,465 tokens per answer on average, 2.5 times the average without stops.
- **Use the log:** the lengths are right, and no token is written twice.

The paper names the second way too. It is sure to work if the machine gives the same bits each time, whatever else it computes in the same batch. Otherwise another answer may come out. You saw this in [Part 8](part-8-the-engine-room.md).

> [!WARNING] What this test does not show
> The lengths and the rate of stops are our choice. The paper gives no numbers for its own clusters. We also count the recovery with the log as free. In truth it costs time, above all if the KV cache is lost.

## Training with a million tokens {§5.2.4}

> [!PAPER] · §5.2.4 · page 35
> [![Light cards and heavy data](/img/papers/deepseek-v4/p12-million.png)](/img/papers/deepseek-v4/p12-million.png)
>
> **What it says:** the data is split into "lightweight metadata and heavy per-token fields".
>
> **What it means:**
>
> Think of a library. To plan the day, you need only the index cards, not the books. V4 uses small records to shuffle all texts and to plan how they fit into batches. The heavy part, the numbers for each token, is loaded in small batches and released right after use.

## Safe rooms for tools {§5.2.5}

An agent runs programs, and a program can do harm. So each agent works in a closed room, a **sandbox**. DeepSeek's system for this is called DSec. One cluster runs hundreds of thousands of such rooms at the same time.

> [!PAPER] · §5.2.5 · page 35
> [![Four kinds of sandbox](/img/papers/deepseek-v4/p12-four.png)](/img/papers/deepseek-v4/p12-four.png)
>
> **What it says:** one library "abstracts four execution substrates", and to change between them "requires only a parameter change".
>
> **What it means:**
>
> A small calculation needs only a container that is ready at once. A risky program gets a virtual machine, which shuts it off better. Some jobs need another operating system. All have the same door.

{{FIG:rooms|Four kinds of room for different jobs. The order is not a ranking of safety.}}

Two more ideas keep this fast. A container fetches the blocks of its files only when it needs them. And many microVMs share one basic image that nobody can change. Each microVM writes its own changes to a separate copy.

> [!PAPER] · §5.2.5 · page 36
> [![A diary for each sandbox](/img/papers/deepseek-v4/p12-replay.png)](/img/papers/deepseek-v4/p12-replay.png)
>
> **What it says:** DSec has "a globally ordered trajectory log for each sandbox". When training goes on after a pause for a more urgent job, it "replays cached results for previously completed commands".
>
> **What it means:**
>
> Here is the diary again. Imagine that the agent has sent an e-mail, and then the job must pause. To run everything again would send it twice. So the system does not run finished commands again. It shows their old results. This works because the room itself is kept while the job waits.

> [!TIP] Try it yourself
> Short answers survive in 80% of cases and long ones in 20%. Half of all answers should be short. After every stop, a fresh answer is drawn. What share of the finished answers is short?

<details><summary>The answer</summary>

$$0.5 \times 0.8 = 0.40$$ and $$0.5 \times 0.2 = 0.10$$. So $$0.40 / 0.50 = 80\%$$ are short.

</details>

> [!TAKEAWAYS]
> - The routed experts of V4 use 4 bits for each weight, with one scale for 32 weights. The last stage of training prepares the model for it.
> - FP4 weights fit into FP8 without loss if one scale can serve the whole block. So the old training programs can be used.
> - A fresh answer after every stop favours short answers. This is a bias, not a taste.
> - A log with one entry for each token solves it, and no token is written twice.
> - Each sandbox has a diary. When a paused training job goes on and its sandbox was kept, finished commands are not run again.

## Check yourself

<details><summary>Why does each strip of 32 weights get its own scale?</summary>

FP4 has only eight sizes. With its own scale, a strip of small weights can use all of them.

</details>

<details><summary>Why does a fresh answer after each stop favour short answers?</summary>

A long answer needs more time, so a stop hits it more often. Short ones get finished.

</details>

<details><summary>What is wrong with starting again with the same dice?</summary>

The lengths are right if the machine repeats every bit. But much work is done twice or more. In our test it was 2.5 times the work on average.

</details>

The model is finished. How good is it? [Part 13](part-13-results.md) reads the scores, and reads them carefully.

## The page on one map

{{MAP:part-12-small-numbers-and-interruptions}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [the FP4 format](https://arxiv.org/abs/2310.10537) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
