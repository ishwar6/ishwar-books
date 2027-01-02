---
title: "The Engine Room: Nobody Waits, Nothing Changes"
description: "How DeepSeek keeps many GPUs busy: experts in waves, the right amount of network, and programs that give the same bits every time. With a test on a Mac."
part: 8
covers: "§3.1 with Figure 5, §3.2, §3.3, §3.4.4"
date: 2027-01-01
tags: [deepseek, gpu, inference, reproducibility, llm]
---

Go into the kitchen of a busy restaurant. In a bad kitchen, the cook waits until all orders are in. Then the waiters wait until all plates are ready. Somebody always stands around.

In a good kitchen, the cook starts with the first table while the second one is still ordering. The first plates go out while the next are on the stove.

The experts of V4 sit on many GPUs, and the tokens must travel to them and back. This page is about that kitchen. It is the most technical part of the paper, and we keep to the ideas.

## Hide the travel behind the work {§3.1}

> [!PAPER] · §3.1 · page 15
> [![Travel can be hidden behind computing](/img/papers/deepseek-v4/p8-hidden.png)](/img/papers/deepseek-v4/p8-hidden.png)
>
> **What it says:** "the communication latency can be effectively hidden beneath computation". In one layer, "the total time of communication is less than that of the computation".
>
> **What it means:**
>
> A layer of experts has four stages. **Dispatch** sends each token to its experts. **Linear-1** and **Linear-2** are the two parts of the computing. **Combine** sends the results back.
>
> Travel and computing use different parts of the chip. So they can run at the same time, if the plan is good.

> [!PAPER] · Figure 5 · page 15
> [![Three plans: one after the other, Comet, and waves](/img/papers/deepseek-v4/p8-figure5.png)](/img/papers/deepseek-v4/p8-figure5.png)
>
> **What it says:** the scheme works "by splitting and scheduling experts into waves". The theoretical speedups are 1.42 times for Comet, an older plan, and 1.92 times for DeepSeek's.
>
> **What it means:**
>
> In plan (a), everything waits for everything. In plan (b), travel overlaps with computing twice. In plan (c), the experts are cut into small groups, the waves. While one wave is computed, the next one arrives and the last one leaves.

{{FIG:rk8_kitchen|Above: three long waits. Below: four tables, one after the other, and the cook has no gaps.}}

How much can overlap bring at best? Count all travel as one job and all computing as another. If both overlap completely, only the longer one counts.

$$
\text{speedup} = \frac{T_{\text{comp}} + T_{\text{comm}}}{\max(T_{\text{comp}}, T_{\text{comm}})}
$$

Here $$T_{\text{comp}}$$ is the time for computing and $$T_{\text{comm}}$$ the time for travel. If both are equal, the speedup is 2, and it can never be more.

The paper prints no times, and Figure 5 is only an illustration. But we can measure how long its bars are drawn. That gives the split of the drawing, not real times. Let plan (a) take 100. Then computing takes 48.3 and travel 51.7. If the shorter job hides completely, 51.7 is left, and $$100 / 51.7 = 1.93$$.

{{FIG:plan|The plans (a) and (b) with the lengths that we measured in Figure 5. Plan (a) takes 100.}}

With the same lengths we checked both printed speedups. Then we ran our own simpler simulation, with more and more waves:

[![Terminal: the bars of Figure 5, both speedups, and our simulation with 1 to 256 waves](/img/papers/deepseek-v4/v4_part8_waves-run.png)](/img/papers/deepseek-v4/v4_part8_waves-run.png)

The bars of plan (b) end at 70.3 and those of plan (c) at 52.2. That gives 1.42 and $$100 / 52.2 = 1.92$$, as printed. So the drawing fits the printed speedups.

{{FIG:speed|Our simulation. More and smaller waves come closer to the limit, and the first few bring the most.}}

With 3 waves we get 1.53 times, and with 32 it is 1.92. After that there is almost nothing left to win.

In this small model of the kitchen, you can see who waits:

{{SCENE:pp_v4_waves|Our simulation of one network link and one chip. With one wave, one of them always waits. Cut the same work into 3 or 32 waves, and both work at the same time.}}

Figure 5 reaches 1.92 with only three drawn waves. Its plan is cleverer than ours. There, Linear-1 starts before its wave has fully arrived, and Combine starts before Linear-2 has finished the wave. The activation, a small step between Linear-1 and Linear-2, also runs beside the matrix work. In our simulation, each stage of a wave waits for the one before. So our 32 does not mean that DeepSeek uses 32 waves.

> [!NOTE]
> In the drawing, travel takes slightly longer than computing. The text says that DeepSeek measured the opposite, but it gives no percentages. So 51.7 and 48.3 describe only the drawing. We cannot calculate the speedup of real chips from them.

> [!WARNING] What this test does not show
> This is a simulation with one network link and one computing unit. In it, all waves are equal, and starting one costs nothing. On a real GPU it costs something, so there must be a best number of waves. The paper does not say how many it uses.

What did DeepSeek measure on real chips?

> [!PAPER] · §3.1 · page 16
> [![The measured speedup](/img/papers/deepseek-v4/p8-speed.png)](/img/papers/deepseek-v4/p8-speed.png)
>
> **What it says:** the scheme brings "1.50 ∼1.73× speedup for general inference workloads", and "up to 1.96×" when quick answers matter most.
>
> **What it means:**
>
> It ran on NVIDIA GPUs and on HUAWEI chips, and the code for NVIDIA is open. The 1.96 is larger than the 1.92 of Figure 5. That is no contradiction, because the two numbers compare different things. Figure 5 compares two plans on paper. The 1.96 compares two real programs. [DeepSeek's own table](https://github.com/deepseek-ai/DeepGEMM/pull/316) shows it for V4-Flash on eight GPUs, with one token for each GPU, against the older program.

## How much network is enough? {§3.1}

> [!PAPER] · §3.1 · page 16
> [![The balance of computing and bandwidth](/img/papers/deepseek-v4/p8-ratio.png)](/img/papers/deepseek-v4/p8-ratio.png)
>
> **What it says:** full overlap depends on the "computation-communication ratio". For V4-Pro, the limit is "6144 FLOPs/Byte".
>
> **What it means:**
>
> A faster network helps this layer until travel is hidden. After that, the computing is the slow part, and more network brings less and less. Other work may still need it.

The rule compares a chip with a job:

$$
\frac{C}{B} \leq \frac{V_{\text{comp}}}{V_{\text{comm}}}
$$

| Symbol | Meaning |
|---|---|
| $$C$$ | calculations that the chip can do in a second |
| $$B$$ | bytes that the network can move in a second |
| $$V_{\text{comp}}$$ | calculations for one token in one expert |
| $$V_{\text{comm}}$$ | bytes that travel for it |

It follows from one wish: travel time must not be longer than computing time, $$V_{\text{comm}}/B \leq V_{\text{comp}}/C$$. Move the terms, and you have the rule.

Now count both volumes. Let $$h$$ be the numbers that describe a token, and $$d$$ the inner width of an expert.

- **Computing:** an expert has three matrices. Two of them, gate and up, form Linear-1, and each turns $$h$$ numbers into $$d$$. The third, down, is Linear-2 and turns $$d$$ numbers back into $$h$$. Each has $$h \times d$$ entries. Each entry needs one multiplication and one addition. That is $$3 \times 2 \times h d = 6hd$$.
- **Travel:** the token goes out with 1 byte for each number (FP8), and comes back with 2 bytes (BF16). That is $$3h$$.

How do the two results of gate and up become one input for down? V4 first cuts each gate value off at 10, and keeps each up value between −10 and 10. Then the activation puts each gate value through a curve called SiLU and multiplies it by the matching up value. That leaves $$d$$ numbers. This step is small, and the paper's $$6hd$$ counts only the three matrices.

$$
\frac{6hd}{3h} = 2d = 2 \times 3{,}072 = 6{,}144 \text{ calculations for each byte}
$$

An example with an invented chip: it does 1,000 trillion calculations in a second. One GB is a billion bytes. So 1 GB in a second is enough for 6,144 billion calculations, which is 6.144 trillion. The chip needs $$1{,}000 / 6.144 \approx 163$$ GB in a second to hide all travel, if the overlap is perfect.

> [!NOTE]
> Be careful with the letters. In this section, $$d$$ is the inner width of an expert, 3,072. In the rest of the paper, $$d$$ is the width of a token, 7,168 in V4-Pro. With that value the result would be wrong.

The authors also give advice to chip makers. Leave room in the power supply, because now all parts work at once. And they would like a simpler function inside the experts, without exponentials and divisions, so that the computing does not stall.

## Writing the small programs {§3.2}

A program that runs on a GPU is called a **kernel**. New ideas like CSA and mHC need new kernels, and to write them by hand is slow work.

> [!PAPER] · §3.2 · page 17
> [![TileLang](/img/papers/deepseek-v4/p8-tilelang.png)](/img/papers/deepseek-v4/p8-tilelang.png)
>
> **What it says:** DeepSeek wrote its joined kernels in TileLang, a language that balances "development productivity with runtime efficiency".
>
> **What it means:**
>
> Without it, the model would call hundreds of tiny standard operations. A joined kernel does many of them in one go. TileLang looks almost like Python, and DeepSeek's public code for V4 uses it too.

Two details show how far this work goes.

> [!PAPER] · §3.2 · page 17
> [![Host Codegen](/img/papers/deepseek-v4/p8-codegen.png)](/img/papers/deepseek-v4/p8-codegen.png)
>
> **What it says:** with "Host Codegen", the time for checks before each kernel falls "from tens or hundreds of microseconds to less than one microsecond".
>
> **What it means:**
>
> Before a kernel starts, the computer checks its inputs. In Python, this can take longer than the kernel itself. Now TileLang writes two programs together. One is the kernel for the GPU. The other is a small, fast starter for the CPU, which checks the inputs and then starts the kernel.

The second detail is a proof machine. The compiler must know facts like "these two parts of the memory never overlap". TileLang hands such questions to Z3, a program that can prove statements about whole numbers. The paper says that this costs "just a few seconds" when a kernel is built.

## The same question, the same bits {§3.3}

Ask a model the same question twice, with no dice in the game. You expect the same answer. Often you do not get it. Why?

Computers round after each step, so the order of a sum can matter:

{{FIG:rk8_order|Three numbers, two orders, two results, in the 64-bit numbers of Python. The difference is tiny, but the bits are not the same.}}

Not every sum shows it: with 32 bits, both orders of this one give the same result. But a GPU adds thousands of numbers, and it may choose another order when more requests share the chip. Then the last digits can change. Sometimes that is enough to pick another word.

> [!PAPER] · §3.3 · page 18
> [![Batch invariance](/img/papers/deepseek-v4/p8-batch.png)](/img/papers/deepseek-v4/p8-batch.png)
>
> **What it says:** batch invariance means that the output of a token "remains bitwise identical, regardless of its position within a batch".
>
> **What it means:**
>
> A **batch** is a group of requests that are computed together. Your answer should not depend on who else is asking. DeepSeek gives up some popular tricks for this, because they split a sum in different ways for different batch sizes.

We tried it on a Mac with a small model:

[![Terminal: the same prompts alone and in a batch](/img/papers/deepseek-v4/v4_part8_batch-run.png)](/img/papers/deepseek-v4/v4_part8_batch-run.png)

The model first reads 127 tokens of each text at once. Then it gets the 128th token alone and uses its saved memory. A model that writes an answer works in this way, token by token. But we gave it the known token, so it wrote nothing itself.

Look at the first two columns. Each prompt alone, twice, and the whole batch, twice: all bits are equal. We saw no change between two equal runs.

At each place, the model gives a raw **score** to every possible next token. This model has places for 151,936 scores, although its tokenizer knows only 151,665 tokens. We compare all these scores, not only the best one. For the single token that makes $$16 \times 151{,}936 = 2{,}430{,}976$$ scores.

Now the third column, alone against batch. While the model reads on the GPU, the batch changes nothing at all. But for the single token, only 2.1% of the scores have the same bits with 32-bit numbers, and 54.1% with 16-bit numbers. On the CPU, even the reading changes.

The gaps are small. For the single token on the GPU, the largest is about 0.00009 with 32 bits and about 0.027 with 16 bits. In our 16 cases the token with the best score never changed. But a long answer has thousands of steps. One close race between two words is enough, and from there on the two answers go different ways.

Why does DeepSeek care so much? In reinforcement learning, one program writes the answers and another one trains on them. If the two give different chances to the same words, the training can be pulled in a wrong direction. Large or regular differences can make it unstable. And a strange jump in training is much easier to study if you can repeat it exactly.

> [!PAPER] · §3.3 · page 19
> [![Determinism in training](/img/papers/deepseek-v4/p8-determinism.png)](/img/papers/deepseek-v4/p8-determinism.png)
>
> **What it says:** deterministic training is "highly beneficial for debugging". The usual enemy is a "non-deterministic accumulation order".
>
> **What it means:**
>
> Deterministic means: run it again, and get the same bits. When many small workers add to the same number, the first to arrive is added first, and that can change from run to run.
>
> The paper lists three cures. In attention, each group of workers gets its own buffer, and the buffers are then added in a fixed order. For the experts, the order of the tokens is fixed before sending, and each sending GPU gets its own buffer. For mHC, the parts are stored separately, and a second kernel adds them in a fixed order.

The third case is an old friend. The mixing numbers of mHC come from a multiplication with only 24 results. In [Part 3](part-3-safer-shortcuts.md) you can count them: 4 for A, 4 for C and 16 for B.

> [!WARNING] What this test does not show
> A Mac is not a server with NVIDIA chips, and 16 single tokens are few. We wrote no answers. The test shows that the effect is real, not how often it changes an answer.

> [!WARNING] A common mistake
> "With temperature 0, a model always gives the same answer." In many programs, temperature 0 removes the dice: the word with the best score wins. It does not remove the rounding, and it does not fix the order of the sums. And some services ignore the setting. [DeepSeek's API](https://api-docs.deepseek.com/guides/thinking_mode/) does so in thinking mode, which is on by default.

## Forget now, compute again later {§3.4.4}

Training first runs the model forward. Then it goes backward to find the gradients, and for that it needs many of the values from the way forward. To keep them all would fill the memory. So programs throw some away and compute them again when needed. This is called **checkpointing**.

> [!PAPER] · §3.4.4 · page 21
> [![Checkpointing for single tensors](/img/papers/deepseek-v4/p8-checkpoint.png)](/img/papers/deepseek-v4/p8-checkpoint.png)
>
> **What it says:** DeepSeek built a "tensor-level activation checkpointing mechanism". Its developers "only need to implement the forward pass" and mark single tensors.
>
> **What it means:**
>
> A tensor is a block of numbers. Usually you choose for a whole module, such as a layer: keep its result or compute it again. Here you mark single blocks. The system then finds the smallest piece of work that brings a block back.

A small example. A layer makes two blocks. Block 1 takes 8 GB and a quick addition. Block 2 takes 1 GB and a slow multiplication. The best choice is clear: throw away block 1 and keep block 2. One rule for the whole layer could not do that.

> [!TIP] Try it yourself
> The experts of V4-Flash have an inner width of 2,048. How many calculations for each byte is the limit there?

<details><summary>The answer</summary>

$$2 \times 2{,}048 = 4{,}096$$ calculations for each byte. So for the same chip, Flash needs a network 1.5 times as fast as Pro.

</details>

> [!TAKEAWAYS]
> - Experts are computed in waves, so that travel and computing overlap. In Figure 5 this is 1.92 times as fast as one step after the other, for Flash.
> - For V4-Pro, the network is fast enough if it moves one byte for every 6,144 calculations.
> - With TileLang, DeepSeek joined many small steps into larger GPU programs. They replace most of the small standard operations.
> - The order of a sum can change the last bits. DeepSeek keeps the order fixed, so results can be repeated.
> - Memory is saved block by block: throw away what is large and quick to make.

## Check yourself

<details><summary>Travel takes half as long as computing. What is the largest possible speedup from overlap?</summary>

$$(1 + 0.5)/1 = 1.5$$ times.

</details>

<details><summary>Why can overlap never make a layer more than twice as fast?</summary>

The best case is that both jobs take the same time and hide each other completely. Then half of the total is left.

</details>

<details><summary>Why can your answer depend on other people's requests?</summary>

They share the batch. With another batch size the GPU may add in another order, and that can change the rounded result.

</details>

The kitchen runs. [Part 10](part-10-specialists-and-habits.md) looks at the habits that the finished model has: how long it thinks, and how it calls tools.

## The page on one map

{{MAP:part-8-the-engine-room}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [the open kernel for experts in waves](https://github.com/deepseek-ai/DeepGEMM/pull/304) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
