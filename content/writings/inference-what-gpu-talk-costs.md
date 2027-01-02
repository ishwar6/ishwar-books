---
title: "What GPU Talk Costs: Rings, Two-Step Sums, and a 70B Step"
description: "How a group of GPUs adds up its results, why a ring is slow for small messages, and why 8 GPUs make a Llama 3.1 70B step 3.3 times faster than 2, not 4 times."
date: 2026-10-11
tags: [inference, distributed, parallelism, llm]
series: "LLM Inference from the Ground Up"
series_part: 30
motif: grid
accent: "#ff8a65"
---

Go from 2 GPUs to 8, and each one has a quarter of the weights to read. You would expect each token to come 4 times faster. My estimate for Llama 3.1 70B says **3.3 times**. Where does the rest go?

It goes into adding up. When every layer is [cut over several GPUs](inference-tensor-parallelism.md), the GPUs must add their partial results twice in each layer. This page shows how a group of GPUs does that sum, what it costs, and how much of a real step it takes.

One formula comes from before. [A message of $$n$$ bytes](llm-inference-7-beyond-one-gpu.md#what-one-message-costs-latency-plus-size-over-bandwidth) takes $$\alpha + n/\beta$$: a fixed cost, then the size over the bandwidth. All times for NVIDIA GPUs here are calculated from the peak numbers of an H100 SXM, and $$\alpha$$ is assumed.

## Collectives: how a group of GPUs exchanges data

### The four you need

When a group of GPUs exchanges data in a fixed pattern, the operation is called a **collective**. NVIDIA's NCCL library runs them on GPUs, and `torch.distributed` calls it. Four of them cover almost every way to split a model. In the table, $$x_r$$ is the vector that GPU $$r$$ starts with, and $$x_r[i]$$ is piece $$i$$ of it, for GPUs and pieces 0 to $$p-1$$.

| Collective | What GPU $$r$$ holds at the end | Used for |
|---|---|---|
| **all-reduce** | the whole sum $$x_0 + x_1 + \dots + x_{p-1}$$ | tensor parallelism |
| **all-gather** | what every GPU put in, side by side: $$x_0,\ x_1,\ \dots,\ x_{p-1}$$ | the second half of an all-reduce |
| **reduce-scatter** | only piece $$r$$ of the sum: $$x_0[r] + x_1[r] + \dots + x_{p-1}[r]$$ | the first half of an all-reduce |
| **all-to-all** | piece $$r$$ from every GPU: $$x_0[r],\ x_1[r],\ \dots,\ x_{p-1}[r]$$ | sending tokens to experts |

An all-reduce is exactly a reduce-scatter followed by an all-gather: first make each piece of the sum in one place, then share the pieces. The four panels of the picture are separate examples. The all-gather there shares 0, 11, 22 and 33, one number from each GPU's start. To finish the reduce-scatter panel, you would gather 60, 64, 68 and 72 instead.

<figure class="fig"><svg viewBox="0 0 760 312" role="img" aria-label="Four collectives on four ranks. All-reduce gives everyone the elementwise sum [60, 64, 68, 72]. All-gather gives everyone [0, 11, 22, 33]. Reduce-scatter gives rank r the sum of piece r. All-to-all sends piece r of every rank to rank r, a transpose."><defs><marker id="ah7" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><rect class="plane" x="10.0" y="14.0" width="178.0" height="260.0" rx="10"/><text class="t-title" x="99.0" y="38.0" text-anchor="middle">all-reduce</text><text class="t-tick" x="99.0" y="58.0" text-anchor="middle">all get the full sum</text><text class="t-tick" x="24.0" y="95.0" text-anchor="start">r0</text><rect class="box-1" x="48.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="64.0" y="95.0" text-anchor="middle">60</text><rect class="box-1" x="82.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="98.0" y="95.0" text-anchor="middle">64</text><rect class="box-1" x="116.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="132.0" y="95.0" text-anchor="middle">68</text><rect class="box-1" x="150.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="166.0" y="95.0" text-anchor="middle">72</text><text class="t-tick" x="24.0" y="135.0" text-anchor="start">r1</text><rect class="box-1" x="48.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="64.0" y="135.0" text-anchor="middle">60</text><rect class="box-1" x="82.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="98.0" y="135.0" text-anchor="middle">64</text><rect class="box-1" x="116.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="132.0" y="135.0" text-anchor="middle">68</text><rect class="box-1" x="150.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="166.0" y="135.0" text-anchor="middle">72</text><text class="t-tick" x="24.0" y="175.0" text-anchor="start">r2</text><rect class="box-1" x="48.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="64.0" y="175.0" text-anchor="middle">60</text><rect class="box-1" x="82.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="98.0" y="175.0" text-anchor="middle">64</text><rect class="box-1" x="116.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="132.0" y="175.0" text-anchor="middle">68</text><rect class="box-1" x="150.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="166.0" y="175.0" text-anchor="middle">72</text><text class="t-tick" x="24.0" y="215.0" text-anchor="start">r3</text><rect class="box-1" x="48.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="64.0" y="215.0" text-anchor="middle">60</text><rect class="box-1" x="82.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="98.0" y="215.0" text-anchor="middle">64</text><rect class="box-1" x="116.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="132.0" y="215.0" text-anchor="middle">68</text><rect class="box-1" x="150.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="166.0" y="215.0" text-anchor="middle">72</text><text class="t-tick" x="99.0" y="260.0" text-anchor="middle">tensor parallel (Megatron)</text><rect class="plane" x="198.0" y="14.0" width="178.0" height="260.0" rx="10"/><text class="t-title" x="287.0" y="38.0" text-anchor="middle">all-gather</text><text class="t-tick" x="287.0" y="58.0" text-anchor="middle">all get every piece</text><text class="t-tick" x="212.0" y="95.0" text-anchor="start">r0</text><rect class="box-1" x="236.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="252.0" y="95.0" text-anchor="middle">0</text><rect class="box-1" x="270.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="286.0" y="95.0" text-anchor="middle">11</text><rect class="box-1" x="304.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="320.0" y="95.0" text-anchor="middle">22</text><rect class="box-1" x="338.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="354.0" y="95.0" text-anchor="middle">33</text><text class="t-tick" x="212.0" y="135.0" text-anchor="start">r1</text><rect class="box-1" x="236.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="252.0" y="135.0" text-anchor="middle">0</text><rect class="box-1" x="270.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="286.0" y="135.0" text-anchor="middle">11</text><rect class="box-1" x="304.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="320.0" y="135.0" text-anchor="middle">22</text><rect class="box-1" x="338.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="354.0" y="135.0" text-anchor="middle">33</text><text class="t-tick" x="212.0" y="175.0" text-anchor="start">r2</text><rect class="box-1" x="236.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="252.0" y="175.0" text-anchor="middle">0</text><rect class="box-1" x="270.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="286.0" y="175.0" text-anchor="middle">11</text><rect class="box-1" x="304.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="320.0" y="175.0" text-anchor="middle">22</text><rect class="box-1" x="338.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="354.0" y="175.0" text-anchor="middle">33</text><text class="t-tick" x="212.0" y="215.0" text-anchor="start">r3</text><rect class="box-1" x="236.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="252.0" y="215.0" text-anchor="middle">0</text><rect class="box-1" x="270.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="286.0" y="215.0" text-anchor="middle">11</text><rect class="box-1" x="304.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="320.0" y="215.0" text-anchor="middle">22</text><rect class="box-1" x="338.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="354.0" y="215.0" text-anchor="middle">33</text><text class="t-tick" x="287.0" y="260.0" text-anchor="middle">data-parallel attention</text><rect class="plane" x="386.0" y="14.0" width="178.0" height="260.0" rx="10"/><text class="t-title" x="475.0" y="38.0" text-anchor="middle">reduce-scatter</text><text class="t-tick" x="475.0" y="58.0" text-anchor="middle">rank r: sum of piece r</text><text class="t-tick" x="400.0" y="95.0" text-anchor="start">r0</text><rect class="box-1" x="424.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="440.0" y="95.0" text-anchor="middle">60</text><text class="t-tick" x="400.0" y="135.0" text-anchor="start">r1</text><rect class="box-1" x="424.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="440.0" y="135.0" text-anchor="middle">64</text><text class="t-tick" x="400.0" y="175.0" text-anchor="start">r2</text><rect class="box-1" x="424.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="440.0" y="175.0" text-anchor="middle">68</text><text class="t-tick" x="400.0" y="215.0" text-anchor="start">r3</text><rect class="box-1" x="424.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="440.0" y="215.0" text-anchor="middle">72</text><text class="t-tick" x="475.0" y="260.0" text-anchor="middle">half of a ring all-reduce</text><rect class="plane" x="574.0" y="14.0" width="178.0" height="260.0" rx="10"/><text class="t-title" x="663.0" y="38.0" text-anchor="middle">all-to-all</text><text class="t-tick" x="663.0" y="58.0" text-anchor="middle">piece r goes to rank r</text><text class="t-tick" x="588.0" y="95.0" text-anchor="start">r0</text><rect class="box-2" x="612.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="628.0" y="95.0" text-anchor="middle">0</text><rect class="box-1" x="646.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="662.0" y="95.0" text-anchor="middle">10</text><rect class="box-1" x="680.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="696.0" y="95.0" text-anchor="middle">20</text><rect class="box-1" x="714.0" y="76.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="730.0" y="95.0" text-anchor="middle">30</text><text class="t-tick" x="588.0" y="135.0" text-anchor="start">r1</text><rect class="box-1" x="612.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="628.0" y="135.0" text-anchor="middle">1</text><rect class="box-2" x="646.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="662.0" y="135.0" text-anchor="middle">11</text><rect class="box-1" x="680.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="696.0" y="135.0" text-anchor="middle">21</text><rect class="box-1" x="714.0" y="116.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="730.0" y="135.0" text-anchor="middle">31</text><text class="t-tick" x="588.0" y="175.0" text-anchor="start">r2</text><rect class="box-1" x="612.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="628.0" y="175.0" text-anchor="middle">2</text><rect class="box-1" x="646.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="662.0" y="175.0" text-anchor="middle">12</text><rect class="box-2" x="680.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="696.0" y="175.0" text-anchor="middle">22</text><rect class="box-1" x="714.0" y="156.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="730.0" y="175.0" text-anchor="middle">32</text><text class="t-tick" x="588.0" y="215.0" text-anchor="start">r3</text><rect class="box-1" x="612.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="628.0" y="215.0" text-anchor="middle">3</text><rect class="box-1" x="646.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="662.0" y="215.0" text-anchor="middle">13</text><rect class="box-1" x="680.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="696.0" y="215.0" text-anchor="middle">23</text><rect class="box-2" x="714.0" y="196.0" width="32.0" height="28.0" rx="3"/><text class="t-cell" x="730.0" y="215.0" text-anchor="middle">33</text><text class="t-tick" x="663.0" y="260.0" text-anchor="middle">expert parallel (MoE)</text><text class="t-tick" x="380.0" y="298.0" text-anchor="middle">Start: rank r holds [10r, 10r+1, 10r+2, 10r+3]. All-gather shares each rank&#x27;s own piece (piece r).</text></svg><figcaption>The four collectives on four GPUs, with the numbers from collectives.py. GPU r starts with 10r, 10r+1, 10r+2 and 10r+3. All-to-all keeps piece r on GPU r (highlighted) and swaps the rest.</figcaption></figure>

### Ring all-reduce, step by step

How can GPUs add their vectors without sending everything to one of them? The classic answer is a **ring**. Put the $$p$$ GPUs in a circle, and cut each vector into $$p$$ pieces.

1. **Add on the way, $$p-1$$ steps.** At each step, every GPU sends one piece to its right-hand neighbour, which adds it to its own copy. GPU $$r$$ starts with piece $$r$$. After that, it always passes on the piece that it has just added to. After $$p-1$$ steps, each GPU holds one finished piece. In this order, GPU $$r$$ holds piece $$r+1$$, and the last GPU holds piece 0.
2. **Share the results, $$p-1$$ more steps.** The finished pieces travel round the ring until everyone has all of them.

<figure class="scene3d"><div class="scene3d-box" data-scene="ring"></div><figcaption>Four GPUs hold 1, 2, 3 and 4 times the vector [1, 2, 3, 4]. Follow one number round the ring: 1 + 2 = 3, 3 + 3 = 6, 6 + 4 = 10. After 6 steps every GPU has the sum [10, 20, 30, 40]. When every GPU can reach every other directly, 2 steps are enough.</figcaption></figure>

<details>
<summary>Every step of the ring in numbers</summary>

[![Terminal output of collectives.py. It traces the ring all-reduce, with each rank's four numbers after every reduce-scatter and all-gather step. Every rank ends with the plain sum. The bytes each rank sends for p = 2, 4 and 8 match the formula. The other three collectives follow.](/img/multigpu/collectives-run.png)](/img/multigpu/collectives-run.png)

</details>

### What the ring costs

Each step of the ring moves one piece, $$n/p$$ bytes, from every GPU at the same time. There are $$2(p-1)$$ steps, and each one is a message with its own fixed cost:

$$
\begin{aligned} T_{\text{ring}} & = 2(p-1)\left(\alpha + \frac{n}{p\,\beta}\right) \\ & = \underbrace{2(p-1)\,\alpha}_{\text{grows with } p} + \underbrace{\frac{2(p-1)}{p}\cdot\frac{n}{\beta}}_{\text{almost constant}} \end{aligned}
$$

$$p$$ is the number of GPUs, and $$n$$ is the size of the vector in bytes. $$\alpha$$ is the fixed cost of one step, and $$\beta$$ is the bandwidth at which a GPU sends.

**Try it by hand.** With 4 GPUs and a vector of 4 MB, each piece is 1 MB. Every GPU sends 6 pieces, so 6 MB, or 1.5 times the vector. That is the fraction $$2(p-1)/p$$. It is 1 for 2 GPUs and 1.75 for 8, and it never reaches 2.

The number of steps keeps growing. On 8 GPUs a ring takes 14 steps, and at every step each GPU waits for its neighbour. Take Llama 3.1 70B with one conversation (batch 1), cut over the GPUs of a server. Tensor parallelism (TP) cuts each of its 80 layers, and each layer needs two sums. That makes 160 all-reduces for each token. Each one adds up one vector of 8,192 numbers at 2 bytes, so 16 KiB. On NVLink:

- the bytes take $$\frac{14}{8}\times\frac{16{,}384}{450\times10^9}$$ s = 64 ns;
- the steps take $$14\alpha$$, which is 28 to 140 µs for $$\alpha$$ between 2 and 10 µs.

Times 160 all-reduces, that is **4.5 to 22.4 ms per token**, where the bytes alone need 0.01 ms. A ring is the wrong shape for tiny messages.

### Fewer steps for small messages

Inside a server, a switch chip called NVSwitch joins the fast NVLink wires of all GPUs. So every GPU can reach every other directly. Each GPU can send each peer its piece in one step, and gather the finished pieces in one more. That is **two steps, whatever $$p$$ is**.

In each step a GPU sends to all its peers at the same time, and I charge the fixed cost once for the whole step. That is an ideal. It needs a switch that lets all the transfers run together.

NVIDIA's version in TensorRT-LLM is called MultiShot:

> "This process is repeated 2N-2 times where N is the number of GPUs working together ... This increases latency, as all GPUs need to stay synchronized at every step of the ring." ([NVIDIA technical blog, *3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot*, November 2024](https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/))

$$
T_{\text{two-step}} \approx 2\alpha + \frac{2(p-1)}{p}\cdot\frac{n}{\beta}
$$

This formula is for plain messages, where a GPU sends its finished piece to each peer separately. So the bytes are the same as in the ring, but only two delays are left. MultiShot sends less: in its second step each GPU sends its piece once, and the switch copies it to all the others. At this size, that changes almost nothing.

Engines choose the method by size and hardware. For small vectors, vLLM also has a version with **one** data step: every GPU reads all the vectors and adds them itself. The GPUs still wait for each other before and after that step, so only a measurement can show what it saves.

For the 70B example that is 160 × 2 × $$\alpha$$, or **0.65 to 3.2 ms per token** with the bytes. The ring waits 7 times longer. NVIDIA reports all-reduces up to about 3 times faster in practice. The [estimate for 70B](#what-tp-buys-on-70b) uses this two-step formula.

With a batch of $$b$$ conversations, each all-reduce adds up $$n = 2bd$$ bytes, for a width $$d$$ = 8,192 and 2 bytes for each number. That is 16 KiB at batch 1 and 1 MiB at batch 64:

| Llama 3.1 70B | Ring | Two steps | Bytes only |
|---|---|---|---|
| TP=2, batch 1, NVLink | 0.65 to 3.21 ms | 0.65 to 3.21 ms | 0.006 ms |
| TP=8, batch 1, NVLink | 4.49 to 22.41 ms | 0.65 to 3.21 ms | 0.010 ms |
| TP=8, batch 64, NVLink | 5.13 to 23.05 ms | 1.29 to 3.85 ms | 0.65 ms |
| TP=8, batch 64, PCIe Gen5 | 9.07 to 26.99 ms | 5.23 to 7.79 ms | 4.59 ms |
| TP=8, batch 64, one 400 Gb/s card for each GPU | 10.35 to 28.27 ms | 6.51 to 9.07 ms | 5.87 ms |

Each row is the time for all 160 all-reduces of one decode step. The PCIe and network rows assume that every GPU can send to all others at once, which is optimistic. The ranges are for a fixed cost of 2 to 10 µs, and the bandwidths are peaks in one direction. At batch 1 **only the number of steps matters**. At batch 64 the bytes start to count. On PCIe or a network they take 4.6 to 5.9 ms in every step, about as long as reading the weights once (5.2 ms).

<details>
<summary>The script's output for this table</summary>

[![Terminal output of collectives.py section 3, the cost of the all-reduces in one decode step of Llama 3.1 70B. For each layout it gives the ring and the two-step method with a fixed cost of 2 to 10 microseconds, and the time for the bytes alone.](/img/multigpu/collectives_sums-run.png)](/img/multigpu/collectives_sums-run.png)

</details>

## What TP buys on 70B

Tensor parallelism (TP) cuts every layer over $$p$$ GPUs, and each layer then needs two all-reduces. Now estimate one token of Llama 3.1 70B for one conversation that already has 4,096 tokens, on eight H100s:

- **Reading.** The 141 GB of weights and 1.3 GB of cache (4,096 tokens × [320 KiB](llm-inference-7-beyond-one-gpu.md#memory-weights-plus-the-kv-cache)) come out of eight memories together, at 26.8 TB/s. That takes **5.3 ms**. (The input table is counted here for simplicity, which makes it 1.5% too long.)
- **Calculating.** At peak speed the arithmetic takes only 0.02 ms. It overlaps with the reading, so only the longer of the two counts.
- **Talking.** There are 160 all-reduces of two steps each, at 5 µs for a step. That takes **1.6 ms**. The bytes add 0.01 ms.

The total is **6.9 ms**, and 23% of it is talking.

Now the same sum for any batch, and for TP=2, 4 and 8, which share the work evenly. (With one GPU there is no talking. Past 8 GPUs, ordinary TP [stores each KV head of 70B more than once](inference-tensor-parallelism.md#splitting-attention-whole-heads-per-gpu), twice at TP=16, and the formula no longer holds.) First, the work on the GPUs themselves:

$$
t_{\text{local}} = \max\!\left(\frac{W + V}{p\,B_{\text{HBM}}},\ \frac{2Nb}{p\,F}\right)
$$

$$W$$ is the bytes of the weights and $$V$$ the bytes of cache read in the step. All $$p$$ GPUs share them. $$2Nb$$ is the arithmetic for $$b$$ tokens, one multiplication and one addition for each of $$N$$ weights. $$F$$ is the peak of one GPU, 989 TFLOP/s in BF16, and $$B_{\text{HBM}}$$ is 3.35 TB/s. For 70B, $$N$$ is 70.55 billion, and $$b$$ conversations of $$C$$ tokens have a cache of $$V = 327{,}680\,bC$$ bytes.

Attention over the cache is left out. It adds $$4LbCd$$ operations, with $$L$$ = 80 layers of width $$d$$, which is 8% more here. With chats this long, reading wins [at any batch size](inference-roofline.md#up-the-slope-of-the-roofline).

Next, one all-reduce of $$n$$ bytes. I assume the [two-step version](#fewer-steps-for-small-messages), with $$\beta$$ = 450 GB/s. In each step, a GPU sends $$p-1$$ pieces of $$n/p$$ bytes. For 8 GPUs and 16 KiB, each GPU sends 2 × 7 × 2 KiB = 28 KiB. The whole step has two such exchanges in each of $$L$$ layers:

$$
t_{\text{step}} = t_{\text{local}} + 2L\,T_{\text{two-step}}
$$

<figure class="fig sketch"><svg viewBox="0 0 600 390" role="img" aria-label="One step of Llama 3.1 70B. On 2 GPUs: 21.3 ms of reading weights and KV cache and 1.6 ms of talking, 22.9 ms. On 8 GPUs: 5.3 ms of reading and still 1.6 ms of talking, 6.9 ms."><text class="sk-t sk-b" x="14" y="34" font-size="22" text-anchor="start">2 GPUs</text><text class="sk-t sk-b" x="586" y="34" font-size="23" text-anchor="end">22.9 ms</text><path class="sk-f2" d="M21 50L535 50Q542 50 542 57L542 105Q542 112 535 112L21 112Q14 112 14 105L14 57Q14 50 21 50Z"/><path class="sk-l2" d="M20.1 49.4 C124.6 51.6, 226.7 51.5, 534.3 49.4 M20.8 49.9 C200.2 52.5, 380.5 52.5, 535 49.7 M535 50 C538.8 48.6, 541.7 52, 542.5 58.7 M535.7 50.6 C542.1 49.5, 542.5 52, 542.7 59.2 M542 58.9 C542.7 73.7, 543.3 86.8, 541.6 107 M541.3 57.1 C540.9 70.4, 542.2 82, 542.4 105.9 M542 105 C540.6 109.3, 538.7 111.9, 533.7 114.2 M543.3 105.6 C540.9 108.3, 537.2 113, 532.7 109.7 M535.1 111.8 C347.8 114, 159.1 113.3, 21.9 112.5 M534.6 112.4 C410.7 111.2, 285.8 111.3, 21.4 111.9 M21 112 C17.9 113.8, 16 109.2, 12.3 103.6 M22.5 110.3 C16.8 114.1, 13 110.8, 16.3 106.2 M13.6 106.7 C16.1 87.3, 15.7 75.1, 14.4 58.3 M13.5 103.9 C13.2 86.5, 13.7 69.7, 14.3 57.6 M14 57 C14.7 54, 16.9 48.4, 22.3 48 M14.8 58.6 C15.5 51.6, 17.1 50.8, 22.6 51.7 M21 50 C21 50, 21 50, 21 50 M21 50 C21 50, 21 50, 21 50"/><text class="sk-t sk-b" x="278" y="87.8" font-size="20" text-anchor="middle">reading weights and KV cache: 21.3 ms</text><path class="sk-fbad" d="M551 50L577 50Q584 50 584 57L584 105Q584 112 577 112L551 112Q544 112 544 105L544 57Q544 50 551 50Z"/><path class="sk-lbad" d="M551.9 51.9 C555.6 49, 563.1 50, 576.6 51.3 M550.8 49 C561.2 49.3, 569.9 50.9, 577.4 48.9 M577 50 C583.5 48.1, 584 51, 584.9 55.5 M576.8 50.4 C580.5 51.2, 582.8 53, 585.1 58.4 M584.3 55.1 C582.7 69, 584 80.4, 582 107 M584.3 57.3 C584.2 68, 583.4 77.2, 583 104.9 M584 105 C584.7 107.7, 580.3 114.1, 575.8 111.7 M585.1 103.5 C585.3 110, 581.3 112.1, 576.9 114 M575.6 112.4 C567.1 111.7, 556 113.5, 553.2 113.7 M577.6 113 C570.5 112.7, 561.7 112.2, 551 111.9 M551 112 C548.5 111.9, 546 107.5, 545.5 103.1 M549.3 110.4 C547.3 113.3, 543.9 110.6, 542.6 103.8 M542.6 103.5 C543.9 91.7, 544.7 76.2, 544.8 58.8 M544.2 104.5 C543.9 91.2, 543.2 78.3, 543.9 56.2 M544 57 C545.1 50.2, 547.9 49.1, 549.6 49.9 M545.2 57.9 C545.4 50.5, 545.4 48.4, 551 49.5 M551 50 C551 50, 551 50, 551 50 M551 50 C551 50, 551 50, 551 50"/><text class="sk-t sk-b" x="564" y="87.6" font-size="19.5" text-anchor="middle">1.6</text><text class="sk-t sk-b" x="14" y="170" font-size="22" text-anchor="start">8 GPUs</text><text class="sk-t sk-c3 sk-b" x="586" y="170" font-size="23" text-anchor="end">6.9 ms</text><path class="sk-f2" d="M21 186L139 186Q146 186 146 193L146 241Q146 248 139 248L21 248Q14 248 14 241L14 193Q14 186 21 186Z"/><path class="sk-l2" d="M20.7 186.7 C45.8 184.6, 67.1 186.7, 139.9 185.5 M21.2 186.4 C67.2 185.4, 114.4 186.4, 139.9 186.9 M139 186 C143.8 188, 146.3 190.4, 147.3 192.7 M138 186.1 C143.9 183.9, 148.1 190.1, 147.6 193.7 M146.6 191.7 C147.1 209.9, 144.7 229.2, 146.8 243 M145 193.5 C146.1 211.2, 145.6 229.8, 145.9 239.9 M146 241 C144.3 246.5, 141.8 247.8, 137.9 249.6 M147 241.8 C144.6 247.6, 145.5 247.2, 141.1 249.3 M140.5 249.3 C113.4 248.2, 88.8 249.2, 23.2 245.8 M139 249 C103.1 247.2, 66.3 248, 20.1 248.1 M21 248 C14.6 246, 16 246.3, 14.4 243 M20.4 246.4 C17.7 248.5, 14.8 246.4, 14.1 242.5 M15.9 240.7 C11.7 227.8, 13.7 217.7, 15.2 190.9 M14.9 241.2 C14.5 222.2, 14.8 203.6, 13.5 193.1 M14 193 C15.5 186.7, 14.5 185.8, 21.4 187.8 M15.7 193.2 C15.2 190.3, 18.8 187.1, 19.4 188.2 M21 186 C21 186, 21 186, 21 186 M21 186 C21 186, 21 186, 21 186"/><text class="sk-t sk-b" x="80" y="223.8" font-size="20" text-anchor="middle">5.3 ms</text><path class="sk-fbad" d="M155 186L181 186Q188 186 188 193L188 241Q188 248 181 248L155 248Q148 248 148 241L148 193Q148 186 155 186Z"/><path class="sk-lbad" d="M153.4 185.6 C158.9 188.1, 165.8 187.1, 178.9 188.1 M155.6 185.6 C159.9 185.3, 166 185.6, 180.1 186.6 M181 186 C184.1 187.5, 188.6 189.4, 189.7 193.8 M179.1 185.9 C187.3 185.6, 188.4 186, 190 192.9 M188.9 192.2 C185.8 205.2, 188.5 222.8, 187.1 243 M188 193.6 C187.2 208.9, 189 225, 188.7 241.2 M188 241 C188.3 244.9, 187.8 250, 180 247 M188.9 239.7 C188.9 244.1, 184.6 246.2, 180.2 248.7 M180.9 250.1 C173.5 246.1, 169.3 246.2, 157.2 246.3 M180.3 249 C173.1 248.1, 163.3 248.1, 155.3 248.2 M155 248 C149.1 248.4, 149.9 244.6, 147.2 242.5 M155.6 246.5 C152.1 247.7, 149.8 246.2, 149.5 240.2 M148.9 241.8 C149.2 232.2, 148 218.8, 149.6 191.4 M147.4 241.8 C149.2 226.9, 148.3 212.1, 147 194 M148 193 C150 187.3, 149.5 186.5, 157.2 185.3 M150.1 192.5 C149.1 189.1, 151.1 184.7, 156.9 185.9 M155 186 C155 186, 155 186, 155 186 M155 186 C155 186, 155 186, 155 186"/><text class="sk-t sk-b" x="168" y="223.6" font-size="19.5" text-anchor="middle">1.6</text><path class="sk-lbad sk-dash" d="M561 117.1 C488.9 136.8, 417.8 154.5, 199.5 206.2 M560.6 118.6 C475.6 141.5, 391.2 162, 199.7 206.2"/><path class="sk-lbad" d="M200.1 206.6 C201.2 204.2, 203.5 202.9, 209.4 196.3 M199.7 206.1 C202.5 203.9, 204.7 201.3, 209.2 196.9"/><path class="sk-lbad" d="M199.7 206.2 C202.4 206.4, 205.2 208.1, 213.1 210.3 M199.8 205.8 C203.3 207.3, 206.5 207.9, 212.6 209.8"/><text class="sk-t sk-cbad sk-b" x="446" y="192" font-size="20" text-anchor="middle">the same</text><path class="sk-l0 sk-dash" d="M13.1 279.8 C129.1 279.7, 242.1 281.3, 585.5 279.8 M14 280.3 C184.6 283.1, 356.1 283.1, 586.4 279.8"/><path class="sk-f2" d="M26 298L280 298Q292 298 292 310L292 364Q292 376 280 376L26 376Q14 376 14 364L14 310Q14 298 26 298Z"/><path class="sk-l2" d="M26.8 296.6 C76.1 301.9, 127.3 298.9, 280.1 299.7 M26.2 298 C107.9 296.9, 188.1 296.4, 279.4 297.4 M280 298 C286.7 297, 293.9 302.5, 291.2 308 M278.3 296.7 C286.7 296.1, 293.8 299.8, 291.2 311.1 M290 312.2 C292.9 328.9, 290.4 346, 291.8 365.8 M292.6 309.3 C292.8 325.4, 293.4 340.6, 292.5 363.7 M292 364 C293.5 371.9, 287.9 375.7, 279.7 375.7 M292.2 365.4 C289.6 373.5, 287.7 374.6, 280.1 378.2 M280.8 377.7 C189.4 372.9, 100.2 372.9, 27.7 376.6 M280.5 376.7 C198.9 377, 117.8 377, 25.9 376.7 M26 376 C19.5 375.5, 15.8 371.6, 16.1 362.9 M28 374.9 C16.9 376.8, 15.4 371.5, 12.4 366.5 M14.3 362 C14.5 353.1, 14.9 338.7, 13.1 310.9 M14.8 363.5 C14.9 350.4, 14.7 336.3, 13.1 310.9 M14 310 C13.6 303.7, 17.9 297.7, 28.1 298 M13.8 310.3 C14.4 302, 20.5 299.8, 25 296.7 M26 298 C26 298, 26 298, 26 298 M26 298 C26 298, 26 298, 26 298"/><text class="sk-t sk-b" x="153" y="330.7" font-size="21" text-anchor="middle">reading</text><text class="sk-t" x="153" y="357.6" font-size="21" text-anchor="middle">4 times shorter</text><path class="sk-fbad" d="M320 298L574 298Q586 298 586 310L586 364Q586 376 574 376L320 376Q308 376 308 364L308 310Q308 298 320 298Z"/><path class="sk-lbad" d="M319.7 299.3 C371.6 297.9, 422.6 295.8, 575.2 298.2 M320.6 297.3 C406.8 298.3, 493.9 299.1, 573.7 297.1 M574 298 C583.4 296.4, 583.8 301.5, 585.6 309.1 M575.9 296.5 C582.1 297.9, 586.1 300.9, 585.7 310.3 M584.3 308.3 C584.9 323.8, 587.5 338.8, 584.2 365.8 M585.4 309.5 C584.5 322.7, 585.2 335.2, 585.1 364.9 M586 364 C585.1 370.3, 581.4 377.9, 573.8 377.5 M586.1 363.3 C586 370.1, 583.9 373.7, 576.3 377.5 M573.5 374.8 C476.7 378.7, 382.8 378.1, 321.7 377 M574 376.7 C484.3 377.9, 393.8 377.2, 319.1 376.8 M320 376 C314.1 378, 309.8 369.9, 308.9 362.4 M318.7 374.9 C311.3 376.1, 310.3 371.3, 307.8 364.2 M307.3 363.2 C306.3 342.6, 307.8 323.1, 307.4 311.4 M307.3 364.2 C307.3 344.9, 308.1 324.3, 308.9 309.6 M308 310 C308 299.9, 312.9 298.4, 319.5 299.9 M308.3 309.6 C308.2 300.8, 312.8 297.4, 322.5 299.4 M320 298 C320 298, 320 298, 320 298 M320 298 C320 298, 320 298, 320 298"/><text class="sk-t sk-b" x="447" y="330.7" font-size="21" text-anchor="middle">talking: 160 stops</text><text class="sk-t" x="447" y="357.6" font-size="21" text-anchor="middle">not shorter at all</text></svg><figcaption>In short: going from 2 to 8 GPUs cuts the reading by four, but the talking stays the same. So the step gets 3.3 times faster, not 4. One Llama 3.1 70B decode step for one user on H100s, calculated with 5 µs for each step of a sum. The reading counts the weights, the input table and the KV cache.</figcaption></figure>

On 2 GPUs the same formula gives 21.3 + 1.6 = **22.9 ms**. From 2 to 8 GPUs, talking grew from 7% to 23% of the step. The result depends on the assumed fixed cost. With 2 µs the TP=8 step takes 6.0 ms, and with 10 µs it takes 8.5 ms.

A Google team saw the same on its own chips, for a layout like this one. With more chips, the time to read and to calculate falls, but the time to talk stays about the same. Past a point, more GPUs for each copy buy almost nothing. Another layout in that paper cuts each matrix in two directions. Its talking time falls with $$1/\sqrt{p}$$.

So **tensor parallelism belongs where messages are cheap**: inside one group of GPUs with NVLink. In the servers with eight H100s that I assume here, that group is one server. Some systems join several servers with NVLink, so check how yours are connected.

<details>
<summary>The paper on this limit</summary>

> [!PAPER] Pope et al., Efficiently Scaling Transformer Inference · Section 3.2.1 · page 4
> [![Pope et al.: As we parallelize the computation across more chips, the memory latency and compute latency does decrease, often near-linearly. However, the communication latency remains roughly constant independent of the number of chips used, since the entire activation matrix is aggregated across chips for every pair of matrix multiplications. As the number of chips grows larger, communication becomes a bottleneck.](/img/multigpu/paper-pope-constant.png)](/img/multigpu/paper-pope-constant.png)
>
> **What it says:** with more chips, memory time and compute time fall, "often near-linearly". But "the communication latency remains roughly constant independent of the number of chips used". In the end "communication becomes a bottleneck".
>
> **What it means:** in this layout, each chip gathers the whole input before a pair of multiplications. Afterwards the partial outputs are added, and each chip keeps its own piece of the sum. So there is always about the same amount to exchange. The paper analyses it on TPU v4 chips.
>
> [Read Section 3.2.1](https://arxiv.org/pdf/2211.05102#page=4)

</details>

<details>
<summary>Measured: small slices stop getting faster, even with no communication</summary>

`measure_mps.py` times one MLP matrix of Llama 3.1 8B on the M5 Pro's GPU. The matrix has 14,336 × 4,096 numbers in BF16, 117 MB. It runs the whole matrix, then the half and the quarter that TP=2 and TP=4 would give each GPU.

<figure class="fig"><svg viewBox="0 0 760 374" role="img" aria-label="Measured time to multiply one Llama 3.1 8B MLP matrix by 1 to 4,096 tokens, whole and as the half and quarter shards that TP=2 and TP=4 would give each GPU."><defs><marker id="ah7" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><rect class="s1" x="150.0" y="10.0" width="12.0" height="12.0" rx="3"/><text class="t-tick" x="168.0" y="20.0" text-anchor="start">whole matrix</text><rect class="s2" x="262.4" y="10.0" width="12.0" height="12.0" rx="3"/><text class="t-tick" x="280.4" y="20.0" text-anchor="start">TP=2 shard</text><rect class="s3" x="360.4" y="10.0" width="12.0" height="12.0" rx="3"/><text class="t-tick" x="378.4" y="20.0" text-anchor="start">TP=4 shard</text><text class="t-note" x="140.0" y="62.0" text-anchor="end">1 token</text><g class="mark"><title>1 tokens TP=1: 0.879 ms</title><rect class="s1" x="150.0" y="36.0" width="470.0" height="14.0" rx="3"/></g><text class="t-tick" x="626.0" y="48.0" text-anchor="start">0.879 ms</text><g class="mark"><title>1 tokens TP=2: 0.690 ms</title><rect class="s2" x="150.0" y="53.0" width="368.9" height="14.0" rx="3"/></g><text class="t-tick" x="524.9" y="65.0" text-anchor="start">0.690 ms  1.27x</text><g class="mark"><title>1 tokens TP=4: 0.728 ms</title><rect class="s3" x="150.0" y="70.0" width="389.4" height="14.0" rx="3"/></g><text class="t-tick" x="545.4" y="82.0" text-anchor="start">0.728 ms  1.21x</text><text class="t-note" x="140.0" y="126.0" text-anchor="end">16 tokens</text><g class="mark"><title>16 tokens TP=1: 1.388 ms</title><rect class="s1" x="150.0" y="100.0" width="470.0" height="14.0" rx="3"/></g><text class="t-tick" x="626.0" y="112.0" text-anchor="start">1.388 ms</text><g class="mark"><title>16 tokens TP=2: 0.930 ms</title><rect class="s2" x="150.0" y="117.0" width="315.1" height="14.0" rx="3"/></g><text class="t-tick" x="471.1" y="129.0" text-anchor="start">0.930 ms  1.49x</text><g class="mark"><title>16 tokens TP=4: 0.737 ms</title><rect class="s3" x="150.0" y="134.0" width="249.7" height="14.0" rx="3"/></g><text class="t-tick" x="405.7" y="146.0" text-anchor="start">0.737 ms  1.88x</text><text class="t-note" x="140.0" y="190.0" text-anchor="end">128 tokens</text><g class="mark"><title>128 tokens TP=1: 1.546 ms</title><rect class="s1" x="150.0" y="164.0" width="470.0" height="14.0" rx="3"/></g><text class="t-tick" x="626.0" y="176.0" text-anchor="start">1.546 ms</text><g class="mark"><title>128 tokens TP=2: 1.022 ms</title><rect class="s2" x="150.0" y="181.0" width="310.7" height="14.0" rx="3"/></g><text class="t-tick" x="466.7" y="193.0" text-anchor="start">1.022 ms  1.51x</text><g class="mark"><title>128 tokens TP=4: 0.819 ms</title><rect class="s3" x="150.0" y="198.0" width="248.8" height="14.0" rx="3"/></g><text class="t-tick" x="404.8" y="210.0" text-anchor="start">0.819 ms  1.89x</text><text class="t-note" x="140.0" y="254.0" text-anchor="end">1,024 tokens</text><g class="mark"><title>1024 tokens TP=1: 6.441 ms</title><rect class="s1" x="150.0" y="228.0" width="470.0" height="14.0" rx="3"/></g><text class="t-tick" x="626.0" y="240.0" text-anchor="start">6.441 ms</text><g class="mark"><title>1024 tokens TP=2: 3.825 ms</title><rect class="s2" x="150.0" y="245.0" width="279.1" height="14.0" rx="3"/></g><text class="t-tick" x="435.1" y="257.0" text-anchor="start">3.825 ms  1.68x</text><g class="mark"><title>1024 tokens TP=4: 2.023 ms</title><rect class="s3" x="150.0" y="262.0" width="147.6" height="14.0" rx="3"/></g><text class="t-tick" x="303.6" y="274.0" text-anchor="start">2.023 ms  3.18x</text><text class="t-note" x="140.0" y="318.0" text-anchor="end">4,096 tokens</text><g class="mark"><title>4096 tokens TP=1: 32.829 ms</title><rect class="s1" x="150.0" y="292.0" width="470.0" height="14.0" rx="3"/></g><text class="t-tick" x="626.0" y="304.0" text-anchor="start">32.829 ms</text><g class="mark"><title>4096 tokens TP=2: 16.181 ms</title><rect class="s2" x="150.0" y="309.0" width="231.7" height="14.0" rx="3"/></g><text class="t-tick" x="387.7" y="321.0" text-anchor="start">16.181 ms  2.03x</text><g class="mark"><title>4096 tokens TP=4: 9.032 ms</title><rect class="s3" x="150.0" y="326.0" width="129.3" height="14.0" rx="3"/></g><text class="t-tick" x="285.3" y="338.0" text-anchor="start">9.032 ms  3.63x</text><text class="t-tick" x="380.0" y="362.0" text-anchor="middle">Measured on the Apple GPU (mps), BF16, 14,336 x 4,096 matrix. Bars scaled per row.</text></svg><figcaption>Measured on the Apple GPU (mps): one 8B MLP matrix, whole and as TP=2 and TP=4 slices, for 1 to 4,096 tokens. Fastest of 40 runs.</figcaption></figure>

With 4,096 tokens the work is arithmetic, and slicing helps as hoped. The half is 2.03x faster and the quarter 3.63x. With one token, the whole matrix takes 0.88 ms. The half takes 0.69 ms and the quarter 0.73 ms, so the gain is only 1.27x and 1.21x.

Why so little? [Starting an operation and waiting for its end](inference-inside-one-step.md#inside-one-step-from-python-to-the-gpu) costs time that slicing does not reduce. Less efficient GPU code for small matrices, or other programs on the machine, could also play a part. This test does not separate them. The copy bandwidth in this run was 153 GB/s. An [earlier bandwidth test](llm-inference-1-prefill-and-decode.md#check-it-against-the-clock) gave 262 GB/s, but its output was not saved, so I cannot say why the two differ.

This matrix is a widening one, and its output stays on its GPU. The last block of the output is a separate sum for the narrowing matrix, whose output needs the all-reduce. Its times leave out the fixed cost.

[![Terminal output of measure_mps.py. GPU copy bandwidth comes first. Then come the time, TFLOP/s, GB/s and speedup for 1 to 4,096 tokens. The rows are the whole matrix and the TP=2 and TP=4 shards. The last block lists the bytes of the all-reduce after the narrowing matrix.](/img/multigpu/measure_mps-run.png)](/img/multigpu/measure_mps-run.png)

</details>

## Summary

> [!TAKEAWAYS]
> - A **collective** is a fixed pattern of exchange. An all-reduce gives every GPU the whole sum.
> - A ring needs $$2(p-1)$$ steps, 14 on 8 GPUs. A two-step version waits **7 times less**, and sends the same bytes or fewer.
> - For one user of 70B at TP=8, a step takes **6.9 ms**, and 23% of it is talking (calculated, with 5 µs for each step of a message).
> - In this layout, more GPUs shorten the reading but not the talking. So keep tensor parallelism **where the wires are fast**, which here is inside one server with eight H100s.

**Check yourself**

<details>
<summary>With 4 GPUs and a vector of 4 MB, how many bytes does each GPU send in a ring all-reduce, and in how many steps?</summary>

6 steps of 1 MB each, so 6 MB. That is 2 × 3/4 = 1.5 times the vector.

</details>

<details>
<summary>At batch 1, would a link with twice the bandwidth help the 160 all-reduces of 70B?</summary>

Hardly. The bytes take only 0.01 ms of the 1.6 ms. Fewer steps or a smaller fixed cost would help.

</details>

<details>
<summary>Why does the talking not get shorter with more GPUs?</summary>

The number of sums is set by the layers, not by the GPUs. And in the two-step method assumed here, each sum waits twice, however many GPUs there are. With a ring, more GPUs even mean more waiting.

</details>

**Next:** [Pipeline parallelism, and how to choose a layout](inference-pipeline-parallelism-and-layouts.md). It cuts between the layers, so the GPUs hardly talk at all.

<details>
<summary>Run the code of this page</summary>

The scripts are in [`code/multigpu`](https://github.com/ishwar6/ishwar-books/tree/main/code/multigpu). None of them needs an NVIDIA GPU.

```bash
python code/multigpu/collectives.py     # the ring step by step, the four collectives, the cost tables
python code/multigpu/layout_model.py    # the estimate for 70B
python code/multigpu/measure_mps.py     # slice timings (needs an Apple GPU)
```

To run `measure_mps.py` on an NVIDIA GPU, set `dev = 'cuda'` and also `sync = torch.cuda.synchronize`.

Part C of `tp_demo.py` measures whole all-reduces between CPU processes. If you treat them as plain rings, divide the fixed part by $$2(p-1)$$ for the cost of one step. That gives about 125 µs with 2 processes and 213 µs with 4. The real method also cuts long messages into parts, so this is only a rough value. For GPUs, time the library and the links you will use.

</details>

## References

1. NVIDIA. [*3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot*](https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/). November 2024.
2. R. Pope et al. [*Efficiently Scaling Transformer Inference*](https://arxiv.org/abs/2211.05102). MLSys 2023.
3. NVIDIA. [H100](https://www.nvidia.com/en-us/data-center/h100/) and [ConnectX-7 adapters](https://www.nvidia.com/en-us/networking/infiniband-adapters/), for the peak numbers.
4. My results: [collectives](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/collectives.json), [70B estimate](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/layout_model.json), [slice timings](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/measure_mps.json).

