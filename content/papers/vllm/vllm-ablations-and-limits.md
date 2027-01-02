---
title: "The Ablations and the Limits"
description: "Looking up blocks makes attention 20% to 26% slower. Blocks can be too small and too large, and a stopped request can come back in two ways. We read the price of the design, and where the authors say not to use it."
part: 5.6
covers: "§7 to §10, Figures 18 and 19"
date: 2026-10-24
tags: [llm-serving, inference, benchmarks, throughput, kv-cache]
---
A library that puts books on any free shelf never runs out of gaps. But every reader must first look into the catalogue. Is the walk to the catalogue worth it?

vLLM stores the **KV cache**, the keys and values of each request, in small **blocks** wherever there is room. A table says where each block is. That fits many more requests into memory. 

This page reads the other side. What does the table cost? How large should a block be? How does a request come back that had to leave? And when is the whole idea the wrong tool?

## The cost of the indirection {§7.1}

An **ablation** test removes or changes one part of a system to see what that part contributes. In §7, the paper asks what vLLM's design costs and which settings are right.

> [!DEFINITION] Kernel
> One program that runs on the GPU, on thousands of threads at once. The attention of one layer is one kernel. The block table adds a step to that kernel: before it reads a block, it looks up where the block lives.

> [!PAPER] · §7.1 · page 12
> [![The kernel microbenchmark paragraph, with accessing the block table, handling variable sequence lengths, 20 to 26% higher attention kernel latency and only affects the attention operator highlighted](/img/papers/vllm/p5-kernel.png)](/img/papers/vllm/p5-kernel.png)
> [![Figure 18a of the paper: attention kernel latency in microseconds against context length for vLLM and FasterTransformer at batch sizes 8 and 32; vLLM's lines sit a little above](/img/papers/vllm/p5-figure18a.png)](/img/papers/vllm/p5-figure18a.png)
>
> **What it says:** PagedAttention's kernel has extra work: "accessing the block table", extra branches and "handling variable sequence lengths". This gives "20–26% higher attention kernel latency" than FasterTransformer's kernel. The authors call this small, because it "only affects the attention operator", not the other layers.
>
> **What it means:**
>
> Nothing is free. A contiguous kernel computes one address and reads straight through. The paged kernel must first look up each block in the block table. Figure 18a measures the cost: the vLLM lines sit above the FasterTransformer lines at every context length. Not every point fits the text. For a batch of 8 and 64 tokens, we read about 31 against 22 microseconds, which is about 40% more.
>
> The authors' argument is about proportion. The large matrix products of the other layers are not touched, so a slower attention costs only part of a step. In return, the batch is two or more times larger.

## Block size {§7.2}

> [!PAPER] · §7.2 · page 12
> [![The block size paragraph, with too small, fully utilize the GPU's parallelism, too large, internal fragmentation increases, block sizes from 16 to 128, sequences become shorter than the block sizes, block size 16 is large enough and default block size as 16 highlighted](/img/papers/vllm/p5-blocksize.png)](/img/papers/vllm/p5-blocksize.png)
> [![Figure 18b of the paper: normalized latency against block size from 1 to 256 for ShareGPT and Alpaca; both are high at sizes 1 to 4, low at 16 and 32, and Alpaca rises steeply above 64](/img/papers/vllm/p5-figure18b.png)](/img/papers/vllm/p5-figure18b.png)
>
> **What it says:** if the block size is "too small", vLLM may not "fully utilize the GPU's parallelism". If it is "too large", internal fragmentation increases and sharing becomes less likely. On ShareGPT, "block sizes from 16 to 128" work best. On Alpaca, larger blocks hurt because the "sequences become shorter than the block sizes". The authors find "block size 16 is large enough" and set the "default block size as 16".
>
> **What it means:**
>
> Block size is a tug of war between two costs. Small blocks waste little memory, but the GPU reads them in tiny pieces, and many tiny reads are slow. Large blocks are read efficiently, but the last block of each request is mostly empty. An Alpaca request of 80 tokens in a 256-token block wastes more than two thirds of it.
>
> Figure 18b shows both sides. At block sizes 1 to 4, latency is high on both datasets: that is the slow-read side. Above 64, Alpaca's latency climbs steeply: that is the fragmentation side. In between, at 16 and 32, both datasets do well. The paper picks 16.

Our simulator can show only one side of this tug of war. It counts memory exactly, but its step time does not depend on the block size, so tiny blocks cost nothing in it. We run vLLM with block sizes 1 to 256, at about the rate where 16-token blocks cross our 0.1 s/token line. (On ShareGPT we round this rate to 3.0, where the latency is still 0.076.)

The output:

```text
== 7. Figure 18b rebuilt: vLLM in the simulator with block sizes 1 to 256 (memory only, no kernel cost)
ShareGPT at 3.0 req/s: 1: 0.072, 2: 0.073, 4: 0.072, 8: 0.074, 16: 0.076, 32: 0.080, 64: 0.085, 128: 0.107, 256: 0.150
Alpaca at 102.3 req/s: 1: 0.084, 2: 0.085, 4: 0.086, 8: 0.092, 16: 0.100, 32: 0.114, 64: 0.148, 128: 0.221, 256: 0.392
```

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Two lines of normalized latency against block size. Both stay flat for small blocks and rise for large blocks; the Alpaca line rises earlier and higher."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">vLLM with different block sizes (our simulator, memory effects only)</text><line class="l1" x1="20" y1="46" x2="38" y2="46"/><rect class="s1" x="25.5" y="42.5" width="7" height="7" rx="1"/><text class="t-tick" x="44.0" y="50.0" text-anchor="start">ShareGPT</text><line class="l2" x1="131.6" y1="46" x2="149.6" y2="46"/><rect class="s2" x="137.1" y="42.5" width="7" height="7" rx="1"/><text class="t-tick" x="155.6" y="50.0" text-anchor="start">Alpaca</text><line class="grid" x1="80" y1="240.0" x2="640" y2="240.0"/><text class="t-tick" x="74.0" y="244.0" text-anchor="end">0.0</text><line class="grid" x1="80" y1="200.0" x2="640" y2="200.0"/><text class="t-tick" x="74.0" y="204.0" text-anchor="end">0.1</text><line class="grid" x1="80" y1="160.0" x2="640" y2="160.0"/><text class="t-tick" x="74.0" y="164.0" text-anchor="end">0.2</text><line class="grid" x1="80" y1="120.0" x2="640" y2="120.0"/><text class="t-tick" x="74.0" y="124.0" text-anchor="end">0.3</text><line class="grid" x1="80" y1="80.0" x2="640" y2="80.0"/><text class="t-tick" x="74.0" y="84.0" text-anchor="end">0.4</text><text class="t-tick" x="80.0" y="258.0" text-anchor="middle">1</text><text class="t-tick" x="150.0" y="258.0" text-anchor="middle">2</text><text class="t-tick" x="220.0" y="258.0" text-anchor="middle">4</text><text class="t-tick" x="290.0" y="258.0" text-anchor="middle">8</text><text class="t-tick" x="360.0" y="258.0" text-anchor="middle">16</text><text class="t-tick" x="430.0" y="258.0" text-anchor="middle">32</text><text class="t-tick" x="500.0" y="258.0" text-anchor="middle">64</text><text class="t-tick" x="570.0" y="258.0" text-anchor="middle">128</text><text class="t-tick" x="640.0" y="258.0" text-anchor="middle">256</text><line class="axis" x1="80" y1="240" x2="640" y2="240"/><text class="t-tick" x="360.0" y="278.0" text-anchor="middle">block size (tokens)</text><text class="t-tick" x="74.0" y="70.0" text-anchor="end">s/token</text><polyline class="l1" points="80.0,211.2 150.0,211.0 220.0,211.0 290.0,210.4 360.0,209.5 430.0,207.8 500.0,206.0 570.0,197.4 640.0,179.9"/><g class="mark"><title>ShareGPT, 1: 0.072</title><circle class="s1 ring" cx="80.0" cy="211.2" r="4"/></g><g class="mark"><title>ShareGPT, 2: 0.073</title><circle class="s1 ring" cx="150.0" cy="211.0" r="4"/></g><g class="mark"><title>ShareGPT, 4: 0.072</title><circle class="s1 ring" cx="220.0" cy="211.0" r="4"/></g><g class="mark"><title>ShareGPT, 8: 0.074</title><circle class="s1 ring" cx="290.0" cy="210.4" r="4"/></g><g class="mark"><title>ShareGPT, 16: 0.076</title><circle class="s1 ring" cx="360.0" cy="209.5" r="4"/></g><g class="mark"><title>ShareGPT, 32: 0.080</title><circle class="s1 ring" cx="430.0" cy="207.8" r="4"/></g><g class="mark"><title>ShareGPT, 64: 0.085</title><circle class="s1 ring" cx="500.0" cy="206.0" r="4"/></g><g class="mark"><title>ShareGPT, 128: 0.107</title><circle class="s1 ring" cx="570.0" cy="197.4" r="4"/></g><g class="mark"><title>ShareGPT, 256: 0.150</title><circle class="s1 ring" cx="640.0" cy="179.9" r="4"/></g><polyline class="l2" points="80.0,206.5 150.0,205.9 220.0,205.6 290.0,203.1 360.0,199.9 430.0,194.5 500.0,180.6 570.0,151.6 640.0,83.3"/><g class="mark"><title>Alpaca, 1: 0.084</title><circle class="s2 ring" cx="80.0" cy="206.5" r="4"/></g><g class="mark"><title>Alpaca, 2: 0.085</title><circle class="s2 ring" cx="150.0" cy="205.9" r="4"/></g><g class="mark"><title>Alpaca, 4: 0.086</title><circle class="s2 ring" cx="220.0" cy="205.6" r="4"/></g><g class="mark"><title>Alpaca, 8: 0.092</title><circle class="s2 ring" cx="290.0" cy="203.1" r="4"/></g><g class="mark"><title>Alpaca, 16: 0.100</title><circle class="s2 ring" cx="360.0" cy="199.9" r="4"/></g><g class="mark"><title>Alpaca, 32: 0.114</title><circle class="s2 ring" cx="430.0" cy="194.5" r="4"/></g><g class="mark"><title>Alpaca, 64: 0.148</title><circle class="s2 ring" cx="500.0" cy="180.6" r="4"/></g><g class="mark"><title>Alpaca, 128: 0.221</title><circle class="s2 ring" cx="570.0" cy="151.6" r="4"/></g><g class="mark"><title>Alpaca, 256: 0.392</title><circle class="s2 ring" cx="640.0" cy="83.3" r="4"/></g><text class="t-tick" x="20.0" y="294.0" text-anchor="start">fixed rates: ShareGPT 3.0 req/s, Alpaca 102.3 req/s</text></svg><figcaption>Our simulator with block sizes 1 to 256. Without a kernel cost, small blocks are free, so only the right side of the paper's Figure 18b appears: large blocks hurt, and they hurt short Alpaca requests far more.</figcaption></figure>

The right side of the paper's figure appears clearly. From 16 to 256, Alpaca's latency grows almost four times, from 0.100 to 0.392 s/token. ShareGPT's about doubles, from 0.076 to 0.150. Short requests suffer more from large blocks, as the paper says.

The left side does not appear, and that is the lesson. In our simulator, block size 1 is the best. The paper's high latency at block sizes 1 to 4 comes from the GPU kernel, which we did not model. So memory alone pushes toward small blocks, and the GPU kernel sets the lower limit.

## Recompute or swap {§7.3}

> [!PAPER] · Figure 19 · page 13
> [![Figure 19 of the paper: (a) time in milliseconds of recompute, swap in, swap out and swap in plus out against block size; (b) normalized latency of recompute and swap against block size for OPT-13B on ShareGPT](/img/papers/vllm/p5-figure19.png)](/img/papers/vllm/p5-figure19.png)
> [![The §7.3 paragraph, with excessive overhead with small block sizes, limits the effective PCIe bandwidth, remains constant across, never higher than 20% of swapping's latency and comparable end-to-end highlighted](/img/papers/vllm/p5-swap.png)](/img/papers/vllm/p5-swap.png)
>
> **What it says:** swapping has "excessive overhead with small block sizes", because many small copies between CPU and GPU limit "the effective PCIe bandwidth". The cost of recomputation "remains constant across" block sizes. Swapping wins at large block sizes, but recomputation's cost is "never higher than 20% of swapping's latency". From 16 to 64, the two give "comparable end-to-end" performance.
>
> **What it means:**
>
> When no block is free, vLLM stops a request and [brings it back later](vllm-when-memory-runs-out.md) in one of two ways. Swapping copies its blocks to CPU memory and back. Recomputing throws the blocks away and runs the prompt phase again over the prompt and the tokens written so far.
>
> Each copy between CPU and GPU has a fixed start-up cost, whatever its size. With 1-token blocks, a request's cache becomes thousands of tiny copies, and the start-up costs dominate. Recomputation does not care about blocks at all: it is one prompt pass, one big matrix product of the kind GPUs do well.
>
> The "20%" does not fit the paper's own chart. In panel (a), recomputation stays near 40 ms. Swapping both ways falls from about 137 ms to about 33 ms. So with large blocks, recomputation takes about 20% longer than swapping, and with small blocks it takes less. Read the sentence as "at most about 20% above swapping".

> [!DEFINITION] PCIe bandwidth
> PCIe is the link between the CPU's memory and the GPU. Its bandwidth is how many bytes per second it moves. A big copy reaches the full bandwidth; a tiny copy spends most of its time starting up, so its effective bandwidth is low.

We time both on the laptop. We take the real KV cache of OPT-125M after a 1,024-token prompt. We copy it to CPU memory and back, one block of each layer at a time, for block sizes 1 to 256. Then we time one prompt pass that rebuilds the same cache:

```python
for b in BS:
    def out():
        for g, c in zip(gpu, cpu):
            for j in range(0, CTX, b):
                c[:, :, j:j + b].copy_(g[:, :, j:j + b])

    def back():
        for g, c in zip(gpu, cpu):
            for j in range(0, CTX, b):
                g[:, :, j:j + b].copy_(c[:, :, j:j + b])
    t_out, t_in = fastest(out, 3), fastest(back, 3)
```

```text
== 8. Figure 19a rebuilt: move a 1,024-token KV cache (OPT-125M, FP16) GPU -> CPU -> GPU, block by block,
       against recomputing it with one prompt pass (laptop, fastest of 3 runs)
KV cache: 37.7 MB in 24 tensors; recompute (one prompt pass): 21.1 ms
block  copies swap out ms swap in ms
    1  24,576      7350.2     5298.7
    2  12,288      2826.4     2787.9
    4   6,144      1278.6     1217.5
    8   3,072       716.2      577.4
   16   1,536       351.9      325.7
   32     768       131.6      165.3
   64     384       126.7      151.3
  128     192        56.5       56.4
  256      96        29.2       29.4
swap in + out against recompute: 599x slower at block size 1, 2.8x at block size 256; never faster on this laptop
```

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Two lines on a log scale. Swapping falls from 12,649 ms at block size 1 to 59 ms at block size 256. Recompute is flat at 21.1 ms."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Bring back a 1,024-token KV cache on our laptop (37.7 MB, OPT-125M)</text><line class="l2" x1="20" y1="46" x2="38" y2="46"/><rect class="s2" x="25.5" y="42.5" width="7" height="7" rx="1"/><text class="t-tick" x="44.0" y="50.0" text-anchor="start">swap out + swap in</text><line class="l1" x1="203.6" y1="46" x2="221.6" y2="46"/><rect class="s1" x="209.1" y="42.5" width="7" height="7" rx="1"/><text class="t-tick" x="227.6" y="50.0" text-anchor="start">recompute (one prompt pass)</text><line class="grid" x1="80" y1="240.0" x2="640" y2="240.0"/><text class="t-tick" x="74.0" y="244.0" text-anchor="end">10</text><line class="grid" x1="80" y1="191.5" x2="640" y2="191.5"/><text class="t-tick" x="74.0" y="195.5" text-anchor="end">100</text><line class="grid" x1="80" y1="143.1" x2="640" y2="143.1"/><text class="t-tick" x="74.0" y="147.1" text-anchor="end">1,000</text><line class="grid" x1="80" y1="94.6" x2="640" y2="94.6"/><text class="t-tick" x="74.0" y="98.6" text-anchor="end">10,000</text><text class="t-tick" x="80.0" y="258.0" text-anchor="middle">1</text><text class="t-tick" x="150.0" y="258.0" text-anchor="middle">2</text><text class="t-tick" x="220.0" y="258.0" text-anchor="middle">4</text><text class="t-tick" x="290.0" y="258.0" text-anchor="middle">8</text><text class="t-tick" x="360.0" y="258.0" text-anchor="middle">16</text><text class="t-tick" x="430.0" y="258.0" text-anchor="middle">32</text><text class="t-tick" x="500.0" y="258.0" text-anchor="middle">64</text><text class="t-tick" x="570.0" y="258.0" text-anchor="middle">128</text><text class="t-tick" x="640.0" y="258.0" text-anchor="middle">256</text><line class="axis" x1="80" y1="240" x2="640" y2="240"/><text class="t-tick" x="360.0" y="278.0" text-anchor="middle">block size (tokens)</text><text class="t-tick" x="74.0" y="70.0" text-anchor="end">ms (log)</text><polyline class="l2" points="80.0,89.6 150.0,106.7 220.0,123.8 290.0,137.6 360.0,151.3 430.0,168.6 500.0,170.0 570.0,189.0 640.0,202.8"/><g class="mark"><title>swap, 1: 12648.956</title><circle class="s2 ring" cx="80.0" cy="89.6" r="4"/></g><g class="mark"><title>swap, 2: 5614.308</title><circle class="s2 ring" cx="150.0" cy="106.7" r="4"/></g><g class="mark"><title>swap, 4: 2496.038</title><circle class="s2 ring" cx="220.0" cy="123.8" r="4"/></g><g class="mark"><title>swap, 8: 1293.582</title><circle class="s2 ring" cx="290.0" cy="137.6" r="4"/></g><g class="mark"><title>swap, 16: 677.537</title><circle class="s2 ring" cx="360.0" cy="151.3" r="4"/></g><g class="mark"><title>swap, 32: 296.897</title><circle class="s2 ring" cx="430.0" cy="168.6" r="4"/></g><g class="mark"><title>swap, 64: 277.922</title><circle class="s2 ring" cx="500.0" cy="170.0" r="4"/></g><g class="mark"><title>swap, 128: 112.974</title><circle class="s2 ring" cx="570.0" cy="189.0" r="4"/></g><g class="mark"><title>swap, 256: 58.575</title><circle class="s2 ring" cx="640.0" cy="202.8" r="4"/></g><polyline class="l1" points="80.0,224.3 150.0,224.3 220.0,224.3 290.0,224.3 360.0,224.3 430.0,224.3 500.0,224.3 570.0,224.3 640.0,224.3"/><g class="mark"><title>recompute, 1: 21.130</title><circle class="s1 ring" cx="80.0" cy="224.3" r="4"/></g><g class="mark"><title>recompute, 2: 21.130</title><circle class="s1 ring" cx="150.0" cy="224.3" r="4"/></g><g class="mark"><title>recompute, 4: 21.130</title><circle class="s1 ring" cx="220.0" cy="224.3" r="4"/></g><g class="mark"><title>recompute, 8: 21.130</title><circle class="s1 ring" cx="290.0" cy="224.3" r="4"/></g><g class="mark"><title>recompute, 16: 21.130</title><circle class="s1 ring" cx="360.0" cy="224.3" r="4"/></g><g class="mark"><title>recompute, 32: 21.130</title><circle class="s1 ring" cx="430.0" cy="224.3" r="4"/></g><g class="mark"><title>recompute, 64: 21.130</title><circle class="s1 ring" cx="500.0" cy="224.3" r="4"/></g><g class="mark"><title>recompute, 128: 21.130</title><circle class="s1 ring" cx="570.0" cy="224.3" r="4"/></g><g class="mark"><title>recompute, 256: 21.130</title><circle class="s1 ring" cx="640.0" cy="224.3" r="4"/></g></svg><figcaption>Our laptop version of Figure 19a, on a log scale. Swapping gets cheaper as blocks grow, because there are fewer copies. Recomputing does not depend on the block size at all.</figcaption></figure>

The shape is the paper's. With 1-token blocks, the cache becomes 24,576 copies: 7,350 ms to move it out and 5,299 ms to move it back. With 256-token blocks it is 96 copies, 29.2 ms out and 29.4 ms back. The start-up cost of each copy dominates. Recomputation does not use blocks. We timed it once, at 21.1 ms.

The ending differs. On the A100, swapping wins at large blocks. On our laptop, recomputation wins at every size, by 2.8 times even at 256. An Apple laptop has one memory for CPU and GPU and no PCIe link. Each small copy has its own start-up cost, and a 125M model recomputes 1,024 tokens very quickly. So the winner depends on the hardware, and the vLLM of the paper supports both.

## What the idea is good for {§8}

> [!PAPER] · §8 · page 13
> [![The discussion paragraph on other GPU workloads, with dynamic memory allocation, bound by the GPU memory capacity, tensor shapes are typically static, primarily compute-bound and may rather degrade the performance highlighted](/img/papers/vllm/p5-disc-other.png)](/img/papers/vllm/p5-disc-other.png)
>
> **What it says:** paging works for LLM serving because the workload needs "dynamic memory allocation" and its performance is "bound by the GPU memory capacity". That is not true of every GPU workload. In training, "tensor shapes are typically static". Serving neural networks that are not LLMs is "primarily compute-bound". There, vLLM's techniques "may rather degrade the performance".
>
> **What it means:**
>
> This paragraph says when not to use the idea. Paging pays off only when two things are true at once. Memory needs must change at run time in ways nobody can predict, and memory, not arithmetic, must limit the speed. LLM serving has both.
>
> Training usually has neither: the batches have known shapes, so a framework can plan the memory before the first step. Many other networks, such as image models, are limited by arithmetic when they are served. There, the block table is just an extra lookup, a price with nothing to buy.

> [!PAPER] · §8 · page 13
> [![The start of the paragraph on LLM-specific optimizations, with application-specific semantics and all-or-nothing highlighted](/img/papers/vllm/p5-disc-llm.png)](/img/papers/vllm/p5-disc-llm.png)
> [![The rest of the paragraph, with swap-out policy, recomputation method to recover the evicted blocks, not feasible in OS and fusing the GPU kernels highlighted](/img/papers/vllm/p5-disc-llm-2.png)](/img/papers/vllm/p5-disc-llm-2.png)
>
> **What it says:** vLLM adapts paging using "application-specific semantics". Its "all-or-nothing" "swap-out policy" uses the fact that a request needs all its tokens in GPU memory. The "recomputation method to recover the evicted blocks" is "not feasible in OS". And vLLM hides the cost of the indirection by "fusing the GPU kernels" for memory access with attention.
>
> **What it means:**
>
> vLLM did not copy an operating system; it borrowed the idea and bent it to fit. An operating system knows little about the programs it serves. It evicts single pages and guesses which ones will be needed next. The vLLM scheduler knows that a request touches every one of its blocks at every step. Evicting half a request would be pointless, so it evicts all of it or none.
>
> Recomputation is the clearest difference. An operating system cannot rebuild a lost page of a program's memory. The vLLM engine can, because the KV cache is a function of the tokens, and the tokens are kept.

## Related work {§9}

> [!PAPER] · §9 · page 13
> [![The comparison to Orca paragraph, with complementary, scheduling and interleaving the requests, increasing memory utilization, working sets of more requests fit into memory, 2-4x and speedup compared to Orca highlighted](/img/papers/vllm/p5-orca-compare.png)](/img/papers/vllm/p5-orca-compare.png)
>
> **What it says:** Orca's iteration-level scheduling and vLLM's PagedAttention are "complementary". Orca raises GPU use by "scheduling and interleaving the requests". vLLM raises it by "increasing memory utilization" so that the "working sets of more requests fit into memory". The result is a "2-4×" "speedup compared to Orca".
>
> **What it means:**
>
> The two ideas solve two different problems, and vLLM uses both. Iteration-level scheduling makes sure no slot in the batch sits idle. Paging makes sure more requests fit in memory in the first place. The paper adds a sharp point: fine-grained scheduling makes memory harder to manage, because requests start and stop at every step. So the better the scheduler, the more paging matters.
>
> The rest of §9 places vLLM among general serving systems and memory techniques. Its claim is a new idea: block-level memory management for online serving, where nobody knows who arrives next or how long they will talk.

## The conclusion {§10}

> [!PAPER] · §10 · page 14
> [![The conclusion, with non-contiguous paged memory, virtual memory and copy-on-write, and 2-4x throughput improvements highlighted](/img/papers/vllm/p5-conclusion.png)](/img/papers/vllm/p5-conclusion.png)
>
> **What it says:** PagedAttention lets keys and values be stored in "non-contiguous paged memory". vLLM shows how "virtual memory and copy-on-write" from operating systems can manage the KV cache. The experiments show "2-4× throughput improvements" over the best earlier systems.
>
> **What it means:**
>
> The whole paper fits in three steps. The KV cache is large, it grows, and nobody knows how far. Contiguous storage wastes most of it, so batches stay small and the GPU sits idle. Blocks on demand waste almost nothing, so batches grow and the same GPU serves two to four times more users.

## The limits

Some limits are the paper's. Orca was not public, so the authors rebuilt it with an assumed buddy allocator. The largest numbers, 8× and 22×, compare against Orca (Max) and FasterTransformer; against the best possible Orca the ShareGPT gain is 1.7× to 2.7×. Arrival times are random, while real traffic comes in bursts. And the gain shrinks when memory is not the limit, as Figure 12 (f) and §8 say.

Some limits are ours. The simulator is a model, not vLLM. Its clock comes from OPT-125M on a busy laptop, with a fit that is off by up to 29%. It also leaves out some limits of a real server. 

In it, a larger batch makes each step slower: 19.8 ms with Orca (Oracle) and 36.6 ms with vLLM on ShareGPT. So 2.4 times the tokens a step become only 1.3 times the tokens a second. We did not measure this on an A100.

 What our runs show reliably is the memory side: how many requests fit, and why.

> [!TIP] Try it yourself
> Attention takes 30% of a step, and the block table makes attention 25% slower. How much longer is the step? Is it worth it if the batch becomes twice as large and the step takes 1.5 times as long because of that?

<details><summary>The answer</summary>

The step becomes 0.7 + 0.3 × 1.25 = 1.075 times as long, so 7.5% longer. With both effects it takes 1.075 × 1.5 = 1.61 times as long, but writes 2 times the tokens. That is 1.24 times the throughput.

</details>

> [!TAKEAWAYS] Key takeaways
> - **The price of the table:** the attention kernel is 20% to 26% slower. The rest of the step does not change.
> - **The size of a block:** small blocks are slow to read, large blocks stay half empty. The paper takes 16 tokens.
> - **Swap or compute again:** swapping is slow with small blocks. Computing again takes the same time for every block size. On our laptop it always won.
> - **Not for everything:** paging helps when the memory needs change in ways nobody can predict, and when memory is the limit.
> - **The largest gains,** 8 and 22 times, are against the most wasteful systems. Against the best possible Orca, the gain on ShareGPT is 1.7 to 2.7 times.

## Check yourself

<details><summary>Our simulator finds a block size of 1 best. Why is this wrong for a real server?</summary>

The simulator counts only memory. Tiny blocks are slow for the GPU to read, and it does not model that.

</details>

<details><summary>Why does paging not help in training?</summary>

All batches have the same shapes. The program can plan its memory before the first step.

</details>

<details><summary>Orca schedules better, vLLM stores better. Why does one need the other?</summary>

Scheduling at every step makes requests come and go all the time. That makes the memory harder to manage, and blocks solve exactly this.

</details>

You have seen every idea of the paper. [Part 6](part-6-build-it-from-scratch.md) builds them in Python, one after another, until a small server runs.

<details>
<summary>Run it yourself</summary>

The script behind these six pages is [`code/papers/vllm/vllm_part5.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vllm/vllm_part5.py). It checks Table 1 and counts the lengths of ShareGPT and Alpaca requests. It times OPT-125M steps on the laptop GPU and fits a step-time model. Then it runs the serving simulator for five systems and checks its batch sizes with a closed form.

Last, it counts the blocks of parallel sampling two ways, sweeps the block size, and times swapping against recomputing. The numbers are saved in `results/part5.json`, and the full output is in `results/part5_stdout.txt`. On an Apple M-series laptop it takes a few minutes after the downloads. The timings change from run to run.

```bash
pip install torch transformers datasets numpy
python vllm_part5.py   # downloads facebook/opt-125m, two OPT configs, tatsu-lab/alpaca and the ShareGPT file (about 670 MB)
```

<figure><img src="/img/papers/vllm/part5-run.png" alt="Terminal output of vllm_part5.py: Table 1, the dataset lengths, the step-time model, the latency table of five systems, the batch sizes, the sharing savings, the block sizes and the swap timings" loading="lazy" /><figcaption>The first 60 lines of the output of vllm_part5.py, as it ran for this article. The full log is results/part5_stdout.txt.</figcaption></figure>

</details>

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)
