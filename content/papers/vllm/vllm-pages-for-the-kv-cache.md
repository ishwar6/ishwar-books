---
title: "Pages for the KV Cache: The Paper's Fix"
description: "Cut the cache into small blocks, place them anywhere, and keep a table. We read how the paper introduces PagedAttention and vLLM, see the whole system on one map, and check the headline claim."
part: 1.4
covers: "§1, and a first look at Figure 4"
date: 2026-10-19
tags: [llm-serving, inference, kv-cache, gpu-memory, systems]
---
A request arrives with 7 tokens. An older server gives it room for 2,048, just in case. What if the server gave it room for 8, and came back later with more?

Then the next piece of room may be far away from the first. The older servers could not work with that, and this is the knot that the paper unties. This page reads the fix in the paper's own words. It also shows the whole system, vLLM, on one map.

Two words first. The **KV cache** is what a request keeps in memory: a key and a value for each of its tokens. **Fragmentation** is memory that is booked or free, but of no use to anybody.

## The fix: pages for the KV cache {§1}

> [!PAPER] · §1
> [![The paragraph that introduces PagedAttention, with virtual memory with paging, divides the request's KV cache into blocks, fixed number of tokens, not necessarily stored in contiguous space, and blocks as pages, tokens as bytes, and requests as processes highlighted](/img/papers/vllm/p1-intro-paged.png)](/img/papers/vllm/p1-intro-paged.png)
>
> **What it says:** PagedAttention borrows "virtual memory with paging" from operating systems. It "divides the request's KV cache into blocks", each holding the keys and values of a "fixed number of tokens". The blocks are "not necessarily stored in contiguous space". Think of "blocks as pages, tokens as bytes, and requests as processes".
>
> **What it means:**
>
> The analogy is exact, and it is worth reading slowly. In an operating system, a **process** (a running program) sees its memory as one long row of bytes. Behind the scenes the row is cut into pages, and the pages sit anywhere. In vLLM, a request sees its cache as one long row of tokens. Behind the scenes the row is cut into blocks, and the blocks sit anywhere.
>
> The hard part is in the name: Paged**Attention**. The attention computation must now read keys and values from blocks scattered across memory, not from one tidy tensor. The authors wrote a new GPU kernel that follows each request's block table while it computes attention. [Part 3](part-3-pagedattention.md) opens that kernel.

Think of a binder of loose pages. The pages of one chapter can sit anywhere, because the table of contents lists where each one is. The paper makes the same move with the KV cache:

<figure class="fig"><svg viewBox="0 0 720 330" role="img" aria-label="Two rows. Top: a program sees pages 0, 1 and 2 in order; its page table maps them to frames 5, 1 and 6 of physical memory. Bottom: a request sees blocks 0, 1 and 2; its block table maps them to GPU blocks 2, 7 and 4."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">The same idea twice: pages in an operating system, blocks in vLLM</text><text class="t-tick t-strong" x="20.0" y="64.0" text-anchor="start">Operating system</text><rect class="box-1" x="20.0" y="76.0" width="50.0" height="28.0" rx="6"/><text class="t-tick" x="45.0" y="94.5" text-anchor="middle">page 0</text><rect class="box-1" x="76.0" y="76.0" width="50.0" height="28.0" rx="6"/><text class="t-tick" x="101.0" y="94.5" text-anchor="middle">page 1</text><rect class="box-1" x="132.0" y="76.0" width="50.0" height="28.0" rx="6"/><text class="t-tick" x="157.0" y="94.5" text-anchor="middle">page 2</text><text class="t-muted" x="20.0" y="124.0" text-anchor="start">one program (a process)</text><text class="t-tick t-strong" x="214.0" y="64.0" text-anchor="start">page table</text><rect class="box" x="214.0" y="76.0" width="56.0" height="20.0" rx="6"/><text class="t-tick" x="242.0" y="90.5" text-anchor="middle">page 0</text><rect class="box" x="274.0" y="76.0" width="40.0" height="20.0" rx="6"/><text class="t-tick" x="294.0" y="90.5" text-anchor="middle">-&gt; 5</text><rect class="box" x="214.0" y="98.0" width="56.0" height="20.0" rx="6"/><text class="t-tick" x="242.0" y="112.5" text-anchor="middle">page 1</text><rect class="box" x="274.0" y="98.0" width="40.0" height="20.0" rx="6"/><text class="t-tick" x="294.0" y="112.5" text-anchor="middle">-&gt; 1</text><rect class="box" x="214.0" y="120.0" width="56.0" height="20.0" rx="6"/><text class="t-tick" x="242.0" y="134.5" text-anchor="middle">page 2</text><rect class="box" x="274.0" y="120.0" width="40.0" height="20.0" rx="6"/><text class="t-tick" x="294.0" y="134.5" text-anchor="middle">-&gt; 6</text><text class="t-tick t-strong" x="400.0" y="64.0" text-anchor="start">physical memory (frames 0 to 7)</text><rect class="box-ghost" x="400.0" y="76.0" width="34.0" height="28.0" rx="6"/><text class="t-muted" x="417.0" y="94.5" text-anchor="middle">0</text><rect class="box-1" x="438.0" y="76.0" width="34.0" height="28.0" rx="6"/><text class="t-tick" x="455.0" y="94.5" text-anchor="middle">p1</text><rect class="box-ghost" x="476.0" y="76.0" width="34.0" height="28.0" rx="6"/><text class="t-muted" x="493.0" y="94.5" text-anchor="middle">2</text><rect class="box-ghost" x="514.0" y="76.0" width="34.0" height="28.0" rx="6"/><text class="t-muted" x="531.0" y="94.5" text-anchor="middle">3</text><rect class="box-ghost" x="552.0" y="76.0" width="34.0" height="28.0" rx="6"/><text class="t-muted" x="569.0" y="94.5" text-anchor="middle">4</text><rect class="box-1" x="590.0" y="76.0" width="34.0" height="28.0" rx="6"/><text class="t-tick" x="607.0" y="94.5" text-anchor="middle">p0</text><rect class="box-1" x="628.0" y="76.0" width="34.0" height="28.0" rx="6"/><text class="t-tick" x="645.0" y="94.5" text-anchor="middle">p2</text><rect class="box-ghost" x="666.0" y="76.0" width="34.0" height="28.0" rx="6"/><text class="t-muted" x="683.0" y="94.5" text-anchor="middle">7</text><text class="t-muted" x="400.0" y="124.0" text-anchor="start">the real places, scattered</text><text class="t-tick t-strong" x="20.0" y="184.0" text-anchor="start">vLLM</text><rect class="box-2" x="20.0" y="196.0" width="50.0" height="28.0" rx="6"/><text class="t-tick" x="45.0" y="214.5" text-anchor="middle">block 0</text><rect class="box-2" x="76.0" y="196.0" width="50.0" height="28.0" rx="6"/><text class="t-tick" x="101.0" y="214.5" text-anchor="middle">block 1</text><rect class="box-2" x="132.0" y="196.0" width="50.0" height="28.0" rx="6"/><text class="t-tick" x="157.0" y="214.5" text-anchor="middle">block 2</text><text class="t-muted" x="20.0" y="244.0" text-anchor="start">one request</text><text class="t-tick t-strong" x="214.0" y="184.0" text-anchor="start">block table</text><rect class="box" x="214.0" y="196.0" width="56.0" height="20.0" rx="6"/><text class="t-tick" x="242.0" y="210.5" text-anchor="middle">block 0</text><rect class="box" x="274.0" y="196.0" width="40.0" height="20.0" rx="6"/><text class="t-tick" x="294.0" y="210.5" text-anchor="middle">-&gt; 2</text><rect class="box" x="214.0" y="218.0" width="56.0" height="20.0" rx="6"/><text class="t-tick" x="242.0" y="232.5" text-anchor="middle">block 1</text><rect class="box" x="274.0" y="218.0" width="40.0" height="20.0" rx="6"/><text class="t-tick" x="294.0" y="232.5" text-anchor="middle">-&gt; 7</text><rect class="box" x="214.0" y="240.0" width="56.0" height="20.0" rx="6"/><text class="t-tick" x="242.0" y="254.5" text-anchor="middle">block 2</text><rect class="box" x="274.0" y="240.0" width="40.0" height="20.0" rx="6"/><text class="t-tick" x="294.0" y="254.5" text-anchor="middle">-&gt; 4</text><text class="t-tick t-strong" x="400.0" y="184.0" text-anchor="start">GPU KV cache (blocks 0 to 7)</text><rect class="box-ghost" x="400.0" y="196.0" width="34.0" height="28.0" rx="6"/><text class="t-muted" x="417.0" y="214.5" text-anchor="middle">0</text><rect class="box-ghost" x="438.0" y="196.0" width="34.0" height="28.0" rx="6"/><text class="t-muted" x="455.0" y="214.5" text-anchor="middle">1</text><rect class="box-2" x="476.0" y="196.0" width="34.0" height="28.0" rx="6"/><text class="t-tick" x="493.0" y="214.5" text-anchor="middle">b0</text><rect class="box-ghost" x="514.0" y="196.0" width="34.0" height="28.0" rx="6"/><text class="t-muted" x="531.0" y="214.5" text-anchor="middle">3</text><rect class="box-2" x="552.0" y="196.0" width="34.0" height="28.0" rx="6"/><text class="t-tick" x="569.0" y="214.5" text-anchor="middle">b2</text><rect class="box-ghost" x="590.0" y="196.0" width="34.0" height="28.0" rx="6"/><text class="t-muted" x="607.0" y="214.5" text-anchor="middle">5</text><rect class="box-ghost" x="628.0" y="196.0" width="34.0" height="28.0" rx="6"/><text class="t-muted" x="645.0" y="214.5" text-anchor="middle">6</text><rect class="box-2" x="666.0" y="196.0" width="34.0" height="28.0" rx="6"/><text class="t-tick" x="683.0" y="214.5" text-anchor="middle">b1</text><text class="t-muted" x="400.0" y="244.0" text-anchor="start">the real places, scattered</text><text class="t-tick" x="20.0" y="300.0" text-anchor="start">Pages are blocks, bytes are tokens, programs are requests. Only the table knows where each piece lives.</text></svg><figcaption>Paging in an operating system and in vLLM. A program sees pages 0, 1 and 2 in order, and its page table maps them to scattered frames. A request sees blocks 0, 1 and 2, and its block table maps them to scattered GPU blocks.</figcaption></figure>

Say a block holds 4 tokens. Counting from 0, token 9 is in block 2 at place 1, because $$9 = 2 \times 4 + 1$$. The table sends block 2 to GPU block 4, so the token is there.

> [!DEFINITION] Process
> A running program, as the operating system sees it. Each process has its own address space and its own page table.

> [!DEFINITION] GPU kernel
> A function that runs on the GPU, on thousands of threads at once. Attention in a serving system is one kernel. PagedAttention is a kernel that reads keys and values through a block table.

> [!PAPER] · §1
> [![The next lines, with relatively small blocks and allocating them on demand, eliminates external fragmentation, all blocks have the same size, and at the granularity of a block highlighted](/img/papers/vllm/p1-intro-paged-2.png)](/img/papers/vllm/p1-intro-paged-2.png)
>
> **What it says:** the design reduces internal fragmentation "by using relatively small blocks and allocating them on demand". It "eliminates external fragmentation as all blocks have the same size". And it enables memory sharing "at the granularity of a block".
>
> **What it means:**
>
> Each of the three wastes falls to one property of blocks. Blocks are given **on demand**, so a request books at most the rest of one block ahead: almost no reservation. Blocks are **small**, so the empty part of the last block is small: almost no internal fragmentation. Blocks are **all the same size**, so any free block fits any request: no external fragmentation.
>
> Sharing follows from the block table. Two tables can point to the same block. When one of the two sequences must write into a shared block, vLLM copies that one block first, a trick from operating systems called **copy-on-write**. [Part 4](part-4-sharing-scheduling-and-many-gpus.md) shows it at work.

> [!NOTE] Copy-on-write in an operating system
> In Unix, the call `fork()` makes a copy of a running program. Copying all of its memory would be slow, and the copy often replaces itself with another program right away. So modern Unix systems let the two programs share every page, marked read-only. When one program writes to a page, the system copies that one page first.
>
> Think of two students who share one textbook. When one of them wants to write notes in a chapter, they photocopy that chapter only. The paper does the same with blocks. It counts how many tables point to each block, and copies a block only when a shared block must change.

## The map of vLLM

Here is the whole system that the paper builds, drawn from its Figure 4. Each box gets its own page later, so this is a map to come back to.

<figure class="fig"><svg viewBox="0 0 720 380" role="img" aria-label="The architecture of vLLM. On the left, requests from users. In the centre, the scheduler, which contains the KV cache manager with block tables, a GPU block allocator and a CPU block allocator. On the right, workers 0 to N-1, each with a cache engine and a shard of the model. New tokens flow back."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">The parts of vLLM (a redraw of the paper's Figure 4)</text><text class="t-tick t-strong" x="20.0" y="62.0" text-anchor="start">Requests</text><rect class="box" x="20.0" y="76.0" width="120.0" height="34.0" rx="8"/><text class="t-tick" x="80.0" y="97.5" text-anchor="middle">user 1: prompt</text><rect class="box" x="20.0" y="126.0" width="120.0" height="34.0" rx="8"/><text class="t-tick" x="80.0" y="147.5" text-anchor="middle">user 2: prompt</text><rect class="box" x="20.0" y="176.0" width="120.0" height="34.0" rx="8"/><text class="t-tick" x="80.0" y="197.5" text-anchor="middle">user 3: prompt</text><text class="t-tick" x="80.0" y="238.0" text-anchor="middle">...</text><rect class="box" x="170.0" y="48.0" width="250.0" height="236.0" rx="10"/><text class="t-title" x="184.0" y="72.0" text-anchor="start">Scheduler</text><text class="t-tick" x="184.0" y="90.0" text-anchor="start">picks the requests of the next step</text><rect class="box-ghost" x="184.0" y="104.0" width="222.0" height="166.0" rx="8"/><text class="t-tick t-strong" x="196.0" y="124.0" text-anchor="start">KV cache manager</text><rect class="box" x="196.0" y="136.0" width="198.0" height="34.0" rx="8"/><text class="t-tick" x="295.0" y="157.5" text-anchor="middle">Block tables</text><rect class="box" x="196.0" y="180.0" width="198.0" height="34.0" rx="8"/><text class="t-tick" x="295.0" y="201.5" text-anchor="middle">GPU block allocator</text><rect class="box" x="196.0" y="224.0" width="198.0" height="34.0" rx="8"/><text class="t-tick" x="295.0" y="245.5" text-anchor="middle">CPU block allocator</text><rect class="box" x="504.0" y="48.0" width="196.0" height="100.0" rx="10"/><text class="t-tick t-strong" x="516.0" y="70.0" text-anchor="start">Worker 0</text><rect class="box" x="516.0" y="80.0" width="172.0" height="26.0" rx="8"/><text class="t-tick" x="602.0" y="97.5" text-anchor="middle">Cache engine</text><rect class="box" x="516.0" y="112.0" width="172.0" height="26.0" rx="8"/><text class="t-tick" x="602.0" y="129.5" text-anchor="middle">Model shard</text><rect class="box" x="504.0" y="184.0" width="196.0" height="100.0" rx="10"/><text class="t-tick t-strong" x="516.0" y="206.0" text-anchor="start">Worker N-1</text><rect class="box" x="516.0" y="216.0" width="172.0" height="26.0" rx="8"/><text class="t-tick" x="602.0" y="233.5" text-anchor="middle">Cache engine</text><rect class="box" x="516.0" y="248.0" width="172.0" height="26.0" rx="8"/><text class="t-tick" x="602.0" y="265.5" text-anchor="middle">Model shard</text><text class="t-tick" x="602.0" y="172.0" text-anchor="middle">...</text><line class="edge" x1="144.0" y1="166.0" x2="164.0" y2="166.0" marker-end="url(#ah)"/><line class="edge" x1="422.0" y1="120.0" x2="498.0" y2="98.0" marker-end="url(#ah)"/><line class="edge" x1="422.0" y1="212.0" x2="498.0" y2="234.0" marker-end="url(#ah)"/><text class="t-tick" x="462.0" y="150.0" text-anchor="middle">one step:</text><text class="t-tick" x="462.0" y="166.0" text-anchor="middle">batch and</text><text class="t-tick" x="462.0" y="182.0" text-anchor="middle">block tables</text><path class="edge-dim" d="M602.0,290 V306 H80 V258" marker-end="url(#ah)"/><text class="t-tick" x="300.0" y="322.0" text-anchor="middle">new tokens go back to the users, and to the scheduler for the next step</text><text class="t-tick" x="20.0" y="352.0" text-anchor="start">Part 3: the block tables, the allocators and the attention kernel.</text><text class="t-tick" x="20.0" y="370.0" text-anchor="start">Part 4: sharing, the scheduler, the CPU swap and many GPUs.</text></svg><figcaption>The parts of vLLM. Requests enter the scheduler. Inside it, the KV cache manager keeps a block table per request and two allocators. Workers run the model on the GPUs. New tokens go back to the users and to the next step.</figcaption></figure>

Requests from users arrive on the left. In the centre, the **scheduler** decides which requests run in the next step. Inside it, the **KV cache manager** decides where in memory each request's cache lives. It keeps a **block table** for each request. It also has two allocators: one hands out pieces of GPU memory, and one hands out CPU memory as an overflow area.

On the right are the **workers**. Each worker drives one GPU. Its **cache engine** holds the KV cache memory on that GPU, and its **model shard** holds its part of the weights. After each step, the new tokens go back to the users and to the scheduler.

[Part 3](part-3-pagedattention.md) opens the block tables, the allocators and the attention kernel. [Part 4](part-4-sharing-scheduling-and-many-gpus.md) explains sharing, what the scheduler does when memory runs out, and how the workers split a model.

> [!DEFINITION] Worker and model shard
> A **worker** is the program that controls one GPU and runs the model on it. When a model is too large for one GPU, its weights are split into pieces, and each GPU holds one piece: a **shard**. With one GPU, there is one worker and the shard is the whole model.

## vLLM, and the claim {§1}

> [!PAPER] · §1
> [![The paragraph about vLLM, with near-zero waste in KV cache memory, preemptive request scheduling, by 2-4×, and without affecting the model accuracy at all highlighted](/img/papers/vllm/p1-intro-vllm.png)](/img/papers/vllm/p1-intro-vllm.png)
>
> **What it says:** vLLM is "a high-throughput distributed LLM serving engine" built on PagedAttention that achieves "near-zero waste in KV cache memory". It uses block-level memory management and "preemptive request scheduling". It improves throughput "by 2-4×" over the state of the art "without affecting the model accuracy at all".
>
> **What it means:**
>
> PagedAttention is a kernel. vLLM is the whole engine around it. It has a scheduler that decides which requests run in each step. A manager hands out blocks, and workers run the model on one or more GPUs. "Preemptive" means that when memory runs out, the scheduler can pause a request, free or move its blocks, and resume it later.
>
> "Without affecting the model accuracy at all" is an important promise. Many speed-ups for language models change the numbers: smaller number formats, pruned weights, approximate attention. PagedAttention changes only where the keys and values are stored. The attention result is mathematically the same, so the answers are the same. Our [test with and without a cache](vllm-how-large-is-the-cache.md#why-the-kv-cache-exists-on-a-laptop) shows the same idea on a small scale: a cache changes the time, never the tokens.

> [!DEFINITION] Preemption
> Stopping a running job before it finishes, to give its resources to another job, and resuming it later. Operating systems preempt programs many times per second. When memory is short, they can also move a paused program's pages to disk and bring them back later; this is **swapping**. The paper can move blocks to CPU memory in the same way, with the CPU block allocator of the map.

### The paper's numbers, checked

Our script turns the percentages of the paper's [Figure 2](vllm-where-the-memory-is-wasted.md) into ratios, so we can compare them with the claim of "2-4×". Look at the line that starts with "vLLM keeps":

```text
== 7. The paper's headline numbers, checked
Figure 2, token states in Orca (Max)      20.4%   -> waste  79.6%
Figure 2, token states in Orca (Pow2)     26.8%   -> waste  73.2%
Figure 2, token states in Orca (Oracle)   38.2%   -> waste  61.8%
Figure 2, token states in vLLM            96.3%   -> waste   3.7%
Figure 2: vLLM keeps 4.7x to 2.5x more of the memory for real tokens
§3: 819,200 bytes x 2048 tokens = 1.56 GiB = 1.68 GB ("1.6 GB")
```

These ratios explain the size of the headline claim. vLLM keeps 2.5 to 4.7 times more of the cache memory full of real tokens. More full memory means larger batches, and larger batches mean more throughput. The measured gain of "2-4×" is of the same size. The two need not match, because speed also depends on compute and on the load. In §6.2, the gain over Orca (Max) goes from 2.7× to 8×.

> [!TIP] Try it yourself
> Two requests have 5 and 9 tokens. Count the slots they hold and the slots that stay empty: first with one piece of 16 slots each, then with blocks of 4.

<details><summary>The answer</summary>

Pieces of 16: 32 slots held, 14 used, 18 empty. Blocks of 4: 5 tokens need 2 blocks and 9 tokens need 3, so 20 slots are held and 6 are empty.

</details>

> [!TAKEAWAYS] Key takeaways
> - **PagedAttention** cuts the cache of a request into small blocks of one size. A block table says where each block is.
> - **On demand, small, all the same size:** these three properties remove most reservation, most internal fragmentation and all external fragmentation.
> - **Two tables can point to one block,** so answers to one prompt can share its cache. A shared block is copied only when somebody must write into it.
> - **vLLM** is the engine around it: a scheduler, a KV cache manager and the workers on the GPUs.
> - **The claim of 2 to 4 times** fits the memory numbers. Compared with the three versions of Orca, vLLM keeps 2.5 to 4.7 times more of the memory in use.

## Check yourself

<details><summary>Which property of blocks removes external fragmentation?</summary>

They all have the same size. Any free block fits any request, so there is no gap that is too small.

</details>

<details><summary>Why can ordinary attention code not read such a cache?</summary>

It expects the keys and values of a request side by side in one tensor. Here they are in scattered blocks, and a table must be read first.

</details>

<details><summary>Does PagedAttention change the answers of the model?</summary>

No. It changes where the keys and values are stored, not what is computed with them.

</details>

The idea is on the table. Before the paper builds it, it explains why memory is the limit in the first place. [Part 2](part-2-why-memory-is-the-bottleneck.md) starts there, with what a model must remember to write one word.

> [!TIP] Try it
> Size a KV cache, watch contiguous memory go to waste, then serve the same requests with blocks, sharing and a live scheduler: [the interactive demo](/papers/vllm/demo).

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)
