---
title: "How vLLM Serves Thousands: Paging, Batching and Caching"
description: "How vLLM stores the KV cache in small pages, reuses them, and refills the batch at every step: from 48 to about 415 requests on one GPU, pauses cut from 463 ms to an estimated 40 ms, a 7.6x faster first token."
date: 2026-09-28
tags: [inference, vllm, llm]
series: "LLM Inference from the Ground Up"
series_part: 3
motif: blocks
accent: "#c4a1ff"
---

<figure class="wide-scroll"><a class="pp-zoom" href="/img/writings/llm-inference/p3-vllm-flow.png" title="Click to enlarge"><img src="/img/writings/llm-inference/p3-vllm-flow.png" width="1570" height="1025" alt="vLLM: small blocks, busy batches. Top row, a loop: waiting requests go into the plan for each step, made of decodes and prompt slices; the model runs once for the whole batch; the new tokens are appended and finished requests leave. Their blocks are freed, the batch is refilled, and the loop repeats. Below, three levers that keep the batch full. Paged KV: a block table finds the pieces in the pool, and blocks are given out as the tokens grow. Prefix cache: two prompts that begin with the same full blocks A and B reuse them. Chunked prefill: each step runs decodes together with one slice of a prompt. The result is more room for requests and a steadier decode. Signed Ishwar Jangid." /></a><figcaption>Top: one step of the engine, again and again. Below: the three ideas that keep the batch full, each with a small example. This page builds them one by one.</figcaption></figure>

When a language model writes a word, it needs stored notes about every word before it. These notes are the KV cache of [Part 2](llm-inference-2-kv-cache.md), and they sit in GPU memory. [Part 1](llm-inference-1-prefill-and-decode.md) showed that a GPU earns its keep only when it writes for many conversations in one step. So the number of caches that fit decides how well the GPU is used.

The trouble is that nobody knows how long an answer will be. Older servers reserved space for the longest possible one. The vLLM paper measured such systems: only 20.4% to 38.2% of their KV memory held real tokens.

I simulated two ways to store the same conversations on one 80 GB GPU. With space reserved for the longest answer, **48** fit. With small pieces of memory, given out as each answer grows, **about 415** fit.

How does the GPU find all those pieces? And how does it stay busy when some answers end much earlier than others? The first answer is an idea that operating systems have used since the 1960s.

{{SK:s3_map|The path of this page. The first five stops are the main idea, in order. The boxes below add what a real server needs: shared blocks, long prompts, a plan for full memory, and the commands to run it.}}

> [!TIP] The whole idea in one minute
> The serving engine vLLM cuts the KV cache into small **blocks**. It hands them out one at a time, like an operating system hands out pages of memory. A small table for each request records where its blocks are. That one change removes almost all the waste from Part 2, so many more requests fit. The scheduler then keeps the batch full: at every step, a waiting request takes the place of a finished one.

## A lesson from operating systems

Your laptop runs dozens of programs at once. Each one asks for memory while it runs, and none of them knows in advance how much it will need. A browser tab can use 50 MB or 2 GB. This is the problem that Part 2 ended with: something grows, nobody knows how far, and the memory is shared.

Operating systems solved it in the 1960s with **paging**. Think of a report in a ring binder, with loose pages and a contents page at the front. Page 1 of the report can be the 5th sheet, and page 2 can be the 2nd. The contents page tells you where each one is. When the report gets longer, you take any blank sheet and add one line to the contents page. You never had to set aside 200 blank sheets on the first day.

In a computer, a program's memory is cut into **pages** of one fixed size, often 4 KiB. The memory chips are cut into slots of the same size, called **frames**, and a page can sit in any of them. A **page table**, one for each program, records which frame holds each page. When a program needs more memory, the operating system takes **any** free frame and adds one row to the table.

Two facts follow. A program does not need to hold memory for data that it might write later. And because every page and every frame has the same size, any free frame fits any request.

{{SK:s3_table|In short: paging on a laptop and paging on a GPU are one idea with new names. The program sees its pages in order, and a small table says where each one really is.}}

## The same idea for the KV cache

In 2023 a team at UC Berkeley noticed that the KV cache has the same problem. They applied paging to it, called the result **PagedAttention**, and built a serving engine around it: **vLLM**.

A page becomes a **KV block**. A program becomes a request, and its page table becomes a **block table**. The memory chips become the GPU's memory. vLLM reserves nothing for the answer ahead. It hands out one block at a time.

<details>
<summary>See the evidence in the paper: like pages in virtual memory</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.2 · page 5
> [![The paragraph that compares vLLM's memory manager to virtual memory, with analogous to the virtual memory, fixed-sized pages, needs not to be fully reserved in advance and fixed-size KV blocks, like pages in virtual memory highlighted](/img/writings/llm-inference/p3-vm-idea.png)](/img/writings/llm-inference/p3-vm-idea.png)
>
> **What it says:** the memory manager is "analogous to the virtual memory" of operating systems. The OS cuts memory into "fixed-sized pages", and physical memory "needs not to be fully reserved in advance". vLLM organises the KV cache "as fixed-size KV blocks, like pages in virtual memory."
>
> **What it means:**
>
> The authors say openly that the idea is borrowed. The sentence that matters most is the one about reserving: a slab for the longest possible answer is no longer needed.

</details>

A **KV block** holds the keys and values of a fixed number of tokens. This page uses **16 tokens for each block**, the paper's choice and vLLM's default until November 2026. Newer versions use 64, and [a section below](#how-large-should-a-block-be) shows why both work. For Llama 3.1 8B, at 128 KiB for each token (Part 2), one 16-token block across all 32 layers is 2 MiB.

Each request sees its own blocks in order, called **logical blocks**. Block 0 has tokens 1 to 16, block 1 has tokens 17 to 32, and so on. In GPU memory, each one is stored in a **physical block** that can be anywhere. The request's **block table** is a small list. Entry $$i$$ gives the number of the physical block that holds logical block $$i$$.

{{FIG:kv_blocks|Request A has 37 tokens in three logical blocks, and request B has 20 tokens in two. Their block tables, [7, 1, 3] and [2, 6], point at physical blocks scattered in GPU memory. Physical blocks 0, 4 and 5 are free for anyone.}}

At startup, vLLM measures how much GPU memory is left after the model's weights and working memory. It cuts all of that into physical blocks and puts them in a **free pool**. In the simulation below, Llama 3.1 8B runs on one 80 GB GPU. Its budget for the KV cache is 51.94 GB, or 24,766 blocks.

### One request, token by token

Follow one request with a prompt of 30 tokens. Prefill computes the keys and values of all 30 at once. The request gets two blocks from the free pool, say blocks 7 and 1. The first holds tokens 1 to 16. The second holds tokens 17 to 30 and has 2 empty slots.

Decode then adds one token in each step. Token 31 goes into an empty slot of block 1, and token 32 fills it. Token 33 has no room, so the request gets one more block from the pool, block 3, and one more entry in its block table. Nothing else moves. Tokens 34 to 48 fill block 3, and token 49 gets block 12.

{{FIG:grow_steps|One request with a 30-token prompt, step by step. It holds two blocks while they have room. Token 33 gets a new block, and token 49 gets another. The dashed outline marks the block that was just added.}}

The paper walks through the same steps with a block size of 4, so that the picture fits on a page.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.3 · page 6
> [![Figure 6 of the paper: the prompt Four score and seven years ago our, logical blocks on the left, a block table in the middle with physical block numbers and fill counts, and physical blocks on the right](/img/writings/llm-inference/p3-figure6.png)](/img/writings/llm-inference/p3-figure6.png)
> [![The walk-through of Figure 6, with does not require reserving the memory for the maximum possible generated, the prompt has 7 tokens, so vLLM maps the first 2 logical KV blocks, one slot remains available and allocates a new physical block highlighted](/img/writings/llm-inference/p3-walkthrough.png)](/img/writings/llm-inference/p3-walkthrough.png)
>
> **What it says:** vLLM "does not require reserving the memory for the maximum possible generated sequence length". "The prompt has 7 tokens, so vLLM maps the first 2 logical KV blocks" to physical blocks 7 and 1. The first decode step uses the one slot that remains. At the second step the last block is full, so vLLM "allocates a new physical block (physical block 3)".
>
> **What it means:**
>
> Follow the small circled numbers in the figure. Step 1 is prefill: seven prompt tokens fill block 0 (four slots) and three slots of block 1. Step 2 writes "fathers" into the last free slot of block 1, and the "# filled" column of the block table goes from 3 to 4. Step 3 writes "brought", finds no room, and gets physical block 3.
>
> The block table has two columns: which physical block, and how many of its slots are filled. The second column is how the kernel knows where the real tokens end in a partly filled block.

The "filled" column follows from the request's length. With 37 tokens and 16-token blocks, the last block holds 37 − 2 × 16 = 5. So code can keep only the block numbers and the length, and this page does the same.

### The two equations of a block table

How many blocks does a request need? Divide its tokens by the block size and round up, as you count boxes for eggs.

$$
\text{blocks}(n) = \left\lceil \frac{n}{B} \right\rceil
$$

Here $$n$$ is the number of tokens in the cache, $$B$$ is the block size, and $$\lceil\ \rceil$$ means "round up to a whole number". For $$n = 37$$ and $$B = 16$$: 37 ÷ 16 = 2.31, so 3 blocks.

And where is one token? Finding it is like finding page 200 of a book that is printed in volumes of 64 pages. One division gives the volume, and the remainder gives the page inside it.

$$
\text{physical block} = \text{table}\left[\left\lfloor \frac{t}{B} \right\rfloor\right]
$$

$$
\text{slot} = t \bmod B
$$

Here $$t$$ is the token's position, counted from 0. The symbol $$\lfloor\ \rfloor$$ means "round down", and $$t \bmod B$$ is the remainder of the division. Take token 33 of our request, which has $$t = 32$$. Then 32 ÷ 16 = 2 with remainder 0, so it is in logical block 2, slot 0. Entry 2 of the table [7, 1, 3] is 3, so the token is in the first slot of physical block 3.

<details>
<summary>The parts of vLLM, and two requests in one pool, in the paper's own figures</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4 · page 5
> [![Figure 4 of the paper: a scheduler, a KV cache manager with block tables, CPU and GPU block allocators, and workers that each hold a model shard and a cache engine](/img/writings/llm-inference/p3-figure4.png)](/img/writings/llm-inference/p3-figure4.png)
>
> **What it says:** Figure 4 is the "vLLM system overview": a scheduler, a KV cache manager that holds the block tables, a GPU block allocator and a CPU block allocator, and workers that run the model.
>
> **What it means:**
>
> Read the picture from the top. The **scheduler** decides which requests run in the next step. The **KV cache manager** owns every block table. The two **block allocators** keep the free pools. One is for blocks in GPU memory, and one is for blocks copied out to CPU memory (see [below](#when-memory-runs-out-anyway)).
>
> The workers on the right are GPUs. They do the arithmetic, and they store the blocks, but they do not decide anything. In each step they get a list of tokens and the block tables, and they read and write the blocks those tables name. All the bookkeeping is in one place, on the left.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.3 · page 6
> [![Figure 7 of the paper: request A and request B with their logical blocks, both mapped into one set of physical blocks](/img/writings/llm-inference/p3-figure7.png)](/img/writings/llm-inference/p3-figure7.png)
>
> **What it says:** Figure 7 shows "Storing the KV cache of two requests at the same time". The blocks of request A ("Four score and seven...") and request B ("It was the best of times") sit side by side in one physical pool.
>
> **What it means:**
>
> Physical block 1 holds A's tokens, block 2 holds B's, block 3 holds A's again. Neither request knows or cares. Each one follows its own block table.
>
> This is what lets a server keep hundreds of requests in flight. A request that finishes returns its blocks to the pool, and the very next step can hand them to someone else.

</details>

## What happens to the waste

[Part 2](llm-inference-2-kv-cache.md) named three ways a slab wastes memory: reserved slots, internal fragmentation and external fragmentation. Paging limits the first two to one block, and it removes the third.

### At most one block for each request

Take a request that has 37 tokens now and will end at 300, which nobody knows yet. An older system books a slab of 2,048 slots for it. Of the 2,011 empty slots, 263 are reserved for tokens still to come. The other 1,748 will never hold a token.

vLLM gives the same request 3 blocks, 48 slots. Only 11 slots are empty, and the next 11 tokens fill them. For Llama 3.1 8B, the slab takes 256 MiB right now, and the three blocks take 6 MiB.

{{FIG:waste_reserved|Reserved slots. Top: the slab holds 37 tokens, 263 slots kept for tokens still to come, and 1,748 slots the answer will never reach. Middle: the same request with blocks, drawn on the same scale. Bottom: those 48 slots zoomed in, with 11 empty slots for the next 11 tokens.}}

The empty slots are what the blocks hold minus what the tokens fill.

$$
\text{empty}(n) = B\left\lceil \frac{n}{B} \right\rceil - n
$$

The first term is the number of slots in the blocks, and $$n$$ is the number of slots with a token. For 37 tokens: 16 × 3 − 37 = 11. For the finished answer of 300 tokens: 16 × 19 − 300 = 4. The worst case is a last block with a single token, which leaves $$B - 1$$ slots empty, here 15. This limit does not depend on $$n$$, so a long answer wastes no more than a short one.

Say the last block is equally likely to hold any number of tokens from 1 to $$B$$. Then the average is the middle of the range from 0 to $$B - 1$$:

$$
\text{average empty} = \frac{B - 1}{2}
$$

For $$B = 16$$ that is 7.5 slots. The simulation below measured 7.5 over 200,000 requests.

The paper states the same limit: all waste of a request is "within one block". And when a request finishes, any other request can use its blocks at once.

<details>
<summary>See the evidence in the paper: waste within one block</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.3 · page 6
> [![The paragraph after Figure 6, with physical block is only allocated when all previous blocks, limits all the memory wastes for a request within one block, and its KV blocks can be freed highlighted](/img/writings/llm-inference/p3-one-block.png)](/img/writings/llm-inference/p3-one-block.png)
>
> **What it says:** "a new physical block is only allocated when all previous blocks are full", so vLLM "limits all the memory wastes for a request within one block". When a request finishes, "its KV blocks can be freed" for other requests.
>
> **What it means:**
>
> One rule limits both wastes. No slot is held for the far future, because a new block comes only when it is needed. No long tail is left empty at the end, because the request never had one.

</details>

### No gap is too small

Here is a tiny memory of 16 slots. Earlier requests have finished, and A, B and C are still running. The 7 free slots sit in gaps of 2, 3 and 2. Request D needs 6 slots. As one slab it does not fit, because no gap is big enough.

Now cut the same memory into blocks of 2 slots. D needs 3 blocks, and blocks 2, 5 and 7 are free. They are not next to each other, but D's block table records where they are. Every block has the same size, so a free block always fits.

{{FIG:waste_external|External fragmentation. Top: seven free slots, but no gap holds the six slots that request D needs in one piece. Bottom: with blocks of two slots, D takes the free blocks 2, 5 and 7, and its block table records them.}}

B has 3 tokens, so its second block holds one token and one empty slot. Paging does not make waste zero. It moves all of it into the last block of each request, where it is small and bounded.

{{SCENE:paging|A larger example: 12 requests and 64 blocks of 16 tokens. With one slab each, 4 requests start and 13% of the booked space holds tokens. Block by block, all 12 start in 33 blocks, and 82% holds tokens. Switch at any step to compare, or follow one request and read its block table.}}

### How many more requests fit

To see the effect at the scale of a real server, I simulated 200,000 requests for Llama 3.1 8B on one 80 GB GPU. Prompt and answer lengths came from wide, realistic spreads. I took a snapshot of each request at a random moment in its life.

The pool has 24,766 blocks, or about **396,000 token slots**. That is the entire budget. If every request reserves 8,192 slots, 48 requests fit.

Now look at what the requests really use. In the snapshots, the average request had **948 tokens**. With blocks of 16 it held about **956 slots**. The difference is the empty space in its last block. The same budget, divided by this smaller number, gives about **415 average-sized requests**.

As equations, first count the blocks in the pool, then estimate the requests:

$$
K = \left\lfloor \frac{M}{B \times b} \right\rfloor
$$

$$
\hat{N} = \frac{K \times B}{\bar{s}}
$$

$$K$$ is the number of blocks. $$M$$ is the memory for the KV cache, $$B$$ is the block size, and $$b$$ is the size of one token's keys and values. $$\hat{N}$$ is the estimated number of requests, and $$\bar{s}$$ is the average number of slots that a request holds. The storage policy changes only $$\bar{s}$$. Here $$\hat{N}$$ = 24,766 × 16 ÷ 955.8 = 414.6.

| Allocation policy | Memory holding real tokens | Requests that fit |
|---|---|---|
| reserve a maximum length of 8,192 tokens | 11.6% | 48 |
| reserve prompt + the request's `max_tokens` | 33.7% | 141 |
| reserve the exact final length (impossible: needs the future) | 83.5% | 349 |
| **paged, 16-token blocks** | **99.2%** | **415** |

{{SK:s3_fit|In short: a slab is booked for the longest possible answer, and most of it stays empty. Blocks are handed out only when tokens fill them, so the same memory holds about 415 requests instead of 48. Simulated, with Llama 3.1 8B on an 80 GB GPU.}}

Paging beats even an oracle that knows every answer's length. The oracle still has to hold space for tokens that it has not written yet. My simulation also leaves out external fragmentation, so the three slab policies look better here than they would on a real server.

The estimate is an average, and it has three limits.

**Real requests are not average.** For requests that share no blocks, what must hold is that all their blocks fit into the pool:

$$
\sum_{i=1}^{N} \left\lceil \frac{n_i}{B} \right\rceil \le K
$$

$$n_i$$ is the number of tokens that request $$i$$ has now. I cut the 200,000 requests into 481 groups of 415. In 245 of them, the sum was above 24,766 blocks. So a full server needs [a plan for full memory](#when-memory-runs-out-anyway). How often it needs the plan depends on how requests arrive and leave, which I did not simulate.

**Long answers stay longer.** The table counts each request once. A running server meets a long answer more often, because it is there for more steps. If I count every step instead, paging fits about 350 requests, and reserving the maximum still fits 48. The gain is then about 7 times, not 8.6 times.

**A cache in memory is not yet a turn on the GPU.** The scheduler also limits how many sequences and tokens run in one step. A larger batch makes each step longer, so memory is not the only limit.

The real system agrees. Orca is an older system whose code was not public, so the authors built three versions of it, each with its own rule for reserving. In those, real tokens filled 20.4% to 38.2% of the KV memory. In vLLM they filled 96.3%. More useful memory means larger batches. Across their tests, the authors report **2 to 4 times** the throughput of the best systems of the time, "with the same level of latency".

## The price of paging

Attention compares the newest token's query with the key of **every** token so far, its own included. Then it mixes their values. The GPU code that does this, the attention kernel, normally reads those keys and values from one unbroken array. With paging, they are in pieces.

### The kernel follows the table

vLLM's kernel reads the cache through the block table. For each logical block, it looks up the physical block and computes the scores of the tokens in it. The softmax covers the scores of all blocks together.

{{FIG:paged_attn|The kernel for the newest token, number 37. It reads the block table, then visits physical blocks 7, 1 and 3 in logical order. Each block gives the scores of its tokens. One softmax over all 37 scores and one weighted sum give the output.}}

A small example shows how. Three tokens have $$e^{\text{score}}$$ of 1, 2 and 1, stored as two blocks: [1, 2] and [1]. The total over **both** blocks is 4, so the weights are 0.25, 0.5 and 0.25. With the values 2, 4 and 8, the output is 0.25 × 2 + 0.5 × 4 + 0.25 × 8 = 4.5. One unbroken array gives the same.

As an equation, this is the attention of Part 2 with the sum cut into blocks:

$$
\text{output} = \sum_{j=0}^{m-1} \ \sum_{i \in \text{block } j} a_i \, v_i
$$

$$
a_i = \frac{e^{\,q \cdot k_i / \sqrt{d}}}{\sum_{\text{all } l} e^{\,q \cdot k_l / \sqrt{d}}}
$$

The newest token's query is $$q$$. Each token $$i$$ so far has a key $$k_i$$ and a value $$v_i$$, and $$d$$ is the length of a key. The weight $$a_i$$ says how much token $$i$$ matters. The outer sum visits the $$m$$ logical blocks, and the inner sum visits the tokens inside one block. The bottom of the fraction runs over all tokens, so a block has no softmax of its own.

On real tensors, the two ways differed by at most 0.00000015, which is rounding noise in 32-bit numbers. What did change is the reading: three lookups instead of one sweep.

<details>
<summary>Check that paged attention gives the same result</summary>

The script stores the keys and values of 37 tokens in a pool of 8 blocks, with the table [7, 1, 3]. Method 1 is blockwise attention, following the paper. Method 2 is PyTorch's built-in attention on one ordinary array.

```python
def paged_attention(q, pool_k, pool_v, block_table, n_tok):
    """Method 1: the paper's blockwise form. Visit blocks in logical order, look up each physical block."""
    scores, values = [], []
    for j, phys in enumerate(block_table):
        filled = min(B, n_tok - j * B)                  # the last block may be partly filled
        Kj = pool_k[phys, :filled]                      # (filled, d): one lookup, one block
        scores.append(Kj @ q / math.sqrt(d))            # q . k for the tokens of this block
        values.append(pool_v[phys, :filled])
    s = torch.cat(scores)
    a = torch.exp(s - s.max()); a = a / a.sum()          # softmax over all 37 tokens
    return a @ torch.cat(values)
```

A fast kernel does not need to keep all the scores first. It can add up the bottom of the fraction and the output while it goes from block to block, and divide at the end.

</details>

### Slower attention, a much larger batch

A book in loose pages, spread over several rooms, has the same words. But the index on the door and the walking take time. The paper measured this cost. Its attention kernel was **20 to 26% slower** than the one of FasterTransformer, a fast NVIDIA library that keeps the cache in one unbroken array.

<details>
<summary>See the evidence in the paper: Figure 18</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §7.1 · page 12
> [![Section 7.1, Kernel Microbenchmark, with extra overheads of accessing the block table, executing extra branches, 20 to 26 percent higher attention kernel latency, only affects the attention operator and significantly outperform FasterTransformer in end-to-end performance highlighted](/img/writings/llm-inference/p3-kernel-overhead.png)](/img/writings/llm-inference/p3-kernel-overhead.png)
> [![Figure 18a of the paper: kernel latency in microseconds against context lengths 64, 128 and 256, for vLLM and FasterTransformer at batch sizes 8 and 32](/img/writings/llm-inference/p3-figure18.png)](/img/writings/llm-inference/p3-figure18.png)
>
> **What it says:** the vLLM kernels have "extra overheads of accessing the block table, executing extra branches, and handling variable sequence lengths". This leads to "20–26% higher attention kernel latency" than FasterTransformer. The authors believe the overhead is small because it "only affects the attention operator", and vLLM still "significantly outperform[s] FasterTransformer in end-to-end performance".
>
> **What it means:**
>
> Read the left chart of Figure 18. The horizontal axis is the context length: how many earlier tokens each sequence attends to. The vertical axis is the time of one attention kernel call, in microseconds. Blue lines are vLLM, orange lines are FasterTransformer, at batch sizes 8 and 32. Every blue line sits a little above its orange partner: that gap is the 20 to 26%.
>
> The paper names three sources of the gap. "Accessing the block table" is the index on the front door. "Extra branches" are the checks a GPU thread must make, such as "is this the last block, and how full is it?". Branches are costly on a GPU, because threads that run in step must wait for each other when they take different paths. "Variable sequence lengths" means each request in the batch has a different number of blocks.
>
> The right chart, Figure 18b, is the block size study, which comes next.

</details>

So attention is slower. Why is the whole system still much faster? There are two reasons.

**First, attention is only part of a step.** A decode step also runs the large matrix multiplications of every layer, which read almost all of the model's weights. Paging does not touch that work.

$$
T_{\text{new}} = T_{\text{old}} \times (1 + a \times s)
$$

$$T$$ is the time of one step, $$a$$ is the share of it that is attention, and $$s$$ is how much slower attention gets. If attention is a quarter of the step and gets 26% slower, then $$1 + 0.25 \times 0.26 = 1.065$$. The step takes 6.5% longer. The quarter is an assumption for this example. The real share depends on the model, the batch and the context length.

**Second, paging buys a much larger batch.** In our simulation the same GPU fits about 415 requests instead of 48. Part 1 measured what batch size is worth. The timings on this page come from a small model, Qwen2.5-0.5B, on an Apple M5 Pro. There, going from 1 to 128 sequences gave 44 times more tokens per second, for a step only about 3 times slower.

{{SK:s3_price|In short: in our example, a step grows from 100 to 106.5 parts, because only attention gets slower. In return, the same memory holds about 415 requests instead of 48.}}

### How large should a block be?

A small block wastes little, but the kernel does more lookups for less data each time. A large block is the reverse. The authors tried sizes from 1 to 256. They found 16 "large enough to efficiently utilize the GPU" and small enough to waste little, so 16 became the default.

<details>
<summary>See the evidence in the paper: the block size study</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §7.2 · page 12
> [![The conclusion of the block size study, with the block size 16 is large enough to efficiently utilize the GPU and small enough to avoid significant internal fragmentation highlighted](/img/writings/llm-inference/p3-block-size.png)](/img/writings/llm-inference/p3-block-size.png)
>
> **What it says:** "the block size 16 is large enough to efficiently utilize the GPU and small enough to avoid significant internal fragmentation in most workloads". So 16 became vLLM's default.
>
> **What it means:**
>
> For short requests the trade is sharp. In the paper's Alpaca test, where many requests are shorter than a large block, sizes above 32 got much slower. A block of 128 tokens for a 40-token answer is mostly empty.

</details>

What would a larger block cost in memory? I ran the simulation again with the same 200,000 requests.

| Block size | Average empty slots, measured | Memory holding real tokens | Requests that fit |
|---|---|---|---|
| 1 | 0 | 100.0% | 418 |
| **16** | 7.5 | 99.2% | 415 |
| **64** | 31.5 | 96.8% | 404 |
| 256 | 126.9 | 88.2% | 369 |

With 64 tokens for each block, the memory still holds 404 requests, 3% fewer. In return there are four times fewer blocks to look up, count and name.

> [!NOTE] The default is now 64
> Since **v0.34.0** (November 2026), vLLM uses 64-token blocks by default. The [change](https://github.com/vllm-project/vllm/pull/63231) was made to reduce the bookkeeping for each block: block tables, the allocator and the names used by prefix caching. AMD GPUs keep 16, because their fast kernel supports only 16 and 32. `--block-size 16` gives the old behaviour. The examples on this page keep 16, because small blocks are easier to draw. Every equation works for both sizes.

<details>
<summary>The paper on the kernel: Figure 5, and how it keeps the cost low</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.1 · page 5
> [![Figure 5 of the paper: the query vector for forth points to three non-contiguous blocks of key and value vectors](/img/writings/llm-inference/p3-figure5.png)](/img/writings/llm-inference/p3-figure5.png)
> [![The text under Figure 5, with identifies and fetches different KV blocks separately and not contiguous on the physical memory highlighted](/img/writings/llm-inference/p3-kernel-fetch.png)](/img/writings/llm-inference/p3-kernel-fetch.png)
>
> **What it says:** the PagedAttention kernel "identifies and fetches different KV blocks separately". In Figure 5 the query of "forth" meets three blocks that are "not contiguous on the physical memory". The kernel multiplies the query with the keys of one block at a time, then with the values.
>
> **What it means:**
>
> Paging changes where the numbers sit, not what the model computes. Instead of "the next 37 rows of one array", the kernel reads "16 rows at block 7, then 16 rows at block 1, then 5 rows at block 3".

The authors merged the block lookup into the attention kernel itself.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §5.1 · page 9
> [![Kernel optimisation 2, Fusing block read and attention, with read KV cache according to the block table, attention operations on the fly and assign a GPU warp to read each block highlighted](/img/writings/llm-inference/p3-kernel-opt.png)](/img/writings/llm-inference/p3-kernel-opt.png)
>
> **What it says:** they adapted FasterTransformer's kernel "to read KV cache according to the block table and perform attention operations on the fly". To keep memory reads efficient, they "assign a GPU warp to read each block".
>
> **What it means:**
>
> "On the fly" means there is no separate step that first copies the scattered blocks into one array. That copy would read and write the whole cache once more, which is the most expensive thing a memory-bound step can do.
>
> A **warp** is a group of 32 GPU threads that run in step. If 32 threads read 32 neighbouring numbers together, the GPU serves them in as few wide memory reads as possible. One warp per block keeps each read inside one block, where the numbers are next to each other. Inside a block, the reads are as regular as in an ordinary array.

Today vLLM runs attention through several kernel libraries, and all of them read the cache through block tables.

</details>

## Continuous batching

So far the topic was memory. Now it is time: who runs in each **step**. A step is one forward pass, and it gives every sequence that is in decode one new token.

A large batch helps only while it stays full. The simple way to batch is **static**: gather 64 requests, run them together until all are finished, then take the next 64. But answers have very different lengths. A request that ends after 20 tokens leaves its slot empty, while the batch waits for one that runs to 2,000.

Think of a bus that takes on new passengers only after its last passenger has got off. Most seats ride empty for most of the trip. A better bus lets people off at every stop, and the next person in the queue takes the free seat. **Continuous batching** is that bus. It decides who is in the batch **at every step**.

{{SK:s3_bus|In short: the batch is a bus, and each step is a stop. A finished request gets off at once, and a waiting request takes its seat at the next step.}}

The Orca system introduced it (Yu et al., OSDI 2022), under the name *iteration-level scheduling*.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §2.3 · page 3
> [![The paragraph on fine-grained batching, with the iteration level, completed requests are removed from the batch and new ones are added, waiting for a single iteration and eliminate the need to pad highlighted](/img/papers/vllm/p2-fine-batching.png)](/img/papers/vllm/p2-fine-batching.png)
>
> **What it says:** these techniques "operate at the iteration level". "After each iteration, completed requests are removed from the batch, and new ones are added." A new request waits for "a single iteration", not for the whole batch.
>
> **What it means:**
>
> A step takes a few tens of milliseconds, so "wait one step" means a new request can start almost at once. It needs a free seat and free memory. With static batching it could wait many seconds for the longest answer ahead of it.
>
> The need "to pad" is a separate problem. Some systems fill short sequences with dummy tokens to make them equally long. GPU kernels that accept mixed lengths avoid that work.

{{SK:s3_seats|The same 32 answers on the same 8 seats. A dashed line is an empty seat. Top: the fifth seat is done after 112 steps, then waits until step 958. Bottom: a waiting answer takes a free seat at once. The work ends 1.8 times sooner here. A longer queue gains more, as the next section shows.}}

### Counting the steps

To compare the two, count steps. In this count, each token of an answer takes one step, and reading the prompts is left out. A static batch takes as many steps as its longest answer. So the total is the sum of the longest answers, one from each batch.

$$
\text{static steps} = \sum_{\text{batches}} \max_{i}\, L_i
$$

$$L_i$$ is the length of answer $$i$$ in tokens, $$\max$$ picks the longest one in a batch, and the sum goes over all batches.

Continuous batching has no such formula, because each seat has its own history. But it has a floor. Every token takes one seat for one step, so $$S$$ seats need at least all tokens divided by $$S$$, rounded up. And one answer cannot use two seats, so the longest answer is a floor too:

$$
\text{steps} \ge \max\left( \left\lceil \frac{1}{S} \sum_{i} L_i \right\rceil,\ \max_{i} L_i \right)
$$

Check both with four answers of 2, 8, 3 and 5 tokens on 2 seats. Static: the first batch takes max(2, 8) = 8 steps, the second takes max(3, 5) = 5, so 13 in total. Continuous: the first seat writes 2, then 3, then 5 tokens and stops at step 10, and the second writes 8. That is 10 steps. The floor is the larger of 18 ÷ 2 = 9 and 8, so 9.

Then I simulated 4,096 requests with realistic answer lengths, 378 tokens on average, served through 64 slots:

| | Steps to finish all requests | Slots doing useful work |
|---|---|---|
| static batching | 114,566 | 21% |
| continuous batching | 25,127 | 96% |
| the floor: all tokens ÷ 64 | 24,224 | 100% |

Same requests, same slots, and **78% fewer steps**, or 4.6 times fewer. The exact ratio depends on how uneven the answers are, and on how many wait in the queue. The last column is the share of all seats that wrote a token:

$$
\text{useful share} = \frac{\sum_i L_i}{S \times \text{steps}}
$$

The answers hold 1,550,295 tokens in total. For static batching that gives 1,550,295 ÷ (64 × 114,566) = 21%, and for continuous batching 96%.

This counts idle seats, not seconds. For real speed, Orca reported a **36.9x** throughput gain over NVIDIA FasterTransformer on GPT-3 175B "at the same level of latency."

Continuous batching works best with paging. Orca did it with slabs, but each request then held its longest possible size from the start. Slabs of many sizes that come and go also leave gaps. With blocks, a finished request returns its blocks to the pool, and the next one takes whichever blocks it needs.

In vLLM's current engine, called V1, the batch for each step is one long row of tokens. Every scheduled token from every request sits end to end, and the block tables keep the requests apart. No request is padded to the length of the longest one. `--max-num-seqs` still limits how many requests run at once. With CUDA graphs, the size of the whole batch can also be rounded up to a prepared shape. V1 became the default engine in v0.8 (2025), and since v0.11 it is the only one.

**That is the main idea, complete.** Small blocks let far more requests fit, and a batch that refills at every step keeps them all working. The sections below add what a busy server needs.

## Sharing blocks

Two block tables can point at **the same physical block**. Some requests ask for several answers to one prompt (parallel sampling). In the API that is a setting, such as `n=3`. Typing "give me three versions" only gives one long answer. Beam search, used in translation, keeps several candidate answers and extends the best ones. In both cases, the keys and values of the common start are the same, so they need to be stored only once.

Two students can share one textbook while both only read it. When one wants to write in the margin of page 12, they photocopy page 12 and write on the copy. The rest of the book stays shared. Operating systems use this trick too, and call it **copy-on-write**. To know which blocks are shared, vLLM keeps a **reference count** with each physical block: how many block tables point at it. A block is free only when its count reaches 0.

Here is the paper's design, with two samples of one 20-token prompt. The prompt fills block 7 and 4 slots of block 1. Both samples point at both blocks, so each block has a reference count of 2. Then each sample writes its own token 21 into block 1.

{{FIG:cow|Copy-on-write in three steps. 1: both samples share blocks 7 and 1. 2: sample 1 wants to write into block 1, which is shared, so vLLM copies it to block 3 and sample 1 writes there. 3: block 1 now has one user, so sample 2 writes into it directly.}}

Current vLLM gets most of this in another way. It runs each sample as a request of its own, and the samples find the prompt's full blocks by name, as the next section shows. In this example they share block 7, and each usually has its own copy of the 4 tokens in the last block.

How much memory does sharing save? With $$k$$ samples, a prompt of $$p$$ full blocks is stored once instead of $$k$$ times:

$$
\text{blocks saved} = (k - 1) \times p
$$

Take three samples of a prompt with 100 full blocks and a few tokens more. They save (3 − 1) × 100 = 200 blocks. For Llama 3.1 8B with 2 MiB blocks, that is 400 MiB.

So with sharing, the memory check must count each physical block once:

$$
\left| \bigcup_{i=1}^{N} P_i \right| \le K
$$

$$P_i$$ is the set of blocks in the table of request $$i$$, $$\bigcup$$ joins all the sets, and the bars count what is in them. In step 2 of the figure, the tables [7, 3] and [7, 1] have four entries, but only three different blocks.

In the paper's test with OPT-13B and the Alpaca data, sharing saved 6.1% to 9.8% of KV memory for parallel sampling. For beam search it saved 37.6% to 55.2%, because the candidates also share long stretches of their answers.

<details>
<summary>The same example in the paper: Figure 8 and the copy-on-write paragraph</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.4 · page 7
> [![Figure 8 of the paper: samples A1 and A2 share physical blocks 7 and 1; a copy-on-write arrow copies block 1 to block 3, and the reference count goes from 2 to 1](/img/writings/llm-inference/p3-figure8.png)](/img/writings/llm-inference/p3-figure8.png)
> [![The copy-on-write paragraph, with reference count of the corresponding physical block is greater than 1, allocates a new physical block, decreases the reference count to 1 and directly writes highlighted](/img/writings/llm-inference/p3-cow.png)](/img/writings/llm-inference/p3-cow.png)
>
> **What it says:** when sample A1 writes to its last block, vLLM sees that the block's "reference count ... is greater than 1". It "allocates a new physical block (physical block 3)", copies the data, and "decreases the reference count to 1". Then sample A2 "directly writes" into block 1.
>
> **What it means:**
>
> The figure is our example with the paper's words. The two samples share the prompt "Four score and seven years ago our", then write "fathers" and "mothers". Only the last, partly filled block of the prompt is ever copied. Full blocks are never written again, so they stay shared forever.

</details>

## Prefix caching: reuse across time

Blocks can also be shared **across time**. Many requests to one service start with the same long text: a system prompt with instructions, or one document with a different question each time. If a thousand users send requests that start with the same 2,000-token system prompt, why compute its keys and values a thousand times?

The paper already had this idea, but the operator had to name the shared prompts in advance. Today vLLM finds them by itself, with **automatic prefix caching**.

<details>
<summary>The paper's version: shared prompts that are stored in advance</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.4 · page 8
> [![The shared prefix paragraph, with store the KV cache of the prefix in advance, how OS handles shared library across processes and only needs to execute on the user's task input highlighted](/img/writings/llm-inference/p3-shared-prefix.png)](/img/writings/llm-inference/p3-shared-prefix.png)
>
> **What it says:** the service can "store the KV cache of the prefix in advance", "as how OS handles shared library across processes". A new request maps its first blocks to those cached blocks, and the prompt phase "only needs to execute on the user's task input".
>
> **What it means:**
>
> On a laptop, many programs use the same library of code. It is loaded into memory once, and every program's page table points at it. A shared prompt prefix is the same: its blocks are computed once, and every request's block table points at them.

</details>

### A name for each block

How does vLLM find a match without being told? It gives every **full** block a name, a short code such as `9266d336`. The name comes from the tokens in the block and from the name of the block before it.

$$
h_{-1} = \text{a start value}
$$

$$
h_i = H\left(h_{i-1},\ T_i,\ E_i\right)
$$

$$h_i$$ is the name of block $$i$$, and the first block has $$i = 0$$. $$T_i$$ is the list of tokens in the block. $$E_i$$ holds extra values, such as the ID of a fine-tuned adapter, and it is empty in our example. $$H$$ is a hash function: it turns any input into a short code, and different inputs almost always give different codes. Each name depends on the one before it, so $$h_i$$ stands for the whole text up to the end of block $$i$$.

When a request arrives, vLLM computes the names of its full blocks, in order, and looks each one up. It stops at the first miss.

{{FIG:prefix_hash|Three requests, each with three full blocks. Request 2 has the same first 32 tokens as request 1, so its first two block names match and those blocks are reused. Request 3 differs only in its first token, so every one of its names differs and nothing is reused.}}

Request 2 has 49 tokens, and its first 32 are found. They fill two blocks, so only 17 tokens are left to compute.

Now suppose a prompt has 48 tokens and **all** of them are found. There is one catch. The cache stores keys and values, but the first word of the answer needs the model's output for the last prompt token. So at least that token must run again. Only whole blocks are reused, so the engine reuses 32 tokens and computes the last 16 again.

The rule: reuse as many matching blocks as possible, but leave at least one token to compute.

$$
n_{\text{prefill}} = n - B \times \min\left(m, \left\lfloor \frac{n-1}{B} \right\rfloor\right)
$$

$$n$$ is the length of the prompt and $$m$$ is the number of blocks that were found. The second term in the $$\min$$ is the number of full blocks before the last token. For the two prompts: 49 − 16 × min(2, 3) = 17, and 48 − 16 × min(3, 2) = 16.

Request 3 shows why the name must include the block before it. Its second block has the same 16 tokens as request 1's second block. But the keys and values of a token depend on every token before it, so they are different. Reusing that block would give wrong answers, and the chained name prevents it.

### What it saves

[Part 5](llm-inference-5-sglang-vs-vllm.md) measures the reuse on our small model, for a 2,048-token system prompt followed by a 64-token question:

| | Time to first token |
|---|---|
| full prefill of prompt + question | 100.4 ms |
| system prompt reused from cache, prefill only the question | **13.2 ms** |

That is **7.6 times faster**, and the output scores of the two runs are identical. It is the same arithmetic, done once instead of twice. Prefix caching saves only this first wait. If most of the time goes into writing a long answer, the total changes little.

{{SK:s3_prefix|In short: the keys and values of the common start are computed once. Request 2 still uses them in attention, but it computes new ones only for its question.}}

What happens to cached blocks when memory gets tight? When a request finishes, its blocks go to the free pool but keep their names and contents. If a new request matches them, they come back out of the pool. If the pool needs a block, it takes the one used least recently. So the cache costs no memory that anyone else needs.

> [!NOTE] In the engine today
> Automatic prefix caching is **on by default**. The hash is SHA-256, and it also takes in extra values, such as the ID of a [LoRA adapter](llm-inference-6-serving-in-production.md#many-fine-tunes-one-base-model-multi-lora-serving). For a model like Llama, matching works in whole blocks. With the new 64-token blocks, a shared start of 50 tokens is therefore never reused.

## Chunked prefill

Continuous batching lets a new request join at the next step. But the prefill of a long prompt is one large step. Say 16 users are reading streamed answers, and a new user sends an 8,192-token document. Without care, that prefill runs as one step, and **every streaming user freezes** until it is done.

A fair supermarket till would serve a few items of a full trolley, then a quick customer, then a few more items. **Chunked prefill** does the same. It cuts the long prompt into slices and adds one slice to each step, next to the normal decodes.

{{SK:s3_chunks|In short: a long prompt gives way in small slices, so the text of the other 16 users keeps coming. The times are estimates from measured step costs.}}

Each step now does two jobs: one token for every running user, and one slice of the prompt. The longest pause is one such step. The long prompt must wait for all of them.

$$
t_{\text{pause}} \approx t_{\text{decode}} + t_{\text{prefill}}(C)
$$

$$
t_{\text{first token}} \approx \left\lceil \frac{P}{C} \right\rceil \times t_{\text{pause}}
$$

$$P$$ is the length of the prompt, $$C$$ is the size of a slice, and $$\lceil P / C \rceil$$ is the number of steps. $$t_{\text{pause}}$$ is the longest pause of the running users, and $$t_{\text{first token}}$$ is the wait of the long prompt. $$t_{\text{decode}}$$ is the time of the running users' part of the step, and $$t_{\text{prefill}}(C)$$ is the time to read one slice. Part 1 measured both on the small model. Sixteen decodes took 12.8 ms, a 512-token prefill 27.4 ms, and an 8,192-token prefill 450.5 ms.

With $$C = 512$$ the longest pause is 12.8 + 27.4 = 40.2 ms. The prompt needs 8,192 ÷ 512 = 16 steps, so its first token comes after 16 × 40.2 = 643 ms. Without slices, there is one step of 12.8 + 450.5 = 463 ms, and everyone waits for it.

| | Longest pause for streaming users | Long prompt's first token |
|---|---|---|
| no chunking | 463 ms | 463 ms |
| 512-token chunks | **40 ms** | 643 ms |

These are estimates built by adding measured step costs, not a measured mixed batch. They also treat all steps as equal, and real steps differ. Later slices cost more, because they attend to the slices before them. But a mixed step reads the weights once for both jobs, so it can cost less than the sum. In general, each step $$j$$ has its own time $$t_j$$, and there are $$J$$ of them:

$$
t_{\text{first token}} \approx \sum_{j=1}^{J} t_j
$$

$$
t_{\text{pause}} = \max_{j}\, t_j
$$

> [!PAPER] Agrawal et al. (2024), Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve · §1 · page 2
> [![Sarathi-Serve's two key ideas, with chunked-prefills, stall-free and without pausing ongoing decodes highlighted](/img/writings/llm-inference/p3-sarathi-chunk.png)](/img/writings/llm-inference/p3-sarathi-chunk.png)
>
> **What it says:** "chunked-prefills" split a prefill "into equal compute-sized chunks" over several steps. "Stall-free" scheduling lets "new requests to join a running batch without pausing ongoing decodes".
>
> **What it means:**
>
> Chunking makes the prefill small enough to fit in a step, next to the decodes. The decodes still slow down. In our estimate the gap between two tokens grows from 12.8 to 40.2 ms, but nobody waits 463 ms.
>
> Sarathi-Serve reported up to **2.6x** higher serving capacity than the vLLM of that time, for Mistral-7B on one A100 GPU. Later, vLLM adopted the same approach.

In vLLM V1, chunked prefill is **on by default**. Each step has a **token budget**, set by `--max-num-batched-tokens`. The scheduler plans the running requests first, then fills the rest of the budget with prefill slices. With a budget of 2,048 and 16 running answers, a slice can have up to 2,048 − 16 = 2,032 tokens. Our 8,192-token prompt then takes four slices of 2,032 and a last one of only 64. A smaller budget gives smoother streams, and a larger one gives a faster first token.

## When memory runs out anyway

Paging makes memory go much further, but a GPU can still fill up. Many long answers can grow at once, and each one needs a new block every 16 tokens. When a running request needs a block and the pool is empty, something must give way. The scheduler **preempts** a request: it stops it, takes all of its blocks back, and puts it back in the queue.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.5 · page 8
> [![The start of section 4.5, with output lengths are not known a priori and can run out of the GPU's physical blocks highlighted](/img/writings/llm-inference/p3-preempt.png)](/img/writings/llm-inference/p3-preempt.png)
>
> **What it says:** "output lengths are not known a priori", so as requests grow, vLLM "can run out of the GPU's physical blocks to store the newly generated KV cache".
>
> **What it means:**
>
> This is the price of not reserving. A slab system knows at admission that a request will fit to the end. A paged system admits requests on the bet that they will not all grow long at once. Usually the bet is right, and that is why it fits so many more. Sometimes it is wrong, and then it needs a plan.
>
> The plan has two rules. The request that arrived last gives way first, so that early requests always make progress. And a request gives up all its blocks at once, never some of them, because attention needs every block of a sequence in every step.

There are two ways to take the blocks back.

- **Swap**: copy the blocks to CPU memory, and copy them back when the request runs again. This is the operating system's classic method, which moves pages to disk.
- **Recompute**: drop the blocks. When the request runs again, join its prompt **and** the tokens it already wrote into one new prompt. Then prefill all of it. With prefix caching, blocks that nobody has overwritten yet are found again and skipped.

{{FIG:preempt|When GPU memory is full, the newest request gives way. Swap copies its blocks to CPU memory and back later. Recompute frees them and rebuilds them later with one prefill over the prompt and the tokens written so far.}}

What does each cost? Swapping moves the whole cache of the request twice, out and back. Recomputing reads the whole text once more.

$$
t_{\text{swap}} \ge \frac{2 \, n \, b}{W}
$$

$$
t_{\text{recompute}} \approx t_{\text{prefill}}(n)
$$

$$n$$ is the number of tokens in the cache, and $$b$$ is the size of one token's keys and values. $$W$$ is the speed of the link between GPU and CPU memory. Take 4,096 tokens of Llama 3.1 8B, which is 512 MiB. A PCIe Gen5 x16 link carries at most about 64 GB/s in each direction. So the two copies take at least 2 × 0.537 ÷ 64 = 0.017 s, or 17 ms.

But small pieces make the link slower than its peak. An early vLLM (v0.2) copied the keys and the values of each layer separately. That is 256 blocks × 32 layers × 2 = 16,384 pieces of 32 KiB for each trip.

Recomputing sounds wasteful, but on our small model, writing 1,024 tokens takes about 1,024 × 10 ms = 10 s of decode steps. One prefill over 1,024 tokens takes 47.9 ms (both from Part 1). The slow part is never done again. The equation is the worst case, with nothing left in the prefix cache.

The paper compared the two. Recomputing took about 40 ms at every block size. Swapping took far longer with tiny blocks, about the same at 16, and a little less above that. For block sizes from 16 to 64, the two gave "comparable end-to-end performance".

<details>
<summary>The paper on swapping and recomputation</summary>

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §4.5 · page 8
> [![The paragraphs on swapping and recomputation, with we copy evicted blocks to the CPU memory, recompute the KV, concatenated with the original user prompt as a new and one prompt phase iteration highlighted](/img/writings/llm-inference/p3-swap-recompute.png)](/img/writings/llm-inference/p3-swap-recompute.png)
>
> **What it says:** for swapping, "we copy evicted blocks to the CPU memory". For recomputation, the tokens generated so far are "concatenated with the original user prompt as a new prompt", and their KV cache "can be generated in one prompt phase iteration".
>
> **What it means:**
>
> Writing those tokens took many slow decode steps. Rebuilding their keys and values takes one prefill, which handles many tokens in one pass.

> [!PAPER] Kwon et al. (2023), Efficient Memory Management for Large Language Model Serving with PagedAttention · §7.3 · page 13
> [![The comparison of swapping and recomputation, with swapping incurs excessive overhead with small block sizes, never higher than 20% of swapping's latency and comparable end-to-end highlighted](/img/writings/llm-inference/p3-swap-vs-recompute.png)](/img/writings/llm-inference/p3-swap-vs-recompute.png)
>
> **What it says:** "swapping incurs excessive overhead with small block sizes". Recomputation's overhead is "never higher than 20% of swapping's latency". For block sizes from 16 to 64, the two give "comparable end-to-end performance".
>
> **What it means:**
>
> Small blocks hurt swapping because each block is a separate small copy, and the CPU-GPU link is efficient only for large copies. Recomputation does not care about the block size, because it never reads the old blocks. It rebuilds the keys and values from the tokens.
>
> The "20%" does not match the paper's own chart. In Figure 19, recomputing takes about 40 ms at every size, and swapping falls from about 137 ms to about 33 ms. So read the chart, not the percentage. Later engines chose recomputation, which needs no CPU memory and no copies.

</details>

In vLLM V1 the default is **recompute**. The docs say it "has lower overhead in the V1 architecture". The engine also tries to avoid the problem. Before it admits a new request, it checks that the whole prompt fits in the free blocks, not only the first slice. Copying to CPU memory still exists, but for another job. With `--kv-offloading-size`, the CPU's memory becomes a second, larger home for cached blocks.

Preemption is a warning sign in production. If the logs show it often, the server is short of KV memory, and the [settings below](#the-settings-that-matter) help.

## The whole engine, in one loop

Every idea so far fits into one short loop that runs once for each step.

1. **Plan.** First come the running requests that need their next token, then slices of waiting prompts, within the token budget. Look up each new prompt's full blocks by name before taking new ones. If a waiting request does not fit, it stays in the queue. If a running request needs a block and none is free, preempt another one, normally the newest.
2. **Run.** Lay every scheduled token end to end in one batch, with each request's block table, and run the model once. The attention kernel reads and writes blocks through the tables.
3. **Tidy up.** Append each new token to its request. Return the blocks of finished requests to the free pool, with their names kept for the prefix cache. Then loop.

{{SK:s3_loop|In short: every step plans a mix of short decodes and prompt slices, runs the model once, and gives freed blocks to the next request.}}

Planning takes CPU time, and the GPU must not wait for it. So current versions plan the next step while the GPU still runs this one, called asynchronous scheduling. [Part 5](llm-inference-5-sglang-vs-vllm.md) shows what that saves.

## Running vLLM yourself

All of this happens inside one command. You need vLLM and an NVIDIA GPU with enough memory. The weights take 16 GB, and one request of the full 131,072 tokens takes 17 GB more. Llama 3.1 is a gated model: accept its terms on Hugging Face first, then log in with `hf auth login`. This starts a server:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct
```

The server downloads the weights and loads them onto the GPU. Then it answers requests on port 8000, in the same format as the OpenAI API. Settings go on the same line. For example, this asks for shorter requests and an FP8 cache. FP8 stores keys and values with less precision, which can change the answers. So [compare the quality](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/) on your own prompts first:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 8192 \
  --kv-cache-dtype fp8
```

### The two lines to look for at startup

Before the server accepts its first request, it prints a long log. Two lines in it tell you how big the KV cache is. In vLLM v0.32.0 their format is:

```text
Available KV cache memory: %s GiB
GPU KV cache size: %s tokens, Maximum concurrency for %s tokens per request: %.2fx
```

The first line is the memory that became KV blocks. The second line turns it into tokens. "Maximum concurrency" is how many requests of the full `--max-model-len` could have their whole cache in memory at the same time. Real requests are usually shorter, so more of them fit.

### Computing those lines yourself

> [!NOTE] Newer versions measure instead
> Since v0.34.0, vLLM on NVIDIA and AMD GPUs sizes the cache from the memory that is really free after warm-up. The [release notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) advise you to leave `--gpu-memory-utilization` out. Lower it when other work needs GPU memory that vLLM cannot see at startup.

You can still estimate both lines by hand. We use v0.32.0, so that every assumption is visible. Two equations are enough, with the [size formula of Part 2](llm-inference-2-kv-cache.md#what-exactly-is-stored) for $$b$$.

$$
\text{blocks} = \left\lfloor \frac{u \times M - W - A}{B \times b} \right\rfloor
$$

$$
\text{concurrency} = \frac{\text{blocks}}{\lceil L / B \rceil}
$$

$$M$$ is the GPU's memory, and $$u$$ is the share of it that vLLM may use (`--gpu-memory-utilization`). $$W$$ is the size of the weights, and $$A$$ is the working memory. The bottom of the first fraction is the size of one block. $$L$$ is the longest request that you allow.

We have no NVIDIA GPU for this series, so the numbers below are **computed, not measured**. They follow the formulas of vLLM v0.32.0, for Llama 3.1 8B on one 80 GB H100.

1. **What vLLM may use.** 80 GB × 0.92 = 73.60 GB.
2. **What is left for the cache.** Take away the weights, 16.06 GB, and the working memory. vLLM measures the working memory in a test run at startup. We assume 4 GB. That leaves 53.54 GB, which the log shows as 49.86 GiB.
3. **Blocks.** One block of 16 tokens is 2 MiB. Take care with the units: GB counts in thousands, and MiB in 1,024s. So 53,540,000,000 ÷ 2,097,152 = 25,529 blocks, which is 408,464 tokens.
4. **Concurrency.** Llama 3.1 8B allows 131,072 tokens by default. One request that long needs 8,192 blocks, and 25,529 ÷ 8,192 = 3.12. The log shows this ratio.

{{FIG:startup_math|The startup arithmetic, computed for Llama 3.1 8B on one H100 with vLLM v0.32.0's formulas. 73.60 GB may be used, 53.54 GB is left after the weights and the working memory, which is 25,529 blocks or 408,464 tokens.}}

A ratio of 3.12 does not mean that a part of a request fits. The number of full-length requests is rounded down:

$$
N_{\text{full}} = \left\lfloor \frac{K}{\lceil L / B \rceil} \right\rfloor
$$

$$K$$ is the number of blocks. Here three requests can reach the full length together, and 953 blocks are left for shorter ones.

With `--max-model-len 8192`, the cache is the same size, but each full request needs only 512 blocks, so the concurrency becomes 49.86x. With `--kv-cache-dtype fp8`, each block is 1 MiB, and the cache doubles to 816,944 tokens. The simulation earlier on this page kept 90% of memory, so its budget was a little smaller.

> [!TIP] See it on a real GPU
> [Part 8](llm-inference-8-vllm-on-colab.md) runs these steps on a free Colab T4 with a notebook you can open yourself. There the hand arithmetic predicted 313,824 tokens, and the real log said 313,920. The same page loads the server until latency breaks, turns prefix caching off and on, and forces preemption.

### The settings that matter

Most of these ideas are on by default. These are the settings people tune most often.

| Flag | What it controls |
|---|---|
| `--gpu-memory-utilization` | Share of GPU memory vLLM may use. The default was 0.90 up to v0.19 and 0.92 up to v0.33. Since v0.34, vLLM measures the free memory itself. What the weights and working memory do not need becomes KV blocks. |
| `--max-model-len` | Longest prompt + answer allowed. A lower value means less memory for each request in the worst case. |
| `--max-num-seqs` | Most sequences in one step. |
| `--max-num-batched-tokens` | Token budget for each step. Smaller: smoother streaming. Larger: faster first token. |
| `--block-size` | Tokens in each KV block: 16 by default up to v0.33, 64 since v0.34. |
| `--kv-cache-dtype` | Store the cache in `fp8` to fit about twice as many tokens (Part 2). |
| `--enable-prefix-caching` | Reuse cached blocks across requests (on by default). |

Names and defaults change between releases, so check them against the version you run (`vllm serve --help`).

### Watching the ideas at work: the metrics

A running server publishes numbers at `http://localhost:8000/metrics`, in the text format of Prometheus, a common monitoring tool. Three questions cover the ideas of this page.

**Are requests waiting?**

- `vllm:num_requests_waiting` is the queue. It should be near 0 most of the time. If it grows, the server cannot keep up.
- `vllm:num_requests_running` is the current batch. If it is low while requests wait, look at the memory and at `--max-num-seqs`.
- `vllm:time_to_first_token_seconds` shows what the queue and long prefills cost the user.

**Is the cache full?**

- `vllm:kv_cache_usage_perc` is the share of blocks in use, and 1 means 100%. High is fine. Stuck near 1 with a growing queue is not.
- `vllm:num_preemptions` counts requests that lost their blocks. If it rises fast, the cache is too small for the load.
- `vllm:prefix_cache_hits` and `vllm:prefix_cache_queries` count prompt tokens. Divide them to see how much the prefix cache finds.

Counters like the last three only go up, until the server restarts. To see recent traffic, divide the rates over the same time window. Prometheus adds `_total` to a counter's name:

```text
sum(rate(vllm:prefix_cache_hits_total[5m]))
/
sum(rate(vllm:prefix_cache_queries_total[5m]))
```

**Do users see pauses?**

- `vllm:inter_token_latency_seconds` records each gap between two tokens. Spikes come from long prefills or a batch that is too large.
- `vllm:request_time_per_output_token_seconds` keeps one average for each request (TPOT). It can hide a stall: gaps of 10, 10 and 100 ms become one entry of 40 ms.

The server also prints a short summary to its log every 10 seconds by default. [Part 6](llm-inference-6-serving-in-production.md#what-breaks-in-production) turns these metrics into a dashboard and alerts.

## Beyond one GPU

A model too large for one GPU is split across several. The most common split is [tensor parallelism](llm-inference-7-beyond-one-gpu.md#tensor-parallelism-split-every-layer): every GPU computes its own part of every layer. For attention, each GPU takes some of the heads.

How do blocks work then? Every GPU processes the same tokens, so every GPU needs the same block positions. The scheduler keeps **one** block table for each request. In each step it sends the new entries to all GPUs. Block 7 means the same thing on every GPU. Each GPU stores only the keys and values of its own heads in its copy of block 7.

{{FIG:tp_blocks|Tensor parallelism on two GPUs. The scheduler keeps one block table for each request. Both GPUs use the same block numbers, and each stores the keys and values of its own four KV heads.}}

{{SCENE:block|One block of Llama 3.1 8B, opened up. Left to right: 8 heads. Bottom to top: 16 tokens. Front to back: 32 layers. On two GPUs it splits between the heads. Both halves keep the same number, so one block table is enough for both.}}

Two more ideas build on this engine. The first gives **prefill and decode their own GPUs** and moves the KV cache from one to the other. DistServe (Zhong et al., OSDI 2024) showed that this can serve up to 7.4x more requests, or meet 12.6x tighter latency targets. [Part 7](llm-inference-7-beyond-one-gpu.md#disaggregated-prefill-and-decode) covers it in depth.

The second is **speculative decoding**. Part 1 measured that processing 16 tokens costs about the same as processing one (10.8 ms against 10.0 ms). So a cheap helper can guess the next few tokens, and the big model checks them all in one pass. That is [Part 4](llm-inference-4-speculative-decoding.md).

## Summary

| Idea | The problem | The fix | What we measured or simulated |
|---|---|---|---|
| PagedAttention | reserved memory sits empty | small blocks, allocated on demand | 48 to about 415 requests at once |
| continuous batching | slots idle behind the slowest request | refill slots every step | 4.6x fewer steps |
| sharing blocks | parallel samples store one prompt many times | point at the same blocks, copy on write | (paper) 6.1% to 55.2% less KV memory |
| prefix caching | the same prompt prefilled again and again | reuse blocks by name (hash) | first token 100 ms to 13 ms |
| chunked prefill | long prompts freeze streaming users | slice prompts into each step | worst pause 463 ms to 40 ms (estimate) |

> [!TAKEAWAYS]
> - Decode is limited by memory. So vLLM fits as many sequences as possible into memory, and keeps every step full.
> - The waste of a request is at most $$B - 1$$ slots, and gaps between requests cannot form. The price was a 20 to 26% slower attention kernel in the paper.
> - On a running server, watch three things: how full the cache is, how many requests wait, and how long users wait between tokens. They tell you which part needs attention.

<details>
<summary>The simulations and the small checks: p3_paging.py</summary>

The script `code/writings/llm-inference/p3_paging.py` reproduces the simulations of this page and the small examples. Here are the two simulations.

```python
"""KV allocation policies and static vs continuous batching (pure Python + numpy)."""
import heapq, math
import numpy as np

rng = np.random.default_rng(42)

# ---- how much KV memory each policy wastes (Llama 3.1 8B on one 80 GB GPU)
PER_TOKEN = 2 * 32 * 8 * 128 * 2                    # 128 KiB, from the config
BUDGET = 0.9 * 80e9 - 8.03e9 * 2 - 4e9              # 90% of memory, minus weights and ~4 GB working memory
N, MAX_LEN, MAX_TOKENS, BLOCK = 200_000, 8192, 2048, 16
prompt = np.clip(rng.lognormal(math.log(512), 0.9, N), 16, 6000).astype(int)
output = np.clip(rng.lognormal(math.log(256), 0.9, N), 8, MAX_TOKENS).astype(int)
now = prompt + (rng.uniform(0, 1, N) * output).astype(int)   # a random moment in each request's life

policies = {
    "reserve max length": np.full(N, MAX_LEN),
    "reserve prompt + max_tokens": prompt + MAX_TOKENS,
    "reserve exact final length": prompt + output,
    "paged, 16-token blocks": np.ceil(now / BLOCK).astype(int) * BLOCK,
}
for name, reserved in policies.items():
    print(f"{name:28s} useful {now.sum() / reserved.sum():6.1%}   fits {BUDGET / (reserved.mean() * PER_TOKEN):5.0f} requests")

# ---- static vs continuous batching: 4,096 requests, 64 slots
SLOTS = 64
lens = np.clip(rng.lognormal(math.log(256), 0.9, 4096), 8, 2048).astype(int)
static = sum(lens[i:i + SLOTS].max() for i in range(0, len(lens), SLOTS))
free = [0] * SLOTS
for L in lens:
    heapq.heappush(free, heapq.heappop(free) + L)
continuous = max(free)
print(f"static {static:,} steps, continuous {continuous:,} steps, {static / continuous:.1f}x")
```

Its output, with the small examples from this page:

```text
== 1. How much reserved KV memory holds real tokens (simulation, Llama 3.1 8B, one 80 GB GPU)
reserve max length           useful  11.6%   fits    48 requests
reserve prompt + max_tokens  useful  33.7%   fits   141 requests
reserve exact final length   useful  83.5%   fits   349 requests
paged, 16-token blocks       useful  99.2%   fits   415 requests
paged: mean empty slots in the last block 7.5 (always 0 to 15)

== 2. Static vs continuous batching (simulation, 4,096 requests, 64 slots)
static 114,566 steps, useful 21%
continuous 25,127 steps, useful 96%
ratio 4.6x

== 3. One request of 37 tokens: a 2,048-slot reservation vs 16-token blocks
contiguous: reserved 2,048 slots, used 37, empty 2,011 (1.8% used)
paged: 3 blocks x 16 = 48 slots, used 37, empty 11 (77.1% used)
Llama 3.1 8B, 128 KiB per token: contiguous holds 256 MiB, paged holds 6 MiB, one 16-token block is 2 MiB
KV memory in the simulation's budget: 51.94 GB = 24,766 blocks of 16 tokens
worst case for paged: 15 empty slots in the last block; best case: 0
if the request will end at 300 tokens: of the 2,011 empty slots now, 263 are reserved slots (filled later) and 1,748 are internal fragmentation (never filled)
at the end, contiguous: 1,748 slots never used (14.6% used); paged: 19 blocks = 304 slots, 4 never used (98.7% used)

== 4. A request with a 30-token prompt grows to 50 tokens (block size 16)
tokens 30: block table [7, 1], last block filled 14/16, empty slots  2
tokens 31: block table [7, 1], last block filled 15/16, empty slots  1
tokens 32: block table [7, 1], last block filled 16/16, empty slots  0
tokens 33: block table [7, 1, 3], last block filled  1/16, empty slots 15
tokens 48: block table [7, 1, 3], last block filled 16/16, empty slots  0
tokens 49: block table [7, 1, 3, 12], last block filled  1/16, empty slots 15
tokens 50: block table [7, 1, 3, 12], last block filled  2/16, empty slots 14
new block at token: 1 -> 7, 17 -> 1, 33 -> 3, 49 -> 12

== 5. External fragmentation: 16 slots of memory, three requests finished, one new request
memory AAAA..BBB...CC..  free slots 7, free gaps [2, 3, 2], largest gap 3
a new request needs 6 slots in one piece: fits contiguously? False
with blocks of 2 slots: free blocks 3, the request needs 3: fits? True

== 6. Attention read block by block through a block table equals ordinary attention (CPU, FP32)
block table [7, 1, 3], 37 tokens, block size 16
Method 1 (blocks through the table) vs Method 2 (PyTorch on one contiguous array): max difference 1.5e-07
block lookups for this token: 3; contiguous reads: 1

== 7. Copy-on-write: two samples of one 20-token prompt (block size 16)
after prefill: tables {'sample 1': [7, 1], 'sample 2': [7, 1]}, ref counts {7: 2, 1: 2}, blocks stored 2 (without sharing: 4)
sample 1 writes token 21: block 1 is shared (ref 2), copy it to block 3, ref of 1 -> 1
sample 2 writes token 21: block 1 has ref 1, write in place
now: tables {'sample 1': [7, 3], 'sample 2': [7, 1]}, ref counts {7: 2, 1: 1, 3: 1}, blocks stored 3

== 8. Prefix caching: each full block is named by a hash of its tokens and of the block before it
request 1: 50 tokens, full-block hashes ['9266d336', 'e9d16e46', 'df7fc873'], reused from cache 0 blocks = 0 tokens, prefill 50 tokens
request 2: 49 tokens, full-block hashes ['9266d336', 'e9d16e46', '3953b78c'], reused from cache 2 blocks = 32 tokens, prefill 17 tokens
request 3: 50 tokens, full-block hashes ['5b33b966', '255d9ee6', '9925b8e7'], reused from cache 0 blocks = 0 tokens, prefill 50 tokens

== 9. Block size: the same 200,000 requests as in 1
block size   1: useful 100.0%, fits  418 requests, mean empty slots   0.0 (B-1)/2 = 0.0
block size  16: useful  99.2%, fits  415 requests, mean empty slots   7.5 (B-1)/2 = 7.5
block size  64: useful  96.8%, fits  404 requests, mean empty slots  31.5 (B-1)/2 = 31.5
block size 256: useful  88.2%, fits  369 requests, mean empty slots 126.9 (B-1)/2 = 127.5
mean tokens held by a request: 948

== 10. Batching: the tokens behind the steps
4,096 answers hold 1,550,295 tokens; / 64 slots = 24,224 whole steps at least; mean answer 378 tokens
first 32 answers on 8 slots: [234, 255, 255, 958, 112, 280, 905, 137, 325, 61, 101, 291, 109, 350, 275, 15, 25, 969, 1789, 944, 342, 777, 180, 206, 765, 356, 279, 66, 633, 444, 99, 312]
static 3,862 steps, useful 42%; continuous 2,153 steps, useful 75%; ratio 1.8x

== 11. Two limits of simulation 1
real groups of 415 requests against 24,766 blocks: 245 of 481 groups need more
each step counted once: reserve max length             8,192 slots, fits   48 requests
each step counted once: reserve prompt + max_tokens    2,807 slots, fits  141 requests
each step counted once: reserve exact final length     1,489 slots, fits  266 requests
each step counted once: paged, 16-token blocks         1,131 slots, fits  350 requests

== 12. Small arithmetic
pool: 24,766 blocks = 396,256 slots; / 955.8 slots for each request = 414.6 requests
steps: 78% fewer; seat time used: static 21.1%, continuous 96.4%
startup: 53,540,000,000 bytes / 2,097,152 = 25,529 blocks; 3 full requests of 8,192 blocks, 953 blocks left
8,192-token prompt, budget 2,048 with 16 running answers: 4 slices of 2,032 and one of 64
tables [7, 3] and [7, 1]: 4 entries, 3 blocks
one block of Llama 3.1 8B: 512 bytes for one token in one head of one layer x 8 heads x 16 tokens = 64 KiB for one layer, x 32 layers = 2 MiB; with 4 heads on each of 2 GPUs 1 MiB on each
slices of 512 tokens: pause 12.8 + 27.4 = 40.2 ms, 8,192 / 512 = 16 steps, 643 ms; one step 12.8 + 450.5 = 463 ms (times from Part 1)

== 13. The small memory of the 3D scene
slabs: 4 requests start at once in 64 blocks (13% holds tokens); all done after 186 steps; most blocks in use 64
pages: 12 requests start at once in 33 blocks (82% holds tokens); all done after 90 steps; most blocks in use 55
```

</details>

<details>
<summary>The startup arithmetic: p3_vllm_startup.py</summary>

The script `code/writings/llm-inference/p3_vllm_startup.py` works out the two startup lines with vLLM v0.32.0's formulas. It runs no model and needs no GPU. Its output:

```text
1. vLLM may use 0.92 x 80 GB = 73.60 GB
2. minus weights 16.06 GB and working memory 4 GB = 53.54 GB for the KV cache
   log line: Available KV cache memory: 49.86 GiB

--kv-cache-dtype auto (BF16): one block = 65,536 bytes per layer x 32 layers = 2 MiB
3. blocks = 53.54 GB / 2 MiB = 25,529 blocks = 408,464 tokens
4. --max-model-len 131,072: 8,192 blocks per request -> log line: GPU KV cache size: 408,464 tokens, Maximum concurrency for 131,072 tokens per request: 3.12x
4. --max-model-len 8,192: 512 blocks per request -> log line: GPU KV cache size: 408,464 tokens, Maximum concurrency for 8,192 tokens per request: 49.86x
   requests of 1,024 tokens (prompt + answer): 398 fit at once
   requests of 4,096 tokens (prompt + answer): 99 fit at once

--kv-cache-dtype fp8: one block = 32,768 bytes per layer x 32 layers = 1 MiB
3. blocks = 53.54 GB / 1 MiB = 51,059 blocks = 816,944 tokens
4. --max-model-len 131,072: 8,192 blocks per request -> log line: GPU KV cache size: 816,944 tokens, Maximum concurrency for 131,072 tokens per request: 6.23x
4. --max-model-len 8,192: 512 blocks per request -> log line: GPU KV cache size: 816,944 tokens, Maximum concurrency for 8,192 tokens per request: 99.72x
   requests of 1,024 tokens (prompt + answer): 797 fit at once
   requests of 4,096 tokens (prompt + answer): 199 fit at once
```

</details>

<details>
<summary>Research notes: what changed in vLLM since the paper</summary>

The paper describes vLLM as of 2023. The new block size, chunked prefill and preemption are described above. Two more parts changed.

- **Prefix caching** went from provider-declared prefixes to automatic matching by chained block hashes, on by default. The hash also includes extra values, such as a LoRA adapter ID or a cache salt. Two requests then never share blocks that only look the same.
- **Attention kernels** come from several libraries, which all read the cache through block tables. The paper's own kernel was the first of them.

The paper's footnote 1 adds a detail. A block can hold the keys and values of all layers together, or each layer can have its own blocks and block tables. The authors report no performance difference and chose separate blocks for each layer. That is why this page talks about "a block" as 16 tokens across layers: it is the same total memory either way.

</details>

## References

1. W. Kwon et al. [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180). SOSP 2023.
2. G.-I. Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022.
3. A. Agrawal et al. [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310). OSDI 2024.
4. Y. Zhong et al. [*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*](https://arxiv.org/abs/2401.09670). OSDI 2024.
5. vLLM documentation: [Optimization and tuning](https://docs.vllm.ai/en/stable/configuration/optimization/), [Engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/), [Automatic prefix caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/).
6. vLLM source, v0.32.0: [cache configuration](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/config/cache.py) (block size, prefix caching and memory defaults), [kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/kv_cache_utils.py) (the KV cache size and concurrency log line), [gpu_worker.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu_worker.py) (the available KV memory) and [metrics/loggers.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/metrics/loggers.py) (the metric names).
7. vLLM documentation: [Production metrics](https://docs.vllm.ai/en/stable/usage/metrics/).
8. vLLM v0.34.0: [release notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) and the [change of the default block size](https://github.com/vllm-project/vllm/pull/63231), with the [cache configuration of v0.36.0](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/cache.py).

**Next:** [Part 4, speculative decoding](llm-inference-4-speculative-decoding.md): a cheap helper guesses several tokens, and the big model checks them all in one step.

