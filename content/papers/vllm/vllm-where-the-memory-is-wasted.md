---
title: "Where the Memory Is Wasted"
description: "Older servers booked one long piece of memory for each request, for the longest answer it might write. Only 20% to 38% of it held real data. We read the reasons and count the waste on 2,000 real requests."
part: 1.3
covers: "§1, Figure 2"
date: 2026-10-19
tags: [llm-serving, inference, kv-cache, gpu-memory, systems]
---
A restaurant gives every guest a table for twelve, because a guest might bring eleven friends. Most guests come alone. The room is full after seven guests, and it is almost empty.

Older LLM servers did this with memory. Each request keeps a **KV cache**, the keys and values of its tokens, and it grows with the answer. How much of the booked memory held real data, and where did the rest go? The paper measures it in Figure 2, and we count it again on real request lengths.

## Why the existing systems waste memory {§1}

> [!PAPER] · §1
> [![The paragraph about contiguous memory, with contiguous memory space, tensors to be stored in contiguous memory, dynamically grows and shrinks over time, and lifetime and length are not known a priori highlighted](/img/papers/vllm/p1-intro-contiguous.png)](/img/papers/vllm/p1-intro-contiguous.png)
>
> **What it says:** existing systems store the KV cache of a request "in contiguous memory space", because most deep learning frameworks require "tensors to be stored in contiguous memory". But the KV cache "dynamically grows and shrinks over time", and its "lifetime and length are not known a priori".
>
> **What it means:**
>
> A tensor in PyTorch is one unbroken piece of memory. The fast GPU code that computes attention expects the keys of a request to sit side by side in that piece. So the simple design is one piece per request, and the piece must be big enough for the whole cache.
>
> The trouble is the size. When a request arrives, nobody knows how long the answer will be. It may be 10 tokens or 2,000. A piece that is too small cannot grow in place, because other data may sit right after it. So the system books the largest size up front, just in case.
>
> Ordinary deep learning never hits this problem. When you train a model or classify an image, the tensor sizes are known before the computation starts. The KV cache is the unusual case: its size is decided by the model's own output, one token at a time.

> [!DEFINITION] Contiguous memory
> Memory addresses that follow each other without a gap, like seats in one row. A contiguous piece cannot grow if the next seats are taken; it must move to a larger free row.

> [!DEFINITION] Tensor
> An array of numbers with any number of dimensions, the basic data type of PyTorch. A vector is a 1-D tensor and a matrix is a 2-D tensor. The KV cache of a request is stored as tensors.

> [!NOTE] Why tensors are contiguous
> A tensor library stores a matrix as one long row of numbers. To find the number in row i and column j, it computes one address: the start, plus i times the row length, plus j. No lookup is needed. GPU code is fast partly because of this. Threads that sit side by side read numbers that sit side by side, in one wide read.
>
> Think of a street where the house numbers run in order. You find number 40 without asking anyone. If the houses were scattered across town, you would need a directory first. PagedAttention accepts that small cost. Its kernel reads a table first, then the keys and values, as [Part 3](part-3-pagedattention.md) shows.

> [!PAPER] · §1
> [![The paragraph about fragmentation, with pre-allocate a contiguous chunk, request's maximum length, internal fragmentation, other shorter requests cannot utilize any, external, and only 20.4% - 38.2% of the KV cache memory is used to store the actual token states highlighted](/img/papers/vllm/p1-intro-frag.png)](/img/papers/vllm/p1-intro-frag.png)
>
> **What it says:** existing systems "pre-allocate a contiguous chunk of memory with the request's maximum length (e.g., 2048 tokens)". This causes internal fragmentation, because the real length is often much shorter. Even with a known length, "other shorter requests cannot utilize any part of the chunk" that is still unused. External fragmentation adds more waste. In the authors' profiling, "only 20.4% - 38.2% of the KV cache memory is used to store the actual token states".
>
> **What it means:**
>
> Picture a restaurant that books tables by the longest possible dinner. A couple that stays one hour holds a table for five hours. That is the first waste, **internal fragmentation**: memory inside a request's chunk that its tokens never fill.
>
> Now suppose the restaurant knows exactly how long each guest will stay. It still books the table from the start of the meal to the end. During the first hour the table is half used, but nobody else can sit there. That is the second waste, which the paper calls **reservation**: memory that this request will fill later, but which is blocked now.
>
> The third waste is **external fragmentation**. Chunks of different sizes come and go, and they leave gaps between them. A gap of 300 tokens is useless to a request that needs a chunk of 2,048. This is true even if many such gaps add up to more. All three together leave only 20% to 38% of the cache memory holding real data.

> [!DEFINITION] Internal and external fragmentation
> **Internal fragmentation** is unused memory inside a piece that has been given to someone. **External fragmentation** is free memory between such pieces, split into gaps that are each too small to use. Both are old terms from operating systems.

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Two panels. Left: requests A and B each own one contiguous chunk with reserved and never-used slots, and a small gap between chunks. Right: memory is cut into small blocks, and the blocks of A and B sit at any free place, mapped by a table per request."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Contiguous chunks against blocks</text><text class="t-tick t-strong" x="24.0" y="58.0" text-anchor="start">Existing systems: one chunk per request, sized for its maximum</text><rect class="box-1" x="24.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="box-1" x="37.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="box-1" x="50.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="box-2" x="63.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="box-2" x="76.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="89.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="102.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="115.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="128.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="141.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="154.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="167.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="180.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="193.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="box-ghost" x="206.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="box-ghost" x="219.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="box-3" x="232.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="box-3" x="245.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="box-3" x="258.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="box-2" x="271.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="284.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="297.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="310.0" y="70.0" width="11.0" height="30.0" rx="2"/><rect class="waste" x="323.0" y="70.0" width="11.0" height="30.0" rx="2"/><text class="t-tick" x="24.0" y="120.0" text-anchor="start">A: 3 tokens, 2 reserved, 9 never used</text><text class="t-tick" x="24.0" y="138.0" text-anchor="start">B: 3 tokens, 1 reserved, 4 never used</text><text class="t-tick" x="24.0" y="156.0" text-anchor="start">gap of 2 slots: too small for a new chunk</text><text class="t-tick t-strong" x="400.0" y="58.0" text-anchor="start">PagedAttention: blocks of fixed size, anywhere</text><rect class="box-1" x="400.0" y="70.0" width="34.0" height="30.0" rx="3"/><text class="t-mono" x="417.0" y="90.0" text-anchor="middle">A0</text><rect class="box-3" x="438.0" y="70.0" width="34.0" height="30.0" rx="3"/><text class="t-mono" x="455.0" y="90.0" text-anchor="middle">B0</text><rect class="box-ghost" x="476.0" y="70.0" width="34.0" height="30.0" rx="3"/><text class="t-muted" x="493.0" y="90.0" text-anchor="middle">2</text><rect class="box-1" x="514.0" y="70.0" width="34.0" height="30.0" rx="3"/><text class="t-mono" x="531.0" y="90.0" text-anchor="middle">A1</text><rect class="box-ghost" x="552.0" y="70.0" width="34.0" height="30.0" rx="3"/><text class="t-muted" x="569.0" y="90.0" text-anchor="middle">4</text><rect class="box-3" x="590.0" y="70.0" width="34.0" height="30.0" rx="3"/><text class="t-mono" x="607.0" y="90.0" text-anchor="middle">B1</text><rect class="box-ghost" x="628.0" y="70.0" width="34.0" height="30.0" rx="3"/><text class="t-muted" x="645.0" y="90.0" text-anchor="middle">6</text><rect class="box-ghost" x="666.0" y="70.0" width="34.0" height="30.0" rx="3"/><text class="t-muted" x="683.0" y="90.0" text-anchor="middle">7</text><text class="t-tick" x="400.0" y="120.0" text-anchor="start">A: blocks 0 and 3 (3 tokens, 1 free slot)</text><text class="t-tick" x="400.0" y="138.0" text-anchor="start">B: blocks 1 and 5 (3 tokens, 1 free slot)</text><text class="t-tick" x="400.0" y="156.0" text-anchor="start">a table per request maps its blocks</text><text class="t-tick" x="20.0" y="220.0" text-anchor="start">Left: memory is reserved for the longest possible answer, and gaps between chunks stay empty.</text><text class="t-tick" x="20.0" y="240.0" text-anchor="start">Right: a request takes one small block at a time, wherever one is free, so at most the last</text><text class="t-tick" x="20.0" y="260.0" text-anchor="start">block of each request has empty slots. Part 3 builds this block table step by step.</text></svg><figcaption>Contiguous chunks against blocks. Each request books one chunk for its longest possible answer, and gaps between chunks stay empty. With blocks, a request takes one small block at a time, wherever one is free.</figcaption></figure>

> [!NOTE] Memory allocators
> Programs ask for pieces of memory of many sizes, and give them back in any order. The code that hands out the pieces is an **allocator**, and both kinds of fragmentation are its classic enemies.
>
> One old answer is to round every request up to a power of two. The **buddy allocator** keeps free memory in pieces of 2, 4, 8, 16 units and so on. Splitting and merging such pieces is fast. The price is internal fragmentation: a request for 17 units gets 32. 
>
> The next figure shows three versions of **Orca**, an earlier serving system. They differ in how much they book for an answer. The paper assumes that all three get their memory from such an allocator.
>
> [Paging](vllm-paging.md) works through both kinds of waste with small numbers.

> [!PAPER] · Figure 2
> [![Figure 2 of the paper: stacked bars of KV cache usage for Orca (Max), Orca (Pow2), Orca (Oracle) and vLLM, split into token states, reservation, internal fragmentation, and external fragmentation and others; token states are 20.4, 26.8, 38.2 and 96.3 percent](/img/papers/vllm/p1-figure2.png)](/img/papers/vllm/p1-figure2.png)
>
> **What it says:** the average percentage of "memory wastes" in different serving systems, measured during the experiment of §6.2.
>
> **What it means:**
>
> Each bar is all of the KV cache memory of one system, split by use. Only the green part holds real tokens. Orca (Max) books 2,048 tokens per request: 20.4% green, and 57.3% internal fragmentation. Orca (Pow2) rounds the answer's real length up to a power of two, so it books at most twice too much. It gets 26.8% green, but now 41.6% is lost to "external fragmentation and others", as the figure calls it. Chunks of many sizes leave odd gaps.
>
> Orca (Oracle) cheats on purpose: it knows each answer's length in advance and books exactly that. Even this impossible best case keeps only 38.2% green, because of reservation (25.2%) and external fragmentation and others (36.6%).
>
> vLLM is 96.3% green. The bars say that the problem was never the size of the GPU. In the earlier systems, 62% to 80% of the cache memory was empty or blocked. Fill it, and the same card runs two to four times as many requests.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vl_waste"></div><figcaption>All of the cache memory as 100 cubes. Only the high green ones hold real tokens, and the flat ones are booked or lost. Go from Orca (Max) to vLLM and watch the green part grow from about 20 cubes to 96.</figcaption></figure>

> [!DEFINITION] Power of two
> Any of the numbers 2, 4, 8, 16, ..., 1024, 2048. Booking "the next power of two" for an answer of 25 tokens books 32. Memory allocators often round to powers of two because it makes free space easier to track.

### Figure 2 in miniature

We cannot run Orca, and we have no A100. But we can count where the memory goes under each booking rule, using the lengths of real requests. We take 2,000 random requests of Alpaca, one of the paper's two datasets. We measure their prompt and answer lengths with the OPT tokenizer. Then we walk each request through its life, token by token, and count three kinds of slots at every step:

```python
SCHEMES = {                                                # slots held, given current length, prompt and final length
    'max (2048)': lambda cur, p, final: MAXLEN,
    'pow2': lambda cur, p, final: p + 2 ** math.ceil(math.log2(final - p)),   # output booked up to 2x (25 -> 32)
    'oracle': lambda cur, p, final: final,
    f'paged ({BLOCK})': lambda cur, p, final: BLOCK * math.ceil(cur / BLOCK),
}

def simulate(alloc):
    """Method 1: walk every request step by step. At each step, count the slots that hold a token (used),
    the slots kept for tokens that will come later (reserved) and the slots that no token will ever fill (waste)."""
    used = reserved = waste = 0
    for p, o in REQS:
        final = p + o
        for cur in range(p, final + 1):                    # after the prompt phase, then after each new token
            a = alloc(cur, p, final)
            used += cur
            fut = min(a, final) - cur                       # slots that a later token of this request will fill
            reserved += fut
            waste += a - cur - fut
    return used, reserved, waste
```

Each rule takes the current length, the prompt length and the final length of a request, and returns how many slots it holds. The first three book once, at the start, as the paper's three versions of Orca do. The power-of-two rule rounds the answer's length up, so an answer of 25 tokens books 32 slots. The paged rule books blocks of 16 slots, one more each time the last block is full.

Method 2 computes the same totals with a closed formula instead of the loop. The sum of the current lengths over the steps $$p, p+1, \dots, p+o$$ is $$(o+1)(2p+o)/2$$, so no walk is needed. There are $$o + 1$$ steps, and the average length is $$p + o/2$$. For $$p = 2$$ and $$o = 3$$: $$2 + 3 + 4 + 5 = 14$$, and $$4 \times 7 / 2 = 14$$. The two methods must agree to the slot:

```text
== 6. How much reserved KV cache memory holds real tokens (Alpaca lengths, OPT tokenizer)
2000 requests; mean prompt 18.9 tokens, mean output 58.4 tokens, longest 514 tokens
scheme       token states  reserved  never used  Method 2 agrees
max (2048)           3.6%      2.7%       93.7%             True
pow2                41.2%     31.3%       27.4%             True
oracle              56.8%     43.2%        0.0%             True
paged (16)          90.7%      8.4%        0.8%             True
external fragmentation is not simulated: we place no requests in a real address space
requests of OPT-13B that fit in 12 GB of KV cache, on average over their lifetime:
  max (2048)    2048.0 slots per request ->    7.2 requests
  pow2           177.5 slots per request ->   82.5 requests
  oracle         128.9 slots per request ->  113.7 requests
  paged (16)      80.7 slots per request ->  181.5 requests
```

<figure class="fig"><svg viewBox="0 0 720 240" role="img" aria-label="Four stacked bars. The share of memory that holds a token: max (2048) 3.6 percent, pow2 41.2 percent, oracle 56.8 percent, paged (16) 90.7 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Where the KV cache memory goes (our simulation, 2,000 Alpaca requests)</text><rect class="s1" x="20" y="40" width="12" height="12" rx="2"/><text class="t-tick" x="38.0" y="50.0" text-anchor="start">holds a token now</text><rect class="s2" x="180" y="40" width="12" height="12" rx="2"/><text class="t-tick" x="198.0" y="50.0" text-anchor="start">reserved for a later token</text><rect class="waste" x="412" y="40" width="12" height="12" rx="2"/><text class="t-tick" x="430.0" y="50.0" text-anchor="start">never used</text><text class="t-tick t-strong" x="132.0" y="92.0" text-anchor="end">max (2048)</text><g class="mark"><title>max (2048), tokens: 3.6%</title><rect class="s1" x="140.0" y="76" width="18.6" height="26"/></g><g class="mark"><title>max (2048), reserved: 2.7%</title><rect class="s2" x="158.6" y="76" width="14.1" height="26"/></g><g class="mark"><title>max (2048), waste: 93.7%</title><rect class="waste" x="172.7" y="76" width="487.3" height="26"/></g><text class="t-val" x="668.0" y="92.0" text-anchor="start">3.6%</text><text class="t-tick t-strong" x="132.0" y="132.0" text-anchor="end">pow2</text><g class="mark"><title>pow2, tokens: 41.2%</title><rect class="s1" x="140.0" y="116" width="214.5" height="26"/></g><g class="mark"><title>pow2, reserved: 31.3%</title><rect class="s2" x="354.5" y="116" width="163.0" height="26"/></g><g class="mark"><title>pow2, waste: 27.4%</title><rect class="waste" x="517.4" y="116" width="142.6" height="26"/></g><text class="t-val" x="668.0" y="132.0" text-anchor="start">41.2%</text><text class="t-tick t-strong" x="132.0" y="172.0" text-anchor="end">oracle</text><g class="mark"><title>oracle, tokens: 56.8%</title><rect class="s1" x="140.0" y="156" width="295.5" height="26"/></g><g class="mark"><title>oracle, reserved: 43.2%</title><rect class="s2" x="435.5" y="156" width="224.5" height="26"/></g><text class="t-val" x="668.0" y="172.0" text-anchor="start">56.8%</text><text class="t-tick t-strong" x="132.0" y="212.0" text-anchor="end">paged (16)</text><g class="mark"><title>paged (16), tokens: 90.7%</title><rect class="s1" x="140.0" y="196" width="471.8" height="26"/></g><g class="mark"><title>paged (16), reserved: 8.4%</title><rect class="s2" x="611.8" y="196" width="43.8" height="26"/></g><g class="mark"><title>paged (16), waste: 0.8%</title><rect class="waste" x="655.6" y="196" width="4.4" height="26"/></g><text class="t-val" x="668.0" y="212.0" text-anchor="start">90.7%</text></svg><figcaption>Our simulation on 2,000 Alpaca requests: the share of booked KV cache memory that holds a token, that waits for a later token, and that no token ever fills. Blocks of 16 slots keep 90.7% of the memory full.</figcaption></figure>

The order is the paper's order: max, then power of two, then oracle, then paged. Alpaca requests are short, 77 tokens on average, so booking 2,048 slots is extreme here: only 3.6% of the memory holds tokens. Even the oracle keeps 43.2% blocked as reservation, because a request books its final length on its first step. Paged blocks keep 90.7% of the memory full. On average a request holds 80.7 slots instead of 2,048, so 181 requests fit where 7 did.

Our numbers differ from Figure 2, and the reasons are worth knowing. We place no chunks in a real address space, so we count no external fragmentation; that is why our oracle shows 56.8% instead of 38.2%. The paper's bars come from a running system with ShareGPT or Alpaca traffic, a scheduler and requests that arrive over time. Our paged share is below the paper's 96.3% because our requests are short. The half-empty last block of 16 slots is a larger part of each one. The lesson is the same: booking ahead is what wastes memory.

Here is what those counts mean for one real card. We take the 12 GB that a 13B model leaves for the KV cache on a 40 GB card. We fill it with requests under the first rule and under the paged rule:

<figure class="fig"><svg viewBox="0 0 720 330" role="img" aria-label="Two bars for one 40 GB GPU. Both give 65 percent to the weights. Before vLLM, the 12 GB of KV cache space holds 7.2 chunks of 2,048 slots, mostly empty. With vLLM it holds small blocks, 90.7 percent full, for 181.5 requests on average."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">The same 40 GB GPU, before vLLM and with vLLM</text><text class="t-tick t-strong" x="20.0" y="56.0" text-anchor="start">Before: one chunk of 2,048 slots per request</text><rect class="box" x="20.0" y="64.0" width="440.0" height="54.0" rx="4"/><text class="t-tick" x="241.0" y="96.0" text-anchor="middle">weights: 26 GB (65%), never change</text><rect class="box-ghost" x="462.0" y="64.0" width="32.0" height="54.0" rx="4"/><text class="t-tick" x="20.0" y="138.0" text-anchor="start">7.2 requests fit in the KV cache space; only 3.6% of it holds a token (our Alpaca simulation)</text><rect class="waste" x="496.0" y="64.0" width="27.1" height="54.0" rx="2"/><rect class="box-2" x="496.0" y="115.1" width="27.1" height="2.9" rx="1"/><rect class="waste" x="525.1" y="64.0" width="27.1" height="54.0" rx="2"/><rect class="box-2" x="525.1" y="115.1" width="27.1" height="2.9" rx="1"/><rect class="waste" x="554.3" y="64.0" width="27.1" height="54.0" rx="2"/><rect class="box-2" x="554.3" y="115.1" width="27.1" height="2.9" rx="1"/><rect class="waste" x="583.4" y="64.0" width="27.1" height="54.0" rx="2"/><rect class="box-2" x="583.4" y="115.1" width="27.1" height="2.9" rx="1"/><rect class="waste" x="612.6" y="64.0" width="27.1" height="54.0" rx="2"/><rect class="box-2" x="612.6" y="115.1" width="27.1" height="2.9" rx="1"/><rect class="waste" x="641.7" y="64.0" width="27.1" height="54.0" rx="2"/><rect class="box-2" x="641.7" y="115.1" width="27.1" height="2.9" rx="1"/><rect class="waste" x="670.9" y="64.0" width="27.1" height="54.0" rx="2"/><rect class="box-2" x="670.9" y="115.1" width="27.1" height="2.9" rx="1"/><text class="t-tick t-strong" x="20.0" y="182.0" text-anchor="start">With vLLM: blocks of 16 slots, given on demand</text><rect class="box" x="20.0" y="190.0" width="440.0" height="54.0" rx="4"/><text class="t-tick" x="241.0" y="222.0" text-anchor="middle">weights: 26 GB (65%), never change</text><rect class="box-ghost" x="462.0" y="190.0" width="32.0" height="54.0" rx="4"/><text class="t-tick" x="20.0" y="264.0" text-anchor="start">181.5 requests fit on average; 90.7% of the space holds a token</text><rect class="box-2" x="496.0" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="509.6" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="523.2" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="536.8" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="550.4" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="564.0" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="577.6" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="591.2" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="604.8" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="618.4" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="632.0" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="645.6" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="659.2" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="672.8" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="686.4" y="190.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="496.0" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="509.6" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="523.2" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="536.8" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="550.4" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="564.0" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="577.6" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="591.2" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="604.8" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="618.4" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="632.0" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="645.6" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="659.2" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="672.8" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="686.4" y="199.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="496.0" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="509.6" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="523.2" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="536.8" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="550.4" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="564.0" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="577.6" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="591.2" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="604.8" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="618.4" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="632.0" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="645.6" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="659.2" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="672.8" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="686.4" y="208.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="496.0" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="509.6" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="523.2" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="536.8" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="550.4" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="564.0" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="577.6" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="591.2" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="604.8" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="618.4" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="632.0" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="645.6" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="659.2" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="672.8" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="686.4" y="217.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="496.0" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="509.6" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="523.2" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="536.8" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="550.4" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="564.0" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="577.6" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="591.2" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="604.8" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="618.4" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="632.0" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="645.6" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="659.2" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="672.8" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="686.4" y="226.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="496.0" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="509.6" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="523.2" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="536.8" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="550.4" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="564.0" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="box-2" x="577.6" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="waste" x="591.2" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="waste" x="604.8" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="waste" x="618.4" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="waste" x="632.0" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="waste" x="645.6" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="waste" x="659.2" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="waste" x="672.8" y="235.0" width="12.1" height="7.5" rx="1"/><rect class="waste" x="686.4" y="235.0" width="12.1" height="7.5" rx="1"/><text class="t-tick" x="598.0" y="54.0" text-anchor="middle">KV cache: 12 GB</text><text class="t-tick" x="20.0" y="314.0" text-anchor="start">Orange holds a token. Red dashes are booked but empty. The thin gap is other data. Same model, same card.</text></svg><figcaption>The same 40 GB GPU in our simulation. Before vLLM, 12 GB of KV cache space holds 7.2 chunks of 2,048 slots, and only 3.6% of it holds a token. With blocks of 16 slots, it holds 181.5 requests on average, and 90.7% of it holds a token.</figcaption></figure>

The weights do not change, and neither does the card. Only the way the cache is booked changes, and the number of requests that fit grows from 7 to about 181. For these short Alpaca requests the gap is extreme. The paper counts requests too, in Figure 13: on Alpaca, Orca (Max) runs 7 at once and vLLM runs 132. The "2-4×" of the abstract is another measure, the throughput.

We read 12 GB as 12 billion bytes here, which gives 14,648 slots. The paper's Table 1 has 15.7K slots, because it counts in units of $$2^{30}$$ bytes.

## What this count leaves out

Our Figure 2 is a count, not a measurement of a running server. It has no external fragmentation, no arrival times and no scheduler. [Part 6](part-6-build-it-from-scratch.md) builds a small paged cache and a serving loop that do allocate real blocks.

## The second problem: no sharing {§1}

> [!PAPER] · §1
> [![The start of the paragraph about memory sharing, with cannot exploit the opportunities for memory sharing highlighted](/img/papers/vllm/p1-intro-sharing.png)](/img/papers/vllm/p1-intro-sharing.png)
> [![The rest of the paragraph, with parallel sampling and beam search, partially share their KV cache, and separate contiguous spaces highlighted](/img/papers/vllm/p1-intro-sharing-2.png)](/img/papers/vllm/p1-intro-sharing-2.png)
>
> **What it says:** existing systems "cannot exploit the opportunities for memory sharing". Decoding algorithms such as "parallel sampling and beam search" produce several outputs per request, which could "partially share their KV cache". But each sequence is stored in "separate contiguous spaces", so sharing is impossible.
>
> **What it means:**
>
> A coding assistant often shows you three suggestions for the same line. All three start from the same prompt, so the keys and values of the prompt are identical in all three. Only the new tokens differ. In a contiguous design, each suggestion gets its own chunk, and the prompt's cache is copied three times. That is the "redundant duplication" of the abstract.
>
> Beam search shares even more. It keeps several candidate answers alive, and they share long common beginnings that change as the search goes on. With one chunk per candidate, the shared part cannot be stored once. The paper's §6.3 measures how much memory sharing saves: with beam search, up to 55% on Alpaca and up to 66% on ShareGPT.

<figure class="fig"><svg viewBox="0 0 720 290" role="img" aria-label="Left: three answers, each with its own copy of the prompt cache. Right: one copy of the prompt blocks, and three answers whose tables all point to it."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Three suggestions for one prompt</text><text class="t-tick t-strong" x="20.0" y="58.0" text-anchor="start">Before: each answer has its own chunk</text><rect class="box-1" x="20.0" y="70.0" width="150.0" height="30.0" rx="6"/><text class="t-tick" x="95.0" y="89.5" text-anchor="middle">prompt (copy)</text><rect class="box-2" x="176.0" y="70.0" width="90.0" height="30.0" rx="6"/><text class="t-tick" x="221.0" y="89.5" text-anchor="middle">answer 1</text><rect class="box-1" x="20.0" y="110.0" width="150.0" height="30.0" rx="6"/><text class="t-tick" x="95.0" y="129.5" text-anchor="middle">prompt (copy)</text><rect class="box-2" x="176.0" y="110.0" width="90.0" height="30.0" rx="6"/><text class="t-tick" x="221.0" y="129.5" text-anchor="middle">answer 2</text><rect class="box-1" x="20.0" y="150.0" width="150.0" height="30.0" rx="6"/><text class="t-tick" x="95.0" y="169.5" text-anchor="middle">prompt (copy)</text><rect class="box-2" x="176.0" y="150.0" width="90.0" height="30.0" rx="6"/><text class="t-tick" x="221.0" y="169.5" text-anchor="middle">answer 3</text><text class="t-tick" x="20.0" y="206.0" text-anchor="start">the prompt's keys and values</text><text class="t-tick" x="20.0" y="222.0" text-anchor="start">are stored 3 times</text><text class="t-tick t-strong" x="380.0" y="58.0" text-anchor="start">With vLLM: tables point at one shared copy</text><rect class="box-1" x="380.0" y="140.0" width="150.0" height="30.0" rx="6"/><text class="t-tick" x="455.0" y="159.5" text-anchor="middle">prompt blocks (1 copy)</text><rect class="box-2" x="600.0" y="70.0" width="100.0" height="30.0" rx="6"/><text class="t-tick" x="650.0" y="89.5" text-anchor="middle">answer 1</text><line class="edge" x1="596" y1="85" x2="534" y2="155" marker-end="url(#ah)"/><rect class="box-2" x="600.0" y="140.0" width="100.0" height="30.0" rx="6"/><text class="t-tick" x="650.0" y="159.5" text-anchor="middle">answer 2</text><line class="edge" x1="596" y1="155" x2="534" y2="155" marker-end="url(#ah)"/><rect class="box-2" x="600.0" y="210.0" width="100.0" height="30.0" rx="6"/><text class="t-tick" x="650.0" y="229.5" text-anchor="middle">answer 3</text><line class="edge" x1="596" y1="225" x2="534" y2="155" marker-end="url(#ah)"/><text class="t-tick" x="380.0" y="206.0" text-anchor="start">each answer's table lists the</text><text class="t-tick" x="380.0" y="222.0" text-anchor="start">same prompt blocks, then its own</text><text class="t-tick" x="20.0" y="270.0" text-anchor="start">Part 4 shows how vLLM copies a shared block only when one answer must change it.</text></svg><figcaption>Three suggestions for one prompt. Before, each answer has its own chunk with its own copy of the prompt's cache. With vLLM, the three block tables all point to one shared copy of the prompt blocks.</figcaption></figure>

> [!DEFINITION] Parallel sampling and beam search
> Two **decoding algorithms**, ways to choose the output tokens. **Parallel sampling** draws several different answers to the same prompt. **Beam search** keeps the few most likely partial answers at every step and extends each of them, then returns the best complete one.

> [!TIP] Try it yourself
> A request has a prompt of 20 tokens and writes an answer of 30. How many slots does it hold at the end under each rule: maximum (2,048), power of two, oracle, and blocks of 16?

<details><summary>The answer</summary>

Maximum: 2,048. Power of two: 20 + 32 = 52. Oracle: 20 + 30 = 50. Blocks: 50 tokens need 4 blocks, so 64 slots. The blocks look worse than the oracle at the end. But right after the prompt they hold only 32 slots, while the oracle already holds 50.

</details>

> [!TAKEAWAYS] Key takeaways
> - **One contiguous piece per request** must be booked for the longest answer, because it cannot grow in place.
> - **Three wastes follow:** slots reserved for later tokens, slots never used (internal fragmentation), and gaps between pieces (external fragmentation).
> - **In the paper's test,** only 20.4% to 38.2% of the cache memory held real tokens in the older systems. In vLLM it was 96.3%.
> - **In our count** on 2,000 Alpaca requests, booking 2,048 slots kept 3.6% of the memory in use. Blocks of 16 kept 90.7%.
> - **Nothing could be shared.** Three answers to one prompt stored the prompt three times.

## Check yourself

<details><summary>Orca (Oracle) knows each answer's length. Why does it still waste memory?</summary>

It books the final length at the first step, so slots wait empty for later tokens. And pieces of many sizes leave gaps between them.

</details>

<details><summary>Why does our count show a better oracle (56.8%) than the paper (38.2%)?</summary>

We place no pieces in a real memory, so we count no gaps between them. The paper lost 36.6% to external fragmentation and others.

</details>

<details><summary>Which waste is not waste forever?</summary>

The reserved slots. A later token of the same request will fill them, but until then nobody else can use them.

</details>

All three wastes come from one rule: one piece per request. [Pages for the KV Cache](vllm-pages-for-the-kv-cache.md) drops that rule.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

