---
title: "The Baselines and a Small Simulator"
description: "One request with a 44-token life takes 48 slots in vLLM, 64 in two versions of Orca and 2,048 in two other systems. We see what each system books, then build a simulator that runs all five on real request lengths."
part: 5.2
covers: "§6.1, the baselines"
date: 2026-10-24
tags: [llm-serving, inference, benchmarks, throughput, kv-cache]
---
A hotel can ask each guest how long they will stay. It can also guess, or it can book every room for a year to be safe. The last choice fills the hotel with a handful of guests.

The systems that vLLM is compared with differ in exactly this. Each of them books memory for the **KV cache** of a request, its stored keys and values, before the answer is written. How much does each one book, and how could we test the difference without a server GPU? This page answers both.

## The baselines {§6.1}

A **baseline** is the system you compare against. A new system is only as good as the strongest baseline it beats. The paper picks two families: the fastest engine of the day, and the best scheduler of the day.

**FasterTransformer** is a library of hand-tuned GPU code from NVIDIA. It is an engine, not a server. It runs one batch as fast as it can, but it does not decide which requests go into the batch.

> [!DEFINITION] Dynamic batching
> A scheduler collects the requests that have arrived, up to a maximum batch size, and sends them to the GPU as one batch. The batch then runs until every request in it is done. New requests wait for the next batch. It is a [minibus](vllm-batching.md) that leaves only when everybody is home.

> [!PAPER] · §6.1 · page 10
> [![The first lines on FasterTransformer, with highly optimized for latency highlighted](/img/papers/vllm/p5-ft.png)](/img/papers/vllm/p5-ft.png)
> [![The rest of the paragraph, with dynamic batching, maximum batch size, large as possible and earliest arrived requests highlighted](/img/papers/vllm/p5-ft-2.png)](/img/papers/vllm/p5-ft-2.png)
>
> **What it says:** FasterTransformer is an inference engine "highly optimized for latency". It has no scheduler of its own, so the authors add one with "dynamic batching". They set the "maximum batch size" as "large as possible" for the GPU memory, and the scheduler sends the "earliest arrived requests" as one batch.
>
> **What it means:**
>
> FasterTransformer has very fast GPU code, but it works like a minibus. A batch runs until its longest request ends, and new requests wait for the next trip. It also books the full maximum length for every request. If vLLM beats it, the reason cannot be faster arithmetic; it must be scheduling and memory.

**Orca** is a serving system whose main idea is **iteration-level scheduling**. It works like a city bus. The scheduler looks at the batch after every single token. A finished request leaves at once, and a waiting request joins at once.

One part stayed old-fashioned: memory. Like FasterTransformer, it gives each request one contiguous chunk of KV cache when the request joins. The chunk must be large enough for the whole answer, so Orca must guess the answer length in advance.

> [!PAPER] · §6.1 · page 10
> [![The Orca baseline paragraph with its three versions, with implement our own version of Orca, buddy allocation algorithm, infeasible to achieve in practice, reserves 32 positions for outputs and i.e., 2048 tokens highlighted](/img/papers/vllm/p5-orca.png)](/img/papers/vllm/p5-orca.png)
>
> **What it says:** Orca is not public, so the authors "implement our own version of Orca". They assume it uses the "buddy allocation algorithm". There are three versions. **Orca (Oracle)** knows the real output length in advance, which is "infeasible to achieve in practice". **Orca (Pow2)** books up to twice the output length: for 25 tokens it "reserves 32 positions for outputs". **Orca (Max)** books up to the maximum, "i.e., 2048 tokens".
>
> **What it means:**
>
> Orca is the strong baseline. It has iteration-level batching, and only its memory works the old way: one contiguous chunk per request.
>
> Orca must guess how long each answer will be. Max guesses the worst case, Pow2 guesses within a factor of two, and Oracle never guesses wrong, which no real system can do. If vLLM beats even Oracle, then better guessing would never close the gap.

> [!DEFINITION] Buddy allocator
> A classic way to hand out memory. Every chunk is a power of two in size: 16, 32, 64 slots and so on. A request for 25 slots gets a chunk of 32. When a chunk is freed, it merges with its "buddy", the neighbour of the same size, if that one is free too. It is fast, but it wastes the rounding.

The paper does not know which allocator Orca used. It assumes this one. [Paging](vllm-paging.md) works an example.

The three Orca versions differ only in how much answer they book. Max books for the worst case, Pow2 books up to twice the real answer, and Oracle books the real answer. In our simulator, this function gives the slots each version books for a prompt of $$p$$ tokens and an answer of $$o$$ tokens. Then our buddy allocator rounds that up to a power of two:

```python
def reserve(system, p, o):
    """Slots that an Orca version books for a request at admission (before the buddy allocator rounds it up)."""
    if system == 'Orca (Max)':
        return 2048                                            # the model's maximum sequence length
    if system == 'Orca (Pow2)':
        return p + (1 << (o - 1).bit_length())                 # output booked up to 2x: 25 -> 32
    return p + o                                               # Oracle: knows the real output length
```

A worked example. A request has a prompt of 19 tokens and an answer of 25. Oracle books $$19 + 25 = 44$$ slots, and the buddy allocator gives it 64. Pow2 books $$19 + 32 = 51$$, which also becomes 64. Max books 2,048.

With 16-token blocks, vLLM holds 2 blocks (32 slots) right after the prompt. It takes the third block when token 33 arrives, and it ends with 3 blocks (48 slots).

<figure class="fig"><svg viewBox="0 0 720 340" role="img" aria-label="Five bars, one per system, for a request with a 19-token prompt and a 25-token answer. FasterTransformer and Orca Max set aside 2,048 slots. Orca Pow2 books 51 and Orca Oracle books 44, and the buddy allocator rounds both up to 64. vLLM holds 3 blocks of 16, or 48 slots, and wastes only 4."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Memory set aside for one request: prompt 19 tokens, answer 25 tokens</text><rect class="s1" x="20.0" y="40.0" width="14.0" height="12.0" rx="2"/><text class="t-tick" x="40.0" y="51.0" text-anchor="start">prompt</text><rect class="s2" x="110.0" y="40.0" width="14.0" height="12.0" rx="2"/><text class="t-tick" x="130.0" y="51.0" text-anchor="start">answer, written</text><rect class="waste" x="250.0" y="40.0" width="14.0" height="12.0" rx="2"/><text class="t-tick" x="270.0" y="51.0" text-anchor="start">set aside but never used</text><text class="t-note" x="160.0" y="92.0" text-anchor="end">FasterTransformer</text><rect class="s1" x="170.0" y="74.0" width="102.6" height="26.0" rx="2"/><rect class="s2" x="272.6" y="74.0" width="135.0" height="26.0" rx="2"/><rect class="waste" x="407.6" y="74.0" width="172.8" height="26.0" rx="2"/><path class="edge" d="M584.4000000000001,72 l6,10 l-6,10 l6,10"/><text class="t-tick t-strong" x="598.4" y="92.0" text-anchor="start">... 2,048 slots</text><text class="t-note" x="160.0" y="142.0" text-anchor="end">Orca (Max)</text><rect class="s1" x="170.0" y="124.0" width="102.6" height="26.0" rx="2"/><rect class="s2" x="272.6" y="124.0" width="135.0" height="26.0" rx="2"/><rect class="waste" x="407.6" y="124.0" width="172.8" height="26.0" rx="2"/><path class="edge" d="M584.4000000000001,122 l6,10 l-6,10 l6,10"/><text class="t-tick t-strong" x="598.4" y="142.0" text-anchor="start">... 2,048 slots</text><text class="t-note" x="160.0" y="192.0" text-anchor="end">Orca (Pow2)</text><rect class="s1" x="170.0" y="174.0" width="102.6" height="26.0" rx="2"/><rect class="s2" x="272.6" y="174.0" width="135.0" height="26.0" rx="2"/><rect class="waste" x="407.6" y="174.0" width="108.0" height="26.0" rx="2"/><text class="t-tick" x="523.6" y="186.0" text-anchor="start">books 51</text><text class="t-tick t-strong" x="523.6" y="201.0" text-anchor="start">buddy gives 64</text><text class="t-note" x="160.0" y="242.0" text-anchor="end">Orca (Oracle)</text><rect class="s1" x="170.0" y="224.0" width="102.6" height="26.0" rx="2"/><rect class="s2" x="272.6" y="224.0" width="135.0" height="26.0" rx="2"/><rect class="waste" x="407.6" y="224.0" width="108.0" height="26.0" rx="2"/><text class="t-tick" x="523.6" y="236.0" text-anchor="start">books 44</text><text class="t-tick t-strong" x="523.6" y="251.0" text-anchor="start">buddy gives 64</text><text class="t-note" x="160.0" y="292.0" text-anchor="end">vLLM</text><rect class="s1" x="170.0" y="274.0" width="102.6" height="26.0" rx="2"/><rect class="s2" x="272.6" y="274.0" width="135.0" height="26.0" rx="2"/><rect class="waste" x="407.6" y="274.0" width="21.6" height="26.0" rx="2"/><rect class="box-ghost" x="170.0" y="271.0" width="86.4" height="32.0" rx="3"/><rect class="box-ghost" x="256.4" y="271.0" width="86.4" height="32.0" rx="3"/><rect class="box-ghost" x="342.8" y="271.0" width="86.4" height="32.0" rx="3"/><text class="t-tick t-strong" x="437.2" y="286.0" text-anchor="start">3 blocks of 16 = 48</text><text class="t-tick" x="437.2" y="301.0" text-anchor="start">taken one at a time</text><text class="t-tick" x="20.0" y="334.0" text-anchor="start">One slot holds the keys and values of one token. Bars are drawn to scale up to 76 slots.</text></svg><figcaption>One request, five systems. Blue is the prompt, orange is the answer that the model really writes, and the dashed red part is memory set aside but never used. Only vLLM keeps the waste below one block.</figcaption></figure>

The picture is the whole experiment in small. Every system writes the same 44 tokens. FasterTransformer and Orca (Max) block 2,048 slots to do it, more than 46 times what is needed. Even the perfect guess of Oracle loses 20 slots to the buddy rounding. The vLLM bar loses 4, and it takes its blocks one at a time, as the answer grows.

## The simulator

We cannot run OPT-13B on an A100 here. We can rebuild the logic of the experiment and keep the part that the paper is about: memory. Our simulator has five pieces.

1. **Requests**: 1,000 real (prompt, answer) lengths from ShareGPT or Alpaca, with Poisson arrival times.
2. **Memory**: 15,728 slots, the Table 1 budget of OPT-13B on one A100.
3. **Five ways to store the cache**: FasterTransformer, three Orca versions with a real buddy allocator, and vLLM. FasterTransformer runs up to 7 requests as one batch, and all answers come back when the longest one ends. The vLLM version has 16-token blocks and preemption by recomputation (the next box).
4. **A scheduler**: first come, first served, at most 256 running requests, the default of the first vLLM versions.
5. **A clock**: each iteration costs a time from a step-time model measured on our laptop.

> [!DEFINITION] Preemption by recomputation
> When memory runs out, the scheduler stops a running request and frees all its blocks. The request goes back to the queue. When there is room again, one prompt pass over its prompt and the tokens written so far rebuilds the KV cache.

> [!DEFINITION] Iteration
> One step of the model for the whole batch. Each running request gets one new token, and each new request gets its prompt processed. A 100-token answer needs 100 iterations.

A step with more requests, or with longer caches, takes longer. We time real decode steps of OPT-125M on the laptop GPU for many batch sizes and cache lengths, and fit a straight line:

```python
def step_time(n_decode, cached, prompt_tokens):
    """One iteration: the fixed cost, plus each decoding request, plus each cached token it reads, plus prompt tokens."""
    return A_STEP + B_REQ * n_decode + C_TOK * cached + E_PRE * prompt_tokens
```

```text
== 3. Step-time model: OPT-125M on the laptop GPU (FP16, fastest of 15 runs)
batch context decode step ms
    1      64          10.47
    1     512          11.88
    1    1024          13.14
    8      64          12.40
    8     512          14.01
    8    1024          21.82
   32      64          16.91
   32     512          32.51
   32    1024          60.79
   64      64          25.13
   64     256          31.63
   64     512          73.90
  128      64          25.64
  128     256          81.49
fit: decode step = 8.62 ms + 78.0 us per request + 1667.8 ns per cached token (largest error of the fit 29%)
prompt pass ms for 64, 128, 256, 512, 1024 tokens: 12.3, 14.3, 16.1, 32.2, 49.8
fit: prompt pass = 8.83 ms + 40.6 us per prompt token
```

One decode step costs 8.62 ms even for a single request: the fixed cost of a pass through the model, which batching shares. Each cached token adds about 1.7 microseconds, because attention must read it. The fit is off by up to 29%, and the laptop was busy with other work. So treat our seconds as a shape, not as a server measurement.

The heart of the simulator is the vLLM path. Before each iteration, every running request needs room for one more token. If a new block is needed and none is free, the latest arrival gives up all its blocks. It goes back to the front of the queue.

A small case shows the rule. Say 2 blocks are free, and four running requests each need a new block. The first two get them. The third finds none, so the fourth, which arrived last, is preempted, and its blocks pay for the third. In the code, `need` is the number of new blocks a request needs, `free` the free blocks, and `hold` the blocks each request holds:

```python
        if paged:                                              # room for one more token in each running request
            k = 0
            while k < len(running):
                i = running[k]
                need = -(-(P[i] + gen[i] + 1) // block) - hold[i]
                while need > free and running[-1] != i:        # preempt the latest arrival: free all its blocks
                    v = running.pop(); free += hold.pop(v); waiting.appendleft(v); preempt += 1; preempted = True
                if need > free:                                # i itself is the latest arrival
                    running.pop(); free += hold.pop(i); waiting.appendleft(i); preempt += 1; preempted = True
                    break
                free -= need; hold[i] += need; k += 1
```

The expression `-(-x // block)` is the number of blocks that $$x$$ tokens need, rounded up. For 17 tokens and blocks of 16, it gives 2. In the Orca path there is no such loop. A request joins only if the buddy allocator finds a chunk for its whole reservation, and it never needs more.

> [!WARNING] What the simulator cannot show
> It is a model, not vLLM. Its clock comes from OPT-125M on a busy laptop, with a fit that is off by up to 29%. It joins the step times of a small model with the memory of a large one, and it ignores the cost of reading scattered blocks. What it shows reliably is the memory side: how many requests fit, and why.

> [!TIP] Try it yourself
> A request has a prompt of 100 tokens and an answer of 40. How many slots does each version of Orca give it, after the buddy rounding? And vLLM with blocks of 16, at the end?

<details><summary>The answer</summary>

Max: 2,048. Pow2: 100 + 64 = 164, rounded up to 256. Oracle: 140, rounded up to 256. vLLM: 9 blocks, so 144 slots.

</details>

> [!TAKEAWAYS] Key takeaways
> - **FasterTransformer** has very fast GPU code, but a batch stays together until its longest answer ends.
> - **Orca** lets requests in and out at every step, but it books one piece of memory for each whole answer.
> - **Three versions of Orca** guess the answer length: the maximum, the next power of two, or the true length. No real system can know the last one.
> - **For a request of 44 tokens,** they book 2,048, 64 and 64 slots. vLLM ends with 48.
> - **Our simulator** counts memory exactly, and takes its clock from steps measured on a laptop.

## Check yourself

<details><summary>Why does the paper compare with Orca (Oracle), if no such system can exist?</summary>

It is the best that guessing could ever reach. If vLLM beats it, better guessing is not the answer.

</details>

<details><summary>Why does even Oracle lose memory?</summary>

The buddy allocator rounds 44 up to 64. And the slots for later tokens wait empty.

</details>

<details><summary>Which request does vLLM stop when no block is free?</summary>

The one that arrived last. It goes back to the front of the queue and is computed again later.

</details>

Now we turn up the load. [Latency Against Load](vllm-latency-against-load.md) reads the main result of the paper.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

