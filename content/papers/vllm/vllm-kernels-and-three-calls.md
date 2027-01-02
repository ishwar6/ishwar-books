---
title: "The Kernels and Three Small Calls"
description: "Blocks mean many small reads and writes, and each start of a GPU job costs time. vLLM joins them into single jobs. We time the difference, and see how fork, append and free carry every way of decoding."
part: 4.5
covers: "§5"
date: 2026-10-24
tags: [llm-serving, inference, kv-cache, beam-search, tensor-parallelism]
---
You need ten things from the shop. You can go ten times, or you can go once with a list. The things are the same, but the walking is not.

A cache in small **blocks** tempts a program to go ten times. Each new token is one small write, each shared block may need one small copy, and each of them is a job for the GPU. This page reads how vLLM makes the list. It also shows the small interface that hides the blocks from everything above them.

Some terms first. The **KV cache** holds the keys and values of all tokens so far. The **block table** of a sequence says in which blocks they lie. A **reference count** says how many sequences use a block. **Copy-on-write** means that a sequence gets its own copy of a shared block before it writes into it.

## The implementation {§5}

> [!PAPER] · §5 · page 9
> [![The opening of §5, with 8.5K lines of Python and 2K lines of C++/CUDA code and custom CUDA kernels highlighted](/img/papers/vllm/p4-impl.png)](/img/papers/vllm/p4-impl.png)
>
> **What it says:** vLLM has a FastAPI frontend that extends the OpenAI API, and an engine of "8.5K lines of Python and 2K lines of C++/CUDA code". The scheduler and block manager are Python; "custom CUDA kernels" handle key operations such as PagedAttention.
>
> **What it means:**
>
> The split follows the cost. The scheduler and the block manager run once per step and deal with lists and counters. Python is fast enough for that, and easy to change. The work that reads every number of the running requests' cache, at every step, runs on the GPU in hand-written kernels.
>
> Our block manager is the same idea in one short Python class. What we cannot write in Python is the fast GPU side. The next two boxes show why it needs special kernels.

> [!DEFINITION] Kernel and kernel launch
> A **kernel** is a function that runs on the GPU, on many threads at once. A **kernel launch** is the CPU telling the GPU to start one. Each launch has a small fixed cost, so a thousand tiny kernels can cost more than the work they do.

> [!NOTE] Why joining kernels helps
> A GPU has thousands of small cores, but it does not run a whole program by itself. The CPU hands it one job at a time: "multiply these two matrices", "copy these bytes". Each job is a kernel. With NVIDIA's **CUDA**, programmers write their own kernels in a form of C++. A **thread** is one of the many copies of the kernel that run at once, each on its own piece of the data.
>
> Every launch has a fixed cost, a few microseconds on a server GPU, before any real work starts. Think of a trip to the shop. Buying ten things in ten trips costs ten journeys; buying them in one trip costs one. **Kernel fusion** is the one trip. Several small steps are joined into one kernel, so the fixed cost is paid once. The data also stays on the chip between the steps.
>
> The vLLM authors took the attention kernel of NVIDIA's FasterTransformer library and changed it to read keys and values through a block table.

## Three fused kernels {§5.1}

> [!PAPER] · §5.1 · page 9
> [![The first part of §5.1, with Fused reshape and block write, into a single kernel., Fusing block read and attention and assign a GPU warp to read each block highlighted](/img/papers/vllm/p4-kern-1.png)](/img/papers/vllm/p4-kern-1.png)
>
> **What it says:** (1) "Fused reshape and block write": the new KV cache is split into blocks, reshaped and saved at the places that the block table gives, all "into a single kernel". (2) "Fusing block read and attention": the attention kernel reads the cache through the block table on the fly, and they "assign a GPU warp to read each block".
>
> **What it means:**
>
> At every decoding step, every layer writes one new key and value per sequence into some slot of some block. In the prompt step, it writes a pair for every prompt token. Done naively, that is one small copy per token per layer. To *reshape* is to change the order of the numbers in memory, here so that a block is fast to read later. The fused kernel gets a list of target slots and writes them all in one launch.
>
> The second kernel is PagedAttention itself. It reads keys and values block by block, following the table, inside the attention computation. A **warp** is a group of 32 GPU threads that run in lockstep. Giving each block to one warp makes those threads read neighbouring addresses at the same time, which is the fast way to read GPU memory.

> [!PAPER] · §5.1 · page 9
> [![The end of §5.1, with Fused block copy, numerous invocations of small data movements and into a single kernel launch highlighted](/img/papers/vllm/p4-kern-2.png)](/img/papers/vllm/p4-kern-2.png)
>
> **What it says:** (3) "Fused block copy": the copies that copy-on-write asks for may touch scattered blocks. With one cudaMemcpyAsync call per block, that means "numerous invocations of small data movements". vLLM batches all of them "into a single kernel launch".
>
> **What it means:**
>
> In one step of a large beam search, dozens of blocks may need copy-on-write. Each copy is small: for OPT-13B, a block of 16 tokens is about 328 KB in each layer. Paid one launch at a time, the fixed costs add up. One kernel that gets the full list of (source, target) pairs does all of them in one go.

We try both fused writes in PyTorch on the laptop GPU. For the block write, 256 sequences each store one new key. The slot of a token is its physical block times 16 plus its offset inside the block. In the code, `B9` is 16, `lens` holds the length of each sequence, and `tables` its blocks. Length 37 is place 5 of the third block. If that is block 5, the slot is 5 × 16 + 5 = 85:

```python
slots = (tables[torch.arange(256), lens // B9] * B9 + lens % B9).to(GPU)       # where each new token goes
```

```python
def write_loop():
    for i, slot in enumerate(slots.tolist()):                  # plain numbers, or each write waits for the GPU
        cache[slot] = new[i]

def write_fused():
    cache.index_copy_(0, slots, new)
```

The copy-on-write test copies 128 scattered blocks, once with one copy per block and once with one batched copy. In the output, compare the two times on each line, and check that both ways give the same result:

```text
== 8. Kernels of §5.1 in PyTorch, on the laptop GPU (FP16, one layer's key cache: blocks x 16 x 12 x 64)
block write of 256 new tokens: one copy per token 0.79 ms (256 launches), one scatter 0.113 ms (1 launch); same cache: True; 7x
copy-on-write of 128 scattered blocks: one copy per block 0.66 ms, one batched copy 0.254 ms; same result: True; 2.6x
```

<figure class="fig"><svg viewBox="0 0 720 250" role="img" aria-label="Top: a row of many small launches, each with a fixed start cost and a little work, 0.79 ms in all. Bottom: one launch with one start cost and all the work, 0.113 ms."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Kernel fusion: 256 small writes against one batched write (our laptop GPU)</text><text class="t-tick t-strong" x="20.0" y="60.0" text-anchor="start">one launch per token</text><rect class="box" x="180.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="189.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="196.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="205.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="212.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="221.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="228.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="237.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="244.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="253.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="260.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="269.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="276.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="285.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="292.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="301.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="308.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="317.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="324.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="333.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="340.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="349.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="356.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="365.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="372.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="381.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="388.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="397.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="404.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="413.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="420.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="429.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="436.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="445.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="452.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="461.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="468.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="477.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="484.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="493.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="500.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="509.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="516.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="525.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="532.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="541.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="548.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="557.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="564.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="573.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="580.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="589.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="596.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="605.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="612.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="621.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="628.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="637.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="644.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="653.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="660.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="669.0" y="46.0" width="4.0" height="22.0" rx="1"/><rect class="box" x="676.0" y="46.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="685.0" y="46.0" width="4.0" height="22.0" rx="1"/><text class="t-tick" x="180.0" y="88.0" text-anchor="start">(32 of the 256 shown) each = fixed launch cost (grey) + tiny work (blue): 0.79 ms</text><text class="t-tick t-strong" x="20.0" y="132.0" text-anchor="start">one fused launch</text><rect class="box" x="180.0" y="118.0" width="9.0" height="22.0" rx="1"/><rect class="box-on" x="189.0" y="118.0" width="128.0" height="22.0" rx="1"/><text class="t-tick" x="180.0" y="160.0" text-anchor="start">one fixed cost, then all 256 writes together: 0.113 ms</text><text class="t-tick" x="20.0" y="206.0" text-anchor="start">The work is the same; the fused version pays the start-up cost once.</text><text class="t-tick t-muted" x="20.0" y="228.0" text-anchor="start">The bars are a sketch, not to scale; the times are from our run.</text></svg><figcaption>Kernel fusion in our run. Writing 256 new tokens with one launch each pays the fixed launch cost 256 times; one fused launch pays it once and does the same work. The bars are a sketch; the two times are from our laptop GPU.</figcaption></figure>

Both versions give the same cache, bit for bit. The single scatter is 7 times faster than 256 separate writes. Batching the 128 block copies makes them 2.6 times faster. A PyTorch call on an Apple GPU has much more overhead than a CUDA kernel launch, so the ratios on an A100 are different. The direction is the same: many small operations lose to one large one.

## Fork, append and free {§5.2}

> [!PAPER] · §5.2 · page 9
> [![§5.2, with fork, append, and free, creates a new sequence from an existing one, appends a new token and deletes the sequence highlighted](/img/papers/vllm/p4-api.png)](/img/papers/vllm/p4-api.png)
>
> **What it says:** vLLM builds all its decoding algorithms from three methods: "fork, append, and free". Fork "creates a new sequence from an existing one", append "appends a new token", and free "deletes the sequence". Parallel sampling forks the samples, appends tokens each step and frees finished ones; beam search and prefix sharing use the same calls.
>
> **What it means:**
>
> This is the [block manager that we built](part-4-sharing-scheduling-and-many-gpus.md#parallel-sampling). Parallel sampling is one fork per sample, then appends. Say a prompt fills 2 blocks and we want 3 answers. Three forks give 3 more tables and still 2 blocks. One append to each takes 3 new blocks, 5 in all.
>
> Beam search is: fork the winners, free the losers, append. A shared prefix is a fork of a stored sequence. Copy-on-write and reference counts hide inside the three calls, and the decoding code never touches a block.
>
> The authors add that future decoding methods can be built from the same three calls. The memory side would not change at all: a new method only decides when to fork, append and free.

> [!WARNING] What our small run cannot show
> A PyTorch call on a laptop GPU costs much more than a CUDA launch on a server. So treat 7 times and 2.6 times as a direction, not as a result for vLLM.

> [!TIP] Try it yourself
> A launch costs 5 microseconds, and writing one token costs 0.1. How long do 200 tokens take with one launch each, and with one fused launch?

<details><summary>The answer</summary>

One each: 200 × (5 + 0.1) = 1,020 microseconds. Fused: 5 + 200 × 0.1 = 25 microseconds. That is about 41 times faster.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Every kernel launch has a fixed cost.** Many tiny jobs pay it many times.
> - **Three fused kernels:** reshape and write blocks, read blocks inside attention, and copy many blocks at once.
> - **In our run,** one fused write of 256 tokens was 7 times faster than 256 single writes. One batched copy of 128 blocks was 2.6 times faster than 128 copies.
> - **fork, append and free** are the whole interface between decoding and memory. Reference counts and copy-on-write hide inside them.

## Check yourself

<details><summary>Why can the scheduler be written in Python, but not the attention kernel?</summary>

The scheduler works once per step on short lists. The kernel touches every number of the cache at every step.

</details>

<details><summary>How would you express parallel sampling with the three calls?</summary>

Fork once for each sample, append each new token, and free a sample when it ends.

</details>

<details><summary>What would a new way of decoding have to change in the memory code?</summary>

Nothing, if it can be built from the three calls. It only decides when to call them.

</details>

The system is built. Is it really faster? [Part 5](part-5-the-experiments.md) puts it under load.

<details>
<summary>Run it yourself</summary>

The script behind these five pages is [`code/papers/vllm/vllm_part4.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vllm/vllm_part4.py). It builds the block manager and runs parallel sampling, beam search and a shared prefix on it, each checked against `model.generate`. It measures the memory saved by sharing. It then simulates the scheduler with swapping and recomputation, and times both on the real model.

Last, it splits one layer over two simulated GPUs and tries two of the fused writes of §5.1. The numbers are saved in `results/part4.json`, and the full output is in `results/part4_stdout.txt`. On an Apple M-series laptop it takes under a minute.

```bash
pip install torch transformers datasets
python vllm_part4.py   # downloads facebook/opt-125m (about 250 MB) and tatsu-lab/alpaca
```

<figure><img src="/img/papers/vllm/part4-run.png" alt="Terminal output of vllm_part4.py: parallel sampling and beam search on the block manager, the memory saved by sharing, the shared prefix, the scheduler simulation, swapping against recomputation, tensor parallelism and the fused kernels" loading="lazy" /><figcaption>The full output of vllm_part4.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)
