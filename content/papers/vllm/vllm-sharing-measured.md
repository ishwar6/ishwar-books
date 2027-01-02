---
title: "Sharing, Measured: Samples, Beams, Prefixes and Chats"
description: "How much memory does sharing save on real requests? From 6% to 66%, depending on what is shared. We rebuild one of the paper's figures with a block manager and with a formula, and the two agree to every digit."
part: 5.5
covers: "§6.3, §6.4, §6.5, Figures 14 to 17"
date: 2026-10-24
tags: [llm-serving, inference, benchmarks, throughput, kv-cache]
---
One office prints a 20-page manual for each new worker. Another office keeps one copy on a shelf, and each worker adds only their own notes. How much paper does the second office save? It depends on how thick the manual is, and how long the notes are.

vLLM keeps the **KV cache**, the stored keys and values of a request, in **blocks** of 16 tokens. Several answers can use the same block. The paper tests this in four settings: several samples, beam search, a shared instruction, and a chat. This page reads the results, and we rebuild one of them in two ways.

The comparison is **Orca**, which stores a full copy for each answer. Its version **Oracle** knows the length of each answer in advance, which no real system can.

## Parallel sampling and beam search {§6.3}

> [!PAPER] · Figure 14 · page 11
> [![Figure 14 of the paper: normalized latency against request rate for parallel generation with 2, 4 and 6 samples, and beam search with width 2, 4 and 6, OPT-13B on Alpaca. vLLM bends last in every panel](/img/papers/vllm/p5-figure14.png)](/img/papers/vllm/p5-figure14.png)
> [![The paragraph on parallel sampling and beam search results, with share the KV cache for the prompt, vLLM brings more improvement, allows for more sharing and from 1.3x in basic sampling to 2.3x in beam search with a width of 6 highlighted](/img/papers/vllm/p5-parallel.png)](/img/papers/vllm/p5-parallel.png)
>
> **What it says:** in parallel sampling, all samples of one request "share the KV cache for the prompt". With more samples, "vLLM brings more improvement" over Orca. Beam search "allows for more sharing", so the gain is larger still. Over Orca (Oracle), it goes "from 1.3× in basic sampling to 2.3× in beam search with a width of 6".
>
> **What it means:**
>
> Each curve is flat while the server keeps up, and it bends where the queue starts to grow. From left to right, each request asks for more outputs: 2, 4 or 6 samples on top, 2, 4 or 6 beams below. Every system bends earlier, but Orca bends much earlier than vLLM. Orca stores the prompt once per output, and vLLM once per request.
>
> Beam search gains the most because its beams share more than the prompt. Beams [often agree](vllm-beam-search-and-shared-prefixes.md) for many tokens before they split, and vLLM keeps one copy of each shared block.

> [!PAPER] · Figure 15 · page 11
> [![Figure 15 of the paper: memory saving from sharing KV blocks for OPT-13B on Alpaca. Parallel sampling with 2, 4, 6 outputs: 6.09, 8.53, 9.79 percent. Beam search with width 2, 4, 6: 37.56, 53.13, 55.16 percent](/img/papers/vllm/p5-figure15.png)](/img/papers/vllm/p5-figure15.png)
> [![The paragraph on memory saving, with number of blocks we saved by sharing divided by the number of total blocks without sharing, 6.1% - 9.8%, 37.6% - 55.2%, 16.2% - 30.5% and 44.3% - 66.3% highlighted](/img/papers/vllm/p5-saving.png)](/img/papers/vllm/p5-saving.png)
>
> **What it says:** the saving is "the number of blocks we saved by sharing divided by the number of total blocks without sharing". On Alpaca it is "6.1% - 9.8%" for parallel sampling and "37.6% - 55.2%" for beam search. On ShareGPT it is "16.2% - 30.5%" and "44.3% - 66.3%".
>
> **What it means:**
>
> Parallel sampling saves little on Alpaca because Alpaca prompts are short. A prompt of 18 tokens is one full block of 16 plus a partial one. Only the full block stays shared; everything after it belongs to one sample. ShareGPT prompts are about eight times longer, so far more blocks are shared, and the saving roughly triples.
>
> Beam search saves much more, because beams share parts of their answers too, not only the prompt.

We rebuild the parallel sampling bars two ways. Method 1 is a small block manager with reference counts and copy-on-write, as in [Part 4](part-4-sharing-scheduling-and-many-gpus.md). Method 2 is a closed form. After the first step, only the $$\lfloor p / 16 \rfloor$$ full prompt blocks stay shared, so with $$n$$ samples and $$\ell = p + g$$ tokens each:

$$
\text{blocks without sharing} = n \left\lceil \frac{\ell}{16} \right\rceil, \qquad \text{blocks with sharing} = \left\lfloor \frac{p}{16} \right\rfloor + n \left( \left\lceil \frac{\ell}{16} \right\rceil - \left\lfloor \frac{p}{16} \right\rfloor \right)
$$

Read it this way. $$\lceil \ell / 16 \rceil$$ is the blocks one sample needs for $$\ell$$ tokens, rounded up. Without sharing, each of the $$n$$ samples has all of them. With sharing, the full prompt blocks are stored once, and each sample keeps only its own blocks after them.

A tiny example: $$p = 18$$, two samples, each with 6 new tokens, so $$\ell = 24$$. Without sharing, $$2 \cdot 2 = 4$$ blocks. With sharing, $$1 + 2 \cdot (2 - 1) = 3$$ blocks. That saves 1 block of 4, or 25%, at this step. For a whole dataset, we add up the blocks of every step of 300 requests, with and without sharing, and compare the two sums.

```python
def sharing_refcount(p, o, n, block=16):
    """Method 1: a block manager. The prompt blocks are mapped by all n samples (reference count n). When a sample
    writes into a block that others still map, it gets its own copy first (copy-on-write). Each step we count the
    physical blocks in use and the blocks that n separate copies would need."""
    ref, nxt = {}, 0

    def new_block():
        nonlocal nxt
        ref[nxt] = 1; nxt += 1
        return nxt - 1
    prompt_blocks = [new_block() for _ in range(-(-p // block))]
    for b in prompt_blocks:
        ref[b] = n
    tables, length = [list(prompt_blocks) for _ in range(n)], [p] * n
    with_sharing = without = 0
    for _ in range(o):                                         # each step, every sample writes one token
        for s in range(n):
            if length[s] % block == 0:
                tables[s].append(new_block())                 # the last block is full: take a fresh one
            elif ref[tables[s][-1]] > 1:                       # shared and about to change: copy-on-write
                ref[tables[s][-1]] -= 1; tables[s][-1] = new_block()
            length[s] += 1
        with_sharing += sum(1 for c in ref.values() if c > 0)
        without += sum(len(t) for t in tables)
    return with_sharing, without
```

```text
== 6. Figure 15a rebuilt: memory saved by sharing prompt blocks in parallel sampling (block size 16)
ShareGPT  2 samples: saved 20.74% (block manager), 20.74% (closed form)
ShareGPT  4 samples: saved 31.10% (block manager), 31.10% (closed form)
ShareGPT  6 samples: saved 34.56% (block manager), 34.56% (closed form)
Alpaca    2 samples: saved  4.51% (block manager),  4.51% (closed form)
Alpaca    4 samples: saved  6.76% (block manager),  6.76% (closed form)
Alpaca    6 samples: saved  7.52% (block manager),  7.52% (closed form)
paper, Figure 15a (Alpaca): 6.09%, 8.53%, 9.79%; §6.3 (ShareGPT): 16.2% to 30.5%
assumption: all samples of a request write as many tokens as the dataset answer (real samples differ)
```

The block manager and the formula agree to every digit. Our Alpaca savings, 4.51% to 7.52%, are a little under the paper's 6.09% to 9.79%. Our ShareGPT savings, 20.74% to 34.56%, are a little over its 16.2% to 30.5%. The pattern is the same: more samples save more, with diminishing returns, and long prompts save far more. One assumption shapes our numbers: every sample writes as many tokens as the dataset's answer, while real samples stop at different times. We did not rebuild beam search, whose sharing depends on the model's choices.

## Shared prefixes and chatbots {§6.4}

> [!PAPER] · §6.4 · page 12
> [![The shared prefix paragraph, with LLaMA-13B, English-to-German translation, single example, 5 examples, 1.67x higher throughput and 3.58x higher throughput highlighted](/img/papers/vllm/p5-prefix.png)](/img/papers/vllm/p5-prefix.png)
> [![Figure 16 of the paper: normalized latency against request rate for Orca Oracle and vLLM with a 1-shot prefix of 80 tokens and a 5-shot prefix of 341 tokens](/img/papers/vllm/p5-figure16.png)](/img/papers/vllm/p5-figure16.png)
>
> **What it says:** a translation test with "LLaMA-13B" on "English-to-German translation". Every prompt starts with the same prefix: an instruction and a "single example" (80 tokens) or "5 examples" (341 tokens). vLLM reaches "1.67× higher throughput" than Orca (Oracle) with the one-example prefix and "3.58× higher throughput" with five.
>
> **What it means:**
>
> Many services put the same long text in front of every user's input: instructions, rules, a few worked examples. 
>
> vLLM can compute the cache of that prefix [once](vllm-beam-search-and-shared-prefixes.md#shared-prefix). Every request then maps its blocks. Orca must store a fresh copy in each request's chunk.
>
> The longer the shared part, the bigger the win. With 80 shared tokens the gain is 1.67×. With 341 shared tokens it is 3.58×, the largest gain over Orca (Oracle) in the paper. Here vLLM saves not only memory but also compute, because the prefix is never processed again.

> [!PAPER] · §6.5 · page 12
> [![The chatbot paragraph, with concatenating the chatting history, last 1024 tokens, at most 1024 tokens, We do not store the KV cache between, 2x higher request, 1024 tokens for the request outputs and behave similarly highlighted](/img/papers/vllm/p5-chatbot.png)](/img/papers/vllm/p5-chatbot.png)
> [![The end of the paragraph, with resolves the problem of memory fragmentation and reservation highlighted](/img/papers/vllm/p5-chatbot-2.png)](/img/papers/vllm/p5-chatbot-2.png)
> [![Figure 17 of the paper: normalized latency against request rate on the chatbot workload; the three Orca versions bend together near 0.5 requests per second and vLLM near 0.85](/img/papers/vllm/p5-figure17.png)](/img/papers/vllm/p5-figure17.png)
>
> **What it says:** for a chatbot, the prompt is the chat history plus the new question, cut to the "last 1024 tokens", and the model writes "at most 1024 tokens". The KV cache is not kept between rounds of a conversation. vLLM sustains "2× higher request" rates than all three Orca versions, which "behave similarly", because the buddy allocator makes them reserve "1024 tokens for the request outputs" whatever they predict.
>
> **What it means:**
>
> Long chats fill the prompt to its 1,024-token limit, and any answer at all pushes the total past 1,024. The next power of two is 2,048. So Max, Pow2 and Oracle all get the same 2,048-slot chunk, and their curves lie close together.
>
> This is the buddy allocator's rounding at its worst. It shows why even a perfect length prediction cannot save a contiguous design. The blocks of vLLM grow 16 tokens at a time, so the same answer costs only the blocks it uses.

> [!TIP] Try it yourself
> Blocks hold 16 tokens. A prompt has 40 tokens, there are 4 samples, and each has written 10 tokens. How many blocks are used without and with sharing, and what is the saving?

<details><summary>The answer</summary>

Each sample has 50 tokens, so 4 blocks. Without sharing: 16 blocks. The prompt has 2 full blocks. With sharing: 2 + 4 × (4 − 2) = 10 blocks. The saving is 6 of 16, or 37.5%.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Parallel samples** share only the full blocks of the prompt. The paper saves 6.1% to 9.8% on short Alpaca prompts and 16.2% to 30.5% on ShareGPT.
> - **Beams** also share parts of their answers: 37.6% to 55.2%, and 44.3% to 66.3%.
> - **A shared instruction** of 341 tokens gave 3.58 times the throughput of Orca (Oracle), because it is stored once and computed once.
> - **In a chat with long prompts,** all three versions of Orca end up with the same 2,048 slots, and vLLM takes twice their load.
> - **Our two counts agree** in every digit: a block manager that simulates each step, and a formula.

## Check yourself

<details><summary>Why do short prompts save so little?</summary>

Only full blocks stay shared. A prompt of 18 tokens has one full block of 16, and everything after it belongs to one sample.

</details>

<details><summary>Why do the three versions of Orca behave the same in the chat test?</summary>

Most prompts are cut at exactly 1,024 tokens, so with any answer the total is more than 1,024. The next power of two is 2,048 for all three.

</details>

<details><summary>What saves computing time, and not only memory?</summary>

The shared prefix. Its keys and values are computed once, so each request computes only its own part. Its attention still reads the shared cache.

</details>

Every design has a price. [The Ablations and the Limits](vllm-ablations-and-limits.md) asks what the blocks cost, and when the idea is not worth it.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

