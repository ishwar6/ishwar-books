---
title: "SGLang Explained: How It Reuses Work, and How It Differs from vLLM"
description: "RadixAttention from a handbook example: KV reuse maths, real prefill timings, cache and scheduling simulations, and a fair comparison with today's vLLM."
date: 2026-10-08
tags: [inference, sglang, vllm, kv-cache, llm]
series: "LLM Inference from the Ground Up"
series_part: 5
motif: graph
accent: "#4fc3d9"
---

You are building an assistant for a company's employee handbook. Every request includes the same instructions and the same handbook, followed by a question:

```text
Request 1: instructions + handbook + "How much annual leave do I get?"
Request 2: instructions + handbook + "Can I carry unused leave forward?"
Request 3: instructions + handbook + "How do I apply for leave?"
```

The model must answer three different questions. But should it process the entire handbook from scratch three times?

**SGLang helps avoid that repeated work.** It is an inference engine: the software that loads a language model, accepts requests, runs the model, and sends back its answers. One of its central ideas, **RadixAttention**, finds prompt beginnings the model has already processed and reuses the saved computation.

vLLM, the engine from [Part 3](llm-inference-3-vllm.md), also reuses repeated prompt beginnings, and in its current engine it does so by default. So "which one caches?" is not the interesting question. Both do. These are the questions that separate them:

- How does each engine find the saved work?
- What does it throw away when memory runs out?
- In what order does it run the waiting requests?
- When does any of this make the user wait less?

The handbook assistant goes with us through all four.

> [!NOTE] Three kinds of numbers in this article
> Every number comes with its source, and the three kinds are kept apart.
>
> **Measured:** real prefill timings of Qwen2.5-0.5B (BF16) on an Apple M5 Pro GPU with PyTorch, the same setup as Parts 1 to 3. This measures the reuse operation itself; it is *not* a run of SGLang or vLLM.
>
> **Simulated:** cache and scheduling simulations in pure Python on a CPU. Where they report milliseconds, the times come from a cost model fitted to the measured timings. No NVIDIA GPU was available for this article, so no engine was benchmarked.
>
> **Reported:** results that the SGLang authors, the SGLang team or the vLLM team published, always with the hardware and versions they used.
>
> Engine defaults and flags were checked in the source code of SGLang (commit `b2cb249`) and vLLM (commit `c23ca06`), both from 8 October 2026.

## 1. What the inference engine does with your question

Serving a model to many people takes more than one forward pass. The engine queues incoming requests, puts work into batches, allocates memory, and returns the generated tokens to the right user.

Each handbook question goes through the two phases from [Part 1](llm-inference-1-prefill-and-decode.md#two-phases-reading-and-writing). In **prefill**, the engine runs the model over the instructions, the handbook and the question, and the user waits for the answer to begin. In **decode**, the model writes the answer one token at a time. Reusing a saved beginning shortens prefill only. The new answer still has to be generated.

SGLang accepts ordinary OpenAI-style requests, so you can put it behind an existing assistant. The original project also included a small Python language for connected model calls, for example "ask, then fork into three parallel judgements, then merge". That frontend is optional. This article is about the serving engine, which the paper calls the SGLang Runtime. [Sources: SGLang documentation](https://docs.sglang.io/), [original paper](https://arxiv.org/abs/2312.07104).

Most of the second request's input is exactly the same as the first request's. To avoid processing it again, we need to know what can be saved.

## 2. Save the model's working state, not the answer

As the model reads the handbook, each attention layer computes a **key** and a **value** for every token. Later positions read them. Within one answer, the engine already keeps them in the **KV cache**, so it never rebuilds the history at every step ([Part 2](llm-inference-2-kv-cache.md#what-exactly-is-stored)).

Now extend the idea **across requests**. After answering the annual-leave question, keep the handbook's KV state. When the carry-forward question arrives, reuse that state and compute only the new question's part.

The saved object is not the answer to the annual-leave question. It is the model's representation of the **shared prefix**, the identical run of token IDs at the very start of two prompts. The match is exact. Two passages that mean roughly the same thing do not count.

### Why the later question does not change the earlier handbook

A causal language model reads in one direction. A token position can use itself and earlier positions, but it cannot look at later ones.

In our prompt, the handbook comes **before** the question, so no handbook token can see the question. Changing the question therefore does not change the handbook's keys and values. The model, the preceding tokens and the positional setup must stay the same.

> [!PAPER] Zheng et al., SGLang · Section 3 · page 4
> [![The SGLang paper states: KV cache computation depends only on prefix tokens.](/img/sglang/paper-prefix.png)](/img/sglang/paper-prefix.png)
>
> **Context:** the authors are explaining when two model calls can share previously computed keys and values.
>
> **What it says:** the KV state at a position is determined by the input up to that position. In our example, the later question cannot change the earlier handbook state.
>
> **Why it matters:** keep the shared instructions and handbook before the changing question. The second request can then reuse the first request's handbook state and process only its new question. Putting different questions first would remove that shared beginning.
>
> [Read Section 3 of the paper](https://arxiv.org/pdf/2312.07104v2#page=4)

If the question comes first, the handbook can attend to a different question each time, so its states may differ and cannot be shared. A changed timestamp, chat template or tool definition near the beginning also shortens the reusable prefix. Keep the intended meaning when you arrange a prompt; do not move information only to improve a cache-hit number.

{{SK:s5_reuse|In short: put the shared text first and the changing question last. Then the second request finds the handbook ready and computes only its own question.}}

### A little maths: the same stored values, a different answer

Attention reads stored values by giving them weights. The current position's **query** sets those weights.

Take just two stored positions with one-number vectors. Their keys are 0 and 1, and their values are 2 and 6. With query 0, both keys score 0, so the weights are equal:

$$
o=\tfrac12(2)+\tfrac12(6)=4.
$$

Now choose query $$\ln 3$$, the number whose exponential is 3. The scores become 0 and $$\ln 3$$. Softmax exponentiates them, giving 1 and 3, then divides by their sum:

$$
\text{weights}=\left(\frac{e^0}{e^0+e^{\ln 3}},\frac{e^{\ln 3}}{e^0+e^{\ln 3}}\right)
=\left(\frac14,\frac34\right).
$$

The weighted result is now:

$$
o=\tfrac14(2)+\tfrac34(6)=5.
$$

**The keys and values stayed the same. The query changed, so the result changed.** Reusing KV does not force two questions to get the same answer. A language model repeats this operation with large vectors, many heads and many layers.

The companion code runs this example and also checks two complete causal-attention layers. Reusing an unchanged prefix agrees with recomputing the full sequence to floating-point precision (largest difference $$4.4\times10^{-16}$$). Reusing a *changed* prefix on purpose does not (largest difference 0.95). Section 4 repeats the check on a real model.

## 3. How big is the saved state?

Before the engine keeps the handbook's KV state, ask what that costs. [Part 2](llm-inference-2-kv-cache.md#what-exactly-is-stored) derived the size of one token's cache:

$$
\text{bytes per token}=2\times L\times H_{\mathrm{KV}}\times d_h\times b
$$

The 2 counts keys and values. $$L$$ is the number of layers, and $$H_{\mathrm{KV}}$$ is the number of KV heads per layer. $$d_h$$ is how many numbers one head stores, and $$b$$ is the bytes per number (2 for BF16). For Llama 3.1 8B that is 128 KiB per token.

Our handbook plus instructions is about 6,000 tokens. Stored once, on Llama 3.1 8B, that is

$$
6{,}000\times128\ \text{KiB}=768{,}000\ \text{KiB}=750\ \text{MiB}.
$$

The table adds the two Qwen models used in this series, from their published configurations ([Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json), [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json)):

| Model | Calculation | Per token | 6,000-token handbook |
|---|---|---:|---:|
| Qwen2.5-0.5B | $$2\times24\times2\times64\times2$$ | 12 KiB | 70 MiB |
| Qwen2.5-7B | $$2\times28\times4\times128\times2$$ | 56 KiB | 328 MiB |
| Llama 3.1 8B | $$2\times32\times8\times128\times2$$ | 128 KiB | 750 MiB |

This is the KV payload only: no model weights, no temporary working memory, no page-table overhead. Quantized caches, sliding-window layers and multi-GPU sharding all change the sum. A cached handbook is not free. It occupies memory that could hold more running requests, and that is why eviction (Section 7) exists.

## 4. What reuse saves: compute first, then time

### Counting the arithmetic

Suppose the cache already holds a prefix of $$P$$ tokens (instructions and handbook), and the new question adds $$S$$ suffix tokens. How much prefill work is left?

**The idea.** Each new token does two kinds of work. First, it is multiplied by every weight in the model. Second, in every layer its query is compared with the keys of every earlier position, and the result mixes their values.

**The equation.** For $$n$$ new tokens on top of $$c$$ cached ones,

$$
F(n,c)=\underbrace{2Nn}_{\text{weights}}+\underbrace{4Ld\left(nc+\tfrac{n(n+1)}{2}\right)}_{\text{attention}}.
$$

**Symbol by symbol.** $$N$$ is the number of non-embedding weights; each weight costs one multiply and one add per token, which gives $$2N$$. $$L$$ is the number of layers and $$d$$ the query width (heads × head size). New token $$i$$ attends to $$c+i$$ positions; summing over $$i=1\ldots n$$ gives $$nc+n(n+1)/2$$ query-key pairs. Each pair costs $$2d$$ for the score and $$2d$$ for mixing the value. Over all layers that is $$4Ld$$ per pair.

Without a cache, the request costs $$F(P+S,0)$$. With the prefix cached, it costs $$F(S,P)$$. The saving is the difference, and the speedup in arithmetic is their ratio:

$$
\text{FLOP ratio}=\frac{F(P+S,\,0)}{F(S,\,P)}.
$$

Notice what the cached version still pays: the $$nc$$ term. The new question **still attends to every cached handbook token**. Reuse removes the handbook's own computation, not the handbook from attention.

**Worked numbers for Qwen2.5-0.5B** ($$N=357{,}898{,}112$$ non-embedding weights, $$L=24$$, $$d=896$$), with a 2,048-token handbook and a 64-token question:

$$
F(2112,0)=2N(2112)+4(24)(896)\tfrac{2112\cdot2113}{2}\approx1{,}704\ \text{GFLOP}
$$

$$
F(64,2048)=2N(64)+4(24)(896)\left(64\cdot2048+\tfrac{64\cdot65}{2}\right)\approx57\ \text{GFLOP}
$$

That is a **30x** reduction in arithmetic. For scale, an 8,192-token prefix on Llama 3.1 8B needs about 132 TFLOP. Even at 100% of an H100's dense BF16 peak of 989 TFLOP/s, that takes 133 ms (a bound, not a measurement).

The companion script prints these numbers for every prefix length. It also prints the KV sizes from Section 3 and the whole-request arithmetic used later in this section:

[![Terminal output of simulate.py, sections 1 and 2. KV bytes per token: 12, 56 and 128 KiB for the three models. Prefill FLOP ratios for P = 512 to 8,192: 8.7x to 97.1x, against measured time ratios of 2.1x to 20.7x. Llama 3.1 8B with an 8,192-token prefix: 132 TFLOP, 133 ms at H100 peak. Whole-request times for answers of 1 to 1,000 tokens](/img/sglang/sim_math-run.png)](/img/sglang/sim_math-run.png)

### Measuring the time on a real model

Arithmetic is not time. So I ran the operation itself: Qwen2.5-0.5B in BF16 on an Apple M5 Pro GPU through PyTorch, the setup used in Parts 1 to 3. **Cold** means prefill handbook and question from nothing. **Warm** means the handbook's KV cache is already there and only the question is prefilled on top of it. Token IDs are random, because the content of the text does not change how long the arithmetic takes. Each time is the median of 9 runs after 3 warm-up runs.

```python
_, prefix_cache = prefill(prefix)                        # done once, then kept
cold_logits, _ = prefill(torch.cat([prefix, suffix], 1)) # everything from scratch
warm_logits, _ = prefill(suffix, copy.deepcopy(prefix_cache))  # only the new tokens
```

[![Terminal output of measure_prefix.py on Qwen2.5-0.5B, BF16, MPS. Cold and warm prefill times are 30.2 and 14.7 ms at P=512, 100.4 and 13.2 at 2048, and 462.3 and 22.3 at 8192. The next token is the same every time. Suffix sweep at P=2048: speedups 6.3x, 7.5x, 5.9x and 2.5x for S = 16, 64, 256 and 1024. Decode step: 12.71 ms](/img/sglang/measure_prefix-run.png)](/img/sglang/measure_prefix-run.png)

{{FIG:measured|Measured on a real model: prefill time with and without a cached prefix, for prefixes of 512 to 8,192 tokens and a 64-token question. The longer the shared beginning, the bigger the saving.}}

This run shows three things:

1. **The answer did not change.** In every case the cold and warm runs chose the same next token. The largest difference between their output scores was 0.0000 to four decimal places. Reuse is the same arithmetic done once, not an approximation.
2. **The saving grows with the shared prefix**, from 2.1x at 512 tokens to 20.7x at 8,192 tokens. Cold prefill grows with $$P$$, but the warm pass stays small.
3. **The time saving is smaller than the arithmetic saving.** At $$P=2048$$ the arithmetic falls 30x, but the time falls 7.6x. A 64-token pass on this GPU costs about 13 ms, however few FLOPs it has. One decode step costs about the same (12.71 ms in the same run). Reading the weights from memory and fixed overheads limit small passes, not arithmetic ([Part 1](llm-inference-1-prefill-and-decode.md)). That is also why $$S=16$$ was no faster than $$S=64$$ here.

To use these timings in simulations later, I fitted a simple cost model to all nine cold and warm measurements:

$$
t(n,c)\approx 11.0+0.0391\,n+3.80\times10^{-6}\,n\left(c+\tfrac n2\right)\ \text{ms},
$$

with $$n$$ new tokens on top of $$c$$ cached ones. The 11.0 ms constant is that fixed floor; the last term is attention to everything already there. It fits the cold runs within 10% and every point within 30%. The worst is the warm run at $$P=8192$$: 22.3 ms measured against 15.5 ms predicted. The model is good enough to compare scheduling orders on this machine, and not a model of any other GPU.

> [!WARNING] What this measurement can and cannot show
> It shows that reusing a prefix's KV cache gives identical output. It also shows how much prefill time that saves, for one request on one small model and one Apple GPU. It cannot show SGLang or vLLM throughput, batching effects, memory pressure, or data-centre GPU timings.
>
> On an H100 with an 8B model the absolute numbers are very different. The shape carries over: savings grow with $$P$$, and small passes have a floor.

### What the user actually waits for

Prefill is only the beginning. The whole request costs the time to the first token (TTFT), plus one decode step (TPOT) for every later answer token:

$$
T=\text{TTFT}+(n_{\text{out}}-1)\times\text{TPOT}.
$$

Prefix reuse shrinks TTFT and leaves TPOT alone, so the speedup of the whole request is

$$
\text{speedup}=\frac{t_{\text{cold}}+(n_{\text{out}}-1)\,\tau}{t_{\text{warm}}+(n_{\text{out}}-1)\,\tau},
$$

where $$\tau$$ is the decode step. With the measured values for a 2,048-token handbook ($$t_{\text{cold}}=100.4$$ ms, $$t_{\text{warm}}=13.2$$ ms, $$\tau=12.71$$ ms):

| Answer length | Cold request | Warm request | Speedup |
|---:|---:|---:|---:|
| 1 token | 100.4 ms | 13.2 ms | 7.63x |
| 20 tokens | 341.9 ms | 254.6 ms | 1.34x |
| 200 tokens | 2,629.7 ms | 2,542.4 ms | 1.03x |
| 1,000 tokens | 12,797.7 ms | 12,710.4 ms | 1.01x |

Same cache hit, very different value. For a "yes / no / which section" style answer it is a 7.6x faster response. For a long essay it barely matters to the person waiting. The GPU time saved can still go to other people's requests. vLLM's own documentation says the same thing about its prefix cache:

> [!PAPER] vLLM documentation · Automatic Prefix Caching · Limits
> [![vLLM docs: APC in general does not reduce the performance of vLLM. With that being said, APC only reduces the time of processing the queries (the prefilling phase) and does not reduce the time of generating new tokens (the decoding phase). So APC does not bring performance gain when vLLM spends most of the time generating answers to the queries, or new queries do not share the same prefix with any of existing queries.](/img/sglang/vllm-apc-limits.png)](/img/sglang/vllm-apc-limits.png)
>
> **Context:** the "Limits" section of vLLM's feature page for automatic prefix caching (APC).
>
> **What it says:** prefix caching only shortens prefill. It does not help when decoding dominates or when nothing is shared.
>
> **Why it matters:** this is engine-independent. It applies to SGLang's radix cache in exactly the same way, and it is what the table above computes. Measure TTFT and total time separately.
>
> [Read the vLLM page](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)

## 5. How SGLang finds the saved beginning: RadixAttention

Our assistant may answer thousands of questions. Some requests share the whole handbook; others share only the instructions. Some are follow-up turns of the same chat and share the whole previous conversation. Scanning every old prompt to find the longest match would be slow. We need an index.

> [!DEFINITION] Radix tree
> A **prefix tree** (trie) stores sequences so that sequences with a common beginning share a path from the root. A **radix tree** is the compact version. A stretch with no branch becomes one edge that carries the whole run of tokens, instead of one node per token.

In this small example, six invented token IDs stand for the shared instructions and handbook:

```text
shared beginning: 10 11 12 13 14 15
first question:                     20 21
second question:                    30 31
```

**First request.** The tree is empty. Compute all eight positions and record the sequence as one edge, pointing at its saved KV.

**Second request.** Follow the stored sequence from the root. The first six IDs match. The next ID is 30 instead of 20, so split the edge at that point. Reuse the six matching positions and compute the two new ones.

{{FIG:radix_steps|The branch appears exactly where the token sequences differ. Both questions refer to the same saved beginning, while their different continuations have separate state.}}

The tree says where to find the states. It is not the large array of states itself: the index lives on the CPU, while the KV tensors live in GPU memory. Splitting an edge changes the index only; the shared prefix is not recalculated or copied.

> [!PAPER] Zheng et al., SGLang · Section 3, "RadixAttention" · page 4
> [![Paper paragraph: a radix tree manages a mapping between sequences of tokens and their KV cache tensors, stored in a non-contiguous paged layout with one token per page; a simple LRU eviction policy evicts the least recently used leaf first; each node maintains a reference counter, and a node is evictable if its reference counter is zero; cached tokens and running requests share one memory pool](/img/sglang/paper-radix-lru.png)](/img/sglang/paper-radix-lru.png)
>
> **Context:** the core of Section 3, right after the authors define the radix tree.
>
> **What it says:** keys are token sequences, values are KV tensors kept in a paged layout with **one token per page**. Eviction removes the least recently used **leaf** first. A **reference counter** protects nodes that running requests are using. There is no separate fixed-size cache: cached tokens and running requests share one memory pool, and when enough requests are waiting the cache shrinks to zero in favour of a bigger batch.
>
> **Why it matters:** this paragraph is the whole design in miniature. One-token pages explain why SGLang can reuse a prefix to the exact token (Section 9 compares this with vLLM's blocks). Leaf-first eviction explains why a shared handbook survives while old questions are dropped (Section 7). The shared pool explains why caching never blocks running work.
>
> [Read Section 3](https://arxiv.org/pdf/2312.07104v2#page=4)

### Run the three-request example

Here is the small radix-tree implementation from the companion code in use:

```python
from experiments import Radix

prefix = [10, 11, 12, 13, 14, 15]
prompts = [
    prefix + [20, 21],
    prefix + [30, 31],
    prefix + [20, 40],
]
cache = Radix()

for number, prompt in enumerate(prompts, 1):
    reused = cache.match(prompt)
    print(f"request {number}: reuse {reused}, compute {len(prompt) - reused}")
    cache.insert(prompt)
```

[![Terminal output of walkthrough.py. Radix cache: request 1 reuses 0 and computes 8, request 2 reuses 6 and computes 2, request 3 reuses 7 and computes 1. Blocks of 4: the three requests reuse 0, 4 and 4 tokens and compute 8, 4 and 4. The attention example gives output 4.00 for query 0 and 5.00 for query ln(3)](/img/sglang/walkthrough-run.png)](/img/sglang/walkthrough-run.png)

Look at the third request. It shares the six-token beginning **and token 20** with the first request. Matching continues into that branch, stopping only when 40 differs from 21. The reusable part is discovered from the tokens; it does not have to end at a boundary we called "the handbook."

This example runs the lookup and insertion logic on the CPU. It counts token positions that need computing; it does not run a model for them. The full [`Radix` implementation](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/experiments.py) includes the edge splitting just illustrated, and it is checked against a brute-force longest-common-prefix search on 600 random requests.

### The paper's own picture

The paper draws the same process for a richer mix of traffic. It has two chat sessions, a batch of few-shot questions, and several samples of one question.

> [!PAPER] Zheng et al., SGLang · Figure 3 · page 5
> [![Figure 3 of the SGLang paper: nine snapshots of a radix tree. (1) empty; (2) one chat turn stored as a single edge; (3) a second turn appended; (4) a second chat session splits the system prompt edge; (5) memory runs out and node c is evicted; (6) a few-shot query adds a new branch at the root; (7) more few-shot queries split node e to share the examples; (8) the second chat session is evicted; (9) more samples for one question evict nodes i, k and l](/img/sglang/paper-fig3.png)](/img/sglang/paper-fig3.png)
>
> **Context:** Figure 3, with a long caption that walks through all nine steps. Green nodes are new, blue nodes are cache hits at that step, red nodes are evicted.
>
> **What it says:** the tree grows by appending and splitting, exactly as in our small example. When memory is short, whole branches that were not used recently disappear (steps 5, 8 and 9), while the shared system prompt at the top stays.
>
> **Why it matters:** look at step (7). Several few-shot questions share a long list of examples, and the tree splits node "e" so the examples are stored once and every question hangs below them. That is our handbook with several questions, drawn by the authors.
>
> [Read the figure on page 5](https://arxiv.org/pdf/2312.07104v2#page=5)

The SGLang team's launch post summarised which kinds of programs produce this sharing. Our handbook assistant is pattern (a); a support chat is pattern (c).

> [!PAPER] LMSYS blog, "Fast and Expressive LLM Inference with RadixAttention and SGLang" (January 2024) · Figure 3
> [![Four KV cache sharing patterns: (a) few-shot learning, where three prompts share the same few-shot examples; (b) self-consistency, where one question is answered three times; (c) multi-turn chat, where each turn shares the whole chat history; (d) tree-of-thought, where branches share a growing search history. Blue boxes are shareable, green and yellow are not](/img/sglang/blog-sharing-patterns.png)](/img/sglang/blog-sharing-patterns.png)
>
> **Context:** the section "Backend: Automatic KV Cache Reuse with RadixAttention".
>
> **What it says:** blue parts can be shared, green parts are each request's own input, yellow parts are each request's own output. The shareable part can be a fixed list of examples, one question, a growing chat history, or a branching search history.
>
> **Why it matters:** in (c) and (d) the shared part is a previous **output**. That is why both SGLang and vLLM also cache the KV of generated tokens: the next chat turn begins with the previous answer.
>
> [Read the post](https://www.lmsys.org/blog/2024-01-17-sglang/)

## 6. How much memory the tree shares

Reuse saves computation once. Sharing saves memory for as long as requests run together. If 32 people are asking about the handbook at the same moment, should there be 32 copies of its KV cache in GPU memory?

**The idea.** In a radix tree, every token position is stored once, on exactly one edge, however many requests pass through that edge.

**The equation.** Without sharing, memory is the sum of the request lengths. With a tree, it is the sum of the edge lengths:

$$
M_{\text{no sharing}}=\sum_{r}|r|,\qquad M_{\text{tree}}=\sum_{e\in\text{edges}}|e|.
$$

**Worked numbers.** Take 32 active requests, each with 512 instruction tokens, one of 4 handbook sections of 1,536 tokens, and its own 64-token question. Each request is $$512+1536+64=2112$$ tokens.

$$
M_{\text{no sharing}}=32\times2112=67{,}584\ \text{token slots}
$$

$$
M_{\text{tree}}=\underbrace{512}_{\text{instructions}}+\underbrace{4\times1536}_{\text{sections}}+\underbrace{32\times64}_{\text{questions}}=8{,}704\ \text{token slots}
$$

That is **7.8x** less KV memory, and the companion simulation gives the same two totals. Multiply by the bytes per token from Section 3. On Llama 3.1 8B, it is 8.25 GiB without sharing against 1.06 GiB with the tree. On Qwen2.5-0.5B, it is 0.77 GiB against 0.10 GiB.

{{SK:s5_tree|In short: a prompt is a path from the root to a leaf, and each part of the tree is stored once. For 32 simultaneous requests, the tree needs 8,704 token slots instead of 67,584.}}

More free memory means more requests fit in a batch, and Part 1 showed that bigger decode batches mean more tokens per second. That is the second, less obvious benefit of prefix sharing.

**Be careful what this compares against.** "No sharing" means an engine that copies the prefix into every request. vLLM shares too: identical full blocks are stored once and reference-counted ([Part 3](llm-inference-3-vllm.md)). So against vLLM the difference is not 7.8x. It is at most the partial-block tokens that blocks cannot share (Section 9).

## 7. When the cache fills up: LRU eviction

GPU memory is finite. Sooner or later, keeping one more handbook means dropping something else. The paper applies the **least recently used (LRU)** rule to leaves. **Evict the leaf that has gone unused the longest, and never evict anything a running request is using.**

**The equation.** Give every node $$v$$ a last-access time $$\tau(v)$$ and a reference count $$\text{ref}(v)$$ (how many running requests use it). While memory used exceeds capacity $$C$$, remove

$$
v^\star=\arg\min_{v\,\in\,\text{leaves},\ \text{ref}(v)=0}\ \tau(v).
$$

**Why leaves only, and why it is safe.** Every time a request uses a node, it walks through all the node's ancestors and touches them too. So a parent is always at least as recent as any of its children:

$$
\tau(\text{parent})\ \ge\ \max_{\text{children}}\tau(\text{child}).
$$

Plain LRU would therefore never remove a parent before its children anyway. Evicting only leaves keeps the tree well formed. The shared handbook sits above many questions, so it can only go after every question below it has gone.

A worked trace, with room for only 10 tokens:

{{FIG:lru|Leaf-first LRU with room for 10 tokens. When q3 arrives the oldest question branch (20 21) is evicted. Later q2 hits completely, and when q1 returns its branch must be recomputed; the least recently used leaf is now 40 41, so that goes. The handbook node is never evicted.}}

[![Terminal output of simulate.py, sections 3 and 4. Memory sharing: 67,584 token slots without sharing against 8,704 in the tree, ratio 7.8x. LRU trace with capacity 10: q1 computes 8, q2 reuses 6, and q3 reuses 6 and evicts 20 21. Then q2 reuses all 8, and q1 reuses 6 and computes 2](/img/sglang/sim_memory-run.png)](/img/sglang/sim_memory-run.png)

Current SGLang keeps exactly this rule as its default and adds alternatives. Its documentation states the leaf-first walk directly:

> [!PAPER] SGLang documentation · Radix Cache Eviction Policies
> [![SGLang docs: How eviction picks a victim. Eviction only ever considers evictable leaves: nodes whose KV is present, unlocked (no in-flight request holds them), and not shadowed by a child that still holds KV. The root is never evictable. The policy scores each candidate and the lowest score is evicted first. Once a leaf is evicted, its parent may become a leaf and re-enter the candidate set, so eviction walks a branch from its tip toward the root.](/img/sglang/sglang-eviction-doc.png)](/img/sglang/sglang-eviction-doc.png)
>
> **Context:** the page for the `--radix-eviction-policy` flag.
>
> **What it says:** only unlocked leaves are candidates, the lowest score goes first, and eviction walks up a branch from its tip.
>
> **Why it matters:** the policy only decides the *score*. The default score is recency (`lru`); the same page lists `lfu`, `slru`, `priority` and `tlru` as alternatives, for workloads where a stable hot set or tail first-token latency matters more than recency.
>
> [Read the SGLang page](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy)

One detail matters for the comparison later: in the source we checked, SGLang's [`RadixCache.evict`](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/mem_cache/radix_cache.py#L533) frees a chosen leaf **whole**. If the least recently used leaf is a 1,500-token handbook section, all 1,500 tokens go at once. Section 9 shows what that costs.

So a second handbook request can reuse the first request's work **only if that work is still in the cache**. A matching prompt alone does not guarantee a hit.

## 8. Hit rate and the expected saving

The paper defines the number that tells you whether all this is working:

$$
\text{cache hit rate}\ h=\frac{\text{cached prompt tokens}}{\text{total prompt tokens}}.
$$

The rate is weighted by tokens. A request that reuses 2,000 of its 2,064 tokens counts far more than one that reuses 10 of 50. Two consequences follow directly.

**Expected computation.** The prompt tokens that still need prefill are

$$
\text{computed tokens}=(1-h)\times\sum_r|r_{\text{prompt}}|.
$$

**Expected first-token time.** Suppose each handbook request either finds the handbook cached (probability $$p$$) or does not. With the measured times from Section 4,

$$
\mathbb{E}[t]=p\,t_{\text{warm}}+(1-p)\,t_{\text{cold}}.
$$

At $$p=0.5$$ that is $$0.5(13.2)+0.5(100.4)=56.8$$ ms; at $$p=0.9$$ it is 21.9 ms. The expected time falls in a straight line as the hit probability rises. Each extra percentage point of hits is worth the same, here about 0.87 ms.

{{FIG:hitrate|Expected prefill time for one handbook request against the probability that its 2,048-token handbook is still cached, using the measured cold (100.4 ms) and warm (13.2 ms) times on Qwen2.5-0.5B.}}

What hit rates happen in practice? The paper reports one production data point:

> [!PAPER] Zheng et al., SGLang · Section 6.2, "Production deployment" · page 8
> [![Paper paragraph: SGLang has been deployed in Chatbot Arena; after one month the authors observed a 52.4% RadixAttention cache hit rate for LLaVA-Next-34B and 74.1% for Vicuna-33B, from common system messages, reused example images and multi-turn chat histories, which reduces first-token latency by an average of 1.7x for Vicuna-33B](/img/sglang/paper-arena.png)](/img/sglang/paper-arena.png)
>
> **Context:** a live service, Chatbot Arena, with one SGLang worker per model because traffic per model was low.
>
> **What it says:** after one month, hit rates of 52.4% (LLaVA-Next-34B) and 74.1% (Vicuna-33B), and an average 1.7x lower first-token latency for Vicuna-33B.
>
> **Why it matters:** even real public chat traffic, with no deliberate prompt design, has a lot of repeated beginnings: system messages and chat histories. The numbers are specific to that service and those 2024 models; they tell you that measuring your own hit rate is worth it, not what it will be.
>
> [Read Section 6.2](https://arxiv.org/pdf/2312.07104v2#page=8)

## 9. How vLLM handles the same two requests

vLLM also reuses prefixes, and in its current engine this is **on by default**: [`enable_prefix_caching: bool = True`](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/cache.py#L141) in the version we checked. It finds saved work differently. It cuts every sequence into fixed-size **blocks** of 16 tokens by default, the same [KV blocks](llm-inference-3-vllm.md#the-same-idea-for-the-kv-cache) that PagedAttention stores. Each full block gets a **hash**, a compact fingerprint used to look it up.

> [!PAPER] vLLM documentation · Design · Automatic Prefix Caching
> [![vLLM design doc diagram: the sentence A gentle breeze stirred the leaves as children laughed in the distance split into three blocks; block 1 is identified by its own tokens; block 2 by the prefix plus its tokens; block 3 by the longer prefix plus its tokens](/img/sglang/vllm-hash-blocks.png)](/img/sglang/vllm-hash-blocks.png)
>
> **Context:** the opening of vLLM's design page for prefix caching, which describes vLLM's choice as "a hash-based approach".
>
> **What it says:** the third block is identified by its own tokens *and* all the tokens before it. In practice each block's hash combines the parent block's hash, the block's tokens, and extra values such as LoRA IDs, image hashes and a cache salt. The same page notes "We only cache full blocks" and that since v0.11 the default hash is SHA-256.
>
> **Why it matters:** chaining in the parent hash makes a block's key stand for the whole prefix up to that point, which is what a radix path does too. Two identical blocks that follow different beginnings get different keys and cannot be confused.
>
> [Read the vLLM design page](https://docs.vllm.ai/en/latest/design/prefix_caching/)

**The equation.** With block size $$B$$, block $$i$$'s key is

$$
k_i=H\big(k_{i-1},\ \text{tokens}_{(i-1)B+1\,\ldots\,iB},\ \text{extra}\big),\qquad k_0=\text{empty}.
$$

The reusable length for a new prompt is the longest run of blocks whose keys are all in the cache:

$$
\text{reused}=B\times\max\{\,j: k_1,\ldots,k_j\ \text{all cached}\,\}.
$$

With an unlimited cache, this equals the radix tree's exact match $$\ell$$ rounded down to whole blocks, $$B\lfloor \ell/B\rfloor$$. The companion code checks that identity on 300 random requests for each of $$B=1,4,16$$.

Use four-token blocks on our second request to see the rounding:

{{FIG:blocks|The second request against the first. A radix tree with one-token pages reuses six tokens. With four-token blocks, block 1 matches, but block 2 holds 14 15 30 31 instead of 14 15 20 21, so its hash differs and tokens 14 and 15 are recomputed.}}

### How much does rounding cost?

Suppose two prompts diverge at a random place inside a block. The reuse lost to rounding is $$\ell\bmod B$$, and each value $$0,1,\ldots,B-1$$ is equally likely:

$$
\mathbb{E}[\text{lost}]=\frac{0+1+\cdots+(B-1)}{B}=\frac{B-1}{2}.
$$

For vLLM's default $$B=16$$, that is 7.5 tokens per request on average; the simulation over 100,000 random prefix lengths gives 7.52. Next to a 2,048-token handbook it is noise. It matters only when the shared parts are short, or very many short shared pieces are stitched together.

[![Terminal output of simulate.py, sections 5 and 6. Mean tokens lost to rounding: 0.00, 7.52, 15.55, 31.56 and 63.57 for block sizes 1, 16, 32, 64 and 128. These match (B-1)/2. Then the capacity sweep: hit rates of the four caches at capacities of 4,096 to 65,536 tokens](/img/sglang/sim_capacity-run.png)](/img/sglang/sim_capacity-run.png)

This does **not** mean SGLang always reuses individual tokens while vLLM always uses blocks. In the source we checked, SGLang's page size defaults to one token on NVIDIA GPUs. But it is configurable, and some backends and models set larger pages. Its matcher rounds down to the page size exactly like blocks ([`RadixKey.match_at`](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/mem_cache/radix_cache.py#L182)).

### The vLLM picture: lookup, then allocation

vLLM's design page walks through a small example with four-token blocks. Here a second request shares its first 10 tokens with the first:

> [!PAPER] vLLM documentation · Design · Automatic Prefix Caching · Example, Time 3
> [![vLLM docs example: request 0 holds blocks 0 to 4 with hashes A-D, A-H, A-L, A-P; request 1, whose prompt shares 10 tokens, reuses blocks 0 and 1 (hashes A-D and A-H) and gets new blocks 5 and 6; a cache-blocks table maps hashes to block IDs; three free blocks wait in a doubly linked free queue](/img/sglang/vllm-example-time3.png)](/img/sglang/vllm-example-time3.png)
>
> **Context:** step "Time 3" of the worked example, with block size 4 and 10 blocks in total.
>
> **What it says:** "only the first 2 blocks (8 tokens) hit the cache, because the 3rd block only matches 2 of 4 tokens." The hash table maps a hash to a physical block; free blocks wait in a doubly linked queue.
>
> **Why it matters:** this is our `blocks` figure with real data structures: a dictionary from hash to block, plus a free queue. There is no tree, but the parent hash inside every key gives the same prefix meaning.
>
> [Read the example](https://docs.vllm.ai/en/latest/design/prefix_caching/#example)

Two more vLLM details complete the picture. When a whole prompt is already cached, vLLM still recomputes its **last token**. It needs that position's output scores to pick the first answer token ([`max_cache_hit_length = request.num_tokens - 1`](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/v1/core/kv_cache_manager.py#L295)). Our simulations apply the same rule to both caches. And vLLM's eviction is also LRU, with a twist:

> [!PAPER] vLLM documentation · Design · Automatic Prefix Caching · Free
> [![vLLM docs: when a request is finished, we free all its blocks if no other requests are using them (reference count = 0). The freed blocks are added to the tail of the free queue in the reverse order. This is because the last block of a request must hash more tokens and is less likely to be reused by other requests. As a result, it should be evicted first.](/img/sglang/vllm-free-reverse.png)](/img/sglang/vllm-free-reverse.png)
>
> **Context:** the "Free" operation, just before the "Eviction (LRU)" section.
>
> **What it says:** a finished request's blocks join the LRU free queue last block first, so its tail is evicted before its head.
>
> **Why it matters:** this is vLLM's version of "leaf first". The tail block of a request is the most specific part of it, like a leaf; the first blocks are the most widely shared, like the root's children. The difference is granularity: vLLM can drop *one 16-token block* from the end of a handbook, while SGLang's leaf eviction drops a whole leaf.
>
> [Read the Free section](https://docs.vllm.ai/en/latest/design/prefix_caching/#free)

### Does the tree win when memory is tight?

It is tempting to assume that the radix tree must give more hits. So I simulated both caches on one trace, under memory pressure. The trace has 600 requests, and they run one at a time. Each has 300 instruction tokens, one of six handbooks of 900 to 2,100 tokens, and a question of 20 to 90 tokens. A few handbooks are far more popular than the others (Zipf-like popularity).

Of all requests, 35% are follow-ups in an existing chat, so the previous answer becomes part of the prefix. Answers of 40 to 160 tokens are cached too. Four caches see the same trace:

- **radix, page 1:** leaf-first LRU, evicting a whole leaf, as in SGLang;
- **radix, trims leaf tails:** an ablation that shortens the LRU leaf from its end by only as many tokens as needed;
- **blocks of 16** and **blocks of 64:** hash-chained full blocks with an LRU free queue in reverse order, as in vLLM.

{{FIG:capacity|Token hit rate against cache capacity on the same 600-request trace. With a small cache the 16-token block cache beats the whole-leaf radix cache (58.0% against 52.5% at 4,096 tokens). Letting the radix cache trim leaf tails (58.3%) closes the gap, so eviction granularity, not the index shape, is what differs. With room for the working set all four reach 95% to 96%.}}

| Capacity (tokens) | Radix, page 1 | Radix, trims tails | Blocks of 16 | Blocks of 64 |
|---:|---:|---:|---:|---:|
| 4,096 | 52.5% | 58.3% | 58.0% | 57.0% |
| 8,192 | 78.3% | 81.6% | 81.3% | 80.5% |
| 16,384 | 94.4% | 94.7% | 94.4% | 93.6% |
| 32,768 | 96.3% | 96.3% | 95.9% | 95.0% |

This goes against the easy story:

- **With enough memory, the index hardly matters.** At 32,768 tokens every cache is within 1.3 points. The radix tree's small edge is the block-rounding loss computed above.
- **Under memory pressure, the block cache won in this simulation.** At 4,096 tokens, it kept 58.0% against 52.5%. The ablation shows why: a radix cache that may trim a leaf's tail gets 58.3%. Whole-leaf eviction throws away the useful start of a long handbook together with its end. Block eviction removes a sequence from its end, block by block.
- **This is a simulation, not an engine benchmark.** It runs one request at a time, has no concurrency, no batching, no real memory pool shared with running requests, and only one trace. It cannot tell you which engine has the higher hit rate on your traffic. It does show that "tree versus hash table" is the wrong question. Granularity of eviction, block size and what you count as capacity matter more.

{{SK:s5_evict|In short: when memory is short, the size of the piece you throw away matters more than the index. Both hit rates are simulated, with a cache of 4,096 tokens.}}

A simpler workload shows the other end, with enough memory. Every shared part is a multiple of 16 tokens and there is no capacity limit. Both indexes then compute exactly the same 6,144 tokens instead of 86,016.

{{FIG:work|With 1,024 shared instruction tokens, four 256-token sections and 64 unique 64-token questions (all multiples of 16) and no capacity limit, both indexes avoid the same 79,872 repeated token computations.}}

### Where PagedAttention fits

PagedAttention, from [Part 3](llm-inference-3-vllm.md), does a different job from the prefix cache, and the two are easy to mix up:

| Job | Question it answers |
|---|---|
| **Paged KV storage** | Where in memory should this request's keys and values go? |
| **Prefix-cache lookup** | Have these token positions already been computed, and where is their saved state? |

A radix tree can point to KV stored in pages; SGLang's paper says RadixAttention is "compatible with" paged attention and continuous batching, and its pages are simply one token long by default. RadixAttention does not replace the attention computation or make paging unnecessary. It is an index and an eviction policy on top of paged storage.

## 10. When the assistant gets busy: the order of requests matters

So far, one request finished before the next started, in arrival order. A real service has a queue. When several requests are waiting, the scheduler chooses which runs next, and that choice decides what is still in the cache when each request runs.

### The paper's idea: longest prefix first

> [!PAPER] Zheng et al., SGLang · Section 3, "Cache-aware scheduling" · pages 5 and 6
> [![Paper text: in the batch-processing setting we sort the requests by matched prefix length and prioritize requests with longer matched prefixes instead of using a first-come, first-served schedule. Theorem 3.1: for a batch of requests, we can achieve an optimal cache hit rate by visiting the radix tree of the requests in the depth-first search order, with a cache size at least the maximum request length; the longest-shared-prefix-first order is equivalent to a depth-first search order. While greedy cache-aware scheduling can achieve high throughput, it can lead to starvation; integration with fair scheduling is left as future work.](/img/sglang/paper-schedule.png)](/img/sglang/paper-schedule.png)
>
> **Context:** the paragraph after the hit-rate definition. The proof is in Appendix A.3, and the pseudocode (Algorithm 1) is in the research notes at the end of this article.
>
> **What it says:** sort the waiting requests by how much of each is already cached, and run the longest match first. For a batch known in advance, visiting the tree depth-first gives the best possible hit rate, as long as the cache can hold the longest single request; longest-prefix-first produces a depth-first order. The authors also warn that this greedy order "can lead to starvation".
>
> **Why it matters:** the theorem gives a lower bound on work. Every edge of the requests' tree must be computed at least once, so the minimum prefill is $$\sum_{e}|e|$$; depth-first order reaches it because it finishes everything under an edge before leaving it. The starvation warning is the price, and we will measure it.
>
> [Read pages 5 and 6](https://arxiv.org/pdf/2312.07104v2#page=6)

**The equations.** Suppose one server prefills the waiting requests one at a time, and request $$k$$ in the chosen order takes $$t_k$$. Then request $$k$$ gets its first token at

$$
W_k=\sum_{j\le k}t_j,\qquad \overline{W}=\frac1n\sum_{k=1}^{n}W_k=\frac1n\sum_{k=1}^{n}(n-k+1)\,t_k.
$$

Every request's time $$t_j$$ is added into the wait of everyone after it. A schedule that turns misses into hits early shortens not only those requests but every request behind them. And the lower bound from the theorem says the total computed tokens can never go below $$\sum_e |e|$$.

### A simulation: four handbooks, room for two

Now 32 handbook questions are waiting at once. They ask about four handbook sections and arrive in the order A B C D A B C D and so on. Each request is 512 instruction tokens, a 1,536-token section and a 64-token question. The cache holds 4,096 tokens: the instructions plus two sections and a few questions. One prefill runs at a time, timed with the cost model from Section 4.

The best possible work is the size of the tree: $$512+4\times1536+32\times64=8{,}704$$ tokens. We compare arrival order, which is first come, first served (**FCFS**), with the paper's longest prefix match (**LPM**) and a random order.

{{FIG:schedule|Thirty-two waiting requests, coloured by handbook section. In arrival order (FCFS) the scheduler switches section every request, so every section is evicted before it is needed again. Longest-prefix-match (LPM) runs all requests for one section together; each section is computed once.}}

| Order | Tokens computed | Hit rate | Last request done | Mean wait | Worst wait |
|---|---:|---:|---:|---:|---:|
| FCFS (arrival order) | 51,712 | 23.5% | 2,630 ms | 1,366 ms | 2,630 ms |
| Random | 27,136 | 59.8% | 1,550 ms | 841 ms | 1,550 ms |
| LPM (longest prefix first) | **8,704** | **87.1%** | **740 ms** | **421 ms** | **740 ms** |

LPM reached the theorem's lower bound exactly: 8,704 tokens. The arithmetic of the timeline is easy to check. Under FCFS the first request costs about 102 ms. Each of the other 31 still finds the instructions but misses its section, and costs about 82 ms, so $$102+31\times82\approx2{,}630$$ ms. Under LPM there are four section misses and 28 hits of about 14 ms: $$102+3\times82+28\times14\approx740$$ ms.

The mean wait falls from 1,366 ms to 421 ms. By the formula above, every millisecond saved early in the queue is saved again for everyone behind it.

Arrival order is the worst possible case here on purpose. It cycles through more sections than fit in the cache, which is exactly the "cache thrashing" the paper describes. With arrivals already grouped, FCFS would do as well as LPM.

### The price: starvation

Now a different situation. Handbook A is popular: 60 A questions arrive, one every 10 ms. Each takes about 14 ms with A cached, so a queue builds up. One handbook-D question arrives at 25 ms. D is not cached and needs a full section prefill.

{{FIG:starvation|Waiting times when a stream of cached handbook-A questions competes with one uncached handbook-D question. LPM keeps choosing the cached A requests, so D waits until the stream ends.}}

| Order | D question waits | A questions, mean | A questions, worst |
|---|---:|---:|---:|
| FCFS | 187 ms | 299 ms | 422 ms |
| LPM | **987 ms** | 221 ms | 341 ms |

LPM made the average A request faster but made the D user wait 5.3 times longer, until the A stream ended. In a real service with a never-ending A stream, D could wait much longer. That is the starvation the paper warns about.

[![Terminal output of simulate.py, sections 7 and 8. Tokens computed under fcfs, random and lpm: 51,712, 27,136 and 8,704. Mean waits: 1,366, 841 and 421 ms. In the starvation case, D waits 187 ms under fcfs and 987 ms under lpm](/img/sglang/sim_schedule-run.png)](/img/sglang/sim_schedule-run.png)

**What this simulation can and cannot show.** It isolates the effect of order on hit rate and waiting, with one server, one prefill at a time, no decode and no batching. Real engines batch many prefills and decodes per step (Part 3), so the gaps would be smaller and shaped differently. The direction of both effects, fewer misses with grouping and longer waits for the unlucky request, is what carries over.

{{SK:s5_order|In short: grouping questions about the same handbook saves work for almost everyone, and one unlucky request pays for it. All waits are simulated, and the two halves are two different runs.}}

### What the engines do today

This is where the paper and the current code differ, and where the comparison is most often overstated.

- **SGLang's default is first come, first served.** The `--schedule-policy` flag defaults to `fcfs` in the source we checked ([`schedule.py`](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/arg_groups/fields/schedule.py#L82)). The paper's longest-prefix-match is available as `lpm`, alongside `dfs-weight`, `lof`, `priority`, `random`, `routing-key` and others.
- **Even with `lpm`, very long queues fall back to FCFS.** When more than 128 requests are waiting, SGLang turns off the prefix matching and sorting because it is expensive ([`_determine_active_policy`](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/managers/schedule_policy.py#L271)).
- **SGLang also has an in-batch trick.** Several waiting requests may share a prefix that is not cached yet. SGLang can then run one of them first, so that the others hit the cache afterwards (the "in-batch prefix caching" check in the same file).
- **vLLM's scheduler offers `fcfs` and `priority`** ([`SchedulerPolicy`](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/scheduler.py#L159)); neither sorts the queue by cached prefix length.

> [!PAPER] SGLang documentation · Hyperparameter Tuning
> [![SGLang docs: If the workload has many shared prefixes, try --schedule-policy lpm. Here, lpm stands for longest prefix match. It reorders requests to encourage more cache hits but introduces more scheduling overhead.](/img/sglang/sglang-lpm-doc.png)](/img/sglang/sglang-lpm-doc.png)
>
> **Context:** the tuning guide's list of scheduler settings.
>
> **What it says:** LPM is a setting you *try* for prefix-heavy workloads; it costs scheduling overhead.
>
> **Why it matters:** if you benchmark SGLang with default flags, you are not testing the paper's cache-aware scheduling. Turn it on deliberately, and watch the slowest requests as well as the average.
>
> [Read the tuning guide](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning)

### Several servers: route to the warm one

With several replicas, *placement* is the same problem one level up. A request sent to the worker that already holds its handbook avoids rebuilding it; a request sent round-robin probably lands on a cold worker.

> [!PAPER] LMSYS blog, "SGLang v0.4" (December 2024) · Cache-Aware Load Balancer
> [![Diagram: round-robin data parallel routing in SGLang v0.3 sends prefix 1 and prefix 2 requests to both workers, about 20% cache hit rate; the cache-aware router in v0.4 keeps an approximate tree per worker and sends each prefix to one worker, about 75% cache hit rate](/img/sglang/blog-cache-aware-router.png)](/img/sglang/blog-cache-aware-router.png)
>
> **Context:** the "Cache-Aware Load Balancer" section of the v0.4 release post.
>
> **What it says:** the router keeps an approximate radix tree for each worker and sends a request to the worker with the longest match, while balancing load. On their benchmark, throughput went from 82,665 to 158,596 tokens/s and the hit rate from 20% to 75%.
>
> **Why it matters:** the team notes the benchmark had "multiple long prefix groups" that were "perfectly balanced", which is close to the best case. The idea is sound; your gain depends on how concentrated your prefixes are and how evenly they load the workers. A warm worker with a long queue can still lose to an idle cold one.
>
> [Read the post](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)

## 11. A second idea from the paper: decode JSON faster

Suppose the assistant must answer in a fixed format so another program can read it:

```json
{"employee": "Asha Rao", "leave_type": "annual", "days": 12}
```

Engines enforce such a format with **constrained decoding**. The schema becomes a grammar or a finite state machine (FSM). At each step, tokens that would break the format get probability zero. Both SGLang and vLLM do this today through grammar libraries. SGLang uses `xgrammar` by default and also offers `outlines` and `llguidance`. vLLM's default is `auto`, which chooses between backends such as `xgrammar` and `guidance`.

The SGLang paper noticed a waste. Much of a JSON answer is not a choice at all: after `{` the schema forces `"employee": "`. Decoding those characters one token per forward pass spends a full model step on text the model has no say in.

> [!PAPER] Zheng et al., SGLang · Figure 4 · page 6
> [![Figure 4 of the SGLang paper: (a) a normal FSM for the regex {"summary": " has one state per character; (b) the compressed FSM has a single edge carrying the whole string; (c) decoding with the normal FSM alternates tokens and LLM calls; (d) with the compressed FSM the tokens are added together before one LLM call](/img/sglang/paper-fig4.png)](/img/sglang/paper-fig4.png)
>
> **Context:** Section 4, "Efficient Constrained Decoding with Compressed Finite State Machine".
>
> **What it says:** where an FSM state has only one way forward, consecutive edges are merged into one **compressed edge**. The whole forced string can then be added in a single forward pass instead of one pass per token.
>
> **Why it matters:** this is **jump-forward decoding**. The model still processes the forced tokens (they enter the KV cache like a short prefill), but in one step. On the paper's JSON benchmark the authors report 1.6x higher throughput from the compressed FSM.
>
> [Read Section 4](https://arxiv.org/pdf/2312.07104v2#page=6)

**The equation.** If an answer has $$n_f$$ forced tokens grouped into $$r$$ forced runs, and $$n_m$$ tokens the model chooses, then

$$
\text{passes}_{\text{token by token}}=n_f+n_m,\qquad \text{passes}_{\text{jump}}=n_m+r.
$$

The saving is $$n_f-r$$ passes. It is large when forced runs are long (verbose keys, fixed templates) and small when the model writes most of the text.

**Worked numbers.** I tokenized our JSON answer with the real Qwen2.5 tokenizer and marked each token as forced or chosen. The model chooses where the free string `Asha Rao` ends, so its closing quote counts as a choice. After the fixed value `annual`, the closing quote is forced.

{{FIG:jump|The same 22-token JSON answer, decoded token by token (top) and with each run of forced tokens merged into one step (bottom): 15 forced tokens in 4 runs, 7 chosen tokens, so 22 passes become 11.}}

$$
n_f=15,\quad n_m=7,\quad r=4:\qquad 15+7=22\ \text{passes}\ \longrightarrow\ 7+4=11\ \text{passes}.
$$

[![Terminal output of simulate.py, section 9. The JSON answer has 22 tokens: 15 forced in 4 runs, and 7 free. Forward passes: 22 token by token and 11 with jump-forward](/img/sglang/sim_jump-run.png)](/img/sglang/sim_jump-run.png)

Look at the token `",` after `Rao`. This one token holds the model's closing quote and a forced comma. Tokens do not respect the grammar's boundaries, so a real implementation must handle text that is half forced and half chosen. The SGLang team's post on this method describes exactly that "tokenization boundary" problem and re-tokenizes the jumped text.

> [!PAPER] LMSYS blog, "Fast JSON Decoding for Local LLMs with Compressed Finite State Machine" (February 2024) · Figure 5
> [![Comparison of jump-forward decoding with compressed FSM and normal decoding: for a Harry Potter character JSON, jump-forward decoding prefills whole forced chunks such as the "age" key in orange while the model decodes only Har, ry, Pot, ter, 1, 1 and G in blue; normal decoding with an FSM needs a decode step for every token including braces, newlines and keys](/img/sglang/blog-jump-forward.png)](/img/sglang/blog-jump-forward.png)
>
> **Context:** the method section of the post that introduced jump-forward decoding.
>
> **What it says:** orange chunks are forced text added in one step; blue boxes are real decode steps. Once the model writes `G` for the house, `ryffindor",` is forced and jumped.
>
> **Why it matters:** forced text is not only punctuation and keys. With an enum, the first few characters can force the rest of the value.
>
> [Read the post](https://www.lmsys.org/blog/2024-02-05-compressed-fsm/)

**Current status.** In the SGLang source we checked, the grammar backends still define a `try_jump_forward` hook ([`base_grammar_backend.py`](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/constrained/base_grammar_backend.py#L119)), but no scheduler code calls it. So treat jump-forward decoding as a published idea with a measured result, not as something the default server does for you today.

Both engines' structured-output speed now comes mainly from fast grammar engines such as XGrammar. The SGLang v0.4 post reported up to 10x faster structured outputs from adopting it. Valid JSON can still hold wrong facts, so check those separately. [Sources: SGLang structured outputs](https://docs.sglang.io/docs/advanced_features/structured_outputs), [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/).

## 12. Two more things a busy server needs

### Prepare the next batch while the GPU runs the current one

Even when KV reuse works, the GPU can sit idle while the CPU prepares the next batch. The CPU has to match prefixes, allocate memory and build the input arrays.

**The equation.** Let CPU preparation take $$c$$ and GPU execution take $$g$$ per batch. A serial loop costs $$c+g$$ per batch. An overlapped loop costs $$\max(c,g)$$ once it is running. With $$c=2$$ ms and $$g=8$$ ms, 100 batches take 1,000 ms serially and $$2+8+99\times8=802$$ ms overlapped.

{{FIG:overlap|Orange is CPU preparation; blue is GPU execution. In the lower timeline, preparation for the next batch overlaps the current batch's GPU work. The durations are illustrative.}}

> [!PAPER] LMSYS blog, "SGLang v0.4" (December 2024) · Zero-Overhead Batch Scheduler
> [![Timeline from the post: the CPU launches compute batch 2, processes results of batch 1, launches sample batch 2 and prepares compute batch 3 while the GPU runs compute batch 2 and sample batch 2, then compute batch 3, with no idle gap on the GPU](/img/sglang/blog-overlap-scheduler.png)](/img/sglang/blog-overlap-scheduler.png)
>
> **Context:** the "Zero-Overhead Batch Scheduler" section. The team says the idea had been proposed earlier in NanoFlow.
>
> **What it says:** the scheduler runs one batch ahead, so the CPU work for batch 3 happens while the GPU computes batch 2. The team reported a 1.1x speedup over their previous version and stated that the feature is on by default.
>
> **Why it matters:** this saves idle time, not repeated computation; it is independent of prefix caching. It is also not unique to SGLang: vLLM's current configuration enables asynchronous scheduling by default unless an incompatible option is set ([`vllm/config/vllm.py`](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/vllm.py#L1615)).
>
> [Read the post](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)

### Keep more handbooks outside GPU memory

SGLang's **HiCache** extends the radix cache into host memory and optional storage backends. It is off by default (`--enable-hierarchical-cache`).

vLLM has a native option that offloads KV to CPU memory ([`kv_offloading_size`](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/cache.py#L266)) and connectors such as [LMCache](https://docs.vllm.ai/en/latest/examples/disaggregated/lmcache/). A host-memory hit still has to copy the KV back to the GPU before it can be used. [Source: HiCache design](https://docs.sglang.io/docs/advanced_features/hicache_design).

**The decision rule.** Fetching saved work pays off only if moving it is cheaper than recomputing it:

$$
\frac{\text{prefix bytes}}{\text{transfer bandwidth}}\ <\ t_{\text{recompute}}.
$$

For a 1 GiB prefix (8,192 tokens on Llama 3.1 8B) at an assumed effective 25 GB/s, the copy alone takes $$2^{30}/(25\times10^9)\approx43$$ ms. If recomputing that prefix takes 20 ms, a blocking copy loses; if it takes 200 ms, the copy wins. Lookup, allocation and contention add costs, and overlapping the copy with other work can hide some of them. The 25 GB/s is an assumption for the arithmetic, not a measurement.

## 13. What the paper measured, and what it does not tell you today

The headline numbers from the paper are real, but they compare SGLang with the vLLM of late 2023.

> [!PAPER] Zheng et al., SGLang · Figure 5 · page 7
> [![Figure 5 of the SGLang paper: normalized throughput on Llama-7B for SGLang, vLLM, Guidance and LMQL across MMLU, ReAct agents, generative agents, tree of thought, skeleton of thought, LLM judge, HellaSwag, JSON decoding, multi-turn chat short and long, and a DSPy RAG pipeline; SGLang is 1.0 on every task, vLLM ranges from near zero on HellaSwag to close to 1.0 on long multi-turn chat](/img/sglang/paper-fig5.png)](/img/sglang/paper-fig5.png)
>
> **Context:** Section 6. Llama-7B in FP16 on one NVIDIA A10G (24 GB); the baseline is vLLM **v0.2.5** with its default API server. A footnote says RadixAttention had by then been "partially integrated as an optional experimental feature" into vLLM, so the authors used the earlier version.
>
> **What it says:** up to 6.4x higher throughput and up to 3.7x lower latency across these workloads, from KV reuse, parallelism inside one program, and faster constrained decoding. On long multi-turn chat, where decoding dominates, there is almost no speedup.
>
> **Why it matters:** in late 2023 the baseline had no automatic prefix caching, so the gap measures "reuse versus no reuse" as much as "SGLang versus vLLM". Today vLLM caches prefixes by default. Use the figure to see *which workloads* benefit from reuse (few-shot, branching, agents), not as a current engine ranking.
>
> [Read Section 6](https://arxiv.org/pdf/2312.07104v2#page=7)

The same evaluation also measured what the tree costs when nothing is shared:

> [!PAPER] Zheng et al., SGLang · Section 6.3, "Overhead of RadixAttention" · page 9
> [![Paper paragraph: on a ShareGPT benchmark with no KV cache reuse opportunities, running 100 requests takes 74.3 seconds, while managing the RadixAttention data structures takes only 0.2 seconds, a negligible overhead of less than 0.3 percent, so RadixAttention can be on by default](/img/sglang/paper-overhead.png)](/img/sglang/paper-overhead.png)
>
> **Context:** the ablation section, testing the worst case for a cache: no reuse at all.
>
> **What it says:** 0.2 seconds of tree management out of 74.3 seconds, under 0.3%.
>
> **Why it matters:** the index is cheap compared with the model, which is why both engines can leave prefix caching on by default. Our own CPU simulation agrees in spirit: matching and inserting thousands of requests takes milliseconds of Python.
>
> [Read Section 6.3](https://arxiv.org/pdf/2312.07104v2#page=9)

## 14. So how does SGLang differ from vLLM?

We can now compare the engines on the problems we have actually worked through. Defaults are from the source code checked on 8 October 2026 (SGLang `b2cb249`, vLLM `c23ca06`) and can change between releases.

| Problem | SGLang | vLLM |
|---|---|---|
| Prefix caching on by default? | Yes (`--disable-radix-cache` turns it off) | Yes (`enable_prefix_caching=True`) |
| How saved work is found | Radix tree over token IDs | Hash table of chained full-block hashes (SHA-256 by default) |
| Reuse granularity | Page size; 1 token by default on NVIDIA GPUs | Block size; 16 tokens by default |
| Generated tokens cached? | Yes | Yes (full blocks) |
| Eviction | Leaf-first, whole leaf; `lru` default, also `lfu`, `slru`, `priority`, `tlru` | LRU free queue; a request's blocks freed last block first |
| Isolation between tenants | Extra key and cache salt in the radix key | `cache_salt` and extra hashes in the block key |
| Queue order | `fcfs` default; `lpm` and others opt-in; LPM falls back to FCFS above 128 waiting | `fcfs` or `priority` |
| Routing across replicas | `cache_aware` policy in SGLang Model Gateway, the router introduced in v0.4 | Not part of the engine; separate routing projects |
| CPU and GPU overlap | Overlap scheduler, on by default | Async scheduling, on by default when compatible |
| KV beyond GPU memory | HiCache (host memory, storage backends), off by default | Native CPU offloading, LMCache and other connectors |
| Structured output | Grammar backends, `xgrammar` default; jump-forward hook not called | Grammar backends, `auto` (for example `xgrammar`, `guidance`) |

**Both engines avoid repeated prefill for shared beginnings, by default.** The real differences are smaller and more specific than "tree versus no tree":

- **Matching.** Token by token against block by block, a difference of a few tokens per request.
- **Eviction.** A whole leaf against one block at a time. This mattered under tight memory in our simulation.
- **Queue order.** SGLang has an optional cache-aware order, with a starvation risk.
- **Routing.** SGLang comes with a cache-aware router.

Everything else on the list exists in both, under different names.

{{SK:s5_engines|In short: both engines reuse shared beginnings by default, and they differ in the details. Only a test with your own requests can choose between them.}}

For our handbook assistant, the useful question is: **which configuration answers our actual requests within the target time using less hardware?** Test at least these three cases:

1. **One shared handbook, many questions.** This shows the value of retaining and reusing the prefix.
2. **Many unrelated handbooks, more than fit in memory.** This tests eviction and, for SGLang, whether `--schedule-policy lpm` helps or starves anyone.
3. **Long generated answers.** This shows whether decoding dominates once input work is reduced.

Use the same model snapshot, hardware, request trace, and generation settings. Record time to first token, time to finish, completed requests per second, errors, answer quality and the engines' own cache-hit metrics. Test both a fresh cache and a deliberately warmed one, and report the slowest requests, not only the average. There is no universal winner independent of workload.

## 15. Try it yourself

The [companion code](https://github.com/ishwar6/ishwar-books/tree/main/code/sglang) contains every script, saved output and figure source used above.

### The CPU examples and simulations

From the repository root:

```bash
python3 -m venv /tmp/sglang-article-env
/tmp/sglang-article-env/bin/pip install -r code/sglang/requirements.txt
/tmp/sglang-article-env/bin/python code/sglang/walkthrough.py     # three-request trace, attention example
/tmp/sglang-article-env/bin/python code/sglang/experiments.py     # 64-request workload, attention equivalence
/tmp/sglang-article-env/bin/python code/sglang/simulate.py        # sections 3 to 11 of this article
/tmp/sglang-article-env/bin/python -m unittest discover -s code/sglang -p 'test_*.py'
```

`simulate.py` needs the saved timings in `results/measure_prefix.json` and the Qwen2.5 tokenizer (for the JSON example). The unit tests check both caches against a brute-force longest-prefix search, the leaf-first eviction rule, reference-count locking, and block eviction order.

### The real prefill measurement

`measure_prefix.py` needs PyTorch and Transformers, and runs on Apple GPUs (`mps`), NVIDIA GPUs (`cuda`) or slowly on a CPU:

```bash
python code/sglang/measure_prefix.py
```

It prints the table shown in Section 4 and saves the hardware, versions and every timing to `results/measure_prefix.json`.

### Then try a real model server

On a compatible GPU machine, install each engine in its own environment using its [SGLang installation guide](https://docs.sglang.io/docs/get-started/install) or [vLLM installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/). Use the same downloaded model snapshot for both, and start **one** server at a time on the same GPU:

```bash
# SGLang (radix cache is on by default; add --schedule-policy lpm to test cache-aware order)
python -m sglang.launch_server \
  --model-path /models/qwen2.5-0.5b-instruct-snapshot \
  --served-model-name comparison-model \
  --host 127.0.0.1 --port 30000
```

```bash
# vLLM (prefix caching is on by default in current versions)
vllm serve /models/qwen2.5-0.5b-instruct-snapshot \
  --served-model-name comparison-model \
  --host 127.0.0.1 --port 8000
```

Check the installed version's `--help` for available flags. The official request guides cover [SGLang](https://docs.sglang.io/docs/basic_usage/send_request) and [vLLM](https://docs.vllm.ai/en/latest/serving/online_serving/).

Then send two different questions after the same handbook-like prefix:

```bash
python3 code/sglang/probe_server.py \
  --url http://127.0.0.1:30000 --model comparison-model \
  --output /tmp/sglang-probe.json
```

Use port 8000 and a different output file for vLLM. The probe saves the answers, time to first nonempty text, total streaming time, and token usage when the server supplies it.

This checks that requests work. Two requests cannot establish a throughput winner, and a faster second response alone does not prove a cache hit; read the engine's cache metrics. **The GPU commands are a reproduction recipe and were not run for this article**, because no NVIDIA GPU was available. The [README](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/README.md) records what was run and the limits of each experiment.

## The whole part, on one page

| Question | Answer | Where the number comes from |
|---|---|---|
| What is saved? | The prefix's keys and values, not the answer | Causal attention; exact match on a real model |
| How big is it? | $$2LH_{\mathrm{KV}}d_hb$$ per token: 128 KiB on Llama 3.1 8B, 750 MiB per 6,000-token handbook | Arithmetic from model configs |
| How much prefill does it save? | 30x fewer FLOPs, 7.6x less time at $$P=2048$$, $$S=64$$ | Measured, Qwen2.5-0.5B on an M5 Pro |
| Does the whole request get faster? | 7.6x for a 1-token answer, 1.03x for 200 tokens | Measured prefill and decode, combined |
| How much memory does sharing save? | $$\sum_r|r|$$ down to $$\sum_e|e|$$: 7.8x for 32 handbook requests | Arithmetic, checked by simulation |
| Radix tree or hashed blocks? | Same reuse with ample memory; under pressure, eviction granularity matters more | Simulation, one trace |
| Does request order matter? | LPM reached the 8,704-token optimum (87.1% hits) against 23.5% for FCFS, but one request waited 5.3x longer | Simulation with a measured cost model |
| What did the paper report? | Up to 6.4x throughput against vLLM v0.2.5 (2023); 74.1% hits and 1.7x faster first token in Chatbot Arena | Reported by the authors |

Return to the three handbook questions at the start. Both SGLang and vLLM can keep the handbook's working state, find it again, and spend their effort only on each new question. SGLang finds it through a radix tree and offers a cache-aware order; vLLM finds it through chained block hashes. The handbook is processed once either way. How fast your assistant feels depends on the length of the shared part and the length of the answers. It also depends on whether the handbook is still in memory, and on who has to wait.

<details>
<summary>Research notes: the paper's scheduling algorithm, and a few details</summary>

> [!PAPER] Zheng et al., SGLang · Algorithm 1 · page 15
> [![Algorithm 1 of the SGLang paper, cache-aware scheduling for RadixAttention with continuous batching: get all waiting requests; match each request's prefix in the radix tree; sort the requests by matched prefix length; admit requests while their size fits the evictable plus available memory, increasing reference counters of their prefix nodes; merge them into the running batch; allocate memory, evicting from the tree if needed; run the batch; for finished requests decrease reference counters and insert them into the tree](/img/sglang/paper-alg1.png)](/img/sglang/paper-alg1.png)
>
> **Context:** Appendix A.2, the pseudocode behind Section 3's scheduling paragraph.
>
> **What it says:** matching, sorting (`requests.sort()`), admission against *evictable plus free* memory, reference-count increments, eviction on allocation failure, and insertion of finished requests back into the tree.
>
> **Why it matters:** admission counts evictable cached tokens as available memory. That is the "cached tokens and running requests share one pool" rule from Section 3 in code form: the cache gives way to running work.
>
> [Read Appendix A.2](https://arxiv.org/pdf/2312.07104v2#page=15)

- **Multi-GPU.** With tensor parallelism each GPU holds a shard of every KV tensor. The tree is the same on every GPU, so no extra synchronisation is needed (paper, Section 3). For data parallelism the paper describes a router that holds a meta-tree of the workers' trees (Appendix A.4). The v0.4 cache-aware router above follows the same idea with an approximate tree per worker.
- **Images.** For multimodal models, SGLang hashes each input image and uses the hash as the radix key for the image tokens. The same image is then reused (paper, Section 6.2). vLLM puts the image hash into the block's extra hash.
- **API models.** The paper's Section 5, "API speculative execution", is about black-box API models and does not apply to self-hosted serving, so it is left out here.
- **Source pins.** SGLang `b2cb24995d4adefb2628d73cbf9cf84dae896bc1` and vLLM `c23ca06b6d944579ad9d220297441236755b4744`, both 8 October 2026; the paper PDF is arXiv 2312.07104v2. Hashes are in `results/sources.json`.

</details>

## References

**Papers**

1. L. Zheng et al. [*SGLang: Efficient Execution of Structured Language Model Programs*](https://arxiv.org/abs/2312.07104). arXiv 2312.07104, version 2.
2. W. Kwon et al. [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180). SOSP 2023.

**Engineering blogs**

3. SGLang team. [*Fast and Expressive LLM Inference with RadixAttention and SGLang*](https://www.lmsys.org/blog/2024-01-17-sglang/). LMSYS blog, January 2024.
4. L. Yin, Y. Sheng, L. Zheng. [*Fast JSON Decoding for Local LLMs with Compressed Finite State Machine*](https://www.lmsys.org/blog/2024-02-05-compressed-fsm/). LMSYS blog, February 2024.
5. SGLang team. [*SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs*](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/). LMSYS blog, December 2024.

**Documentation**

6. vLLM. [Design: Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/), [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/), [Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/).
7. SGLang. [Radix Cache Eviction Policies](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy), [Hyperparameter Tuning](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning), [Structured Outputs](https://docs.sglang.io/docs/advanced_features/structured_outputs), [HiCache design](https://docs.sglang.io/docs/advanced_features/hicache_design).
8. Model configurations: [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json), [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json).

**Source code checked (8 October 2026)**

9. SGLang `b2cb249`: [schedule policy flag](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/arg_groups/fields/schedule.py#L82), [eviction policy flag](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/arg_groups/fields/memory.py#L25), [LPM fallback](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/managers/schedule_policy.py#L271), [radix cache](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/mem_cache/radix_cache.py#L533), [jump-forward hook](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/constrained/base_grammar_backend.py#L119).
10. vLLM `c23ca06`: [cache config](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/cache.py#L141), [scheduler config](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/scheduler.py#L159), [async scheduling default](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/vllm.py#L1615), [last-token rule](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/v1/core/kv_cache_manager.py#L295).

**Companion results**

11. [Prefill measurement](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/measure_prefix.json), [simulations](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/simulate.json), [small walkthrough](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/walkthrough_stdout.txt), [64-request experiment](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/experiments.json), [source pins](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/sources.json).
