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

You are building an assistant for a company's employee handbook. Every request carries the same instructions and the same handbook, followed by a new question:

```text
Request 1: instructions + handbook + "How much annual leave do I get?"
Request 2: instructions + handbook + "Can I carry unused leave forward?"
Request 3: instructions + handbook + "How do I apply for leave?"
```

The model must read all of it before it can answer. Can it do that work once, and keep it?

I tried this on a small model, with random tokens in the place of a real handbook. **Reading 8,192 tokens plus a question of 64 took 462 milliseconds. With the first part already saved, the same request took 22 milliseconds**, and the model chose the same next token.

**SGLang** and **vLLM** are inference engines, the programs that run a model and answer its requests. Both save this work by default. How do they find it again? What do they throw away when memory is full? And which request runs first? SGLang's central idea, **RadixAttention**, answers the first question. vLLM is the engine of [Part 3](llm-inference-3-vllm.md).

{{SK:s5_map|The path of this page. The six numbered stops are the main idea, and stop seven compares the two engines. The last row goes deeper, for readers who want the other ideas in SGLang or want to run the tests.}}

> [!TIP] The whole idea in one minute
> The notes a model makes on a shared beginning do not depend on what comes after it. So an engine can keep them and give them to the next request. SGLang finds them by walking a tree, token by token. vLLM finds them block by block, with fingerprints. Both must throw something away when memory is full, and the order of the queue decides how often the saved work is still there.

> [!NOTE] Three kinds of numbers on this page
> **Measured:** reading times of Qwen2.5-0.5B (BF16) on an Apple M5 Pro GPU with PyTorch. They time the reuse itself, not SGLang or vLLM.
>
> **Simulated:** caches and queues in pure Python, with times from a cost model fitted to the measured ones. I had no NVIDIA GPU, so I did not benchmark either engine.
>
> **Reported:** results that the authors or the engine teams published. Defaults and flags come from the [source code](#references), last checked on 31 December 2026.

## Save the model's working state, not the answer

As the model reads the handbook, each attention layer computes a **key** and a **value** for every token. The key helps a later token decide how relevant this one is. The value is what the later token then takes from it. These are the notes of [Part 2](llm-inference-2-kv-cache.md#what-exactly-is-stored), and within one answer the engine keeps them in the **KV cache**.

Now extend the idea **across requests**. After the annual-leave question is answered, keep the handbook's notes. When the carry-forward question arrives, compute only the new question.

The saved object is not the answer. It is the model's working state for the **shared prefix**, the identical run of token IDs at the very start of two prompts. The match is exact. Two passages that mean roughly the same thing do not count.

You still send the whole handbook with each request, and it still fills the model's context window. Reuse saves work. It does not make a longer prompt fit.

### Why the later question does not change the earlier handbook

A causal language model reads in one direction. A token can use itself and earlier tokens, but it cannot look at later ones. In our prompt the handbook comes **before** the question, so no handbook token can see the question. Change the question, and the handbook's keys and values stay the same.

> [!PAPER] Zheng et al., SGLang · Section 3 · page 4
> [![The SGLang paper states: KV cache computation depends only on prefix tokens.](/img/sglang/paper-prefix.png)](/img/sglang/paper-prefix.png)
>
> **What it says:** the KV state at a position is determined by the input up to that position.
>
> **What it means:**
>
> Keep the shared instructions and handbook before the changing question. The second request then processes only its new question.
>
> [Read Section 3 of the paper](https://arxiv.org/pdf/2312.07104v2#page=4)

If the question comes first, every handbook token can attend to a different question each time, so its notes cannot be shared. A changed timestamp, chat template or tool definition near the beginning also shortens the reusable prefix. To find the cause of a miss, turn both full prompts into token IDs and look for the first difference. One space can be enough, because it can change how the text is split.

{{SK:s5_reuse|In short: put the shared text first and the changing question last. Then the second request finds the handbook ready and computes only its own question.}}

### The same notes give a different answer to each question

If the notes are fixed, how can two questions get two answers? Each question brings its own **query**, and the query decides how much of each value to take. Attention does this in three steps. It scores every stored position against the query. It turns the scores into weights. Then it mixes the values with those weights:

$$
\begin{gathered}
s_i=\frac{q\cdot k_i}{\sqrt{d_h}}, \\[8pt]
w_i=\frac{e^{s_i}}{\sum_j e^{s_j}}, \\[8pt]
o=\sum_i w_i\,v_i .
\end{gathered}
$$

$$i$$ and $$j$$ run over the positions that the query can see, with stored keys $$k_i$$ and values $$v_i$$. $$q\cdot k_i$$ multiplies the two vectors number by number and adds the products. $$d_h$$ is the length of one head's vectors. The weights $$w_i$$ add up to 1, and $$o$$ is the output.

Take two stored positions with one-number vectors, so $$d_h=1$$. Their keys are 0 and 1, and their values are 2 and 6. With query 0, both scores are 0, so the weights are equal:

$$
o=\tfrac12(2)+\tfrac12(6)=4.
$$

Now choose query $$\ln 3$$, the number whose exponential is 3. The scores become 0 and $$\ln 3$$. Their exponentials are 1 and 3, so

$$
\begin{gathered}
w=\left(\frac{1}{1+3},\frac{3}{1+3}\right)=\left(\frac14,\frac34\right), \\[8pt]
o=\tfrac14(2)+\tfrac34(6)=5.
\end{gathered}
$$

**The keys and values stayed the same. The query changed, so the result changed.** A language model repeats this with long vectors, many heads and many layers.

The companion code also checks two complete causal-attention layers. Reusing an unchanged prefix agrees with recomputing the full sequence to floating-point precision (largest difference $$4.4\times10^{-16}$$). Reusing a *changed* prefix on purpose does not (largest difference 0.95).

### How big the saved state is

The notes take memory. Part 2 built the size of one token's notes:

$$
\text{bytes per token}=2\times L\times H_{\mathrm{KV}}\times d_h\times b
$$

The 2 counts keys and values. $$L$$ is the number of layers, and $$H_{\mathrm{KV}}$$ is the number of KV heads in each layer. $$d_h$$ is the vector length of one head, and $$b$$ is the bytes for each number (2 for BF16). Our instructions and handbook are about 6,000 tokens:

| Model | Calculation | Per token | 6,000 tokens |
|---|---|---:|---:|
| Qwen2.5-0.5B | $$2\times24\times2\times64\times2$$ | 12 KiB | 70 MiB |
| Qwen2.5-7B | $$2\times28\times4\times128\times2$$ | 56 KiB | 328 MiB |
| Llama 3.1 8B | $$2\times32\times8\times128\times2$$ | 128 KiB | 750 MiB |

This counts the notes only, without the model weights or working memory. Quantized caches, sliding-window layers and several GPUs change the sum. Saved notes take memory from running requests. That is why an engine must sometimes [throw it away](#when-the-cache-fills-up-drop-the-oldest-leaf).

## What reuse saves: the pause, not the writing

### Measured on a real model

I ran the reuse itself on Qwen2.5-0.5B. Prefill reads the prompt, saves its notes and gives the first token of the answer ([Part 1](llm-inference-1-prefill-and-decode.md)). **Cold** prefills the handbook and the question from nothing. **Warm** finds the handbook's notes ready and prefills only the question.

```python
_, prefix_cache = prefill(prefix)                        # done once, then kept
cold_logits, _ = prefill(torch.cat([prefix, suffix], 1)) # everything from scratch
warm_logits, _ = prefill(suffix, copy.deepcopy(prefix_cache))  # only the new tokens
```

The copy protects the saved notes from the next run, and it is made before the clock starts. An engine shares the saved blocks and copies nothing.

{{FIG:measured|Measured on a real model: prefill time with and without a saved prefix, for prefixes of 512 to 8,192 tokens and a 64-token question. The longer the shared beginning, the bigger the saving.}}

The run shows three things:

1. **The next token did not change.** The highest-scoring token agreed in all nine comparisons. In one of them the scores behind it differed, by up to 0.16.
2. **The saving grows with the shared prefix**, from 2.1x at 512 tokens to 20.7x at 8,192 tokens. The cold time grows with the prefix, and the warm time stays small.
3. **A small pass has a floor of about 13 ms.** A 64-token pass costs about as much as one decode step (12.71 ms in the same run). Reading the weights and starting the kernels set that floor, not arithmetic ([Part 1](llm-inference-1-prefill-and-decode.md#why-writing-is-190-times-slower)).

<details>
<summary>How the measurement was made, and its output</summary>

Token IDs are random, because the meaning of the text does not change how long the arithmetic takes. Each time is the median of 9 runs after 3 warm-up runs. A question of 16 tokens was no faster than one of 64, because of the same floor.

That 16-token question is also the one comparison where the scores differ. The two runs do the same mathematics, but on matrices of different shapes, and BF16 rounds each result. Such a difference can change a token when two candidates are almost equal. I compared one next token each time, not whole answers.

[![Terminal output of measure_prefix.py on Qwen2.5-0.5B, BF16, MPS. Cold and warm prefill times are 30.2 and 14.7 ms at P=512, 100.4 and 13.2 at 2048, and 462.3 and 22.3 at 8192. The next token is the same every time. Suffix sweep at P=2048: speedups 6.3x, 7.5x, 5.9x and 2.5x for S = 16, 64, 256 and 1024. Decode step: 12.71 ms](/img/sglang/measure_prefix-run.png)](/img/sglang/measure_prefix-run.png)

</details>

> [!WARNING] What this measurement can and cannot show
> It is one request on one small model and one Apple GPU. It cannot show the throughput of SGLang or vLLM, the effect of batches, or the times of a data-centre GPU. The shape carries over: savings grow with the prefix, and small passes have a floor.

### What the user waits for

Prefill is only the beginning. The whole request costs the time to the first token (TTFT), plus one step for every later token:

$$
T=\text{TTFT}+(n_{\text{out}}-1)\times\text{TPOT}.
$$

$$n_{\text{out}}$$ is the length of the answer, and TPOT is the average time between two of its tokens. For an estimate, let TTFT be the prefill alone and TPOT one decode step. A real client also waits for scheduling, text processing and the network. Reuse shrinks the first part and not the second, so the whole request becomes faster by

$$
\text{speedup}=\frac{t_{\text{cold}}+(n_{\text{out}}-1)\,\tau}{t_{\text{warm}}+(n_{\text{out}}-1)\,\tau},
$$

where $$t_{\text{cold}}$$ and $$t_{\text{warm}}$$ are the two prefill times and $$\tau$$ is the decode step. The writing time $$(n_{\text{out}}-1)\,\tau$$ stands above and below the line, so a long answer pushes the ratio towards 1. For a 2,048-token handbook we measured 100.40, 13.15 and 12.71 ms:

| Answer length | Cold request | Warm request | Speedup |
|---:|---:|---:|---:|
| 1 token | 100.4 ms | 13.2 ms | 7.63x |
| 20 tokens | 341.9 ms | 254.6 ms | 1.34x |
| 200 tokens | 2,629.7 ms | 2,542.4 ms | 1.03x |
| 1,000 tokens | 12,797.7 ms | 12,710.4 ms | 1.01x |

Every row saves the same 87.25 ms. A queue hides it too: add 100 ms of waiting to both sides, and the one-token answer is only $$200.40/113.15=1.77$$ times faster.

{{SK:s5_wait|In short: saved work shortens the pause before the first token. For an answer of one token that is almost everything. For a long answer the writing takes most of the time, and it does not get shorter.}}

The GPU time that a hit saves is not lost, even for a long answer. It can go to other people's requests. vLLM's documentation states the same limit for its own cache.

> [!PAPER] vLLM documentation · Automatic Prefix Caching · Limits
> [![vLLM docs: APC in general does not reduce the performance of vLLM. With that being said, APC only reduces the time of processing the queries (the prefilling phase) and does not reduce the time of generating new tokens (the decoding phase). So APC does not bring performance gain when vLLM spends most of the time generating answers to the queries, or new queries do not share the same prefix with any of existing queries.](/img/sglang/vllm-apc-limits.png)](/img/sglang/vllm-apc-limits.png)
>
> **What it says:** prefix caching only shortens prefill. It does not help when decoding dominates or when nothing is shared.
>
> **What it means:**
>
> This holds for SGLang's tree in the same way. Measure the time to the first token and the total time separately.
>
> [Read the vLLM page](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)

### Counting the arithmetic

Why is the warm request faster, and why not faster still? Count the work when the first $$P$$ tokens are saved and a question of $$S$$ tokens arrives. Each new token does two kinds of work. It is multiplied by every weight in the model. Then, in every layer, its query is compared with the keys of all earlier positions, and the result mixes their values. For $$n$$ new tokens on top of $$c$$ saved ones, the number of FLOPs is about

$$
F(n,c)\approx\underbrace{2Nn}_{\text{weights}}+\underbrace{4Ld\left(nc+\tfrac{n(n+1)}{2}\right)}_{\text{attention}}.
$$

- $$N$$ is the number of weights that every token passes, without the embedding. Each costs one multiply and one add, which gives $$2N$$ for each token.
- $$L$$ is the number of layers, and $$d$$ is the width of all query heads together (heads × $$d_h$$). One pair of a query and a key costs $$2d$$ for the score and $$2d$$ to mix the value. Over all layers that is $$4Ld$$.
- The bracket counts the pairs. New token $$i$$ looks at the $$c$$ saved tokens and at $$i$$ new ones, itself included. Add that up for $$i=1\ldots n$$.

Check the bracket by hand with 3 saved tokens and 2 new ones. The first new token looks at 4 positions and the second at 5, which makes 9 pairs. The formula gives $$2\cdot3+\tfrac{2\cdot3}{2}=9$$.

The formula leaves out small work: softmax, activations, normalisation and the output layer. That layer runs for one position only and adds about 0.27 GFLOP to both requests.

Without a cache the request costs $$F(P+S,0)$$. With the prefix saved it costs $$F(S,P)$$. For Qwen2.5-0.5B, $$N=357{,}898{,}112$$, $$L=24$$ and $$d=896$$. With a 2,048-token handbook and a 64-token question:

$$
\begin{aligned}
F(2112,0)&\approx2N(2112)\\
&\quad+4(24)(896)\tfrac{2112\cdot2113}{2}\\
&\approx1{,}704\ \text{GFLOP}
\end{aligned}
$$

$$
\begin{aligned}
F(64,2048)&\approx2N(64)\\
&\quad+4(24)(896)\left(64\cdot2048+\tfrac{64\cdot65}{2}\right)\\
&\approx57\ \text{GFLOP}
\end{aligned}
$$

$$
\text{FLOP ratio}=\frac{F(P+S,\,0)}{F(S,\,P)}=\frac{1{,}704}{57}\approx30 .
$$

What exactly did the saved prefix remove? Subtract one cost from the other:

$$
F(P+S,0)-F(S,P)=2NP+4Ld\,\frac{P(P+1)}{2}.
$$

That is the handbook's own trip through the weights, plus the handbook's attention to itself. Here it is $$1{,}703.7-57.3=1{,}646.4$$ GFLOP. The question's length $$S$$ is gone from the right side, because both requests still pay for the question. Its $$nc$$ term stays: the new question **still attends to every saved handbook token**.

The arithmetic falls 30x, but the measured time falls 7.6x, because of the floor.

For scale, an 8,192-token prefix on Llama 3.1 8B needs about 132 TFLOP. Even at 100% of an H100's 989 TFLOP/s, that takes 133 ms. This is a bound, not a measurement.

<details>
<summary>Research notes: all prefix lengths, and the cost model for the simulations</summary>

[![Terminal output of simulate.py, sections 1 and 2. KV bytes per token: 12, 56 and 128 KiB for the three models. Prefill FLOP ratios for P = 512 to 8,192: 8.7x to 97.1x, against measured time ratios of 2.1x to 20.7x. Llama 3.1 8B with an 8,192-token prefix: 132 TFLOP, 133 ms at H100 peak. Whole-request times for answers of 1 to 1,000 tokens](/img/sglang/sim_math-run.png)](/img/sglang/sim_math-run.png)

The simulations on this page need a time for any prefill. I fitted one line to all nine cold and warm measurements:

$$
t(n,c)\approx 11.0+0.0391\,n+3.80\times10^{-6}\,n\left(c+\tfrac n2\right)\ \text{ms},
$$

with $$n$$ new tokens on top of $$c$$ saved ones. The 11.0 ms is the fixed floor. The second term is the work on the weights, and the last term is attention to everything already there. For the warm request above, $$n=64$$ and $$c=2048$$ give $$11.0+2.5+0.5=14.0$$ ms, against 13.2 ms measured.

The line fits the cold runs within 13% and every point within about 30%. The worst point is the warm run at 8,192 tokens: 22.3 ms measured against 15.5 ms predicted. That is good enough to compare orders of requests on this machine, and says nothing about another GPU.

</details>

## How SGLang finds the saved beginning: RadixAttention

Our assistant may answer thousands of questions. Some share the whole handbook, others only the instructions, and a follow-up shares the whole chat before it. To compare a new prompt with every old one would be slow, so the engine needs an index.

Think of a folder path: you start at the top, and each step narrows down where you are. A **prefix tree** stores sequences so that a common beginning is one shared path from the root. A **radix tree** is its compact form. A stretch without a branch is one edge that carries the whole run of tokens, not one node for each token.

### Three requests, one tree

Let six invented token IDs, 10 to 15, stand for the instructions and the handbook. Two more IDs end each request.

{{SCENE:radix|In front is the tree, with one tile for each token. Behind it is GPU memory: each token owns one column through all 24 layers of Qwen2.5-0.5B, 12 KiB in total. Request 2 reuses 6 columns and request 3 reuses 7. The tree splits twice, and no column moves. One tree needs 11 columns, or 132 KiB. A copy for each request needs 24, or 288 KiB.}}

- **Request 1 is `10 11 12 13 14 15 20 21`.** The tree is empty. Compute all 8 positions and store them as one edge that points at the saved notes.
- **Request 2 ends in `30 31`.** Follow the edge from the root. Six IDs match, and the next one is 30, not 20. Split the edge there, reuse 6 positions and compute 2.
- **Request 3 ends in `20 40`.** It shares the handbook **and token 20**. The walk goes on into that branch and stops only at 40. Reuse 7 and compute 1.

So the reusable part is found from the tokens. It does not have to end at a border that we called "the handbook".

The tree says where the notes are. It does not hold them: the index lives on the CPU, and the keys and values live in GPU memory. So a split changes only the index. The keys and values are not computed again and do not move.

The end of a branch, such as `30 31`, is a **leaf**. A leaf can be removed when no running request needs it, so each part of the tree counts the requests that use it.

> [!PAPER] Zheng et al., SGLang · Section 3, "RadixAttention" · page 4
> [![Paper paragraph: a radix tree manages a mapping between sequences of tokens and their KV cache tensors, stored in a non-contiguous paged layout with one token per page; a simple LRU eviction policy evicts the least recently used leaf first; each node maintains a reference counter, and a node is evictable if its reference counter is zero; cached tokens and running requests share one memory pool](/img/sglang/paper-radix-lru.png)](/img/sglang/paper-radix-lru.png)
>
> **What it says:** keys are token sequences, values are KV tensors kept in a paged layout with **one token per page**. Eviction removes the least recently used **leaf** first. A **reference counter** protects nodes that running requests are using. There is no separate fixed-size cache: cached tokens and running requests share one memory pool, and when enough requests are waiting the cache shrinks to zero in favour of a bigger batch.
>
> **What it means:**
>
> One-token pages explain why SGLang can reuse a prefix to the exact token. Leaf-first eviction explains why a shared handbook survives while old questions are dropped.
>
> In the shared pool, saved work that nobody uses gives way to running requests. If running requests need all the memory, new ones must wait.
>
> [Read Section 3](https://arxiv.org/pdf/2312.07104v2#page=4)

<details>
<summary>The same example in code, and its output</summary>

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

This runs the lookup and the insertion on the CPU. It counts positions, and it does not run a model for them. The full [`Radix` implementation](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/experiments.py) includes the edge splitting. It agrees with a brute-force search for the longest common prefix on 600 random requests.

</details>

<details>
<summary>The paper's own picture, and four kinds of traffic that share a beginning</summary>

> [!PAPER] Zheng et al., SGLang · Figure 3 · page 5
> [![Figure 3 of the SGLang paper: nine snapshots of a radix tree. (1) empty; (2) one chat turn stored as a single edge; (3) a second turn appended; (4) a second chat session splits the system prompt edge; (5) memory runs out and node c is evicted; (6) a few-shot query adds a new branch at the root; (7) more few-shot queries split node e to share the examples; (8) the second chat session is evicted; (9) more samples for one question evict nodes i, k and l](/img/sglang/paper-fig3.png)](/img/sglang/paper-fig3.png)
>
> **What it says:** the tree grows by appending and splitting, exactly as in our small example. When memory is short, whole branches that were not used recently disappear (steps 5, 8 and 9), while the shared system prompt at the top stays.
>
> **What it means:**
>
> Look at step (7). Several few-shot questions share a long list of examples. The tree splits node "e", so the examples are stored once. That is our handbook with several questions.
>
> [Read the figure on page 5](https://arxiv.org/pdf/2312.07104v2#page=5)

The launch post shows which programs share like this. Our handbook assistant is pattern (a), and a support chat is pattern (c).

> [!PAPER] LMSYS blog, "Fast and Expressive LLM Inference with RadixAttention and SGLang" (January 2024) · Figure 3
> [![Four KV cache sharing patterns: (a) few-shot learning, where three prompts share the same few-shot examples; (b) self-consistency, where one question is answered three times; (c) multi-turn chat, where each turn shares the whole chat history; (d) tree-of-thought, where branches share a growing search history. Blue boxes are shareable, green and yellow are not](/img/sglang/blog-sharing-patterns.png)](/img/sglang/blog-sharing-patterns.png)
>
> **What it says:** blue parts can be shared, green parts are each request's own input, yellow parts are each request's own output.
>
> **What it means:**
>
> In (c) and (d) the shared part is a previous **output**. That is why both SGLang and vLLM also cache the KV of generated tokens: the next chat turn begins with the previous answer.
>
> [Read the post](https://www.lmsys.org/blog/2024-01-17-sglang/)

</details>

### The tree also saves memory

Reuse saves computation once. Sharing saves memory for as long as the requests run together. In a tree, every token position is stored once, on one edge, however many requests pass through it. So the memory is

$$
\begin{gathered}
M_{\text{no sharing}}=\sum_{r}|r|, \\[8pt]
M_{\text{tree}}=\sum_{e\in\text{edges}}|e|.
\end{gathered}
$$

$$|r|$$ is the number of tokens in request $$r$$, and $$|e|$$ is the number of tokens on edge $$e$$. The three small requests above need $$8+8+8=24$$ slots without sharing. The tree has the edges `10 to 15`, `20`, `21`, `40` and `30 31`, which is $$6+1+1+1+2=11$$.

Now take 32 real-sized requests. Each has 512 instruction tokens, one of 4 handbook sections of 1,536 tokens, and its own 64-token question, so 2,112 tokens in all:

$$
\begin{gathered}
M_{\text{no sharing}}=32\times2112=67{,}584, \\[8pt]
M_{\text{tree}}=\underbrace{512}_{\text{instructions}}+\underbrace{4\times1536}_{\text{sections}}+\underbrace{32\times64}_{\text{questions}}=8{,}704 .
\end{gathered}
$$

{{SK:s5_tree|In short: a prompt is a path from the root to a leaf, and each part of the tree is stored once. For these 32 requests, the ideal tree needs 8,704 token slots, not 67,584.}}

That is **7.8x** less memory, when every shared part is really stored once. On Llama 3.1 8B it is 1.06 GiB against 8.25 GiB. The free memory can hold more requests in the batch, and [a bigger batch writes more tokens per second](llm-inference-1-prefill-and-decode.md#the-fix-write-many-answers-in-one-step).

**This is the ideal.** If 32 requests arrive at a cold server together, several can compute the same handbook before any copy is ready to share.

It also compares with an engine that copies the prefix into every request. vLLM does not: it shares saved full blocks too. If two requests compute the same block at the same time, vLLM [keeps both copies](https://github.com/vllm-project/vllm/blob/11fe4dba2a474999d16fd6f4c34a28e2e89c80b3/vllm/v1/core/block_pool.py#L52). So against vLLM the gap is partly filled blocks plus such duplicates, not 7.8x.

## When the cache fills up: drop the oldest leaf

GPU memory is finite. Sooner or later, to keep one more handbook means to drop something else. SGLang drops the **leaf that has gone unused the longest**. This is the least recently used rule, or LRU. It never drops anything that a running request is using.

Say there is room for ten tokens. The handbook takes 6, so two questions of 2 tokens fit. This is a new story: its question 3 ends in `40 41` and shares only the handbook.

{{SK:s5_slots|In short: question 3 needs two slots, so the leaf that was used least recently must go. Question 2 comes back in time and is found whole. Question 1 comes back too late, and its end is computed again.}}

| Request | Oldest leaf | Removed | Reused | Computed |
|---|---|---|---:|---:|
| Question 1 (`20 21`) | none | nothing | 0 | 8 |
| Question 2 (`30 31`) | `20 21` | nothing | 6 | 2 |
| Question 3 (`40 41`) | `20 21` | `20 21` | 6 | 2 |
| Question 2 again | `30 31` | nothing | 8 | 0 |
| Question 1 again | `40 41` | `40 41` | 6 | 2 |

With room for 12, all three questions stay, and question 1 also comes back with 8 reused and 0 to compute. A matching prompt alone does not guarantee a hit. **The work must still be there.** (The table shows the lookup only. A real engine still computes the last token, as [explained below](#what-rounding-costs).)

Now the same rule in symbols. Give every part $$v$$ of the tree a last-access time $$a(v)$$ and a count $$\text{ref}(v)$$ of the running requests that use it. The parts that may go are

$$
E=\{\,v:\ v\text{ is a leaf and }\text{ref}(v)=0\,\}.
$$

While the cache is too full and $$E$$ is not empty, remove

$$
v^\star=\arg\min_{v\in E}\ a(v),
$$

the member of $$E$$ with the smallest, so the oldest, access time. For question 3, $$E$$ holds `20 21` and `30 31`, and `20 21` is older. If $$E$$ is empty, nothing can go, and new work must wait.

Why is it safe to look only at leaves? A request that uses one part walks through all the parts above it and touches them too. So a parent was always used at least as recently as its children:

$$
a(\text{parent})\ \ge\ \max_{\text{children}}a(\text{child}).
$$

The shared handbook sits above every question. It can go only after all of them have gone.

One detail matters later. SGLang's [`RadixCache.evict`](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/mem_cache/radix_cache.py#L533) frees the chosen leaf **whole**. If the oldest leaf is a 1,536-token handbook section, all 1,536 tokens go at once.

<details>
<summary>SGLang's documentation on eviction, and the output of the trace</summary>

> [!PAPER] SGLang documentation · Radix Cache Eviction Policies
> [![SGLang docs: How eviction picks a victim. Eviction only ever considers evictable leaves: nodes whose KV is present, unlocked (no in-flight request holds them), and not shadowed by a child that still holds KV. The root is never evictable. The policy scores each candidate and the lowest score is evicted first. Once a leaf is evicted, its parent may become a leaf and re-enter the candidate set, so eviction walks a branch from its tip toward the root.](/img/sglang/sglang-eviction-doc.png)](/img/sglang/sglang-eviction-doc.png)
>
> **What it says:** only unlocked leaves are candidates, the lowest score goes first, and eviction walks up a branch from its tip.
>
> **What it means:**
>
> The policy only decides the *score*. The default score is recency (`lru`). The same page lists `lfu`, `slru`, `priority` and `tlru` as alternatives. They suit workloads where a stable hot set or the slowest first tokens matter more than recency.
>
> [Read the SGLang page](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy)

[![Terminal output of simulate.py, sections 3 and 4. Memory sharing: 67,584 token slots without sharing against 8,704 in the tree, ratio 7.8x. LRU trace with capacity 10: q1 computes 8, q2 reuses 6, and q3 reuses 6 and evicts 20 21. Then q2 reuses all 8, and q1 reuses 6 and computes 2](/img/sglang/sim_memory-run.png)](/img/sglang/sim_memory-run.png)

The script numbers the handbook tokens 1 to 6. The rest of the trace is the table above.

</details>

### One number to watch: the hit rate

The paper defines the number that tells you whether all this works:

$$
\begin{gathered}
h=\frac{\text{prompt tokens found in the cache}}{\text{all prompt tokens}}, \\[8pt]
\text{to compute}=(1-h)\times\text{all prompt tokens}.
\end{gathered}
$$

It counts tokens, not requests. Our three small requests reused $$0+6+7=13$$ of 24 tokens, so $$h=54\%$$, and the other 11 were computed. 

The hit rate turns into waiting time. Start with $$R$$ requests, one after the other, that share a handbook which stays saved. The first is cold and the others are warm, so the mean prefill time is

$$
\bar t=\frac{t_{\text{cold}}+(R-1)\,t_{\text{warm}}}{R}.
$$

For ten requests that is $$(100.40+9\times13.15)/10=21.9$$ ms. In general, say a request finds the handbook saved with probability $$p$$. Its expected prefill time is

$$
\mathbb{E}[t]=p\,t_{\text{warm}}+(1-p)\,t_{\text{cold}},
$$

the warm time as often as it hits, and the cold time as often as it misses. Nine hits in ten, $$p=0.9$$, give the same 21.9 ms, and $$p=0.5$$ gives 56.8 ms. Each extra percentage point of hits is worth about 0.87 ms here.

Do not put $$h$$ in the place of $$p$$. One counts tokens and the other counts requests. If every request has a prefix of $$P$$ tokens and a question of $$S$$ tokens, and finds the prefix whole or not at all, then

$$
h=\frac{p\,P}{P+S}.
$$

With $$P=2048$$, $$S=64$$ and $$p=0.9$$, $$h=0.9\times2048/2112=87.3\%$$. The question itself is always new, so $$h$$ stays below $$p$$.

What do real services see? The SGLang authors ran it behind Chatbot Arena, a public chat service. After one month they reported hit rates of 52.4% for one model and 74.1% for another. For the second, the first token came 1.7 times sooner on average.

<details>
<summary>The paper's paragraph on that deployment</summary>

> [!PAPER] Zheng et al., SGLang · Section 6.2, "Production deployment" · page 8
> [![Paper paragraph: SGLang has been deployed in Chatbot Arena; after one month the authors observed a 52.4% RadixAttention cache hit rate for LLaVA-Next-34B and 74.1% for Vicuna-33B, from common system messages, reused example images and multi-turn chat histories, which reduces first-token latency by an average of 1.7x for Vicuna-33B](/img/sglang/paper-arena.png)](/img/sglang/paper-arena.png)
>
> **What it says:** after one month, hit rates of 52.4% (LLaVA-Next-34B) and 74.1% (Vicuna-33B), and an average 1.7x lower first-token latency for Vicuna-33B. The service ran one SGLang worker for each model, because traffic per model was low.
>
> **What it means:**
>
> Even public chat traffic, with no deliberate prompt design, has many repeated beginnings. The numbers belong to that service and those 2024 models. Measure your own.
>
> [Read Section 6.2](https://arxiv.org/pdf/2312.07104v2#page=8)

</details>

## How vLLM finds the same beginning: blocks with fingerprints

vLLM has no tree. It cuts every sequence into the fixed-size [KV blocks](llm-inference-3-vllm.md#the-same-idea-for-the-kv-cache) of Part 3 and gives each full block a **hash**, a short fingerprint of its content. The block's fingerprint also covers the fingerprint before it:

$$
\begin{gathered}
f_i=H\big(f_{i-1},\ \text{tokens of block } i,\ \text{extra}\big), \\[8pt]
f_0=\text{a fixed start value}.
\end{gathered}
$$

$$H$$ is the hash function, SHA-256 by default. $$f_{i-1}$$ is the fingerprint of the block before. The first block has none before it, so vLLM starts from the [hash of a seed](https://github.com/vllm-project/vllm/blob/11fe4dba2a474999d16fd6f4c34a28e2e89c80b3/vllm/v1/core/kv_cache_utils.py#L147). "Extra" holds anything else that must agree, such as a LoRA ID, an image hash or a salt for each customer. Because $$f_1$$ is inside $$f_2$$, and $$f_2$$ is inside $$f_3$$, one fingerprint stands for the whole prompt up to that point. A path in a radix tree does the same.

Take our first two requests and blocks of four tokens, with $$x$$ for the extra values:

$$
\begin{gathered}
f_1=H(f_0,\,[10,11,12,13],\,x), \\[8pt]
f_2=H(f_1,\,[14,15,20,21],\,x), \\[8pt]
f'_2=H(f_1,\,[14,15,30,31],\,x).
\end{gathered}
$$

$$f_1$$ is the same for both, so the first block is reused. $$f_2$$ belongs to request 1 and $$f'_2$$ to request 2. They differ, so the second block is a miss.

{{SK:s5_hash|In short: each fingerprint is made from its block and the fingerprint before it. Here the shared text is longer and fills two blocks. The second request finds both fingerprints in the table and reuses both blocks.}}

> [!PAPER] vLLM documentation · Design · Automatic Prefix Caching
> [![vLLM design doc diagram: the sentence A gentle breeze stirred the leaves as children laughed in the distance split into three blocks; block 1 is identified by its own tokens; block 2 by the prefix plus its tokens; block 3 by the longer prefix plus its tokens](/img/sglang/vllm-hash-blocks.png)](/img/sglang/vllm-hash-blocks.png)
>
> **What it says:** the third block is identified by its own tokens *and* all the tokens before it. In practice each block's hash combines the parent block's hash, the block's tokens, and extra values such as LoRA IDs, image hashes and a cache salt. The same page notes "We only cache full blocks" and that since v0.11 the default hash is SHA-256.
>
> **What it means:**
>
> Two identical blocks that follow different beginnings get different keys and cannot be confused.
>
> [Read the vLLM design page](https://docs.vllm.ai/en/latest/design/prefix_caching/)

### What rounding costs

Stay with those two requests. They begin with the same six tokens. The first four fill a block that matches. The other two, 14 and 15, sit in a block that also holds the question, and that block differs. So six tokens match, and only four are reused.

There is one more rule. Even when the whole prompt is saved, the engine must compute its **last token**. It needs the scores at that position to pick the first token of the answer. For a saved prompt of eight tokens that leaves seven, and seven rounds down to four.

Both rules fit in one formula. Say the prompt has $$m$$ tokens, the first $$\ell$$ of them match saved ones, and a block holds $$B$$ tokens. An ordinary model then reuses

$$
\text{reused}=B\left\lfloor \frac{\min(\ell,\,m-1)}{B}\right\rfloor .
$$

The brackets round down to a whole number. Request 2 has $$m=8$$, $$\ell=6$$ and $$B=4$$, which gives $$4\lfloor 6/4\rfloor=4$$. A whole saved prompt of 2,048 tokens with blocks of 64 gives $$64\lfloor 2047/64\rfloor=1984$$. The missing last token costs a whole block ([source](https://github.com/vllm-project/vllm/blob/11fe4dba2a474999d16fd6f4c34a28e2e89c80b3/vllm/v1/core/kv_cache_manager.py#L507)). SGLang has the same rule, but with one-token pages it computes only one token again.

{{FIG:blocks|The second request against the first. A radix tree with one-token pages reuses six tokens. With four-token blocks, block 1 matches, but block 2 holds 14 15 30 31 and not 14 15 20 21. So its hash differs, and tokens 14 and 15 are computed again.}}

How much is lost on average? Say two prompts part at a random place inside a block. The loss is then between 0 and $$B-1$$ tokens, and each number is equally likely:

$$
\mathbb{E}[\text{lost}]=\frac{0+1+\cdots+(B-1)}{B}=\frac{B-1}{2}.
$$

For $$B=4$$ that is $$(0+1+2+3)/4=1.5$$ tokens. For blocks of 16, the vLLM default until November 2026, it is 7.5. For blocks of 64, the default [since version 0.34](https://github.com/vllm-project/vllm/releases/tag/v0.34.0), it is 31.5. My simulation over 100,000 random prefix lengths gives 7.52 and 31.56. Next to a 2,048-token handbook both are small. They matter when the shared parts are short.

This does **not** mean that SGLang always works token by token. Its page size starts at one token on NVIDIA GPUs, but you can change it. [Some attention backends](https://docs.sglang.io/docs/advanced_features/attention_backend) need pages of 16 to 128 tokens. SGLang then [rounds down](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/mem_cache/radix_cache.py#L182) in the same way. In the other direction, vLLM can match in smaller steps than a block for models that mix several kinds of cache ([`prefix_match_unit`](https://github.com/vllm-project/vllm/blob/11fe4dba2a474999d16fd6f4c34a28e2e89c80b3/vllm/config/cache.py#L222)).

<details>
<summary>vLLM's own example with real data structures</summary>

> [!PAPER] vLLM documentation · Design · Automatic Prefix Caching · Example, Time 3
> [![vLLM docs example: request 0 holds blocks 0 to 4 with hashes A-D, A-H, A-L, A-P; request 1, whose prompt shares 10 tokens, reuses blocks 0 and 1 (hashes A-D and A-H) and gets new blocks 5 and 6; a cache-blocks table maps hashes to block IDs; three free blocks wait in a doubly linked free queue](/img/sglang/vllm-example-time3.png)](/img/sglang/vllm-example-time3.png)
>
> **What it says:** "only the first 2 blocks (8 tokens) hit the cache, because the 3rd block only matches 2 of 4 tokens." The hash table maps a hash to a physical block; free blocks wait in a doubly linked queue.
>
> **What it means:**
>
> This is our small block example with real data structures: a dictionary from hash to block, and a queue of free blocks.
>
> [Read the example](https://docs.vllm.ai/en/latest/design/prefix_caching/#example)

</details>

### Does the tree win when memory is tight?

vLLM also drops the least recently used work first, but in smaller pieces.

> [!PAPER] vLLM documentation · Design · Automatic Prefix Caching · Free
> [![vLLM docs: when a request is finished, we free all its blocks if no other requests are using them (reference count = 0). The freed blocks are added to the tail of the free queue in the reverse order. This is because the last block of a request must hash more tokens and is less likely to be reused by other requests. As a result, it should be evicted first.](/img/sglang/vllm-free-reverse.png)](/img/sglang/vllm-free-reverse.png)
>
> **What it says:** a finished request's blocks join the LRU free queue last block first, so its tail is evicted before its head.
>
> **What it means:**
>
> This is vLLM's version of "leaf first", with the first blocks as the trunk. The difference is the size of the piece. vLLM can drop *one block* from the end of a handbook, while SGLang drops a whole leaf.
>
> [Read the Free section](https://docs.vllm.ai/en/latest/design/prefix_caching/#free)

Say a new request needs 128 more slots, and the oldest work is a handbook section of 1,536 tokens. A tree that drops the whole leaf loses all 1,536. Blocks lose two from the end and keep 1,408.

{{SK:s5_evict|In short: when memory is short, the size of the piece you throw away matters more than the index. The upper half is one worked example. The hit rates below come from the simulation that follows.}}

Does that matter over many requests? I simulated both caches on one trace of 600 requests, one at a time. Each request has 300 instruction tokens, one of six handbooks of 900 to 2,100 tokens, and a question of 20 to 90 tokens. A few handbooks are far more popular than the others. Of all requests, 35% follow up in an existing chat, so the previous answer is part of their prefix.

Four caches run on it. Two are block caches, with blocks of 16 and of 64. One is SGLang's tree, which drops whole leaves. The last is an experimental tree of my own, which may cut only the end off a leaf.

{{FIG:capacity|Simulated: hit rate against cache size on the same 600 requests. Start at 4,096 tokens. The ordinary tree gets 52.5%. To let it cut only the end of a leaf raises that to 58.3%. Follow those two lines to the right, and the difference disappears.}}

- **With enough memory, the index hardly matters.** At 32,768 tokens the four caches are within 1.3 points. The tree's small edge is the rounding loss.
- **With little memory, the blocks won.** At 4,096 tokens the ordinary tree reached 52.5%, blocks of 16 reached 58.0% and blocks of 64 reached 57.0%. The tree that cuts leaves reached 58.3%, so the size of the piece is the cause, not the tree.

This is a simulation, not a benchmark. It has no batches, no running requests that need the same memory, and only one trace. It cannot tell you which engine finds more on your traffic.

<details>
<summary>Research notes: all the hit rates, and a workload where the two indexes are equal</summary>

| Capacity (tokens) | Tree, whole leaf | Tree, shortens leaves | Blocks of 16 | Blocks of 64 |
|---:|---:|---:|---:|---:|
| 4,096 | 52.5% | 58.3% | 58.0% | 57.0% |
| 8,192 | 78.3% | 81.6% | 81.3% | 80.5% |
| 16,384 | 94.4% | 94.7% | 94.4% | 93.6% |
| 32,768 | 96.3% | 96.3% | 95.9% | 95.0% |

Answers of 40 to 160 tokens are cached too, in all four caches. The popularity of the handbooks follows a Zipf-like curve.

[![Terminal output of simulate.py, sections 5 and 6. Mean tokens lost to rounding: 0.00, 7.52, 15.55, 31.56 and 63.57 for block sizes 1, 16, 32, 64 and 128. These match (B-1)/2. Then the capacity sweep: hit rates of the four caches at capacities of 4,096 to 65,536 tokens](/img/sglang/sim_capacity-run.png)](/img/sglang/sim_capacity-run.png)

A second workload has no limit on capacity. It has 1,024 instruction tokens, four sections of 256 tokens and 64 questions of 64 tokens. So every shared part is a multiple of 16. The tree and the blocks of 16 then compute exactly the same 6,144 tokens, against 86,016 without reuse. The code also checks on 300 random requests, for $$B=1$$, 4 and 16, that the block cache reuses the tree's match rounded down.

</details>

> [!NOTE] Where PagedAttention fits
> Paged storage answers "where in memory do this request's notes go?". The prefix cache answers "were these tokens computed before, and where are their notes?". RadixAttention does not replace paging. It is an index and an eviction policy on top of paged storage.

## When the assistant gets busy: the order of requests matters

So far one request finished before the next one started. Now imagine 32 questions that wait together. Eight are about each of four handbook sections, A, B, C and D. They arrived in the order A B C D A B C D, and so on. The cache has room for only two sections. If we answer in arrival order, A is gone by the time we need it again.

What if we answer all the A questions together? The first one saves 512 tokens of instructions and 1,536 tokens of section A. Every other A question can now reuse $$512+1536=2048$$ tokens. The B, C and D questions can reuse only the 512.

So pick the waiting question with the most saved tokens, and look again after each answer. This rule is called **longest prefix match**, or LPM. Here it finishes A before it moves on, and each section is read just once.

### Four handbook sections, room for two

Each request has 512 instruction tokens, a 1,536-token section and its own 64-token question. The cache holds 4,096 tokens: the instructions, two sections and a few questions.

{{FIG:schedule|Simulated: 32 waiting requests, coloured by handbook section. In arrival order (FCFS) the section changes with every request, so each section is gone before it is needed again. Longest prefix match (LPM) runs all requests for one section together, and computes each section once.}}

| Order | Tokens computed | Hit rate | Last request done | Mean wait |
|---|---:|---:|---:|---:|
| Arrival order (FCFS) | 51,712 | 23.5% | 2,630 ms | 1,366 ms |
| Random | 27,136 | 59.8% | 1,550 ms | 841 ms |
| Longest prefix first (LPM) | **8,704** | **87.1%** | **740 ms** | **421 ms** |

You can check the times by hand. In arrival order the first request costs about 102 ms. The other 31 find the instructions but miss their section, at about 82 ms each, so $$102+31\times82\approx2{,}640$$ ms. With LPM there are four section misses and 28 hits of about 14 ms: $$102+3\times82+28\times14=740$$ ms.

Arrival order is the worst case here on purpose. If the requests arrived grouped, it would match LPM.

> [!PAPER] Zheng et al., SGLang · Section 3, "Cache-aware scheduling" · pages 5 and 6
> [![Paper text: in the batch-processing setting we sort the requests by matched prefix length and prioritize requests with longer matched prefixes instead of using a first-come, first-served schedule. Theorem 3.1: for a batch of requests, we can achieve an optimal cache hit rate by visiting the radix tree of the requests in the depth-first search order, with a cache size at least the maximum request length; the longest-shared-prefix-first order is equivalent to a depth-first search order. While greedy cache-aware scheduling can achieve high throughput, it can lead to starvation; integration with fair scheduling is left as future work.](/img/sglang/paper-schedule.png)](/img/sglang/paper-schedule.png)
>
> **What it says:** sort the waiting requests by how much of each is already cached, and run the longest match first. For a batch known in advance, visiting the tree depth-first gives the best possible hit rate, as long as the cache can hold the longest single request; longest-prefix-first produces a depth-first order. The authors also warn that this greedy order "can lead to starvation".
>
> **What it means:**
>
> Depth-first means: finish everything under one branch before you go to the next. That is what LPM did with A, B, C and D. The starvation warning is the price, and we measure it next.
>
> [Read pages 5 and 6](https://arxiv.org/pdf/2312.07104v2#page=6)

The theorem needs a cache that starts empty. Every edge of the requests' tree must then be computed at least once. So no order can compute fewer than $$\sum_e|e|$$ prompt tokens, here $$512+4\times1536+32\times64=8{,}704$$. LPM reached that bound exactly.

Order also changes the waiting. Let one server prefill one request at a time. Request $$k$$ in the chosen order takes $$t_k$$ and gets its first token at $$W_k$$, and the mean over $$n$$ requests is $$\overline W$$:

$$
\begin{gathered}
W_k=\sum_{j\le k}t_j, \\[8pt]
\overline{W}=\frac1n\sum_{k=1}^{n}W_k=\frac1n\sum_{k=1}^{n}(n-k+1)\,t_k.
\end{gathered}
$$

A request waits for everyone before it, and then for itself. So a slow request at the front is added to every wait behind it, which is the factor $$n-k+1$$. Take three requests of 3, 1 and 1 ms. In that order the waits are 3, 4 and 5, and the mean is 4 ms. Run the slow one last, and the waits are 1, 2 and 5, with a mean of 2.7 ms. The total work did not change.

### The price: one request can wait and wait

Now handbook A is popular. Sixty A questions arrive, one every 10 ms. The first is cold and takes 102 ms. The others take 14 ms each, so a queue builds up. One question about handbook D arrives at 25 ms. It finds only the instructions, so it takes 82 ms.

The wait of a request is its finish time minus its arrival time, with its own prefill included:

$$
W_i=C_i-a_i .
$$

$$C_i$$ is when request $$i$$ gets its first token, and $$a_i$$ is when it arrives. In arrival order, three A questions run before D. With LPM, all sixty do:

$$
\begin{aligned}
W_D^{\text{FCFS}}&=102+2(14.05)+81.5-25\approx187\ \text{ms},\\
W_D^{\text{LPM}}&=102+59(14.05)+81.5-25\approx987\ \text{ms}.
\end{aligned}
$$

| Order | The D question waits | A questions, mean | A questions, worst |
|---|---:|---:|---:|
| Arrival order (FCFS) | 187 ms | 299 ms | 422 ms |
| Longest prefix first (LPM) | **987 ms** | 221 ms | 341 ms |

LPM made the average A question faster and made the D user wait 5.3 times longer, until the A questions ended. Both orders compute the same 7,488 tokens and finish together after 1,012 ms. Only the waiting moved. If the A questions never end, D can wait without limit. This is the **starvation** that the paper warns about.

{{SK:s5_order|In short: to group questions saves work when sections must be read again. When nothing is read twice, it only moves the waiting to someone else. Both runs are simulated.}}

A scheduler can prevent this. For example, let the oldest request go next once it has waited longer than a chosen limit. That may cost an extra miss, but nobody waits forever.

These runs have one server, one prefill at a time, no decode and no batches. A real engine mixes many prefills and decodes in each step ([Part 3](llm-inference-3-vllm.md#continuous-batching)), so its numbers will be different. Even the winner can change. The simulation shows what *can* happen. Only a measurement on your engine shows what does.

### What the engines do today

Here the paper and the current code differ.

- **SGLang's default is arrival order.** [`--schedule-policy`](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/arg_groups/fields/schedule.py#L82) is `fcfs` unless you change it. The paper's order is there as `lpm`, next to several others.
- **A very long queue is not fully sorted.** Matching every waiting request costs time. With more than 128 waiting, `lpm` in version 1.0.1 [goes back to arrival order](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/schedule_policies/planner.py#L366). If much shared work is about to be pushed out, it first finishes [a fixed group of 64](https://github.com/sgl-project/sglang/blob/80f09ba6987c6cee7232c555bb24d1e76aebda4b/python/sglang/srt/managers/schedule_policies/bounded_lpm.py). The development code of 31 December sorts [the first 128](https://github.com/sgl-project/sglang/blob/80f09ba6987c6cee7232c555bb24d1e76aebda4b/python/sglang/srt/managers/schedule_policies/planner.py#L314) instead, and limits how often one of them is passed over.
- **SGLang can also hold a request back for a moment.** Several waiting requests may share a prefix that is not saved yet. SGLang can run one of them first, so that the others hit.
- **vLLM offers `fcfs` and `priority`** ([`SchedulerPolicy`](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/scheduler.py#L159)). Neither sorts the queue by saved prefix.

So a benchmark of SGLang with default flags does not test the paper's order. Turn it on deliberately, and watch the slowest requests too.

With several servers the choice returns one level up: which server gets the request? SGLang comes with a router that sends it to the server that holds the handbook. Its team reported 158,596 tokens per second against 82,665, on a benchmark close to the best case. [Part 6](llm-inference-6-serving-in-production.md) compares routing policies.

<details>
<summary>SGLang's documentation on LPM, the router, and the output of the simulation</summary>

> [!PAPER] SGLang documentation · Hyperparameter Tuning
> [![SGLang docs: If the workload has many shared prefixes, try --schedule-policy lpm. Here, lpm stands for longest prefix match. It reorders requests to encourage more cache hits but introduces more scheduling overhead.](/img/sglang/sglang-lpm-doc.png)](/img/sglang/sglang-lpm-doc.png)
>
> **What it says:** LPM is a setting you *try* for prefix-heavy workloads; it costs scheduling overhead.
>
> **What it means:**
>
> The default is still arrival order, so the setting is yours to test.
>
> [Read the tuning guide](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning)

> [!PAPER] LMSYS blog, "SGLang v0.4" (December 2024) · Cache-Aware Load Balancer
> [![Diagram: round-robin data parallel routing in SGLang v0.3 sends prefix 1 and prefix 2 requests to both workers, about 20% cache hit rate; the cache-aware router in v0.4 keeps an approximate tree per worker and sends each prefix to one worker, about 75% cache hit rate](/img/sglang/blog-cache-aware-router.png)](/img/sglang/blog-cache-aware-router.png)
>
> **What it says:** the router keeps an approximate radix tree for each worker and sends a request to the worker with the longest match, while balancing load. On their benchmark, throughput went from 82,665 to 158,596 tokens/s and the hit rate from 20% to 75%.
>
> **What it means:**
>
> The team notes that the benchmark had "multiple long prefix groups" that were "perfectly balanced", which is close to the best case. A warm worker with a long queue can still lose to an idle cold one.
>
> [Read the post](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)

[![Terminal output of simulate.py, sections 7 and 8. Tokens computed under fcfs, random and lpm: 51,712, 27,136 and 8,704. Mean waits: 1,366, 841 and 421 ms. In the starvation case, D waits 187 ms under fcfs and 987 ms under lpm](/img/sglang/sim_schedule-run.png)](/img/sglang/sim_schedule-run.png)

</details>

## So how does SGLang differ from vLLM?

**Both engines avoid repeated prefill for shared beginnings, by default.** The real differences are smaller than "tree or no tree":

| Problem | SGLang | vLLM |
|---|---|---|
| Prefix caching on by default? | Yes (`--disable-radix-cache` turns it off) | Yes (`enable_prefix_caching=True`) |
| How saved work is found | Radix tree over token IDs | Hash table of chained block hashes (SHA-256 by default) |
| Smallest piece reused | One page: 1 token to start with, 16 to 128 for some GPU backends | One block for ordinary models: 64 tokens by default, 16 before version 0.34 and still 16 for paged attention on AMD GPUs |
| Generated tokens cached? | Yes | Yes (full blocks) |
| Eviction | Leaf first, whole leaf; `lru` default, also `lfu`, `slru`, `priority`, `tlru` | LRU; the last block of a request goes first |
| Separation of customers | Extra key and cache salt in the tree's key | `cache_salt` and extra values in the block's hash |
| Queue order | `fcfs` default; `lpm` and others if you ask | `fcfs` or `priority` |

<details>
<summary>More differences: routing, overlap, memory outside the GPU, structured output</summary>

| Problem | SGLang | vLLM |
|---|---|---|
| Routing to several servers | `cache_aware` policy of [`sgl-router`](https://github.com/sgl-project/sglang/tree/main/sgl-router), which replaced the Model Gateway in version 1.0 | Not part of the engine; separate projects such as [Production Stack](https://docs.vllm.ai/projects/production-stack/en/latest/use_cases/kv-cache-aware-routing.html) |
| CPU and GPU overlap | On by default | On by default when compatible |
| Notes outside GPU memory | HiCache, off by default | CPU offloading, LMCache and other connectors |
| Structured output | Grammar backends, `xgrammar` default | Grammar backends, `auto` (for example `xgrammar`, `guidance`) |

</details>

The row on customers is about privacy. A hit answers faster, so a stranger who shares your cache could time the server and learn what it has seen before. A **salt** goes into the first block's hash, and only requests with the same salt can share. The vLLM design page names [this attack](https://docs.vllm.ai/en/latest/design/prefix_caching/) as the reason for the option.

The salt is not automatic. Your application must send one, a long random secret for each group of customers that may share. Without it, all requests share one cache.

The useful question is: **which configuration answers our actual requests within the target time, with less hardware?** Test at least three cases:

1. **One shared handbook, many questions.** This shows the value of reuse.
2. **Many unrelated handbooks, more than fit in memory.** This tests eviction. For SGLang, it also shows whether `--schedule-policy lpm` helps or starves anyone.
3. **Long answers.** This shows whether the writing hides everything else.

Use the same model snapshot, hardware, requests and generation settings. First run the same traffic, with the same arrival times, with prefix caching off and then on. Compare each engine with itself before you compare the two.

Test an empty cache and a warm one. Record the time to the first token, the finish time, requests per second, errors, answer quality and the engine's own hit rate. Report the slowest requests, not only the average.

**That is the main idea, complete.** The next sections go deeper. They cover a second idea from the paper, two more tricks of a busy server, and what the paper's benchmarks mean today.

## A second idea from the paper: decode JSON faster

**Neither engine does this for you today, by default or with a flag.** It is a published idea with a measured result. In October 2026 SGLang still had a [`try_jump_forward` hook](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/constrained/base_grammar_backend.py#L119), but nothing called it. In version 1.0.1, from December, the hook is gone.

Suppose the assistant must answer in a fixed format, so that another program can read it:

```json
{"employee": "Asha Rao", "leave_type": "annual", "days": 12}
```

Engines enforce such a format with **constrained decoding**. The schema becomes a grammar, or a finite state machine (FSM): a map of which characters may come next. At each step, tokens that would break the format get probability zero.

The SGLang authors saw that much of a JSON answer is not a choice at all. Say the grammar fixes the order of the keys and the spaces. Then after `{` it forces `"employee": "`. To decode that one token at a time spends full model steps on text that the model has no say in.

> [!PAPER] Zheng et al., SGLang · Figure 4 · page 6
> [![Figure 4 of the SGLang paper: (a) a normal FSM for the regex {"summary": " has one state per character; (b) the compressed FSM has a single edge carrying the whole string; (c) decoding with the normal FSM alternates tokens and LLM calls; (d) with the compressed FSM the tokens are added together before one LLM call](/img/sglang/paper-fig4.png)](/img/sglang/paper-fig4.png)
>
> **What it says:** where an FSM state has only one way forward, consecutive edges are merged into one **compressed edge**. The whole forced string can then be added in a single forward pass instead of one pass per token.
>
> **What it means:**
>
> This is **jump-forward decoding**. The model still processes the forced tokens (they enter the KV cache like a short prefill), but in one step. On the paper's JSON benchmark the authors report 1.6x higher throughput from the compressed FSM.
>
> [Read Section 4](https://arxiv.org/pdf/2312.07104v2#page=6)

Count the steps. Say the answer has $$n_m$$ tokens that the model chooses and $$n_f$$ forced tokens, and the forced ones form $$r$$ unbroken runs. One token at a time, every token is a step. With jump-forward, a whole run is one group, however long it is:

$$
\begin{gathered}
G_{\text{one at a time}}=n_f+n_m, \\[8pt]
G_{\text{jump}}=n_m+r, \\[8pt]
\text{saved}=n_f-r.
\end{gathered}
$$

A forced run of 5 tokens saves 4 steps, and a run of 1 token saves none. $$G$$ counts groups of tokens, not the exact model calls of an engine. Prefill already gives the first token, and one call can add a run and also score the next choice.

What is forced depends on the grammar. For our answer it is this pattern, with fixed keys, a short list of leave types and exactly two digits for the days:

```text
\{"employee": "[A-Za-z ]+", "leave_type": "(annual|sick|parental)", "days": [0-9]{2}\}
```

So the quote after `annual` and the `}` after `12` are forced. With any number of digits, the model would have to choose that `}`. I used the real Qwen2.5 tokenizer and marked each token as forced or chosen:

{{FIG:jump|The same 22-token JSON answer, decoded token by token (top) and with each run of forced tokens merged into one step (bottom): 15 forced tokens in 4 runs, 7 chosen tokens, so 22 steps become 11 groups.}}

$$
\begin{gathered}
n_f=15,\quad n_m=7,\quad r=4: \\[8pt]
15+7=22\ \text{steps}\ \longrightarrow\ 7+4=11\ \text{groups}.
\end{gathered}
$$

Look at the token `",` after `Rao`. It holds the closing quote, which the model chooses because the name could go on, and a forced comma. Tokens do not respect the borders of the grammar. A real implementation must handle text that is half forced and half chosen, and SGLang's team tokenizes the jumped text again.

Both engines now get their speed here mainly from fast grammar libraries such as XGrammar. The SGLang v0.4 post reported up to 10x faster structured outputs from it. Valid JSON can still hold wrong facts, so check those separately. [Sources: SGLang structured outputs](https://docs.sglang.io/docs/advanced_features/structured_outputs), [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/).

<details>
<summary>The post that introduced jump-forward decoding, and the output of the count</summary>

> [!PAPER] LMSYS blog, "Fast JSON Decoding for Local LLMs with Compressed Finite State Machine" (February 2024) · Figure 5
> [![Comparison of jump-forward decoding with compressed FSM and normal decoding: for a Harry Potter character JSON, jump-forward decoding prefills whole forced chunks such as the "age" key in orange while the model decodes only Har, ry, Pot, ter, 1, 1 and G in blue; normal decoding with an FSM needs a decode step for every token including braces, newlines and keys](/img/sglang/blog-jump-forward.png)](/img/sglang/blog-jump-forward.png)
>
> **What it says:** orange chunks are forced text added in one step; blue boxes are real decode steps. Once the model writes `G` for the house, `ryffindor",` is forced and jumped.
>
> **What it means:**
>
> Forced text is not only punctuation and keys. With an enum, the first few characters can force the rest of the value.
>
> [Read the post](https://www.lmsys.org/blog/2024-02-05-compressed-fsm/)

[![Terminal output of simulate.py, section 9. The JSON answer has 22 tokens: 15 forced in 4 runs, and 7 free. Forward passes: 22 token by token and 11 with jump-forward](/img/sglang/sim_jump-run.png)](/img/sglang/sim_jump-run.png)

</details>

## Two more things a busy server needs

### Prepare the next batch while the GPU runs the current one

Before each batch, the CPU must match prefixes, allocate memory and build the input arrays. If the GPU waits for that, it is idle. So prepare the next batch while the current one runs. With $$c$$ ms of CPU work and $$g$$ ms of GPU work for each batch, $$K$$ batches take

$$
\begin{gathered}
T_{\text{one after the other}}=K(c+g), \\[8pt]
T_{\text{overlapped}}=c+g+(K-1)\max(c,g).
\end{gathered}
$$

In the first form every batch pays for both. In the second, only the first batch does. After that the slower of the two sets the pace. With $$c=2$$ and $$g=8$$ ms, 100 batches take 1,000 ms one after the other, and $$2+8+99\times8=802$$ ms overlapped.

{{FIG:overlap|Orange is CPU preparation, and blue is GPU work. In the lower timeline, the next batch is prepared while the current one runs. The durations are illustrative.}}

The SGLang team reported a 1.1x speedup over its previous version from this. The same idea is in vLLM: its asynchronous scheduling is [on by default](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/vllm.py#L1615) unless an option does not allow it.

<details>
<summary>The SGLang team's timeline</summary>

> [!PAPER] LMSYS blog, "SGLang v0.4" (December 2024) · Zero-Overhead Batch Scheduler
> [![Timeline from the post: the CPU launches compute batch 2, processes results of batch 1, launches sample batch 2 and prepares compute batch 3 while the GPU runs compute batch 2 and sample batch 2, then compute batch 3, with no idle gap on the GPU](/img/sglang/blog-overlap-scheduler.png)](/img/sglang/blog-overlap-scheduler.png)
>
> **What it says:** the scheduler runs one batch ahead, so the CPU work for batch 3 happens while the GPU computes batch 2. The team reported a 1.1x speedup over their previous version and stated that the feature is on by default. It says the idea had been proposed earlier in NanoFlow.
>
> **What it means:**
>
> This saves idle time, not repeated computation, so it is independent of prefix caching.
>
> [Read the post](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)

</details>

### Keep more handbooks outside GPU memory

SGLang's **HiCache** extends the tree into the server's main memory and optional storage. It is off by default (`--enable-hierarchical-cache`). vLLM can [offload KV to CPU memory](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/cache.py#L266) and has connectors such as [LMCache](https://docs.vllm.ai/en/latest/examples/disaggregated/lmcache/). A hit there still has to copy the notes back to the GPU. That pays only if the copy is faster than computing them again:

$$
\frac{\text{prefix bytes}}{\text{transfer bandwidth}}\ <\ t_{\text{recompute}}.
$$

The left side is the time of the copy, and the right side is the prefill it avoids. A prefix of 8,192 tokens on Llama 3.1 8B is $$8{,}192\times128$$ KiB, or 1 GiB. At an assumed 25 GB/s the copy takes $$2^{30}/(25\times10^9)\approx43$$ ms. If computing it again takes 20 ms, a copy that blocks loses. If that takes 200 ms, the copy wins. For comparison, the H100 bound above for this prefix was 133 ms.

The 25 GB/s is an assumption for the arithmetic, not a measurement. Lookup and allocation add to the copy, and work done at the same time can hide some of it. [Source: HiCache design](https://docs.sglang.io/docs/advanced_features/hicache_design).

## What the paper measured, and what it does not tell you today

The paper's headline numbers are real, but they compare SGLang with the vLLM of late 2023.

> [!PAPER] Zheng et al., SGLang · Figure 5 · page 7
> [![Figure 5 of the SGLang paper: normalized throughput on Llama-7B for SGLang, vLLM, Guidance and LMQL across MMLU, ReAct agents, generative agents, tree of thought, skeleton of thought, LLM judge, HellaSwag, JSON decoding, multi-turn chat short and long, and a DSPy RAG pipeline; SGLang is 1.0 on every task, vLLM ranges from near zero on HellaSwag to close to 1.0 on long multi-turn chat](/img/sglang/paper-fig5.png)](/img/sglang/paper-fig5.png)
>
> **What it says:** up to 6.4x higher throughput (Figure 5) and up to 3.7x lower latency (Figure 6) across these workloads. Throughput is finished *programs* per second in a large batch, and one program can call the model many times. Latency is the time of one program that runs alone. The gains come from KV reuse, parallelism inside one program, and faster constrained decoding. On long multi-turn chat, where decoding dominates, there is almost no speedup. The test ran Llama-7B in FP16 on one NVIDIA A10G (24 GB).
>
> **What it means:**
>
> The baseline was vLLM **v0.2.5**. It had no automatic prefix caching. A footnote says that RadixAttention had by then been "partially integrated as an optional experimental feature" into vLLM, so the authors used the earlier version. The gap measures "reuse against no reuse" as much as "SGLang against vLLM".
>
> Use the figure to see *which workloads* gain from reuse (few-shot, branching, agents), not as a ranking of current engines.
>
> [Read Section 6](https://arxiv.org/pdf/2312.07104v2#page=7)

The same evaluation measured what the tree costs when nothing is shared: 0.2 seconds of 74.3, less than 0.3%. That is why an engine can leave prefix caching on.

<details>
<summary>The paper's paragraph on the cost of the tree</summary>

> [!PAPER] Zheng et al., SGLang · Section 6.3, "Overhead of RadixAttention" · page 9
> [![Paper paragraph: on a ShareGPT benchmark with no KV cache reuse opportunities, running 100 requests takes 74.3 seconds, while managing the RadixAttention data structures takes only 0.2 seconds, a negligible overhead of less than 0.3 percent, so RadixAttention can be on by default](/img/sglang/paper-overhead.png)](/img/sglang/paper-overhead.png)
>
> **What it says:** 0.2 seconds of tree management out of 74.3 seconds, under 0.3%.
>
> **What it means:**
>
> The index costs little next to the model.
>
> [Read Section 6.3](https://arxiv.org/pdf/2312.07104v2#page=9)

</details>

## Try it yourself

The [companion code](https://github.com/ishwar6/ishwar-books/tree/main/code/sglang) has every script, saved output and figure source of this page. From the repository root:

```bash
python3 -m venv /tmp/sglang-article-env
/tmp/sglang-article-env/bin/pip install -r code/sglang/requirements.txt
/tmp/sglang-article-env/bin/python code/sglang/walkthrough.py     # three-request trace, attention example
/tmp/sglang-article-env/bin/python code/sglang/experiments.py     # 64-request workload, attention equivalence
/tmp/sglang-article-env/bin/python code/sglang/simulate.py        # arithmetic, eviction, blocks, order, JSON
/tmp/sglang-article-env/bin/python -m unittest discover -s code/sglang -p 'test_*.py'
```

`simulate.py` needs the saved times in `results/measure_prefix.json` and the Qwen2.5 tokenizer. The unit tests check both caches against a brute-force search for the longest prefix. They also check the eviction rules and that a node in use is never removed. `measure_prefix.py` makes the real measurement. It needs PyTorch and Transformers, and runs on Apple GPUs, NVIDIA GPUs or slowly on a CPU.

<details>
<summary>Try a real model server</summary>

On a compatible GPU machine, install each engine in its own environment with its [SGLang installation guide](https://docs.sglang.io/docs/get-started/install) or [vLLM installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/). Use the same downloaded model snapshot for both, and start **one** server at a time on the same GPU:

```bash
# SGLang (radix cache is on by default; add --schedule-policy lpm to test cache-aware order)
python -m sglang.launch_server \
  --model-path /models/qwen2.5-0.5b-instruct-snapshot \
  --served-model-name comparison-model \
  --enable-metrics --enable-cache-report \
  --host 127.0.0.1 --port 30000
```

```bash
# vLLM (prefix caching is on by default in current versions)
vllm serve /models/qwen2.5-0.5b-instruct-snapshot \
  --served-model-name comparison-model \
  --host 127.0.0.1 --port 8000
```

Check the installed version's `--help` for its flags. The official request guides cover [SGLang](https://docs.sglang.io/docs/basic_usage/send_request) and [vLLM](https://docs.vllm.ai/en/latest/serving/online_serving/). Then send two different questions after the same handbook-like prefix:

```bash
python3 code/sglang/probe_server.py \
  --url http://127.0.0.1:30000 --model comparison-model \
  --output /tmp/sglang-probe.json
```

Use port 8000 and a different output file for vLLM. The probe saves the answers, the time to the first nonempty text, the total streaming time, and the token usage when the server gives it.

This checks that requests work. Two requests cannot establish a throughput winner, and a faster second response alone does not prove a cache hit. Read the engine's cache numbers.

With the two extra flags, SGLang reports the reused tokens of each answer in `usage.prompt_tokens_details.cached_tokens`. For vLLM, read `vllm:prompt_tokens_cached_total` and `vllm:prompt_tokens_total` at `/metrics` before and after the test. The growth of the first divided by the growth of the second is the hit rate $$h$$. The counters `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total` count lookups, which need not give the same number.

**I did not run the GPU commands for this page**, because no NVIDIA GPU was available. The [README](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/README.md) records what was run and the limits of each experiment.

</details>

## Summary

| Question | Answer | Where the number comes from |
|---|---|---|
| What is saved? | The prefix's keys and values, not the answer | Causal attention; same highest-scoring next token in nine comparisons |
| How big is it? | $$2LH_{\mathrm{KV}}d_hb$$ per token: 750 MiB for 6,000 tokens on Llama 3.1 8B | Arithmetic from model configs |
| How much prefill does it save? | 30x fewer FLOPs, 7.6x less time for a 2,048-token handbook | Measured, Qwen2.5-0.5B on an M5 Pro |
| Does the whole request get faster? | 7.6x for a 1-token answer, 1.03x for 200 tokens | Measured prefill and decode, combined |
| How much memory does sharing save? | Sum of the edges, not of the requests: 7.8x for 32 requests | Arithmetic, checked by simulation |
| Radix tree or hashed blocks? | Nearly the same reuse with enough memory; with little, the size of the dropped piece matters more | Simulation, one trace |
| Does request order matter? | LPM reached the 8,704-token optimum (87.1% hits) against 23.5% in arrival order. In a second run, one request waited 5.3x longer | Simulation with a measured cost model |
| What did the paper report? | Up to 6.4x throughput against vLLM v0.2.5 (2023); 74.1% hits and 1.7x faster first token in Chatbot Arena | Reported by the authors |

**Next:** [Part 6](llm-inference-6-serving-in-production.md) puts an engine in front of real traffic: latency targets, queues, capacity and cost.

<details>
<summary>Research notes: the paper's scheduling algorithm, and a few details</summary>

> [!PAPER] Zheng et al., SGLang · Algorithm 1 · page 15
> [![Algorithm 1 of the SGLang paper, cache-aware scheduling for RadixAttention with continuous batching: get all waiting requests; match each request's prefix in the radix tree; sort the requests by matched prefix length; admit requests while their size fits the evictable plus available memory, increasing reference counters of their prefix nodes; merge them into the running batch; allocate memory, evicting from the tree if needed; run the batch; for finished requests decrease reference counters and insert them into the tree](/img/sglang/paper-alg1.png)](/img/sglang/paper-alg1.png)
>
> **What it says:** matching, sorting (`requests.sort()`), admission against *evictable plus free* memory, reference-count increments, eviction on allocation failure, and insertion of finished requests back into the tree.
>
> **What it means:**
>
> Admission counts evictable cached tokens as available memory. That is the "cached tokens and running requests share one pool" rule from Section 3 in code form: the cache gives way to running work.
>
> [Read Appendix A.2](https://arxiv.org/pdf/2312.07104v2#page=15)

- **Several GPUs.** With tensor parallelism each GPU holds a part of every KV tensor. With $$g$$ GPUs that is $$\max(1,\,H_{\mathrm{KV}}/g)$$ KV heads each. So 8 heads on 16 GPUs are stored twice: 16 KiB per token on each GPU for Llama 3.1 8B, not 8 KiB. The tree is the same on every GPU, so they need no extra synchronisation (paper, Section 3).
- **Several copies of the model.** For copies of the whole model, the paper describes a router that holds a tree of the workers' trees (Appendix A.4). The v0.4 router follows the same idea with an approximate tree for each worker.
- **Images.** SGLang hashes each input image and uses the hash as the key for the image tokens, so the same image is reused (paper, Section 6.2). In vLLM, the image hash goes into the block's extra values.
- **The language.** The original project also has a small Python language for connected model calls, for example "ask, then fork into three parallel judgements, then merge". It is optional. This page is about the serving engine, which the paper calls the SGLang Runtime, and which accepts ordinary OpenAI-style requests.
- **API models.** The paper's Section 5 is about black-box API models. It does not apply to a server that you run yourself.
- **Source pins.** SGLang `b2cb24995d4adefb2628d73cbf9cf84dae896bc1` and vLLM `c23ca06b6d944579ad9d220297441236755b4744`, both 8 October 2026; the paper PDF is arXiv 2312.07104v2. Hashes are in `results/sources.json`. Checked again on 31 December 2026: SGLang `80f09ba6987c6cee7232c555bb24d1e76aebda4b` and vLLM `11fe4dba2a474999d16fd6f4c34a28e2e89c80b3`.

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

**Source code checked (8 October and 31 December 2026)**

9. SGLang `b2cb249`: [schedule policy flag](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/arg_groups/fields/schedule.py#L82), [eviction policy flag](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/arg_groups/fields/memory.py#L25), [LPM fallback](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/managers/schedule_policy.py#L271), [radix cache](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/mem_cache/radix_cache.py#L533), [jump-forward hook](https://github.com/sgl-project/sglang/blob/b2cb24995d4adefb2628d73cbf9cf84dae896bc1/python/sglang/srt/constrained/base_grammar_backend.py#L119). In `80f09ba`: [order of a long queue](https://github.com/sgl-project/sglang/blob/80f09ba6987c6cee7232c555bb24d1e76aebda4b/python/sglang/srt/managers/schedule_policies/planner.py#L314).
10. vLLM `c23ca06`: [cache config](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/cache.py#L141), [scheduler config](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/scheduler.py#L159), [async scheduling default](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/config/vllm.py#L1615), [last-token rule](https://github.com/vllm-project/vllm/blob/c23ca06b6d944579ad9d220297441236755b4744/vllm/v1/core/kv_cache_manager.py#L295). [Release notes of version 0.34](https://github.com/vllm-project/vllm/releases/tag/v0.34.0), for the new default block size.

**Companion results**

11. [Prefill measurement](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/measure_prefix.json), [simulations](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/simulate.json), [small walkthrough](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/walkthrough_stdout.txt), [64-request experiment](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/experiments.json), [source pins](https://github.com/ishwar6/ishwar-books/blob/main/code/sglang/results/sources.json).
