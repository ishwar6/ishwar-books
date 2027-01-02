---
title: "Three Memory Challenges"
description: "The cache of each request is large, parts of it could be shared but are not, and nobody knows how long it will grow. We put numbers on all three with real model settings, real samples and real answer lengths."
part: 2.4
covers: "§3, the three challenges"
date: 2026-10-20
tags: [llm-serving, inference, kv-cache, attention, gpu-memory]
---
Ask the same model the same question twenty times. In our run, one answer had 2 tokens, and three were cut off at 200. Now be the server: how much memory do you set aside before the answer begins?

Each request needs memory for its **KV cache**, the keys and values of all its tokens. So the number of requests that run together depends on this decision. The paper names three reasons why it is hard. We take them in order, and we test each one.

## Challenge 1: the cache is large {§3}

> [!PAPER] · §3 · page 4
> [![The paragraph on the large KV cache, with 800 KB of space, as much as 1.6 GB and only a few tens of requests could highlighted](/img/papers/vllm/p2-large-kv.png)](/img/papers/vllm/p2-large-kv.png)
>
> **What it says:** for OPT-13B, the KV cache of one token takes "800 KB of space": 2 (key and value) × 5,120 (hidden size) × 40 (layers) × 2 (bytes per FP16 number). A request can reach 2,048 tokens, so its cache can be "as much as 1.6 GB". Even if all GPU memory went to the cache, "only a few tens of requests could" fit.
>
> **What it means:**
>
> Each token keeps one key and one value in each of the 40 layers, and each is 5,120 numbers of 2 bytes. That is 819,200 bytes per token. A full conversation of 2,048 tokens needs 1.68 GB.
>
> [How Large Is the KV Cache?](vllm-how-large-is-the-cache.md) checks this formula against real tensors, to the byte. Here we apply it to the real configuration files of four OPT models.

```text
== 5. KV cache size from the real configs (FP16, 2 bytes per number)
model      layers hidden KB per token GB per 2048 tokens weights GB
opt-125m       12    768           36               0.08       0.25
opt-1.3b       24   2048          192               0.40       2.60
opt-13b        40   5120          800               1.68      26.00
opt-66b        64   9216        2,304               4.83     132.00
OPT-13B on an 80 GB GPU: 54 GB left after the weights = 32 requests of 2048 tokens
```

The cache per token grows with both the width and the depth of the model. OPT-66B needs 2.3 MB for every token, and 4.83 GB for a full request. Even on the largest A100, with 80 GB, OPT-13B leaves room for only 32 full requests after its 26 GB of weights. That is the paper's "a few tens". If a server books the full 2,048 slots for every request, only 32 can fit, however fast the GPU is.

> [!PAPER] · §3 · page 4
> [![The paragraph on hardware trends, with grows faster than the memory capacity, The FLOPS increases by more than 2x and stays at 80GB maximum highlighted](/img/papers/vllm/p2-trend.png)](/img/papers/vllm/p2-trend.png)
>
> **What it says:** GPU computation speed "grows faster than the memory capacity". From the NVIDIA A100 to the H100, "The FLOPS increases by more than 2x", but the memory "stays at 80GB maximum". So memory will be "an increasingly significant bottleneck".
>
> **What it means:**
>
> A new GPU generation can do more than twice the arithmetic in the same time, but holds the same amount of data. A faster GPU wants larger batches to stay busy. Larger batches need more KV cache. So a new GPU of this kind makes the memory problem worse, not better. (Some later GPUs also have more memory, so the balance differs from card to card.)
>
> This is the authors' argument that their work will last. Saving memory is not a trick for one card. It grows more valuable with every card that computes faster without holding more.

## Challenge 2: decoding methods that could share {§3}

> [!PAPER] · §3 · page 4
> [![The paragraph on complex decoding algorithms, with multiple random samples, accounts for 12% of the total KV cache memory, can be shared and should remain unshared highlighted](/img/papers/vllm/p2-decoding.png)](/img/papers/vllm/p2-decoding.png)
> [![The end of the paragraph, with the sharing pattern evolves as the decoding process advances highlighted](/img/papers/vllm/p2-decoding-2.png)](/img/papers/vllm/p2-decoding-2.png)
>
> **What it says:** when a user asks for "multiple random samples" from one prompt, the cache of the prompt, which "accounts for 12% of the total KV cache memory" in the authors' experiment, "can be shared". The cache of the generated parts "should remain unshared", because the samples differ. In beam search, beams can share more (up to 55% saving), and "the sharing pattern evolves as the decoding process advances".
>
> **What it means:**
>
> A code assistant often shows a user several suggestions for one request. All of them start from the same prompt, so the keys and values of the prompt are the same for all of them. The cache of a token depends only on the tokens up to it, and here those are the same. Storing the prompt once would be enough.
>
> Beam search is harder. It keeps several candidate answers, called beams, and at each step keeps the best ones and drops the others. Beams often start the same way and split later. Which beams share which tokens changes at every step. A memory system for beam search must handle sharing that comes and goes.

> [!DEFINITION] Parallel sampling and beam search
> Two ways to get several answers from one prompt. **Parallel sampling** draws several answers at random, each one on its own. **Beam search** keeps the $$k$$ most likely partial answers (the beams) at each step and extends them, so it explores several good paths at once.

We ask OPT-125M for 4 random answers to one prompt with the library's `model.generate`, and look at the cache it keeps. Then we run beam search with 4 beams and count how many of the new tokens the beams have in common:

```text
== 6. Parallel sampling and beam search with model.generate (OPT-125M)
prompt of 16 tokens, 4 samples of up to 40 new tokens; cache shape of layer 0: (4, 12, 55, 64)
the 4 copies of the prompt keys are identical: True
cache held: 16,220,160 bytes; the prompt stored 4 times = 4,718,592 bytes, of which 3 copies (3,538,944 bytes, 22% of the cache) are duplicates
  sample 1: '\nWrite the code to get the sum of the numbers for each varia'
  sample 2: 'This also looks pretty cool.  Thanks for sharing that :)\nTha'
  sample 3: '\nIf a function returns zero from the table and the return am'
  sample 4: '\nWrite your function to return a function that returns an ar'
beam search, 4 beams, 30 new tokens: all 4 share their first 3 new tokens
new tokens stored once per beam: 120; stored once per distinct prefix: 86 (28% less)
  beam 1: '\nWrite a function that returns the sum of a list of numbers.\n\nWrite a '
  beam 2: '\nWrite a Python function that returns the sum of a list of numbers.\n\nW'
  beam 3: '\nWrite a Python function that returns the sum of a list of numbers.\n\nW'
  beam 4: '\nWrite a function that returns the sum of a list of integers.\n\nWrite a'
```

<figure class="fig"><svg viewBox="0 0 720 250" role="img" aria-label="Left: four rows, each with its own copy of the prompt cache and its own sample. Right: one prompt cache that all four samples point to."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Four samples from one prompt of 16 tokens</text><text class="t-tick t-strong" x="20.0" y="54.0" text-anchor="start">what model.generate keeps</text><text class="t-tick t-strong" x="400.0" y="54.0" text-anchor="start">what sharing would keep</text><rect class="box-1" x="20.0" y="66.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="80.0" y="85.5" text-anchor="middle">prompt</text><rect class="box-2" x="144.0" y="66.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="214.0" y="85.5" text-anchor="middle">sample 1</text><rect class="box-2" x="600.0" y="66.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="670.0" y="85.5" text-anchor="middle">sample 1</text><line class="edge" x1="522.0" y1="141.0" x2="596.0" y2="81.0" marker-end="url(#ah)"/><rect class="box-1" x="20.0" y="106.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="80.0" y="125.5" text-anchor="middle">prompt</text><rect class="box-2" x="144.0" y="106.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="214.0" y="125.5" text-anchor="middle">sample 2</text><rect class="box-2" x="600.0" y="106.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="670.0" y="125.5" text-anchor="middle">sample 2</text><line class="edge" x1="522.0" y1="141.0" x2="596.0" y2="121.0" marker-end="url(#ah)"/><rect class="box-1" x="20.0" y="146.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="80.0" y="165.5" text-anchor="middle">prompt</text><rect class="box-2" x="144.0" y="146.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="214.0" y="165.5" text-anchor="middle">sample 3</text><rect class="box-2" x="600.0" y="146.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="670.0" y="165.5" text-anchor="middle">sample 3</text><line class="edge" x1="522.0" y1="141.0" x2="596.0" y2="161.0" marker-end="url(#ah)"/><rect class="box-1" x="20.0" y="186.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="80.0" y="205.5" text-anchor="middle">prompt</text><rect class="box-2" x="144.0" y="186.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="214.0" y="205.5" text-anchor="middle">sample 4</text><rect class="box-2" x="600.0" y="186.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="670.0" y="205.5" text-anchor="middle">sample 4</text><line class="edge" x1="522.0" y1="141.0" x2="596.0" y2="201.0" marker-end="url(#ah)"/><rect class="box-1" x="400.0" y="126.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="460.0" y="145.5" text-anchor="middle">prompt</text><text class="t-tick" x="20.0" y="240.0" text-anchor="start">4 copies of the prompt: 22% of the cache holds duplicates. One shared copy is enough.</text></svg><figcaption>Parallel sampling. The library keeps a full copy of the prompt cache for each of the four samples. All four copies are identical, so one shared copy would be enough.</figcaption></figure>

The cache has a first dimension of 4: one full copy per sample. The four copies of the prompt keys in layer 0, which we compared, are identical, bit for bit. All four copies together are 29% of the cache, and three of them, 22%, are pure duplicates. The paper's 12% is the share of the prompt part. Ours is larger, because our prompt is long next to our 40-token answers.

One detail of the shape: the 55 positions are 16 prompt tokens and 39 new ones, because the last token is not fed back. The numbers are FP32 here, 4 bytes each.

The beams tell the same story with a twist. All four begin with the same 3 tokens. Beams 2 and 3 agree for much longer, and beams 1 and 4 for a while. If each distinct prefix were stored once, 86 token slots would hold what now takes 120, which is 28% less. (A small model often repeats the prompt; the text is not the point.)

To share like this, the memory system must let two sequences point at the same stored tokens. One contiguous chunk per sequence cannot do that.

## Challenge 3: lengths nobody knows in advance {§3}

> [!PAPER] · §3 · page 4
> [![The paragraph on unknown input and output lengths, with variability in their input and output lengths, exhaust available memory and deleting or swapping out the highlighted](/img/papers/vllm/p2-lengths.png)](/img/papers/vllm/p2-lengths.png)
>
> **What it says:** requests show "variability in their input and output lengths". As an output grows, its cache grows and may "exhaust available memory". The system must then make choices, such as "deleting or swapping out the" KV cache of some requests.
>
> **What it means:**
>
> A server must accept a short question and a long document. Worse, it cannot see how long the answer will be. A request that looked small can keep writing until memory is full, and then something has to give.
>
> The paper names the two ways out. The server can delete a request's cache and compute it again later. Or it can copy the cache to the CPU's memory and bring it back when there is room. [When Memory Runs Out](vllm-when-memory-runs-out.md) shows how vLLM does both.

> [!DEFINITION] Swapping
> Moving data out of fast memory into a larger, slower memory to make room, and moving it back when it is needed. Operating systems swap pages to disk; vLLM swaps blocks of KV cache from GPU memory to CPU memory.

How unpredictable are answer lengths? We ask OPT-125M the same question 20 times with random sampling, and stop at its end token or at 200 tokens. We also count the lengths of 2,000 answers in the Alpaca dataset:

```text
== 7. The output length is unknown until the model stops
20 sampled answers to one question (stop at </s> or 200 tokens): lengths [2, 3, 3, 4, 5, 6, 15, 19, 23, 27, 28, 29, 35, 48, 73, 88, 151, 200, 200, 200]
2000 Alpaca answers: shortest 1, median 43, 90th percentile 127, longest 499 tokens
```

The same question gives answers from 2 to 200 tokens, and three answers hit the limit. Nothing about the prompt tells the server which case it will get. Across Alpaca, the median answer has 43 tokens, but one in ten has more than 127 and the longest has 499. A server that books memory in advance has two bad options. It can book for the long case and waste memory on the short ones, or book less and risk running out.

> [!WARNING] What our small runs do not show
> The cache sizes are exact. The sharing and the answer lengths come from OPT-125M and from the library's `model.generate`, which copies the prompt cache once per sample. We did not run the serving systems of the paper.

> [!TIP] Try it yourself
> An OPT-66B token takes 2,304 KB of cache. A server has 21 GiB for the cache. How many tokens fit, and how many requests of 2,048 tokens?

<details><summary>The answer</summary>

21 × 1,024 × 1,024 KB = 22,020,096 KB. Divided by 2,304 this is 9,557 tokens. That is 4.7 requests, so only 4 fit.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Large:** 800 KB per token and 1.68 GB per full request for OPT-13B. Even an 80 GB card holds only 32 full requests after the weights.
> - **It gets worse:** a newer GPU computes more than twice as fast, but its memory stayed the same size.
> - **Shareable but not shared:** four samples of one prompt kept four identical copies of the prompt cache, 22% of the cache in our run.
> - **Unpredictable:** one question gave answers from 2 to 200 tokens. A server must book too much, or run the risk of running out.

## Check yourself

<details><summary>Why does a faster GPU make the memory problem larger?</summary>

It needs larger batches to stay busy. Each request in the batch brings its own cache, and the memory did not grow.

</details>

<details><summary>Why is beam search harder to support than parallel sampling?</summary>

In parallel sampling, only the prompt is shared, and this never changes. In beam search, the beams share parts of their answers, and this changes at every step.

</details>

<details><summary>What can a server do when the memory is full and the answers still grow?</summary>

It can delete the cache of some requests and compute it again later. Or it can move it to CPU memory and bring it back.

</details>

How did servers before vLLM handle all this? With one big piece of memory for each request. [Three Kinds of Waste](vllm-three-kinds-of-waste.md) counts what it cost, slot by slot.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

