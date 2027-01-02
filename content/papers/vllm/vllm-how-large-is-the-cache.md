---
title: "How Large Is the KV Cache?"
description: "Why a model writes one token at a time, what the cache saves, and how many bytes it takes. We check the paper's formula against real tensors, to the byte, and time what batching buys."
part: 1.2
covers: "§1, and the size formula of §3"
date: 2026-10-19
tags: [llm-serving, inference, kv-cache, gpu-memory, systems]
---
You type a short question, and the answer has 300 tokens: words, or pieces of words. For each token the model keeps two long lists of numbers in every layer. For a model of 13 billion parameters, that is 800 KB for a single token. The plain text of many a book takes less.

Why would anybody keep so much? And how many users fit on one card, if each of them needs this? This page reads the lines of §1 about writing and memory. Then we measure both the gain and the cost on a real model.

## Why one token at a time {§1}

> [!PAPER] · §1
> [![The paragraph about autoregressive generation, with one at a time, repeated until the model outputs a termination token, and memory-bound, underutilizing the computation power of GPUs highlighted](/img/papers/vllm/p1-intro-autoregressive.png)](/img/papers/vllm/p1-intro-autoregressive.png)
>
> **What it says:** the model "generates words (tokens), one at a time", based on the prompt and the tokens it generated so far. The process is "repeated until the model outputs a termination token". This makes the workload "memory-bound, underutilizing the computation power of GPUs".
>
> **What it means:**
>
> A language model cannot write a whole answer at once. It writes one token, adds it to the text, and runs again to write the next one. An answer of 300 tokens needs 300 runs of the model, one after another. Each run needs the one before it, so they cannot happen at the same time.
>
> Each run is small work for a GPU: one new token per request. But to do it, the GPU must read all 26 GB of weights from its memory. A GPU can multiply much faster than it can read memory. So most of the time, its arithmetic units sit idle and wait for data. That is what **memory-bound** means. The GPU is not too slow at maths; it is starved of data.
>
> Batching is the cure. If 40 requests share one run, the weights are read once and used 40 times. The cost of the read is split 40 ways.

> [!DEFINITION] Autoregressive generation
> Writing text one token at a time, where each new token depends on all tokens before it. "Auto" (self) and "regressive" (predicting from earlier values): the model feeds its own output back in as input.

> [!DEFINITION] Memory-bound
> A computation whose speed is set by how fast data moves from memory, not by how fast the processor computes. The opposite is **compute-bound**. Writing one token for one request is memory-bound on a GPU.

<figure class="fig"><svg viewBox="0 0 720 270" role="img" aria-label="A diagram: the weights in GPU memory are read once per step by the arithmetic units. A batch of 1 takes 4.51 ms and writes 1 token; a batch of 64 takes 10.01 ms and writes 64 tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">One step reads all the weights, whatever the batch size</text><rect class="box" x="20.0" y="60.0" width="150.0" height="120.0" rx="8"/><text class="t-tick" x="95.0" y="124.5" text-anchor="middle"></text><text class="t-tick t-strong" x="95.0" y="100.0" text-anchor="middle">GPU memory</text><text class="t-tick" x="95.0" y="122.0" text-anchor="middle">weights:</text><text class="t-tick" x="95.0" y="140.0" text-anchor="middle">every number is</text><text class="t-tick" x="95.0" y="158.0" text-anchor="middle">read once per step</text><rect class="box" x="240.0" y="60.0" width="150.0" height="120.0" rx="8"/><text class="t-tick" x="315.0" y="124.5" text-anchor="middle"></text><text class="t-tick t-strong" x="315.0" y="110.0" text-anchor="middle">arithmetic</text><text class="t-tick t-strong" x="315.0" y="130.0" text-anchor="middle">units</text><line class="edge" x1="172.0" y1="120.0" x2="236.0" y2="120.0" marker-end="url(#ah)"/><text class="t-tick" x="204.0" y="110.0" text-anchor="middle">read</text><line class="edge" x1="392.0" y1="90.0" x2="440.0" y2="80.0" marker-end="url(#ah)"/><line class="edge" x1="392.0" y1="150.0" x2="440.0" y2="160.0" marker-end="url(#ah)"/><text class="t-tick t-strong" x="450.0" y="66.0" text-anchor="start">batch of 1: 4.51 ms</text><rect class="box-2" x="450.0" y="74.0" width="20.0" height="16.0" rx="6"/><text class="t-tick" x="460.0" y="86.5" text-anchor="middle"></text><text class="t-tick" x="478.0" y="87.0" text-anchor="start">1 token per step</text><text class="t-tick t-strong" x="450.0" y="132.0" text-anchor="start">batch of 64: 10.01 ms</text><rect class="box-2" x="450.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="463.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="476.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="489.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="502.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="515.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="528.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="541.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="554.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="567.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="580.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="593.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="606.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="619.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="632.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="645.0" y="140.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="450.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="463.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="476.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="489.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="502.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="515.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="528.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="541.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="554.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="567.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="580.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="593.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="606.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="619.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="632.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="645.0" y="153.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="450.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="463.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="476.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="489.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="502.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="515.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="528.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="541.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="554.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="567.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="580.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="593.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="606.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="619.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="632.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="645.0" y="166.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="450.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="463.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="476.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="489.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="502.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="515.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="528.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="541.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="554.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="567.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="580.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="593.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="606.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="619.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="632.0" y="179.0" width="10.0" height="10.0" rx="2"/><rect class="box-2" x="645.0" y="179.0" width="10.0" height="10.0" rx="2"/><text class="t-tick" x="450.0" y="208.0" text-anchor="start">64 tokens per step</text><text class="t-tick" x="20.0" y="236.0" text-anchor="start">The read costs the same for 1 request or 64, so a larger batch spreads it over more tokens.</text><text class="t-tick" x="20.0" y="254.0" text-anchor="start">Times are our run of OPT-125M on a laptop GPU (one decode step, 128 tokens of context).</text></svg><figcaption>Why serving is memory-bound. Each step reads every weight once, whatever the batch size. In our run, a batch of 1 takes 4.51 ms for 1 token, and a batch of 64 takes 10.01 ms for 64 tokens.</figcaption></figure>

> [!NOTE] The memory wall
> Processors got faster much more quickly than memory did. This gap is called the **memory wall**. A GPU makes the gap extreme: thousands of arithmetic units wait on one memory.
>
> Think of a chef who can chop a carrot every second, with a helper who brings one carrot every ten seconds. The chef's speed does not matter; the helper's does. When a model writes one token for one request, it does about one multiply and one add for each weight it reads. With a batch of 64, it does 64 of them for the same read. That is why batching helps so much, and why the next limit is memory space.

### Why the KV cache exists, on a laptop

Before we measure the cache, we check why it exists. The attention layers of the model compare the newest token with every earlier token. For that, each earlier token needs two vectors, its **key** and its **value**. Without a cache, the model would compute the keys and values of the whole text again at every step. With a cache, it computes them once and keeps them.

We use OPT-125M, the smallest model of the OPT family, in FP16 on an Apple laptop GPU. (The paper tests larger ones, from 13B on.) Our prompt has 17 tokens. We write 64 more in the **greedy** way: always take the token with the highest score, which is the `argmax` in the code. We do it three ways: with no cache, with our own loop that keeps a cache, and with the library's `model.generate`. All three must give the same tokens. In the output, look for two things: the word True on both checks, and the times.

```python
@torch.no_grad()
def generate_no_cache(ids, n_new):
    """Recompute the keys and values of every earlier token at every step."""
    for _ in range(n_new):
        logits = model(ids, use_cache=False).logits
        ids = torch.cat([ids, logits[:, -1:].argmax(-1)], dim=1)
    return ids

@torch.no_grad()
def generate_with_cache(ids, n_new):
    """The prompt phase once, then one new token per step; the cache keeps every earlier key and value."""
    out = model(ids, use_cache=True)                       # prompt phase: all prompt tokens in one pass
    cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    toks = [nxt]
    for _ in range(n_new - 1):                             # generation phase: one token in, one token out
        out = model(nxt, past_key_values=cache, use_cache=True)
        cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        toks.append(nxt)
    return torch.cat([ids] + toks, dim=1), cache
```

The first function feeds the whole text into the model at every step. The second feeds the prompt once, then only the newest token, and passes the cache back in. The model reads the old keys and values from the cache instead of computing them again:

```text
== 3. Greedy generation three ways: no cache, our own KV cache loop, model.generate
64 new tokens; same tokens, no cache vs our cache: True; our cache vs generate: True
text: ', a new nation, a new nation, a new nation, a new nation, a new nation, a new nation, a ne' ...
cache after generation: 80 tokens = 2,949,120 bytes (the last token gets its key and value at the next step)
time: no cache 0.308 s, with cache 0.260 s (1.2x)
with a 400-token prompt: no cache 0.633 s, with cache 0.270 s (2.3x)
```

The three methods give the same 64 tokens, so the cache changes nothing about the answer. (A model of 125M parameters repeats itself; the text is not the point.) The time is what changes. With a short prompt the gain is small, 1.2 times, because each step of a tiny model is dominated by fixed costs. With a prompt of 400 tokens, the cache cuts the time by 2.3 times. The longer the context, the more work the cache saves.

After 64 new tokens the cache holds 17 + 63 = 80: the last token has not been fed back yet.

So the cache trades memory for time. Every request keeps its keys and values in GPU memory for as long as it runs. The paper is about the memory side of that trade.

<figure class="fig"><svg viewBox="0 0 720 250" role="img" aria-label="Seven tokens of a request in a row. Under each token sit its key and value. The first four, the prompt, are written in one pass. The next three are added one per step during generation."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">The KV cache of one request, as it grows</text><rect class="box" x="110.0" y="44.0" width="74.0" height="28.0" rx="6"/><text class="t-tick" x="147.0" y="62.5" text-anchor="middle">Four</text><rect class="box-1" x="110.0" y="84.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="147.0" y="102.5" text-anchor="middle">k1</text><rect class="box-1" x="110.0" y="118.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="147.0" y="136.5" text-anchor="middle">v1</text><rect class="box" x="190.0" y="44.0" width="74.0" height="28.0" rx="6"/><text class="t-tick" x="227.0" y="62.5" text-anchor="middle">score</text><rect class="box-1" x="190.0" y="84.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="227.0" y="102.5" text-anchor="middle">k2</text><rect class="box-1" x="190.0" y="118.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="227.0" y="136.5" text-anchor="middle">v2</text><rect class="box" x="270.0" y="44.0" width="74.0" height="28.0" rx="6"/><text class="t-tick" x="307.0" y="62.5" text-anchor="middle">and</text><rect class="box-1" x="270.0" y="84.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="307.0" y="102.5" text-anchor="middle">k3</text><rect class="box-1" x="270.0" y="118.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="307.0" y="136.5" text-anchor="middle">v3</text><rect class="box" x="350.0" y="44.0" width="74.0" height="28.0" rx="6"/><text class="t-tick" x="387.0" y="62.5" text-anchor="middle">seven</text><rect class="box-1" x="350.0" y="84.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="387.0" y="102.5" text-anchor="middle">k4</text><rect class="box-1" x="350.0" y="118.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="387.0" y="136.5" text-anchor="middle">v4</text><rect class="box" x="430.0" y="44.0" width="74.0" height="28.0" rx="6"/><text class="t-tick" x="467.0" y="62.5" text-anchor="middle">years</text><rect class="box-2" x="430.0" y="84.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="467.0" y="102.5" text-anchor="middle">k5</text><rect class="box-2" x="430.0" y="118.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="467.0" y="136.5" text-anchor="middle">v5</text><rect class="box" x="510.0" y="44.0" width="74.0" height="28.0" rx="6"/><text class="t-tick" x="547.0" y="62.5" text-anchor="middle">ago</text><rect class="box-2" x="510.0" y="84.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="547.0" y="102.5" text-anchor="middle">k6</text><rect class="box-2" x="510.0" y="118.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="547.0" y="136.5" text-anchor="middle">v6</text><rect class="box" x="590.0" y="44.0" width="74.0" height="28.0" rx="6"/><text class="t-tick" x="627.0" y="62.5" text-anchor="middle">our</text><rect class="box-2" x="590.0" y="84.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="627.0" y="102.5" text-anchor="middle">k7</text><rect class="box-2" x="590.0" y="118.0" width="74.0" height="28.0" rx="6"/><text class="t-mono" x="627.0" y="136.5" text-anchor="middle">v7</text><text class="t-tick" x="100.0" y="63.0" text-anchor="end">token</text><text class="t-tick" x="100.0" y="103.0" text-anchor="end">key</text><text class="t-tick" x="100.0" y="137.0" text-anchor="end">value</text><line class="edge-dim" x1="427.0" y1="40" x2="427.0" y2="160"/><text class="t-s1" x="110.0" y="176.0" text-anchor="start">prompt phase: 4 tokens, one pass</text><text class="t-s2" x="430.0" y="176.0" text-anchor="start">generation phase: one new column per step</text><text class="t-tick" x="20.0" y="210.0" text-anchor="start">Each column holds one key and one value vector for every layer. A new token reads all earlier</text><text class="t-tick" x="20.0" y="230.0" text-anchor="start">columns and adds its own. The cache grows by one column per step, until the request ends.</text></svg><figcaption>The KV cache of one request. The prompt phase writes the keys and values of all prompt tokens in one pass. Each step of the generation phase adds one more column.</figcaption></figure>

## How large the KV cache is {§1}

> [!PAPER] · §1
> [![The paragraph about batching and Figure 1, with batching multiple requests, Approximately 65% of the memory, remain static, Close to 30% of the memory, dynamic states of the requests, and commonly referred to as KV cache highlighted](/img/papers/vllm/p1-intro-batching.png)](/img/papers/vllm/p1-intro-batching.png)
>
> **What it says:** throughput improves by "batching multiple requests together". For a 13B model on a 40 GB A100, "Approximately 65% of the memory" holds the weights, which "remain static". "Close to 30% of the memory" stores the "dynamic states of the requests": the key and value tensors, "commonly referred to as KV cache".
>
> **What it means:**
>
> The weights are the same for every request, so they are loaded once and stay. The KV cache is different: each request has its own, it starts small, it grows with every token, and it vanishes when the request ends. "Dynamic states" is a good name. It is the working memory of each conversation.
>
> The paper's §3 gives the size. For OPT-13B, one token needs 800 KB of cache. That is 2 (a key and a value) times 5,120 (the vector size) times 40 layers times 2 bytes. A full request of 2,048 tokens needs about 1.6 GB. So 12 GB holds only a few requests of full length.

We check this formula twice. Method 1 applies it to the real configuration file of OPT-13B. Method 2 runs OPT-125M on a prompt and adds up the bytes of the cache tensors that the library really keeps. If the formula is right, it predicts those bytes exactly:

```python
def kv_bytes_per_token(cfg, bytes_per_value=2):
    """The paper's formula (§3): 2 (key and value) x hidden size x number of layers x bytes per FP16 number."""
    return 2 * cfg['hidden_size'] * cfg['num_hidden_layers'] * bytes_per_value

def cache_bytes(cache):
    """Method 2: add up the bytes of every key and value tensor that the library really keeps."""
    return sum(t.numel() * t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))
```

```text
== 1. The KV cache of one token
OPT-13B config: 40 layers, hidden size 5120, max length 2048 tokens
Method 1, formula: 2 x 5120 x 40 x 2 bytes = 819,200 bytes = 800 KB per token
one request of 2048 tokens: 1,677,721,600 bytes = 1.68 GB
OPT-125M: 12 layers, hidden size 768; prompt of 17 tokens
shape of the keys of layer 0: (1, 12, 17, 64)  (batch, heads, tokens, head size), torch.float16
Method 1, formula: 36,864 bytes per token x 17 tokens = 626,688 bytes
Method 2, real tensors: 626,688 bytes; agree: True
```

The formula matches the real tensors to the byte. The shape shows where the "hidden size" goes: 12 attention heads of 64 numbers each make 768. The 800 KB of the paper is 819,200 bytes, which is 800 times 1,024. A full request of OPT-13B is 1.68 GB in decimal units, or 1.56 GiB; the paper rounds to "1.6 GB".

> [!DEFINITION] Key and value vectors
> In each attention layer, every token gets a **query**, a **key** and a **value** vector. The new token's query is compared with the keys of all earlier tokens to decide how much attention each one gets. The answer is a weighted average of their values. Keys and values of earlier tokens never change, which is why they can be cached.

Now the budget of a 40 GB card, as arithmetic. The 13B model takes 26 GB. Suppose the cache gets 30% of the card, 12 GB:

```text
== 2. Figure 1 (left): a 13B model on a 40 GB A100
weights: 13B parameters x 2 bytes = 26 GB = 65% of 40 GB
KV cache room at 30% of the GPU: 12 GB = 14,648 tokens of OPT-13B
requests of 2048 tokens that fit: 7.2
```

Twelve gigabytes sounds large, but it holds only 14,648 tokens of OPT-13B. If every request books room for 2,048 tokens, only 7 requests fit. That is close to the paper's Figure 1, where the older systems fill the card at a batch of about 8. (The paper's Table 1 gives 15.7K tokens for 12 GB, because it counts in units of $$2^{30}$$ bytes. Still only 7 requests fit.)

> [!PAPER] · §1
> [![The next lines of the introduction, with the way the KV cache is managed is critical in determining the maximum batch size highlighted](/img/papers/vllm/p1-intro-batch-limit.png)](/img/papers/vllm/p1-intro-batch-limit.png)
>
> **What it says:** because the weights are constant and the activations are small, "the way the KV cache is managed is critical in determining the maximum batch size".
>
> **What it means:**
>
> This is the key sentence of §1. Of the three slices of memory, two are fixed. The weights cannot shrink without changing the model. The activations are small and short-lived. Only the KV cache slice depends on decisions that the serving system makes. So the batch size, and with it the throughput, is decided by how well the system packs KV caches into that slice.

> [!DEFINITION] Activations
> The temporary results inside the model while it computes one step, such as the output of each layer. They are thrown away after the step. The paper's Figure 1 calls them "Others".

### The two phases, and what batching buys

The paper's §2 names two phases of a request. The prompt phase reads all prompt tokens in one pass. The generation phase writes one token per pass. We time both on the same 400 tokens. If the GPU is starved of data, the second way should be far slower:

```text
== 4. The prompt phase against the generation phase (OPT-125M, 400 tokens)
prompt phase, 400 tokens in one pass:       9.6 ms =    41,536 tokens/s
the same 400 tokens one at a time:       1629.9 ms =       245 tokens/s
one pass is 169x faster for the same work
```

The work is the same, but one pass is 169 times faster. In one pass, the GPU reads the weights once and uses them for 400 tokens. One at a time, it reads them 400 times. On our laptop, part of each step is also the fixed cost of a call from Python. So the factor on a server GPU is different. The direction is the paper's point: the generation phase wastes the GPU.

Batching gives back what the generation phase loses. We run one decode step for 1 to 64 requests at once, each with 128 tokens of cache. The function below is one such step; after it, we cut the cache back, so every timed run does the same work. Watch the step time grow much more slowly than the batch:

```python
def step():
    with torch.no_grad():
        model(step_in, past_key_values=cache, use_cache=True)
        for layer in cache.layers:                      # drop the token just added, so every run is the same
            layer.keys, layer.values = layer.keys[:, :, :CTX], layer.values[:, :, :CTX]
```

```text
== 5. One decode step for a batch of requests (each with a 128-token context)
batch  step ms  tokens/s
    1     4.51       221
    2     5.45       367
    4     5.07       788
    8     6.18     1,294
   16     7.22     2,217
   32     7.93     4,033
   64    10.01     6,393
from batch 1 to 64: step time x2.2, throughput x28.9
```

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Tokens per second of one decode step against the batch size, from 221, 367, 788, 1,294, 2,217, 4,033, 6,393 tokens per second for batches of 1, 2, 4, 8, 16, 32, 64."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="550" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0</text><line class="grid" x1="64" y1="187.1" x2="550" y2="187.1"/><text class="t-tick" x="56.0" y="191.1" text-anchor="end">2,000</text><line class="grid" x1="64" y1="124.3" x2="550" y2="124.3"/><text class="t-tick" x="56.0" y="128.3" text-anchor="end">4,000</text><line class="grid" x1="64" y1="61.4" x2="550" y2="61.4"/><text class="t-tick" x="56.0" y="65.4" text-anchor="end">6,000</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">1</text><text class="t-tick" x="145.0" y="270.0" text-anchor="middle">2</text><text class="t-tick" x="226.0" y="270.0" text-anchor="middle">4</text><text class="t-tick" x="307.0" y="270.0" text-anchor="middle">8</text><text class="t-tick" x="388.0" y="270.0" text-anchor="middle">16</text><text class="t-tick" x="469.0" y="270.0" text-anchor="middle">32</text><text class="t-tick" x="550.0" y="270.0" text-anchor="middle">64</text><line class="axis" x1="64" y1="250" x2="550" y2="250"/><polyline class="l1" points="64.0,243.0 145.0,238.5 226.0,225.2 307.0,209.3 388.0,180.3 469.0,123.2 550.0,49.1"/><g class="mark"><title>tokens/s, 1: 221</title><circle class="s1 ring" cx="64.0" cy="243.0" r="5"/></g><g class="mark"><title>tokens/s, 2: 367</title><circle class="s1 ring" cx="145.0" cy="238.5" r="5"/></g><g class="mark"><title>tokens/s, 4: 788</title><circle class="s1 ring" cx="226.0" cy="225.2" r="5"/></g><g class="mark"><title>tokens/s, 8: 1,294</title><circle class="s1 ring" cx="307.0" cy="209.3" r="5"/></g><g class="mark"><title>tokens/s, 16: 2,217</title><circle class="s1 ring" cx="388.0" cy="180.3" r="5"/></g><g class="mark"><title>tokens/s, 32: 4,033</title><circle class="s1 ring" cx="469.0" cy="123.2" r="5"/></g><g class="mark"><title>tokens/s, 64: 6,393</title><circle class="s1 ring" cx="550.0" cy="49.1" r="5"/></g><line class="grid" x1="556.0" y1="49.1" x2="566.0" y2="49.1"/><rect class="s1" x="570.0" y="44.1" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="53.1" text-anchor="start">tokens/s: 6,393</text><text class="t-tick" x="307.0" y="290.0" text-anchor="middle">batch size (requests decoded together, log scale)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">tokens per second</text></svg><figcaption>Our run: one decode step of OPT-125M on a laptop GPU. A batch of 64 takes 2.2 times as long as a batch of 1, but it writes 64 tokens instead of 1, so throughput grows 29 times.</figcaption></figure>

Sixty-four requests take 2.2 times as long as one request, and they produce 64 tokens. So throughput grows 29 times. This is the bottom panel of the paper's [Figure 1](part-1-the-big-idea.md#figure-1-where-the-memory-goes) on a small scale: throughput climbs with the batch size. On a real server, what stops the climb is the memory for all those caches. Our timings are the fastest of 7 runs on a laptop, so treat them as a shape, not as server numbers.

## What our small run cannot show

Our run measured the KV cache of a real model, and it did not run vLLM or Orca. The paper's PagedAttention kernel is CUDA code for NVIDIA GPUs, and our laptop has an Apple GPU. Our timings come from a model of 125 million parameters, where fixed costs per step are large. On an A100 with a 13B model, the numbers would differ, though the direction would not.

> [!TIP] Try it yourself
> A model has 32 layers and a hidden size of 4,096, in FP16. Each head has its own keys and values, as in OPT, and not shared ones, as in many newer models. How large is the cache of one token, and of a request with 1,000 tokens?

<details><summary>The answer</summary>

One token: 2 × 4,096 × 32 × 2 = 524,288 bytes, which is 512 KB. A thousand tokens take 524,288,000 bytes, about 0.52 GB.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Writing is one token at a time,** and each step must read all the weights. For one request this leaves most of the GPU idle: it is memory-bound.
> - **The KV cache trades memory for time.** With a 400-token prompt, our small model wrote 2.3 times faster with a cache. With the short prompt, we also checked that the tokens were the same.
> - **The size** is 2 × hidden size × layers × 2 bytes per token: 800 KB for OPT-13B. The formula matched the real tensors to the byte.
> - **12 GB of cache is 14,648 tokens of OPT-13B.** If each request books 2,048, only 7 fit.
> - **Batching helps:** in our run, 64 requests took 2.2 times as long as one, and gave 29 times the throughput.

## Check yourself

<details><summary>Where do the two factors of 2 in the size formula come from?</summary>

One is for the key and the value. The other is for the 2 bytes of each FP16 number.

</details>

<details><summary>Why was one pass over 400 tokens 169 times faster than 400 passes?</summary>

One pass reads the weights once and uses them for 400 tokens. One by one, they are read 400 times. On our laptop, the fixed cost of each call adds to this.

</details>

<details><summary>Why does the cache not change the answer?</summary>

The keys and values of earlier tokens never change. Reading a stored copy gives the same numbers as computing them again.

</details>

So 12 GB holds 7 requests if each one books the full length. But most answers are short. [Where the Memory Is Wasted](vllm-where-the-memory-is-wasted.md) counts what stays empty.

<details>
<summary>Run it yourself</summary>

The script behind these first four pages is [`code/papers/vllm/vllm_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vllm/vllm_part1.py). It loads OPT-125M and the OPT-13B configuration file, and measures the KV cache two ways. It times generation with and without a cache, the two phases and a batched decode step. Then it runs the memory simulation on 2,000 Alpaca requests. The numbers are saved in `results/part1.json`, and the full output is in `results/part1_stdout.txt`. On an Apple M-series laptop it takes about two minutes.

```bash
pip install torch transformers datasets
python vllm_part1.py   # downloads facebook/opt-125m (about 250 MB), the OPT-13B config, and tatsu-lab/alpaca
```

<figure><img src="/img/papers/vllm/part1-run.png" alt="Terminal output of vllm_part1.py: the KV cache sizes, the Figure 1 arithmetic, generation with and without a cache, the two phases, the batch timings, the memory simulation and the paper's numbers" loading="lazy" /><figcaption>The full output of vllm_part1.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

