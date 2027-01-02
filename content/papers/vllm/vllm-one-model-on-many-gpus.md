---
title: "One Model on Many GPUs, One Block Table"
description: "A model with 132 GB of weights does not fit on one card. Each GPU takes some of the attention heads, and one addition joins the results. We derive it, check it on a real layer, and see why one block table serves every GPU."
part: 4.4
covers: "§4.6"
date: 2026-10-24
tags: [llm-serving, inference, kv-cache, beam-search, tensor-parallelism]
---
A model has 132 GB of weights, and the card has 40 GB. So four cards must hold it together. Every word of the answer now needs all four, and all four need the **KV cache**, the stored keys and values of earlier tokens.

Who keeps the list of where each block of the cache lies? Four lists could disagree. This page shows how vLLM cuts the model so that one list is enough, and why cutting it changes nothing in the answer.

## Many GPUs {§4.6}

Every number of a model's weights must sit in GPU memory while the model runs. In 16-bit numbers, each parameter takes 2 bytes. So a model of 13 billion parameters needs 26 GB for its weights alone, and the largest A100 holds 80 GB. The paper's Table 1 lists its three models: 26 GB, 132 GB and 346 GB of weights.

<figure class="fig"><svg viewBox="0 0 720 186" role="img" aria-label="Bars: OPT-13B has 26 GB of weights, OPT-66B 132 GB and OPT-175B 346 GB. A line at 80 GB marks one A100. Only the smallest model fits on one GPU."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="34.0" text-anchor="start">Weights alone, in GB (the paper's Table 1), against the memory of one A100</text><text class="t-tick" x="122.0" y="65.0" text-anchor="end">OPT-13B</text><g class="mark"><title>OPT-13B: 26 GB</title><rect class="s1" x="130.0" y="47.0" width="33.9" height="26.0" rx="3"/></g><text class="t-val" x="169.9" y="65.0" text-anchor="start">26 GB</text><text class="t-tick" x="122.0" y="99.0" text-anchor="end">OPT-66B</text><g class="mark"><title>OPT-66B: 132 GB</title><rect class="s1" x="130.0" y="81.0" width="172.3" height="26.0" rx="3"/></g><text class="t-val" x="308.3" y="99.0" text-anchor="start">132 GB</text><text class="t-tick" x="122.0" y="133.0" text-anchor="end">OPT-175B</text><g class="mark"><title>OPT-175B: 346 GB</title><rect class="s1" x="130.0" y="115.0" width="451.7" height="26.0" rx="3"/></g><text class="t-val" x="587.7" y="133.0" text-anchor="start">346 GB</text><line class="bad-line" x1="234.4" y1="40" x2="234.4" y2="150"/><text class="t-tick" x="238.4" y="172.0" text-anchor="start">one A100: 80 GB at most</text><text class="t-tick" x="20.0" y="172.0" text-anchor="start">the paper uses 1, 4 and 8 GPUs</text></svg><figcaption>Why one model needs several GPUs. The weights of the paper's three models (Table 1) against the memory of one A100. Only OPT-13B fits on one card; the paper runs OPT-66B on 4 GPUs and OPT-175B on 8.</figcaption></figure>

The weights are not all. The KV cache also needs room, and that room decides how many requests can run at once. On 4 A100s with 160 GB together, the weights of OPT-66B leave 28 GB. Table 1 gives 21 GB of that to the cache. So the question is not only "does the model fit?" but "how do several GPUs work as one?".

> [!NOTE] Two ways to share one model
> Think of two cooks and one long recipe. One way to share the work: the first cook does the first half of the steps, then passes the dish to the second. That is **pipeline parallelism**. The other way: at every step, both cooks work at once, each on half of the ingredients, and they join the results. That is **tensor parallelism**. The training system Megatron-LM does it at every layer, and vLLM does the same.

> [!DEFINITION] Shard
> One piece of something that is cut up and spread over several machines. A **model shard** is the part of the model's weights that one GPU holds.

> [!PAPER] · §4.6 · pages 8 to 9
> [![The opening of §4.6, with exceeding the capacity of a single GPU, Megatron-LM style tensor model parallelism and SPMD (Single Program Multiple Data) highlighted](/img/papers/vllm/p4-dist-1.png)](/img/papers/vllm/p4-dist-1.png)
> [![Its continuation on page 9, with all-reduce operation, split on the attention head dimension and a subset of attention heads highlighted](/img/papers/vllm/p4-dist-2.png)](/img/papers/vllm/p4-dist-2.png)
>
> **What it says:** many models are "exceeding the capacity of a single GPU". vLLM supports "Megatron-LM style tensor model parallelism", with an "SPMD (Single Program Multiple Data)" schedule. The linear layers are split, and the GPUs combine their results with an "all-reduce operation". Attention is "split on the attention head dimension": each GPU computes "a subset of attention heads".
>
> **What it means:**
>
> As the chart shows, OPT-66B cannot fit on one A100. So the paper serves it on 4 GPUs of 40 GB, and OPT-175B on 8 GPUs of 80 GB (Table 1). The question is how to cut one model into pieces that work together at every step.
>
> Tensor parallelism cuts every layer, not the list of layers. Every GPU runs the same program on every token, which is what SPMD means. Each GPU holds a slice of every weight matrix. For attention the cut is natural: a layer with 12 heads on 2 GPUs gives 6 heads to each. Heads do not talk to each other until the very end, so each GPU can do its own heads alone.

> [!DEFINITION] Tensor parallelism
> Splitting each weight matrix of a model across several GPUs, so that every GPU does part of every layer. The other common split, pipeline parallelism, gives each GPU a different group of whole layers.

> [!DEFINITION] All-reduce
> A group operation: each GPU has a tensor of the same shape, and afterwards every GPU holds the sum of all of them. A library such as NCCL, NVIDIA's library for sending data between GPUs, does it over the links between the cards.

> [!DEFINITION] Attention head
> One of several small attention units that work side by side in one layer. OPT-125M has 12 heads per layer, each with vectors of 64 numbers. Each head makes its own query, key and value and its own output; the layer then joins the 12 outputs.

> [!DEFINITION] SPMD
> Single Program, Multiple Data. Every GPU runs the same code at the same time, each on its own share of the data. Here the "share" is a share of the weights: GPU 0 has heads 0 to 5, GPU 1 has heads 6 to 11.

### Why a sum is enough

The last step of attention multiplies the outputs of all heads, side by side, by an output matrix $$W_o$$. Split the head outputs into GPU 0's part $$h^{(0)}$$ and GPU 1's part $$h^{(1)}$$, and split the rows of $$W_o$$ the same way:

$$
o = \begin{bmatrix} h^{(0)} & h^{(1)} \end{bmatrix} \begin{bmatrix} W_o^{(0)} \\ W_o^{(1)} \end{bmatrix} = h^{(0)} W_o^{(0)} + h^{(1)} W_o^{(1)}
$$

Read it from left to right. The row vector of all head outputs times the full matrix equals two smaller products added together. GPU 0 can compute $$h^{(0)} W_o^{(0)}$$ with its own heads and its own rows of $$W_o$$, and GPU 1 the other term. One all-reduce adds them. This is just how matrix multiplication works, with no approximation.

A tiny example: $$h = (1 \mid 2)$$ and $$W_o$$ with rows 3 and 4. The full product is $$1 \cdot 3 + 2 \cdot 4 = 11$$. GPU 0 computes $$1 \cdot 3 = 3$$, GPU 1 computes $$2 \cdot 4 = 8$$, and the all-reduce gives $$3 + 8 = 11$$.

<figure class="fig"><svg viewBox="0 0 720 360" role="img" aria-label="Two GPU frames. GPU 0 holds heads 0 to 5, GPU 1 holds heads 6 to 11. Each multiplies its head outputs by its rows of the output matrix and gets a partial output: 3 and 8 in the tiny example. An all-reduce adds them to 11 and gives the sum to both GPUs."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Splitting attention by heads, and the all-reduce that joins the halves</text><rect class="box-1" x="20.0" y="40.0" width="330.0" height="190.0" rx="10"/><text class="t-tick t-strong" x="185.0" y="62.0" text-anchor="middle">GPU 0</text><rect class="box" x="35.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="57.5" y="93.5" text-anchor="middle">head 0</text><rect class="box" x="86.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="108.5" y="93.5" text-anchor="middle">head 1</text><rect class="box" x="137.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="159.5" y="93.5" text-anchor="middle">head 2</text><rect class="box" x="188.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="210.5" y="93.5" text-anchor="middle">head 3</text><rect class="box" x="239.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="261.5" y="93.5" text-anchor="middle">head 4</text><rect class="box" x="290.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="312.5" y="93.5" text-anchor="middle">head 5</text><text class="t-tick" x="185.0" y="130.0" text-anchor="middle">outputs of its 6 heads: h(0)</text><text class="t-tick" x="185.0" y="152.0" text-anchor="middle">times its rows of the output matrix: Wo(0)</text><rect class="box" x="85.0" y="168.0" width="200.0" height="30.0" rx="6"/><text class="t-tick" x="185.0" y="187.5" text-anchor="middle">partial output h(0) Wo(0)</text><text class="t-tick t-strong" x="185.0" y="220.0" text-anchor="middle">tiny example: 1 × 3 = 3</text><line class="edge" x1="185.0" y1="232.0" x2="360.0" y2="262.0" marker-end="url(#ah)"/><rect class="box-2" x="370.0" y="40.0" width="330.0" height="190.0" rx="10"/><text class="t-tick t-strong" x="535.0" y="62.0" text-anchor="middle">GPU 1</text><rect class="box" x="385.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="407.5" y="93.5" text-anchor="middle">head 6</text><rect class="box" x="436.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="458.5" y="93.5" text-anchor="middle">head 7</text><rect class="box" x="487.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="509.5" y="93.5" text-anchor="middle">head 8</text><rect class="box" x="538.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="560.5" y="93.5" text-anchor="middle">head 9</text><rect class="box" x="589.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="611.5" y="93.5" text-anchor="middle">head 10</text><rect class="box" x="640.0" y="74.0" width="45.0" height="30.0" rx="6"/><text class="t-tick" x="662.5" y="93.5" text-anchor="middle">head 11</text><text class="t-tick" x="535.0" y="130.0" text-anchor="middle">outputs of its 6 heads: h(1)</text><text class="t-tick" x="535.0" y="152.0" text-anchor="middle">times its rows of the output matrix: Wo(1)</text><rect class="box" x="435.0" y="168.0" width="200.0" height="30.0" rx="6"/><text class="t-tick" x="535.0" y="187.5" text-anchor="middle">partial output h(1) Wo(1)</text><text class="t-tick t-strong" x="535.0" y="220.0" text-anchor="middle">tiny example: 2 × 4 = 8</text><line class="edge" x1="535.0" y1="232.0" x2="360.0" y2="262.0" marker-end="url(#ah)"/><rect class="box-on" x="220.0" y="264.0" width="280.0" height="34.0" rx="6"/><text class="t-tick" x="360.0" y="285.5" text-anchor="middle">all-reduce: 3 + 8 = 11</text><text class="t-tick" x="360.0" y="320.0" text-anchor="middle">afterwards both GPUs hold 11, the same as the unsplit layer (1 × 3 + 2 × 4)</text><text class="t-tick" x="360.0" y="342.0" text-anchor="middle">in our OPT-125M run: max difference 4.2e-07 against the library</text></svg><figcaption>Attention split by heads over two GPUs. GPU 0 holds heads 0 to 5 and GPU 1 heads 6 to 11. Each multiplies its head outputs by its own rows of the output matrix and gets a partial output. The all-reduce adds the partial outputs, 3 + 8 = 11 in the tiny example, and gives the sum to both GPUs.</figcaption></figure>

The heads themselves need no talk between GPUs. Each head reads only its own queries, keys and values. Only the last multiplication mixes the heads, and that is the one place where the GPUs must add their results.

### One GPU's share, in code

Here is one GPU's work, for the first attention layer of OPT-125M. It takes the query, key and value rows of its own heads and runs attention for those heads. Then it multiplies by its own part of the output matrix. The second block is the all-reduce, here just a sum of the two results. If the split is right, the sum must equal the layer of the library:

```python
def attention_shard(x, heads):
    """One GPU's work: the query, key and value rows of its own heads (column split), attention for those heads,
    and its columns of the output matrix (row split). The result is a partial sum, without the output bias."""
    rows = slice(heads.start * D, heads.stop * D)
    q = (x @ attn.q_proj.weight[rows].T + attn.q_proj.bias[rows]) * attn.scaling
    k = x @ attn.k_proj.weight[rows].T + attn.k_proj.bias[rows]
    v = x @ attn.v_proj.weight[rows].T + attn.v_proj.bias[rows]
    h = len(heads)
    q, k, v = (t.view(-1, h, D).transpose(0, 1) for t in (q, k, v))          # (heads, tokens, head size)
    s = q @ k.transpose(1, 2) + torch.full((Tn, Tn), -float('inf')).triu(1)   # causal mask
    o = (torch.softmax(s, -1) @ v).transpose(0, 1).reshape(-1, h * D)
    return o @ attn.out_proj.weight[:, rows].T, k                              # partial output, this GPU's keys
```

```python
parts = [attention_shard(x, range(0, 6)), attention_shard(x, range(6, 12))]
allreduce = parts[0][0] + parts[1][0] + attn.out_proj.bias                    # all-reduce = sum over the GPUs
```

(PyTorch stores a weight matrix transposed. So the "rows of $$W_o$$" in the equation are columns of `out_proj.weight` here.) The bias is added once, after the sum, or it would be counted twice. Method 2 is the unsplit attention layer of the library, which we capture while the model runs. 

We also split the feed-forward layer, which has two matrices. Each GPU computes half of the middle numbers with its part of the first. It multiplies them by its part of the second, and an all-reduce adds the two results. Then we compare the whole layer:

```text
== 7. Tensor parallelism (§4.6): one OPT-125M layer split over 2 simulated GPUs, 6 heads each
11 tokens; GPU 0 has heads 0-5, GPU 1 has heads 6-11; each computes a partial output of shape (11, 768)
all-reduce (sum of the 2 partial outputs) against the unsplit attention of the library: max difference 4.2e-07
the whole layer (attention + feed-forward, 2 all-reduces) against the library layer: max difference 2.3e-05
KV cache per GPU: keys of shape (6, 11, 64) (6 heads, all 11 positions); the two halves together equal the full keys: True
per GPU and per token: 18,432 bytes of KV cache instead of 36,864 (FP16); the same block table serves both
data sent by each all-reduce: 11 x 768 numbers; 2 all-reduces per layer, 24 per pass
```

<figure class="fig"><svg viewBox="0 0 720 340" role="img" aria-label="The input goes to both GPUs. Each computes attention for six heads and a partial output; an all-reduce adds the two partial outputs into the layer output."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">One attention layer on 2 GPUs (our OPT-125M run: 12 heads, 6 per GPU)</text><rect class="box" x="250.0" y="44.0" width="220.0" height="32.0" rx="6"/><text class="t-tick" x="360.0" y="64.5" text-anchor="middle">input x (same on both GPUs)</text><rect class="box-1" x="40.0" y="104.0" width="300.0" height="150.0" rx="10"/><text class="t-tick t-strong" x="190.0" y="126.0" text-anchor="middle">GPU 0: heads 0-5</text><text class="t-tick" x="190.0" y="152.0" text-anchor="middle">Q, K, V rows of its own heads</text><text class="t-tick" x="190.0" y="176.0" text-anchor="middle">attention for 6 heads</text><text class="t-tick" x="190.0" y="200.0" text-anchor="middle">its 384 columns of the output matrix</text><text class="t-tick" x="190.0" y="232.0" text-anchor="middle">KV cache: heads 0-5, same block IDs</text><line class="edge" x1="360.0" y1="76.0" x2="190.0" y2="102.0" marker-end="url(#ah)"/><line class="edge" x1="190.0" y1="256.0" x2="360.0" y2="286.0" marker-end="url(#ah)"/><rect class="box-2" x="380.0" y="104.0" width="300.0" height="150.0" rx="10"/><text class="t-tick t-strong" x="530.0" y="126.0" text-anchor="middle">GPU 1: heads 6-11</text><text class="t-tick" x="530.0" y="152.0" text-anchor="middle">Q, K, V rows of its own heads</text><text class="t-tick" x="530.0" y="176.0" text-anchor="middle">attention for 6 heads</text><text class="t-tick" x="530.0" y="200.0" text-anchor="middle">its 384 columns of the output matrix</text><text class="t-tick" x="530.0" y="232.0" text-anchor="middle">KV cache: heads 6-11, same block IDs</text><line class="edge" x1="360.0" y1="76.0" x2="530.0" y2="102.0" marker-end="url(#ah)"/><line class="edge" x1="530.0" y1="256.0" x2="360.0" y2="286.0" marker-end="url(#ah)"/><rect class="box-on" x="230.0" y="288.0" width="260.0" height="32.0" rx="6"/><text class="t-tick" x="360.0" y="308.5" text-anchor="middle">all-reduce: sum the 2 partial outputs</text><text class="t-tick" x="360.0" y="334.0" text-anchor="middle">sum vs. unsplit layer: max difference 4.2e-07</text></svg><figcaption>One attention layer split over two GPUs, as in our run. Both GPUs get the same input. Each computes six heads and a partial output; the all-reduce adds the two partial outputs into the layer's output.</figcaption></figure>

The two partial outputs add up to the library's attention output, to $$4.2 \times 10^{-7}$$. The whole layer, with a second all-reduce after the feed-forward part, matches to $$2.3 \times 10^{-5}$$. Each layer needs two all-reduces, so OPT-125M on 2 GPUs would need 24 per pass. Our two "GPUs" are two function calls on one laptop; a real setup sends these sums over fast links between the cards.

Look at the keys. Each GPU keeps keys for its 6 heads, but for all 11 positions. One token needs 2 × 768 numbers of 2 bytes in each of 12 layers, 36,864 bytes. Each GPU keeps half, 18,432 bytes, but every position is on every GPU. The next box builds on that fact.

## One manager for all GPUs {§4.6}

> [!PAPER] · §4.6 · page 9
> [![The paragraph on the single KV cache manager, with the same set of input tokens, single KV cache manager, share the manager and only stores a portion of the KV cache highlighted](/img/papers/vllm/p4-one-manager.png)](/img/papers/vllm/p4-one-manager.png)
>
> **What it says:** with model parallelism, each shard still processes "the same set of input tokens", so it needs the KV cache for the same positions. vLLM therefore has a "single KV cache manager" in the central scheduler, and all GPU workers "share the manager". Each worker uses the same physical block IDs but "only stores a portion of the KV cache": the part for its own heads.
>
> **What it means:**
>
> Picture a library whose books are so wide that each book is cut down the middle. The left halves stand on shelf A, the right halves on shelf B. A single catalogue says "your book is at position 26", and both halves stand at position 26 on their shelves.
>
> Block 26 on GPU 0 holds heads 0 to 5 of some 16 tokens. Block 26 on GPU 1 holds heads 6 to 11 of the same 16 tokens. So one block table is right for every GPU. The scheduler can do all the memory bookkeeping in one place, and no GPU ever needs to ask another where a block is.

> [!PAPER] · §4.6 · page 9
> [![The paragraph on one step, with broadcasts this control message, all-reduce communication primitive and do not need to synchronize on memory management highlighted](/img/papers/vllm/p4-control.png)](/img/papers/vllm/p4-control.png)
>
> **What it says:** at each step, the scheduler prepares the token IDs and block tables of the batch and "broadcasts this control message" to the workers. The workers run the model and combine results with the "all-reduce communication primitive", without the scheduler. They send back the sampled tokens. So workers "do not need to synchronize on memory management".
>
> **What it means:**
>
> One step has a simple rhythm. The scheduler decides who runs, updates the block tables, and sends one message with the token IDs and block tables. The GPUs then compute, talking only to each other through all-reduces. At the end they report the new tokens.
>
> All memory decisions happen before the step starts. During the step, the GPUs only read and write the blocks they were told about. That keeps the fast path, the model on the GPUs, free of any memory logic.

> [!WARNING] What our small run cannot show
> Our two "GPUs" are two function calls on one laptop. The result is the same up to rounding, but we did not measure what a real all-reduce costs.

> [!TIP] Try it yourself
> A layer has 8 heads and runs on 4 GPUs. How many heads has each GPU? What share of each token's cache does it hold? And how many block tables does the scheduler keep for one sequence?

<details><summary>The answer</summary>

2 heads, one quarter of the cache, and one block table. All four GPUs use the same block numbers.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Tensor parallelism** cuts every layer, so every GPU does part of every step.
> - **Attention is cut by heads.** The last matrix product splits into a sum, and one **all-reduce** adds the parts. In our tiny example, 3 + 8 = 11.
> - **Nothing is approximated.** Two halves of a real attention layer matched the whole one to $$4.2 \times 10^{-7}$$. With the feed-forward part, the match was $$2.3 \times 10^{-5}$$.
> - **Every GPU holds all token positions,** but only its own heads. So one block table is right for all of them, and the workers never have to agree about memory.

## Check yourself

<details><summary>Why is the bias added once, after the sum?</summary>

If each GPU added it, the sum would contain it several times.

</details>

<details><summary>What does the scheduler send to the GPUs at each step?</summary>

The token IDs and the block tables of the batch. The GPUs then compute and talk only to each other.

</details>

<details><summary>Does each GPU need less cache memory per token?</summary>

Yes. In our run, 18,432 bytes in place of 36,864, because each GPU keeps the keys and values of half the heads.

</details>

The plan is complete. [The Kernels and Three Small Calls](vllm-kernels-and-three-calls.md) shows how it becomes fast code.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

