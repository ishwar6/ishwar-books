---
title: "Tensor Parallelism: Cut Every Layer Across Several GPUs"
description: "How to split the MLP and the attention of every layer over several GPUs with only two sums per layer, checked with a real two-process run of Qwen2.5-0.5B."
date: 2026-10-11
tags: [inference, distributed, parallelism, llm]
series: "LLM Inference from the Ground Up"
series_part: 29
motif: grid
accent: "#ff8a65"
---

Two GPUs share one language model. Each one holds half of every layer, and they work on the same word at the same moment. Where do you cut, so that they almost never have to talk, and the answer stays exactly the same?

This page shows the cut for the two blocks of a layer, and then tests it on a real model. The result is **two sums between the GPUs in each layer**.

You need one fact from before: [a message between GPUs](llm-inference-7-beyond-one-gpu.md#what-one-message-costs-latency-plus-size-over-bandwidth) has a fixed cost, so many small messages are slow even when they carry little data.

## Tensor parallelism: split every layer

Give every GPU a slice of **every** layer. All GPUs then work on the same token at the same time, and they add up their partial results after each block. This is **tensor parallelism**, or TP. "TP=8" means that each layer is cut into eight slices.

It solves [both problems of a big model](llm-inference-7-beyond-one-gpu.md#why-one-gpu-is-not-enough), too little room and too little speed. With $$p$$ GPUs, each one stores and reads about $$1/p$$ of the weights. (Small parts, such as the normalisation weights, are usually copied to every GPU.) The price is talking inside every layer, so the trick is to cut the matrices where the GPUs talk least.

### Splitting the MLP: columns, then rows

The MLP (multilayer perceptron) block of a transformer is two matrix multiplications with a nonlinear function between them:

$$
Y = \mathrm{GeLU}(XA), \qquad Z = YB
$$

$$X$$ is the input, one row of $$d$$ numbers for each token. $$A$$ is a $$d\times f$$ matrix that widens each token to $$f$$ numbers, the hidden units. GeLU changes each of those numbers on its own and gives $$Y$$. $$B$$ is an $$f\times d$$ matrix that narrows each token back, and $$Z$$ is the output. (Llama and Qwen use a block with three matrices. It comes [after the cut](#the-block-that-llama-really-uses).)

A GPU needs a **complete hidden unit** before it can apply the nonlinear function. That tells us where to cut. Try it with two hidden units, and with ReLU in place of GeLU. ReLU keeps a positive number and turns a negative one into 0. Take this input and these weights, and look at one output number, so $$B$$ has one column:

$$
X = [1,\ 1], \qquad A = \begin{bmatrix} 5 & -1 \\ -2 & 0 \end{bmatrix}, \qquad B = \begin{bmatrix} 2 \\ 5 \end{bmatrix}
$$

Then $$XA = [3, -1]$$, and the whole MLP gives $$3\times2 + 0\times5 = 6$$.

- **A cut that works: one unit for each GPU.** GPU 0 computes $$3\times2 = 6$$ and GPU 1 computes $$0\times5 = 0$$. Their sum is 6 again.
- **A cut that fails: a part of each unit for each GPU.** GPU 0 takes the first row of $$A$$ and gets $$[5, -1]$$. GPU 1 takes the second row and gets $$[-2, 0]$$. ReLU of these parts gives $$[5, 0]$$ and $$[0, 0]$$, so the output is $$5\times2 = 10$$, not 6. The GPUs would have to stop and add before the nonlinear function too.

<figure class="scene3d"><div class="scene3d-box" data-scene="cut"></div><figcaption>The same small example as bars. Negative numbers point down, and ReLU removes them. With whole units the two parts add up to 6. With split units a −2 is removed before it can be added, and the result is 10.</figcaption></figure>

So give each GPU whole hidden units. GPU 0 takes $$A_1$$, the left half of the columns of $$A$$, and $$B_1$$, the matching top half of the rows of $$B$$. GPU 1 takes the other halves, $$A_2$$ and $$B_2$$:

$$
\begin{aligned} Z & = \mathrm{GeLU}(X[A_1, A_2])\begin{bmatrix} B_1 \\ B_2 \end{bmatrix} \\ & = \underbrace{\mathrm{GeLU}(XA_1)\,B_1}_{\text{GPU 0}} + \underbrace{\mathrm{GeLU}(XA_2)\,B_2}_{\text{GPU 1}} \end{aligned}
$$

The only shared step is the **+** in the middle. Adding a vector over all GPUs, so that every GPU gets the sum, is called an **all-reduce**.

<figure class="fig"><svg viewBox="0 0 760 276" role="img" aria-label="Tensor-parallel MLP on two GPUs. Each GPU has the full input X, half the columns of A and the matching half of the rows of B. It computes its part with no communication. One all-reduce adds the two partial outputs."><defs><marker id="ah7" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Megatron MLP on 2 GPUs:  Y = GeLU(X A),  Z = Y B</text><rect class="box" x="20.0" y="50.0" width="80.0" height="70.0" rx="8"/><text class="t-node" x="60.0" y="82.0" text-anchor="middle">X</text><text class="t-tick" x="60.0" y="104.0" text-anchor="middle">full copy</text><line class="edge" x1="100.0" y1="85.0" x2="136.0" y2="85.0" marker-end="url(#ah7)"/><rect class="box-1" x="140.0" y="50.0" width="130.0" height="70.0" rx="8"/><text class="t-node" x="205.0" y="80.0" text-anchor="middle">A1</text><text class="t-tick" x="205.0" y="104.0" text-anchor="middle">half the columns</text><line class="edge" x1="270.0" y1="85.0" x2="306.0" y2="85.0" marker-end="url(#ah7)"/><rect class="box-1" x="310.0" y="50.0" width="100.0" height="70.0" rx="8"/><text class="t-tick" x="360.0" y="80.0" text-anchor="middle">Y1 = GeLU(X A1)</text><text class="t-tick" x="360.0" y="102.0" text-anchor="middle">no talking</text><line class="edge" x1="410.0" y1="85.0" x2="446.0" y2="85.0" marker-end="url(#ah7)"/><rect class="box-2" x="450.0" y="50.0" width="120.0" height="70.0" rx="8"/><text class="t-node" x="510.0" y="80.0" text-anchor="middle">B1</text><text class="t-tick" x="510.0" y="104.0" text-anchor="middle">half the rows</text><line class="edge" x1="570.0" y1="85.0" x2="618.0" y2="140.0" marker-end="url(#ah7)"/><text class="t-tick" x="16.0" y="85.0" text-anchor="middle"></text><rect class="box" x="20.0" y="170.0" width="80.0" height="70.0" rx="8"/><text class="t-node" x="60.0" y="202.0" text-anchor="middle">X</text><text class="t-tick" x="60.0" y="224.0" text-anchor="middle">full copy</text><line class="edge" x1="100.0" y1="205.0" x2="136.0" y2="205.0" marker-end="url(#ah7)"/><rect class="box-1" x="140.0" y="170.0" width="130.0" height="70.0" rx="8"/><text class="t-node" x="205.0" y="200.0" text-anchor="middle">A2</text><text class="t-tick" x="205.0" y="224.0" text-anchor="middle">half the columns</text><line class="edge" x1="270.0" y1="205.0" x2="306.0" y2="205.0" marker-end="url(#ah7)"/><rect class="box-1" x="310.0" y="170.0" width="100.0" height="70.0" rx="8"/><text class="t-tick" x="360.0" y="200.0" text-anchor="middle">Y2 = GeLU(X A2)</text><text class="t-tick" x="360.0" y="222.0" text-anchor="middle">no talking</text><line class="edge" x1="410.0" y1="205.0" x2="446.0" y2="205.0" marker-end="url(#ah7)"/><rect class="box-2" x="450.0" y="170.0" width="120.0" height="70.0" rx="8"/><text class="t-node" x="510.0" y="200.0" text-anchor="middle">B2</text><text class="t-tick" x="510.0" y="224.0" text-anchor="middle">half the rows</text><line class="edge" x1="570.0" y1="205.0" x2="618.0" y2="160.0" marker-end="url(#ah7)"/><text class="t-tick" x="16.0" y="205.0" text-anchor="middle"></text><rect class="box-3" x="620.0" y="110.0" width="120.0" height="80.0" rx="8"/><text class="t-note" x="680.0" y="140.0" text-anchor="middle">all-reduce</text><text class="t-tick" x="680.0" y="160.0" text-anchor="middle">Z = Y1 B1 + Y2 B2</text><text class="t-tick" x="680.0" y="176.0" text-anchor="middle">every GPU gets Z</text><text class="t-tick" x="255.0" y="135.0" text-anchor="middle">GPU 0 above, GPU 1 below: each holds half of A and half of B</text><text class="t-tick" x="380.0" y="262.0" text-anchor="middle">The only communication: one sum of the partial outputs, the size of the activations (tokens x d).</text></svg><figcaption>The Megatron MLP split on two GPUs. Each GPU computes a complete partial output with no communication; one all-reduce adds them.</figcaption></figure>

Mesh-TensorFlow described this split in 2018. The Megatron-LM paper used it for transformers on GPUs in 2019, and vLLM names that paper as the source of its own. The MLP costs **one all-reduce** in each layer, however many GPUs share it.

I checked both cuts on an MLP with the sizes of Qwen2.5-0.5B. The column-then-row cut matches the unsplit result to about $$10^{-14}$$ for 2, 4 and 8 pieces, which is only the rounding of 64-bit numbers. The other cut is wrong by up to 0.909, where the average size of an output number, without its sign, is 0.533.

<details>
<summary>The code of that check</summary>

```python
full = F.gelu(X @ A) @ B
for p in [2, 4, 8]:
    A_parts = A.chunk(p, dim=1)              # column split: each GPU gets ffn/p output columns
    B_parts = B.chunk(p, dim=0)              # row split: each GPU gets the matching ffn/p rows
    partial = [F.gelu(X @ Ai) @ Bi for Ai, Bi in zip(A_parts, B_parts)]   # no communication needed here
    Z = sum(partial)                         # the all-reduce: add the p partial outputs
    res[p] = float((Z - full).abs().max())

Xs, As = X.chunk(2, dim=1), A.chunk(2, dim=0)                    # the wrong cut: A by rows
wrong = sum(F.gelu(Xi @ Ai) for Xi, Ai in zip(Xs, As)) @ B
```

```text
PART A: split matrix multiplies (float64, CPU)
p=2: each part A_i (896, 2432), B_i (2432, 896); max |sum of parts - unsplit| = 1.1e-14
p=4: each part A_i (896, 1216), B_i (1216, 896); max |sum of parts - unsplit| = 1.3e-14
p=8: each part A_i (896, 608), B_i (608, 896); max |sum of parts - unsplit| = 1.2e-14
row-split first matrix, GeLU applied before adding: max error 0.909 (mean absolute output 0.533) -> needs a sync before GeLU
```

</details>

### The block that Llama really uses

Llama and Qwen widen each token **twice**, and multiply the two results entry by entry. The function on the first one is called SiLU, a smooth relative of ReLU:

$$
Z = \big[\mathrm{SiLU}(XA_g) \odot (XA_u)\big]\,B
$$

$$A_g$$ and $$A_u$$ are the two widening matrices, $$\odot$$ multiplies matching entries, and $$B$$ narrows as before. A hidden unit needs one column from each widening matrix. So give each GPU the **same columns of both**, and the matching rows of $$B$$. One all-reduce at the end is still enough.

### Splitting attention: whole heads per GPU

Attention is even easier to cut, because its heads are already independent. Each GPU takes a group of whole heads. The heads meet only in the last matrix of the block, the output projection $$W_O$$, and that is a sum again:

$$
\begin{aligned} O\,W_O & = [O_1, O_2]\begin{bmatrix} W_{O,1} \\ W_{O,2} \end{bmatrix} \\ & = \underbrace{O_1 W_{O,1}}_{\text{GPU 0}} + \underbrace{O_2 W_{O,2}}_{\text{GPU 1}} \end{aligned}
$$

$$O$$ holds the results of all heads side by side. $$O_1$$ and $$O_2$$ are the results of each GPU's own heads, and $$W_{O,1}$$ and $$W_{O,2}$$ are the matching rows of $$W_O$$. As in the MLP, one all-reduce adds the parts.

<figure class="fig"><svg viewBox="0 0 760 318" role="img" aria-label="Attention split by heads across two GPUs. Each GPU runs its own query heads with its own key-value heads, keeps only those heads in its KV cache, and produces a partial output. An all-reduce sums the partial outputs."><defs><marker id="ah7" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Attention on 2 GPUs: whole heads per GPU, and each GPU caches only its own heads</text><rect class="plane" x="30.0" y="44.0" width="330.0" height="170.0" rx="12"/><text class="t-note" x="195.0" y="66.0" text-anchor="middle">GPU 0: query heads 0 to 6</text><rect class="box-1" x="46.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="65.0" y="105.0" text-anchor="middle">0</text><rect class="box-1" x="89.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="108.0" y="105.0" text-anchor="middle">1</text><rect class="box-1" x="132.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="151.0" y="105.0" text-anchor="middle">2</text><rect class="box-1" x="175.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="194.0" y="105.0" text-anchor="middle">3</text><rect class="box-1" x="218.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="237.0" y="105.0" text-anchor="middle">4</text><rect class="box-1" x="261.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="280.0" y="105.0" text-anchor="middle">5</text><rect class="box-1" x="304.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="323.0" y="105.0" text-anchor="middle">6</text><rect class="box-2" x="46.0" y="132.0" width="144.0" height="34.0" rx="6"/><text class="t-tick" x="118.0" y="154.0" text-anchor="middle">KV head 0</text><rect class="box" x="200.0" y="132.0" width="144.0" height="34.0" rx="6"/><text class="t-tick" x="272.0" y="154.0" text-anchor="middle">KV cache: half</text><rect class="box-3" x="46.0" y="176.0" width="298.0" height="30.0" rx="6"/><text class="t-tick" x="195.0" y="196.0" text-anchor="middle">partial output = its heads x its rows of W_o</text><rect class="plane" x="390.0" y="44.0" width="330.0" height="170.0" rx="12"/><text class="t-note" x="555.0" y="66.0" text-anchor="middle">GPU 1: query heads 7 to 13</text><rect class="box-1" x="406.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="425.0" y="105.0" text-anchor="middle">7</text><rect class="box-1" x="449.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="468.0" y="105.0" text-anchor="middle">8</text><rect class="box-1" x="492.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="511.0" y="105.0" text-anchor="middle">9</text><rect class="box-1" x="535.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="554.0" y="105.0" text-anchor="middle">10</text><rect class="box-1" x="578.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="597.0" y="105.0" text-anchor="middle">11</text><rect class="box-1" x="621.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="640.0" y="105.0" text-anchor="middle">12</text><rect class="box-1" x="664.0" y="80.0" width="38.0" height="40.0" rx="6"/><text class="t-tick" x="683.0" y="105.0" text-anchor="middle">13</text><rect class="box-2" x="406.0" y="132.0" width="144.0" height="34.0" rx="6"/><text class="t-tick" x="478.0" y="154.0" text-anchor="middle">KV head 1</text><rect class="box" x="560.0" y="132.0" width="144.0" height="34.0" rx="6"/><text class="t-tick" x="632.0" y="154.0" text-anchor="middle">KV cache: half</text><rect class="box-3" x="406.0" y="176.0" width="298.0" height="30.0" rx="6"/><text class="t-tick" x="555.0" y="196.0" text-anchor="middle">partial output = its heads x its rows of W_o</text><line class="edge" x1="195.0" y1="214.0" x2="330.0" y2="248.0" marker-end="url(#ah7)"/><line class="edge" x1="555.0" y1="214.0" x2="430.0" y2="248.0" marker-end="url(#ah7)"/><rect class="box-3" x="300.0" y="248.0" width="160.0" height="36.0" rx="8"/><text class="t-note" x="380.0" y="271.0" text-anchor="middle">all-reduce (sum)</text><text class="t-tick" x="380.0" y="306.0" text-anchor="middle">Qwen2.5-0.5B, the model in our demo: 14 query heads and 2 KV heads, so TP=2 gives 7 + 1 per GPU.</text></svg><figcaption>Attention split by heads. Each GPU computes its own heads, keeps only its own key-value heads in its KV cache, and produces a partial output for the all-reduce.</figcaption></figure>

There is a bonus: **each GPU keeps only the keys and values of its own heads**. The KV cache is split along with the weights, so every GPU you add makes room for more conversations.

There is also a limit. Llama 3.1 70B has 64 query heads but only **8 KV heads**, the heads that keep [keys and values](inference-smaller-kv-cache.md#share-keys-and-values-mha-gqa-and-mqa). At TP=8 each GPU gets exactly one. At TP=16 two GPUs need the same KV head, so ordinary TP stores it twice. The cache on each GPU then stops shrinking.

Some engines can then split the cached tokens between the two GPUs, for more communication. vLLM calls this [decode context parallelism](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/).

So a whole layer costs **two all-reduces**: one after attention and one after the MLP.

<details>
<summary>What the Megatron-LM paper says about the MLP</summary>

> [!PAPER] Shoeybi et al., Megatron-LM · Section 3 · page 4
> [![Megatron-LM: We start by detailing the MLP block. The first part of the block is a GEMM followed by a GeLU nonlinearity, Y = GeLU(XA). One option is to split A along its rows and X along its columns; since GeLU is a nonlinear function, GeLU(X1A1+X2A2) is not GeLU(X1A1)+GeLU(X2A2) and this approach will require a synchronization point before the GeLU function. Another option is to split A along its columns, which allows the GeLU nonlinearity to be independently applied to the output of each partitioned GEMM. Hence, we partition the first GEMM in this column parallel fashion and split the second GEMM along its rows so it takes the output of the GeLU layer directly without requiring any communication. The output of the second GEMM is then reduced across the GPUs. This requires only a single all-reduce operation in the forward pass and a single all-reduce in the backward pass.](/img/multigpu/paper-megatron-mlp.png)](/img/multigpu/paper-megatron-mlp.png)
>
> **What it says:** cut $$A$$ along its **columns**, so that GeLU can "be independently applied" to each part. Cut $$B$$ along its **rows**, so that it takes this output "directly without requiring any communication". This needs "only a single all-reduce operation in the forward pass".
>
> **What it means:** serving runs only the forward pass, so only the first of these two counts.
>
> [Read Section 3](https://arxiv.org/pdf/1909.08053#page=4)

</details>

### A real tensor-parallel run, in two processes

To test the whole recipe, `tp_demo.py` runs **all 24 layers of Qwen2.5-0.5B** in two separate processes. Each process computes with its half of every layer: 7 of 14 query heads, 1 of 2 KV heads, and half of the MLP. They talk only through `all_reduce`, the same kind of call that engines make on NVIDIA GPUs.

- The split model writes the **same 24 tokens** as the original. I also compared the scores after the last prompt token. They differ by at most $$5.0\times10^{-5}$$ from the original. My unsplit version differs from it by at most $$4.9\times10^{-5}$$. Such gaps are normal rounding for float32.
- Each process computes with half of the layer weights (50.006%, because both use the small normalisation weights). This is a count of the numbers used, not of memory saved. The demo loads the whole file first, and its slices keep that memory in use.
- Each process holds half of the KV cache: 456 KiB against 912 KiB. The 14 prompt tokens and 24 new ones fill 38 places. (The demo also feeds the last new token back into the model. An engine can stop before that, with 37.) Each place takes 24 layers × 2 KV heads × 2 (key and value) × 64 numbers × 4 bytes, or 24 KiB.
- Every new token costs **48 all-reduces**, two for each of the 24 layers.

This run checks correctness, not speed. Both "GPUs" are processes on one CPU, so they share the same cores and memory.

<details>
<summary>How the code cuts a real layer, and the full output</summary>

Each process cuts out its share of the weights once, at load time:

```python
qs = slice(rank * self.hq * hd, (rank + 1) * self.hq * hd)     # this rank's query heads
ks = slice(rank * self.hkv * hd, (rank + 1) * self.hkv * hd)   # this rank's KV heads
fs = slice(rank * ffn, (rank + 1) * ffn)                       # this rank's MLP hidden units
self.layers.append(dict(
    ln1=g('input_layernorm.weight'), ln2=g('post_attention_layernorm.weight'),     # copied to both processes
    wq=g('self_attn.q_proj.weight')[qs], bq=g('self_attn.q_proj.bias')[qs],      # column split
    wk=g('self_attn.k_proj.weight')[ks], bk=g('self_attn.k_proj.bias')[ks],
    wv=g('self_attn.v_proj.weight')[ks], bv=g('self_attn.v_proj.bias')[ks],
    wo=g('self_attn.o_proj.weight')[:, qs],                                        # row split
    wg=g('mlp.gate_proj.weight')[fs], wu=g('mlp.up_proj.weight')[fs],              # column split
    wd=g('mlp.down_proj.weight')[:, fs]))                                          # row split
```

PyTorch stores the weight of a linear layer as (output, input). So a **column** split of the maths is a slice of the **first** axis (`[qs]`). A **row** split is a slice of the second (`[:, qs]`).

Then each layer is ordinary code with two collective calls. Before this excerpt, the one KV head of the process is repeated 7 times, once for each of its query heads:

```python
a = F.scaled_dot_product_attention(q, K, V, is_causal=ids.shape[0] > 1)   # my 7 heads only
a = a.transpose(0, 1).reshape(ids.shape[0], -1)
h = h + self.all_reduce(a @ L['wo'].T)       # all-reduce 1 of 2 in this layer
x = rms(h, L['ln2'], c.rms_norm_eps)
m = F.silu(x @ L['wg'].T) * (x @ L['wu'].T)  # my half of the MLP
h = h + self.all_reduce(m @ L['wd'].T)       # all-reduce 2 of 2 in this layer
```

A real engine keeps only its own slices on the GPU, so it saves the memory too. (Each process may first read the whole file.) Here the attention and the MLP use slices. Both processes run the rest in full: embeddings, normalisation, the residual additions and the output head. Megatron can also split the vocabulary, which this demo skips.

[![Terminal output of tp_demo.py part B. With TP=1, one process uses all layer weights and holds 912 KiB of KV cache. With TP=2, each uses 50% of the layer weights and holds 456 KiB. Both give the same 24 greedy tokens as Hugging Face, with a largest logit difference of 5.0e-05. TP=2 makes 48 all-reduce calls per token, carrying 168 KiB.](/img/multigpu/tp_demo_b-run.png)](/img/multigpu/tp_demo_b-run.png)

</details>

### How many bytes per token?

Each all-reduce carries one vector for each token in the step:

$$
\text{calls} = 2L, \qquad n = b\,d\,s
$$

$$L$$ is the number of layers, with two all-reduces in each, and $$n$$ is the bytes in one of them. $$b$$ is the number of tokens in the step, $$d$$ is the width of the model, and $$s$$ is the bytes for each number.

- **Qwen2.5-0.5B in the demo:** 48 calls of 1 × 896 × 4 = 3,584 bytes. That is 168 KiB for each token, exactly what the script counted.
- **Llama 3.1 70B in BF16:** 2 × 80 = **160 calls** in the layers in every step. An engine that also splits the word table or the output scores adds a few more. For one user each call carries 8,192 × 2 bytes = 16 KiB. For a batch of 64 it carries 1 MiB.

These are the bytes of the vector that is added up. What each GPU sends depends on the method. In a ring or the plain two-step method on 8 GPUs it is 1.75 times the vector, so 28 KiB for each call, or 4.4 MiB for all 160. For messages this small, an engine may let each GPU read the 7 other vectors whole. That is 112 KiB for each call.

In the same step each GPU reads 17.4 GB of weights: one eighth of the 139 GB that [a step of 70B reads](llm-inference-7-beyond-one-gpu.md#speed-decode-is-limited-by-reading-the-weights). Next to that, the bytes are nothing. But there are 160 separate stops, and each one must finish before the layer can go on. [What GPU talk costs](inference-what-gpu-talk-costs.md) turns these stops into milliseconds.

## Summary

> [!TAKEAWAYS]
> - **Tensor parallelism** gives each GPU a slice of every layer. With $$p$$ GPUs, each one stores and reads about $$1/p$$ of the weights.
> - Cut the first MLP matrix by columns and the second by rows. Then each GPU has whole hidden units, and one **all-reduce** adds the parts.
> - Give each GPU whole attention heads. The KV cache is split too, but only up to the number of KV heads: 8 in Llama 3.1 70B.
> - The cost is two all-reduces in each layer. In 70B that is **160 stops** in every step, each with a small message.

**Check yourself**

<details>
<summary>Why can you not give each GPU half of the inputs of every hidden unit?</summary>

The nonlinear function needs the complete sum. In the example, the unit is 3 = 5 + (−2). ReLU of the parts gives 5, and ReLU of the whole gives 3. The GPUs would have to add before the function too.

</details>

<details>
<summary>A model has 32 layers and runs at TP=4. How many all-reduces do its layers need in one step? And at TP=8?</summary>

64 in both cases, two for each layer. The number of all-reduces does not depend on the number of GPUs.

</details>

<details>
<summary>Why does the KV cache of 70B stop shrinking past TP=8?</summary>

It has 8 KV heads. At TP=16 two GPUs need the same KV head, so each keeps a copy.

</details>

**Next:** [What GPU talk costs](inference-what-gpu-talk-costs.md). It opens the all-reduce, and finds how much of a 70B step is waiting.

<details>
<summary>Run the code of this page</summary>

The scripts are in [`code/multigpu`](https://github.com/ishwar6/ishwar-books/tree/main/code/multigpu). None of them needs an NVIDIA GPU.

```bash
python code/multigpu/tp_demo.py         # the split MLP, then Qwen2.5-0.5B in two processes
```

On a machine with several NVIDIA GPUs, change the backend in `tp_demo.py` from `gloo` to `nccl`. The script runs on one machine, so `rank` is also the number of the GPU. Call `torch.cuda.set_device(rank)` in each process, and put all weights, inputs and new tensors on that GPU.

Part C also starts four processes, and each needs its own GPU. With only two GPUs, leave out that run. Before you time anything, run each operation a few times. Then call `torch.cuda.synchronize()` before you start the clock and before you stop it.

</details>

## References

1. M. Shoeybi et al. [*Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*](https://arxiv.org/abs/1909.08053). 2019.
2. N. Shazeer et al. [*Mesh-TensorFlow: Deep Learning for Supercomputers*](https://arxiv.org/abs/1811.02084). 2018. Section 8.
3. vLLM documentation. [Parallelism and Scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/), [Context Parallel Deployment](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/).
4. My results: [tensor-parallel demo](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/tp_demo.json).

