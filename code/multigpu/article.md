---
title: "Beyond One GPU: Tensor, Pipeline and Expert Parallelism, and Split Prefill and Decode"
description: "Why big models need many GPUs, what the wires between them cost, and how tensor, pipeline and expert parallelism and disaggregated serving split the work: a real two-process tensor-parallel run, measured MoE routing, and worked arithmetic."
date: 2026-10-11
tags: [inference, distributed, parallelism, llm]
series: "LLM Inference from the Ground Up"
series_part: 7
motif: grid
accent: "#ff8a65"
---

Llama 3.1 70B needs 141 GB for its weights, at two bytes for each number. An NVIDIA H100 has 80 GB of memory. So the model must be split over several GPUs.

Split every layer over eight GPUs, and each one does an eighth of the work. But twice in every layer, the GPUs must add up their results before they can go on. The model has 80 layers. That makes **160 stops for every token**.

How long do the stops take? Assume that each one needs two rounds of messages, and that a round costs 5 µs. That adds up to 160 × 2 × 5 µs = **1.6 ms**. Moving the data itself adds only 0.01 ms for one conversation. In this estimate, the GPUs spend almost a quarter of each step on talking.

So the hard part of using many GPUs is not the data. It is how often they wait for each other. This page shows how to cut a model so that they wait as little as possible.

{{SK:s7_map|The path of this page. The first five stops are the main idea, in order. The last four go deeper, and you can read them in any order.}}

> [!TIP] The whole idea in one minute
> A model that is too big or too slow for one GPU can be cut in two ways. Cut **every layer** into slices, and all GPUs work on each token together, but they must talk inside every layer. Cut the model **between layers**, and the GPUs talk once per cut, but each token still visits them one after another. So use the first cut where the wires are fast, inside a server. Use the second where they are slow, between servers.

[Part 6](llm-inference-6-serving-in-production.md) scaled by adding copies of the model, with one GPU behind each copy. Here one copy needs several GPUs.

> [!NOTE] Where the numbers come from
> **Measured** on an Apple M5 Pro (64 GB) with PyTorch: a real tensor-parallel run in separate processes. Also the time of sliced matrices, and the expert choices of a real model. I have no NVIDIA GPU here, so **I measured no multi-GPU speed**.
>
> **Calculated or simulated** from published model shapes and NVIDIA's peak numbers. Real systems are slower than peak. An assumed input is named, and varied where it matters.
>
> **Reported** by papers and documentation, each with its hardware.

## Why one GPU is not enough

### Memory: weights plus the KV cache

A GPU that serves a model holds two big things: the **weights**, and the **KV cache** of every conversation in progress. An H100 has 80 GB of memory (HBM) for both. The size of the cache comes from the formula in [Part 2](llm-inference-2-kv-cache.md):

$$
M_{\text{total}} = N\,b_w \;+\; \underbrace{2\,L\,H_{\mathrm{KV}}\,d_h\,b_{kv}}_{\text{bytes per token}}\;\times\;S\times C
$$

The first term is the weights: $$N$$ parameters of $$b_w$$ bytes each. The second is the cache. Every token stores a key and a value (the 2) in each of $$L$$ layers. Each layer has $$H_{\mathrm{KV}}$$ heads of $$d_h$$ numbers, at $$b_{kv}$$ bytes per number. Multiply by $$S$$ conversations of $$C$$ tokens.

Take Llama 3.1 70B, with 80 layers, 8 KV heads and 128 numbers per head. Its 70.6 billion parameters at 2 bytes each take **141 GB**. One token of cache takes $$2\times80\times8\times128\times2 = 327{,}680$$ bytes, which is 320 KiB.

So one conversation of 8,192 tokens needs 2.5 GiB of cache, and 32 of them need 80 GiB. That is 86 GB, because a GiB counts in powers of two. With the weights it makes **227 GB**.

I count 72 GB of each H100 as usable. The other 10% is for the runtime and temporary work. Three GPUs give 216 GB and four give 288 GB, so we need **four**.

Fewer bytes per weight can avoid a split, but not here. At one byte, the weights take 70.6 GB. A single conversation of 8,192 tokens adds 2.7 GB, and the 72 GB are full.

{{FIG:fit|Weights (BF16, or FP8 for DeepSeek-V3) plus the KV cache for 32 conversations of 8,192 tokens each. Arithmetic from the published model shapes; 90% of each 80 GB GPU counted as usable.}}

- **Llama 3.1 8B fits on one GPU** with room to spare. For it, more GPUs mean more copies, which is Part 6.
- **Llama 3.1 405B does not even fit in a server with 8 GPUs.** Its weights are 812 GB, and eight H100s have 640 GB. The chart counts memory only, and says 14 GPUs. A real split must also divide the model: 128 query heads do not divide by 14. Meta used 16 GPUs in two machines.
- **DeepSeek-V3 is large, but its cache is small.** It has 671 billion parameters, stored in one byte each. Its compressed cache (MLA, [Part 2](llm-inference-2-kv-cache.md)) keeps 512 + 64 numbers per layer: $$61\times(512+64)\times2 = 70{,}272$$ bytes per token. That is **68.6 KiB, against 504 KiB for Llama 3.1 405B**.

### Speed: decode is limited by reading the weights

**Prefill** reads the prompt and gives the first token. **Decode** then gives each conversation one more token in every step.

A model that fits can still be too slow at decode. [Part 1](llm-inference-1-prefill-and-decode.md) showed that a step for few users is **memory-bound**: the time goes into reading the weights once. Spread them over $$p$$ GPUs, and each one reads only its own share:

$$
t_{\text{step}} \;\ge\; \frac{N\,b_w - E}{p\,B_{\text{HBM}}}
$$

$$t_{\text{step}}$$ is the time for one step. The top of the fraction is the size of the weights in bytes, without the input table $$E$$. That table must be stored, but a step only looks up one row of it for each token. The bottom is the memory bandwidth of all $$p$$ GPUs together, with $$B_{\text{HBM}}$$ = 3.35 TB/s for one H100.

For Llama 3.1 70B, $$E$$ is 128,256 rows of 8,192 numbers, or 2.1 GB. So a step reads 139 of the 141 GB. On 2 GPUs that takes 139 GB ÷ 6.7 TB/s = **20.7 ms**, at best 48 tokens per second for one user.

On 8 GPUs each one reads only 17.4 GB, and the limit drops to **5.2 ms**. So more GPUs do more than hold the model. They also bring more memory bandwidth to every token.

{{SK:s7_why|In short: a second GPU helps for three reasons. Two of them split the model, and only then do the GPUs have to talk. Arithmetic for Llama 3.1 in BF16 on H100s.}}

This limit treats communication as free. It is not.

<details>
<summary>The script's output, and what Meta says about 405B</summary>

> [!PAPER] Llama Team, The Llama 3 Herd of Models · Section 6.1 · page 51
> [![Llama 3 report: When using a BF16 number representation for the model parameters, Llama 3 405B does not fit in the GPU memory of a single machine with 8 Nvidia H100 GPUs. To address this issue, we parallelize model inference using BF16 precision across 16 GPUs on two machines. Within each machine, the high NVLink bandwidth](/img/multigpu/paper-llama3-pp1.png)](/img/multigpu/paper-llama3-pp1.png)
>
> **What it says:** in BF16, the 405B model "does not fit in the GPU memory of a single machine with 8 Nvidia H100 GPUs". So Meta spread it over 16 GPUs in two machines.
>
> [Read Section 6.1](https://arxiv.org/pdf/2407.21783#page=51)

The script divides all the weights by the bandwidth, input table included. So its step limits are a little too long: by 7.0% for 8B, 1.5% for 70B and 0.5% for 405B.

[![Terminal output of memory_math.py, weights plus KV cache for 32 conversations of 8K tokens. Llama 3.1 8B needs 50 GB and 1 H100, and Llama 3.1 70B 227 GB and 4. Llama 3.1 405B needs 947 GB and 14, and DeepSeek-V3 689 GB and 10. The decode floor table follows: 70B takes 21.1 ms on 2 GPUs, 10.5 on 4 and 5.3 on 8.](/img/multigpu/memory_math-run.png)](/img/multigpu/memory_math-run.png)

</details>

## The wires between GPUs

### Inside a server and between servers

A typical AI server, also called a **node**, has eight GPUs. How fast two GPUs can talk depends on whether they are in the same box.

{{FIG:node|One 8-GPU server, as in NVIDIA's DGX H100: NVLink through NVSwitch inside, one 400 Gb/s network card per GPU to the rest of the cluster.}}

**Inside the box**, **NVLink** connects the GPUs directly, and a switch chip called **NVSwitch** lets any GPU talk to any other at full speed. GPUs without NVLink must use **PCIe**, the general connection to the CPU and the network cards.

**Between boxes**, the data crosses a network, often **InfiniBand**. With **RDMA** (remote direct memory access), a network card writes straight into the memory of a GPU in another server. No CPU copies the data.

{{SK:s7_wires|In short: every step away from the GPU's own memory is a much narrower road. The widths are to scale: peak memory bandwidth, and peak link bandwidth in one direction.}}

| Link | Peak bandwidth | Compared with NVLink |
|---|---|---|
| HBM, inside one H100 | 3,350 GB/s | (the GPU's own memory) |
| NVLink 4, GPU to GPU in a server | 900 GB/s both ways (450 each way) | 1x |
| PCIe Gen5 x16 | 128 GB/s both ways (64 each way) | 7x slower |
| InfiniBand NDR, one 400 Gb/s card | 50 GB/s each way | 9x slower |
| Ethernet, 100 Gb/s | 12.5 GB/s each way | 36x slower |

These are peaks from NVIDIA's [H100](https://www.nvidia.com/en-us/data-center/h100/) and [ConnectX-7](https://www.nvidia.com/en-us/networking/infiniband-adapters/) pages. The Blackwell generation doubles NVLink, and can join 72 GPUs in one group. That moves the wall of the "box" further out, but does not remove it.

<details>
<summary>What a real cluster gets, and how the network shaped DeepSeek-V3</summary>

DeepSeek trained on H800s, a version of the H100 with slower NVLink, made for export to China.

> [!PAPER] DeepSeek-AI, DeepSeek-V3 Technical Report · Section 3.2.2 · page 13
> [![DeepSeek-V3 report: in our cluster, cross-node GPUs are fully interconnected with IB, and intra-node communications are handled via NVLink. NVLink offers a bandwidth of 160 GB/s, roughly 3.2 times that of IB (50 GB/s). To effectively leverage the different bandwidths of IB and NVLink, we limit each token to be dispatched to at most 4 nodes, thereby reducing IB traffic.](/img/multigpu/paper-dsv3-links.png)](/img/multigpu/paper-dsv3-links.png)
>
> **What it says:** in their cluster, NVLink gives 160 GB/s and InfiniBand 50 GB/s. So they send each token to at most 4 servers.
>
> **What it means:** the network shaped the model itself. When communication is the slowest part, people change the algorithm to fit the wires.
>
> [Read Section 3.2.2](https://arxiv.org/pdf/2412.19437#page=13)

</details>

### What one message costs: latency plus size over bandwidth

Think of a delivery van. The drive takes the same time for one letter as for a full load, and loading takes longer when there is more to load. A message between GPUs is the same. It has a fixed cost before any data moves, and then a cost for its size:

$$
T(n) = \alpha + \frac{n}{\beta}
$$

$$T(n)$$ is the time to send a message of $$n$$ bytes. $$\alpha$$ (alpha) is the fixed cost of one message, the drive. $$\beta$$ (beta) is the bandwidth of the link in bytes per second.

Send 16 KiB over NVLink at 450 GB/s. The size part is $$16{,}384 / (450\times10^9) = 36$$ ns. NVIDIA does not publish a fixed cost, so I assume **5 µs**. That is about **140 times longer** than the data itself takes. The two parts are equal at $$n = \alpha\beta$$, which is 2.25 MB here. Smaller messages are mostly waiting.

{{SK:s7_msg|In short: a small message is almost all waiting. Sending 16 KiB over NVLink takes 0.036 µs, but the fixed cost of a message is about 5 µs (assumed). So count the messages first, and the bytes second.}}

So ask two separate questions about every design below: **how many messages** for each token, and **how many bytes** in each message.

<details>
<summary>Measured: the same shape between processes on one computer</summary>

I cannot measure the fixed cost of NVLink without the hardware. I can measure the shape. Here separate processes on the M5 Pro's CPU exchange data with `torch.distributed`, the library that also drives NVIDIA GPUs.

{{FIG:alpha_beta|Measured on the M5 Pro: the time for 2 or 4 CPU processes to add up their data (one all-reduce), against message size. The absolute numbers describe this computer, not any GPU link.}}

The curve is flat for small messages, and then it rises with size. The flat part is about 0.25 ms with 2 processes and 1.3 ms with 4, because more members mean more steps and more waiting. These fixed costs are far larger than a GPU's. Only the shape carries over.

</details>

## Tensor parallelism: split every layer

Give every GPU a slice of **every** layer. All GPUs then work on the same token at the same time, and they add up their partial results after each block. This is **tensor parallelism**, or TP. "TP=8" means that each layer is cut into eight slices.

It solves both problems from above. Each GPU stores $$1/p$$ of the weights and reads $$1/p$$ of them in each step. The price is talking inside every layer, so the trick is to cut the matrices where the GPUs talk least.

### Splitting the MLP: columns, then rows

The MLP (multilayer perceptron) block of a transformer is two matrix multiplications with a nonlinear function between them:

$$
Y = \mathrm{GeLU}(XA), \qquad Z = YB
$$

$$X$$ is the input, one row of $$d$$ numbers for each token. $$A$$ is a $$d\times f$$ matrix that widens each token to $$f$$ numbers, the hidden units. GeLU changes each of those numbers on its own and gives $$Y$$. $$B$$ is an $$f\times d$$ matrix that narrows each token back, and $$Z$$ is the output. (Llama uses SwiGLU in place of GeLU. The cut works in the same way.)

A GPU needs a **complete hidden unit** before it can apply the nonlinear function. That tells us where to cut. Try it with two hidden units, and with ReLU in place of GeLU. ReLU keeps a positive number and turns a negative one into 0. Say $$XA = [3, -1]$$ and the rows of $$B$$ are 2 and 5. The whole MLP gives $$3\times2 + 0\times5 = 6$$.

- **A cut that works: one unit for each GPU.** GPU 0 computes $$3\times2 = 6$$ and GPU 1 computes $$0\times5 = 0$$. Their sum is 6 again.
- **A cut that fails: a part of each unit for each GPU.** Say the 3 is really $$5 + (-2)$$, with one part on each GPU. ReLU of the parts gives $$5 + 0 = 5$$, not 3. The GPUs would have to stop and add before the nonlinear function too.

So give each GPU whole hidden units. GPU 0 takes $$A_1$$, the left half of the columns of $$A$$, and $$B_1$$, the matching top half of the rows of $$B$$. GPU 1 takes the other halves, $$A_2$$ and $$B_2$$:

$$
\begin{aligned} Z & = \mathrm{GeLU}(X[A_1, A_2])\begin{bmatrix} B_1 \\ B_2 \end{bmatrix} \\ & = \underbrace{\mathrm{GeLU}(XA_1)\,B_1}_{\text{GPU 0}} + \underbrace{\mathrm{GeLU}(XA_2)\,B_2}_{\text{GPU 1}} \end{aligned}
$$

The only shared step is the **+** in the middle. Adding a vector over all GPUs, so that every GPU gets the sum, is called an **all-reduce**.

{{FIG:tp_mlp|The Megatron MLP split on two GPUs. Each GPU computes a complete partial output with no communication; one all-reduce adds them.}}

The Megatron-LM paper introduced this split in 2019, and vLLM names it as the source of its own. The MLP costs **one all-reduce** in each layer, however many GPUs share it.

I checked both cuts on an MLP with the sizes of Qwen2.5-0.5B. The column-then-row cut matches the unsplit result to $$10^{-14}$$ for 2, 4 and 8 pieces, which is only the rounding of 64-bit numbers. The other cut is wrong by up to 0.909, where the output values are about 0.533 on average.

<details>
<summary>The code of that check</summary>

```python
full = F.gelu(X @ A) @ B
for p in [2, 4, 8]:
    A_parts = A.chunk(p, dim=1)              # column split: each GPU gets ffn/p output columns
    B_parts = B.chunk(p, dim=0)              # row split: each GPU gets the matching ffn/p rows
    partial = [F.gelu(X @ Ai) @ Bi for Ai, Bi in zip(A_parts, B_parts)]   # no communication needed here
    Y = sum(partial)                         # the all-reduce: add the p partial outputs
    res[p] = float((Y - full).abs().max())

Xs, As = X.chunk(2, dim=1), A.chunk(2, dim=0)                    # the wrong cut: A by rows
wrong = sum(F.gelu(Xi @ Ai) for Xi, Ai in zip(Xs, As)) @ B
```

```text
PART A: split matrix multiplies (float64, CPU)
p=2: each part A_i (896, 2432), B_i (2432, 896); max |sum of parts - unsplit| = 1.1e-14
p=4: each part A_i (896, 1216), B_i (1216, 896); max |sum of parts - unsplit| = 1.3e-14
p=8: each part A_i (896, 608), B_i (608, 896); max |sum of parts - unsplit| = 1.2e-14
row-split first matrix, GeLU applied before adding: max error 0.909 (output values are about 0.533 on average) -> needs a sync before GeLU
```

</details>

### Splitting attention: whole heads per GPU

Attention is even easier to cut, because its heads are already independent. Each GPU takes a group of whole heads. The heads meet only in the last matrix of the block, the output projection $$W_O$$, and that is a sum again:

$$
\begin{aligned} O\,W_O & = [O_1, O_2]\begin{bmatrix} W_{O,1} \\ W_{O,2} \end{bmatrix} \\ & = \underbrace{O_1 W_{O,1}}_{\text{GPU 0}} + \underbrace{O_2 W_{O,2}}_{\text{GPU 1}} \end{aligned}
$$

$$O$$ holds the results of all heads side by side. $$O_1$$ and $$O_2$$ are the results of each GPU's own heads, and $$W_{O,1}$$ and $$W_{O,2}$$ are the matching rows of $$W_O$$. As in the MLP, one all-reduce adds the parts.

{{FIG:tp_attn|Attention split by heads. Each GPU computes its own heads, keeps only its own key-value heads in its KV cache, and produces a partial output for the all-reduce.}}

There is a bonus: **each GPU keeps only the keys and values of its own heads**. The KV cache is split along with the weights, so every GPU you add makes room for more conversations.

There is also a limit. Llama 3.1 70B has 64 query heads but only **8 KV heads**. At TP=8 each GPU gets exactly one. At TP=16 two GPUs need the same KV head, so ordinary TP stores it twice, and the cache on each GPU stops shrinking. Some engines can then split the cached tokens between the two GPUs, for more communication. vLLM calls this [decode context parallelism](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/).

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

To test the whole recipe, `tp_demo.py` runs **all 24 layers of Qwen2.5-0.5B** in two separate processes. Each process keeps its half of every layer: 7 of 14 query heads, 1 of 2 KV heads, and half of the MLP. They talk only through `all_reduce`, the same kind of call that engines make on NVIDIA GPUs.

- The split model writes the **same 24 tokens** as the original. Its scores differ by about $$5\times10^{-5}$$ at most, because float32 numbers are added in a different order.
- Each process uses half of the layer weights (50.006%, because both keep the small normalisation weights). It also holds half of the KV cache: 456 KiB against 912 KiB.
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
    wq=g('self_attn.q_proj.weight')[qs], bq=g('self_attn.q_proj.bias')[qs],      # column split
    wk=g('self_attn.k_proj.weight')[ks], bk=g('self_attn.k_proj.bias')[ks],
    wv=g('self_attn.v_proj.weight')[ks], bv=g('self_attn.v_proj.bias')[ks],
    wo=g('self_attn.o_proj.weight')[:, qs],                                        # row split
    wg=g('mlp.gate_proj.weight')[fs], wu=g('mlp.up_proj.weight')[fs],              # column split
    wd=g('mlp.down_proj.weight')[:, fs]))                                          # row split
```

PyTorch stores the weight of a linear layer as (output, input). So a **column** split of the maths is a slice of the **first** axis (`[qs]`). A **row** split is a slice of the second (`[:, qs]`).

Then each layer is ordinary code with two collective calls:

```python
a = F.scaled_dot_product_attention(q, K, V, is_causal=ids.shape[0] > 1)   # my 7 heads only
a = a.transpose(0, 1).reshape(ids.shape[0], -1)
h = h + self.all_reduce(a @ L['wo'].T)       # all-reduce 1 of 2 in this layer
x = rms(h, L['ln2'], c.rms_norm_eps)
m = F.silu(x @ L['wg'].T) * (x @ L['wu'].T)  # my half of the MLP
h = h + self.all_reduce(m @ L['wd'].T)       # all-reduce 2 of 2 in this layer
```

Everything outside the two calls runs in full on both processes: embeddings, normalisation, the residual additions and the output head. Megatron can also split the vocabulary, which this demo skips.

[![Terminal output of tp_demo.py part B. With TP=1, one process holds all layer weights and 912 KiB of KV cache. With TP=2, each holds 50% of the weights and 456 KiB. Both give the same 24 greedy tokens as Hugging Face, with a largest logit difference of 5.0e-05. TP=2 makes 48 all-reduce calls per token, carrying 168 KiB.](/img/multigpu/tp_demo_b-run.png)](/img/multigpu/tp_demo_b-run.png)

[![Terminal output of tp_demo.py part C. It times gloo all_reduce for 2 and 4 processes, with messages from 4 bytes to 64 MiB. The fitted alpha and beta follow each table.](/img/multigpu/tp_demo_c-run.png)](/img/multigpu/tp_demo_c-run.png)

</details>

### How many bytes per token?

Each all-reduce carries one vector for each token in the step:

$$
\text{calls} = 2L, \qquad n = b\,d\,s
$$

$$L$$ is the number of layers, with two all-reduces in each, and $$n$$ is the bytes in one of them. $$b$$ is the number of tokens in the step, $$d$$ is the width of the model, and $$s$$ is the bytes for each number.

- **Qwen2.5-0.5B in the demo:** 48 calls of 1 × 896 × 4 = 3,584 bytes. That is 168 KiB for each token, exactly what the script counted.
- **Llama 3.1 70B in BF16:** 2 × 80 = **160 calls** in every step. For one user each call carries 8,192 × 2 bytes = 16 KiB. For a batch of 64 it carries 1 MiB.

Next to the 17.4 GB of weights that each GPU reads at TP=8, these bytes are nothing. But there are 160 separate stops, and each one must finish before the layer can go on.

### What TP buys on 70B

Now estimate one token for one conversation that already has 4,096 tokens, on eight H100s:

- **Reading.** The 141 GB of weights and 1.3 GB of cache come out of eight memories together, at 26.8 TB/s. That takes **5.3 ms**. (The input table is counted here for simplicity, which makes it 1.5% too long.)
- **Calculating.** At peak speed the arithmetic takes only 0.02 ms. It overlaps with the reading, so only the longer of the two counts.
- **Talking.** There are 160 all-reduces of two rounds each, at 5 µs for a round. That takes **1.6 ms**. The bytes add 0.01 ms.

The total is **6.9 ms**, and 23% of it is talking. Now the same sum for any batch and any number of GPUs. First, the work on the GPUs themselves:

$$
t_{\text{local}} = \max\!\left(\frac{W + V}{p\,B_{\text{HBM}}},\ \frac{2Nb}{p\,F}\right)
$$

$$W$$ is the bytes of the weights and $$V$$ the bytes of cache read in the step. All $$p$$ GPUs share them. $$2Nb$$ is the arithmetic for $$b$$ tokens, one multiplication and one addition for each of $$N$$ weights. $$F$$ is the peak of one GPU, 989 TFLOP/s.

Attention over the cache is left out. It adds $$4LbCd$$ operations for $$C$$ tokens in each chat, which is 8% more here. With chats this long, reading wins [at any batch size](llm-inference-1-prefill-and-decode.md#up-the-slope-of-the-roofline).

Next, one all-reduce of $$n$$ bytes. I assume a version with two rounds. In each round, a GPU sends $$p-1$$ pieces of $$n/p$$ bytes:

$$
t_{\text{exchange}} = 2\alpha + \frac{2(p-1)}{p}\cdot\frac{n}{\beta}
$$

$$\alpha$$ is the fixed cost of a round and $$\beta$$ = 450 GB/s the bandwidth. For 8 GPUs and 16 KiB, each GPU sends 2 × 7 × 2 KiB = 28 KiB. ([Collectives](#collectives-how-a-group-of-gpus-exchanges-data) shows the two rounds.) The whole step has two exchanges in each of $$L$$ layers:

$$
t_{\text{step}} = t_{\text{local}} + 2L\,t_{\text{exchange}}
$$

{{SK:s7_tp|In short: going from 2 to 8 GPUs cuts the reading by four, but the talking stays the same. So the step gets 3.3 times faster, not 4. One Llama 3.1 70B decode step for one user on H100s, calculated with 5 µs for each message.}}

On 2 GPUs the same formula gives 21.3 + 1.6 = **22.9 ms**. From 2 to 8 GPUs, talking grew from 7% to 23% of the step. The result depends on the assumed fixed cost. With 2 µs the TP=8 step takes 6.0 ms, and with 10 µs it takes 8.5 ms.

A Google team saw the same on its own chips. With more chips, the time to read and to calculate falls, but the time to talk stays about the same. Past a point, more GPUs for each copy buy almost nothing.

So **tensor parallelism belongs where messages are cheap**: inside one server with NVLink.

<details>
<summary>The paper on this limit</summary>

> [!PAPER] Pope et al., Efficiently Scaling Transformer Inference · Section 3.2.1 · page 4
> [![Pope et al.: As we parallelize the computation across more chips, the memory latency and compute latency does decrease, often near-linearly. However, the communication latency remains roughly constant independent of the number of chips used, since the entire activation matrix is aggregated across chips for every pair of matrix multiplications. As the number of chips grows larger, communication becomes a bottleneck.](/img/multigpu/paper-pope-constant.png)](/img/multigpu/paper-pope-constant.png)
>
> **What it says:** with more chips, memory time and compute time fall, "often near-linearly". But "the communication latency remains roughly constant independent of the number of chips used". In the end "communication becomes a bottleneck".
>
> **What it means:** every chip must see the whole result after each pair of multiplications, so there is always about the same amount to exchange. The paper analyses this layout on TPU v4 chips.
>
> [Read Section 3.2.1](https://arxiv.org/pdf/2211.05102#page=4)

</details>

<details>
<summary>Measured: small slices stop getting faster, even with no communication</summary>

`measure_mps.py` times one MLP matrix of Llama 3.1 8B on the M5 Pro's GPU. The matrix has 14,336 × 4,096 numbers in BF16, 117 MB. It runs the whole matrix, then the half and the quarter that TP=2 and TP=4 would give each GPU.

{{FIG:mps_shard|Measured on the Apple GPU (mps): one 8B MLP matrix, whole and as TP=2 and TP=4 slices, for 1 to 4,096 tokens. Fastest of 40 runs.}}

With 4,096 tokens the work is arithmetic, and slicing helps as hoped. The half is 2.03x faster and the quarter 3.63x. With one token, the whole matrix takes 0.88 ms. The half takes 0.69 ms and the quarter 0.73 ms, hardly faster.

Every GPU operation has a fixed cost to start ([Part 1](llm-inference-1-prefill-and-decode.md#inside-one-step-from-python-to-the-gpu)), and slicing cannot go below it. The copy bandwidth in this run was 153 GB/s, against 262 GB/s in Part 1, because other work ran at the same time.

The second picture below also has a rougher comparison for 405B. It sends every byte of TP=16 over the network and counts the KV cache once, which gives 31.4 ms for 32 conversations. The [section on both cuts](#both-cuts-together-405b-on-two-servers) corrects these two points.

[![Terminal output of measure_mps.py. GPU copy bandwidth comes first. Then come the time, TFLOP/s, GB/s and speedup for 1 to 4,096 tokens. The rows are the whole matrix and the TP=2 and TP=4 shards. The last block lists the all-reduce bytes each shard would send.](/img/multigpu/measure_mps-run.png)](/img/multigpu/measure_mps-run.png)

[![Terminal output of layout_model.py. It starts with tensor-parallel scaling for Llama 3.1 70B at batch 1 and 64, and the sensitivity to alpha. Then it compares TP=8, two copies at TP=4 and four copies at TP=2 on one node. The 405B two-node comparison and the pipeline schedule come last.](/img/multigpu/layout_model-run.png)](/img/multigpu/layout_model-run.png)

</details>

## Pipeline parallelism: split the layers instead

The other cut goes **between** layers. The first GPU takes the first group of layers, the second takes the next group, and so on. Each group is a **stage**, and a token moves through the stages like a car on an assembly line. This is **pipeline parallelism**, or PP.

{{SCENE:split|One model as a block of layers. Tensor parallelism cuts every layer across its width. Pipeline parallelism cuts the stack between layers. A large model on two servers uses both cuts.}}

The GPUs now talk very little. One stage hands its result to the next **once**, instead of two all-reduces in every layer. The price is idle time.

### Why a pipeline waits, and how to fill it

The next token of a conversation cannot start until its previous token has left the last stage. So one conversation keeps only one stage busy at a time. The fix is to send several independent groups of conversations through the line, one behind the other. Each group is a **micro-batch**.

{{FIG:pp_schedule|Follow micro-batch 0 (mb0) diagonally through all four GPUs. Then it returns to GPU 0 for its next token. Each of the four micro-batches makes three trips, which gives 12 tokens in 15 slots.}}

- **Throughput rises** with micro-batches: 12 tokens in 15 slots, instead of 3 tokens in 12.
- **Latency does not fall.** Each token still passes all 4 stages, one after another, and pays for the trips between them.

The idle time at the two ends of such a picture is called the **bubble**. Its size follows from the number of passes through the line, one behind the other:

$$
f_{\text{idle}} = \frac{K-1}{P+K-1}
$$

$$K$$ is the number of stages and $$P$$ the number of passes. The last pass waits for $$P-1$$ others and then needs $$K$$ slots, so the whole run takes $$P+K-1$$ slots. Each stage works in $$P$$ of them, and is idle in the other $$K-1$$.

In the figure, four micro-batches make three trips each. That is $$P = 12$$, so 3/15 = **20%** is idle. One conversation alone cannot fill the line like this, because each pass must wait for the last one to finish. Its 3 passes take 12 slots, and 75% is idle.

<details>
<summary>The rule of thumb in the GPipe paper</summary>

> [!PAPER] Huang et al., GPipe · Section 2.3 · page 4
> [![GPipe: As illustrated in Figure 2c, partitioning introduces some idle time per accelerator, which we refer to as the bubble overhead. This bubble time is O((K-1)/(M+K-1)) amortized over the number of micro-steps M. In our experiments, we found the bubble overhead to be negligible when M is at least 4 x K.](/img/multigpu/paper-gpipe-bubble.png)](/img/multigpu/paper-gpipe-bubble.png)
>
> **What it says:** the bubble time is $$O\big((K-1)/(M+K-1)\big)$$, and it was "negligible" in their experiments when $$M$$ is at least $$4K$$.
>
> **What it means:** each micro-batch passes once here, so $$M$$ is the $$P$$ of this page. With 4 stages and 16 micro-batches, 3/19 = 16% is idle.
>
> [Read Section 2.3](https://arxiv.org/pdf/1811.06965#page=4)

</details>

### Both cuts together: 405B on two servers

Meta's layout for Llama 3 405B uses each cut where it fits:

> [!PAPER] Llama Team, The Llama 3 Herd of Models · Section 6.1 · page 52
> [![Llama 3 report: Within each machine the high NVLink bandwidth enables the use of tensor parallelism. Across nodes, however, connectivity has lower bandwidth and higher latency, so we use pipeline parallelism instead. During training with pipeline parallelism, bubbles are a major efficiency concern. However, they are not an issue during inference, since inference does not involve a backward pass that requires a pipeline flush. Therefore, we use micro-batching to improve inference throughput with pipeline parallelism. We evaluate the effect of using two micro-batches in inference workloads of 4,096 input tokens and 256 output tokens. The additional synchronization points due to micro-batching also increase latency but, overall, micro-batching still leads to a better throughput-latency trade-off.](/img/multigpu/paper-llama3-pp2.png)](/img/multigpu/paper-llama3-pp2.png)
>
> **What it says:** "Within each machine the high NVLink bandwidth enables the use of tensor parallelism". Across machines there is "lower bandwidth and higher latency, so we use pipeline parallelism instead". Two micro-batches gave "a better throughput-latency trade-off", although they also increased latency.
>
> **What it means:** this is the standard recipe for a model that is too big for one server. The bubbles that hurt training are "not an issue during inference", because there is no backward pass that empties the pipeline.
>
> [Read Section 6.1](https://arxiv.org/pdf/2407.21783#page=52)

How would the other choice do? **TP=16** cuts every layer into 16 slices, so all 252 all-reduces of a step cross the network. **TP=8 with PP=2** gives each server 63 layers, cut 8 ways over NVLink. Only one trip crosses the network. The time of one token is then the time of all stages and the trips between them:

$$
\begin{aligned} t_{\text{token}} & = K\,t_{\text{stage}} + (K-1)\,t_{\text{hop}} \\ \text{tokens per second} & = \frac{M\,b}{t_{\text{token}}} \qquad (M \le K) \end{aligned}
$$

$$K$$ is again the number of stages. $$t_{\text{stage}}$$ is the time for one of them, from the same estimate as before. $$t_{\text{hop}}$$ is one trip over the network, and $$M$$ is the number of micro-batches of $$b$$ conversations each.

**Try it with 64 conversations**, in two micro-batches of 32. A stage takes 18.18 ms, and the trip only 0.03 ms. So a token takes 2 × 18.18 + 0.03 = 36.4 ms, and the two servers write 64 ÷ 0.0364 = 1,760 tokens per second.

TP=16 pays twice. First, **ordinary TP stores the KV cache twice**, because 16 GPUs share only 8 KV heads. Each server holds a full copy:

{{SCENE:copies|Where the KV cache of Llama 3.1 405B goes on two servers. Each block is the cache of one chat: layers from top to bottom, KV heads from left to right, tokens from front to back. The columns are the memory of each server.}}

Second, **a part of every exchange leaves the server**. I assume the direct exchange from before, with the vector cut into 16 pieces. In each round, a GPU sends 8 of the 16 to the other server. The trips inside the server happen at the same time and are shorter, so only the network counts:

$$
T_{\text{network}} = 2\alpha + 2\cdot\frac{8}{16}\cdot\frac{n}{\beta}
$$

$$n$$ is the bytes of the vector and $$\beta$$ = 50 GB/s. I assume $$\alpha$$ = 10 µs here. For 64 conversations, $$n$$ is 2 MiB, so one all-reduce takes 20 + 42 = 62 µs. All 252 take 15.6 ms.

{{SK:s7_pp|In short: talk often where the wire is fast, and once where it is slow. Ordinary TP=16 keeps two copies of the KV cache. The two cuts together keep one, so about twice as many chats fit. Calculated for chats of 4,096 tokens.}}

| Conversations | TP=16 | TP=8 x PP=2 |
|---|---|---|
| 32 | 28.0 ms, 1,140 tokens/s | 34.6 ms, 925 tokens/s |
| 64 | 35.8 ms, 1,790 tokens/s | 36.4 ms, 1,760 tokens/s |
| 128 | does not fit | 40.0 ms, 3,200 tokens/s |
| Most that fit | about 80 | about 160 |

With few users, TP=16 is a little faster, because all 16 GPUs work on each token at once. **With many users the pipeline wins.** It has room for twice as many conversations, and at 128 of them it writes 3,200 tokens per second.

**The winner depends on the software.** Suppose TP=16 adds up inside each server first, and then swaps only one eighth of the vector over the network. Suppose it also splits the cached tokens, so that only one copy is left. Then the same estimate gives 32.0 ms at 128 conversations, which beats the pipeline. This ignores the extra talking that the split cache needs. The pipeline gets its room and its quiet network with no such help, and it stays the usual recipe.

## Choosing a layout

{{SK:s7_choose|In short: ask two questions about size, then look at the model and the traffic. The last two answers have their own sections below. The last step is always to measure.}}

First count how many conversations fit. The free memory is what is left when the weights are in, and each conversation takes its share of KV cache:

$$
S_{\max} = \left\lfloor \frac{0.9\,p\,m - W}{r\,v\,C} \right\rfloor
$$

$$S_{\max}$$ is the largest number of conversations. $$p$$ GPUs of $$m$$ bytes give $$0.9\,p\,m$$ usable bytes, and the weights take $$W$$, which must fit first. $$v$$ is the KV cache of one token, $$C$$ the tokens in one conversation, and $$r$$ the number of copies of the cache. The brackets mean "round down".

For 405B on 16 GPUs, 1,152 − 812 = 340 GB is free, and one conversation takes 2.114 GB. One copy gives **160** conversations. Two copies, as in ordinary TP=16, give **80**.

### Worked example 1: Llama 3.1 8B

The weights take 16 GB, and each token of cache takes 128 KiB. On one H100, $$72 - 16 = 56$$ GB is free. That is about 427,000 tokens of cache, or 52 conversations of 8,192 tokens. A step reads 15.0 GB of the weights, so it takes at least 4.5 ms.

**Use one GPU for each copy, and add copies for more traffic.** TP=2 would halve that limit to 2.2 ms. That is worth it only if you cannot meet a target for the time per token in any other way.

### Worked example 2: Llama 3.1 70B on one 8-GPU node

The weights need at least two GPUs. With 8 GPUs you can run one copy at TP=8, two copies at TP=4, or four copies at TP=2. Here is the same estimate as before, for conversations of 4,096 tokens:

{{FIG:node70b|Modelled Llama 3.1 70B on one 8-GPU H100 node: time per token against tokens per second for the whole node, as the batch per copy grows. Each curve ends at the largest batch I tried that fits; the labels give the real limits.}}

| Layout | Room for conversations | One user | 128 on the server | Best batch tested |
|---|---|---|---|---|
| TP=8, 1 copy | 324 | 6.9 ms | 14.6 ms, 8,779 tokens/s | 256: 22.3 ms, 11,482 tokens/s |
| TP=4, 2 copies | 109 each, 218 total | 12.2 ms | 19.1 ms, 6,702 tokens/s | 64 each: 19.1 ms, 6,702 tokens/s |
| TP=2, 4 copies | 2 each | 22.9 ms | does not fit | 2 each: 347 tokens/s |

**Count the room.** Two copies at TP=4 store the 141 GB of weights twice. Each copy has 4 × 72 = 288 GB usable, so 147 GB is left. One conversation takes 1.25 GiB, so 109 fit. TP=8 stores the weights once and has 435 GB left, enough for **324**.

TP=2 only just fits, so a few GB matter. `nvidia-smi` shows 81,559 MiB on an H100, which is 85.5 GB. Count with that, and each TP=2 copy has room for 9 conversations instead of 2.

You may have heard "prefer more copies over wider tensor parallelism". For this model on 80 GB GPUs, the estimate says the opposite. With the same 128 conversations, one TP=8 copy is faster for each user and for the whole server. Decode is memory-bound, and two copies read the weights twice where one copy reads them once.

More copies do win in other conditions:

- the wires are slow: on PCIe, the extra bytes of TP=8 eat up its advantage from about 130 conversations on the server;
- the model is small, so reading its weights twice costs little;
- you want one failure to stop only a part of the service.

So **count the room for the KV cache in each layout, then compare latency and throughput at the batch size your traffic needs.** Confirm it with a benchmark, as in [Part 6](llm-inference-6-serving-in-production.md).

> [!IMPORTANT] The rule of Part 7
> **Before you split a model, ask how often the GPUs must talk and how fast the wire is.** Split every layer inside a server. Split between layers across servers. If the model fits on one GPU, do not split it: add copies.

That is the main idea of this page. The next four sections stand alone. They cover how an all-reduce works, models made of many experts, reading and writing on separate GPUs, and the flags in real engines.

## Collectives: how a group of GPUs exchanges data

### The four you need

When a group of GPUs exchanges data in a fixed pattern, the operation is called a **collective**. NVIDIA's NCCL library runs them on GPUs, and `torch.distributed` calls it. Four of them cover almost everything on this page. Below, $$x_r$$ is the vector that GPU $$r$$ starts with, and $$x_r[i]$$ is piece $$i$$ of it, for GPUs and pieces 0 to $$p-1$$.

| Collective | What GPU $$r$$ holds at the end | Used for |
|---|---|---|
| **all-reduce** | the whole sum $$x_0 + x_1 + \dots + x_{p-1}$$ | tensor parallelism |
| **all-gather** | what every GPU put in, side by side: $$x_0,\ x_1,\ \dots,\ x_{p-1}$$ | the second half of an all-reduce |
| **reduce-scatter** | only piece $$r$$ of the sum: $$x_0[r] + x_1[r] + \dots + x_{p-1}[r]$$ | the first half of an all-reduce |
| **all-to-all** | piece $$r$$ from every GPU: $$x_0[r],\ x_1[r],\ \dots,\ x_{p-1}[r]$$ | sending tokens to experts |

An all-reduce is exactly a reduce-scatter followed by an all-gather: first make each piece of the sum in one place, then share the pieces. In the picture, each GPU puts only its own piece into the all-gather, as in that second half.

{{FIG:collectives|The four collectives on four GPUs, with the numbers from collectives.py. GPU r starts with 10r, 10r+1, 10r+2 and 10r+3. All-to-all keeps piece r on GPU r (highlighted) and swaps the rest.}}

### Ring all-reduce, step by step

How can GPUs add their vectors without sending everything to one of them? The classic answer is a **ring**. Put the $$p$$ GPUs in a circle, and cut each vector into $$p$$ pieces.

1. **Add on the way, $$p-1$$ steps.** At each step, every GPU sends one piece to its right-hand neighbour, which adds it to its own copy. After $$p-1$$ steps, each GPU holds one finished piece.
2. **Share the results, $$p-1$$ more steps.** The finished pieces travel round the ring until everyone has all of them.

{{SCENE:ring|Four GPUs hold 1, 2, 3 and 4 times the vector [1, 2, 3, 4]. Follow one number round the ring: 1 + 2 = 3, 3 + 3 = 6, 6 + 4 = 10. After 6 steps every GPU has the sum [10, 20, 30, 40]. When every GPU can reach every other directly, 2 steps are enough.}}

<details>
<summary>Every step of the ring in numbers</summary>

[![Terminal output of collectives.py. It traces the ring all-reduce, with each rank's four numbers after every reduce-scatter and all-gather step. Every rank ends with the plain sum. The bytes each rank sends for p = 2, 4 and 8 match the formula. The other three collectives follow.](/img/multigpu/collectives-run.png)](/img/multigpu/collectives-run.png)

</details>

### What the ring costs

Each step moves one piece, $$n/p$$ bytes, from every GPU at the same time. There are $$2(p-1)$$ steps, and each one is a message with its own fixed cost:

$$
\begin{aligned} T_{\text{ring}} & = 2(p-1)\left(\alpha + \frac{n}{p\,\beta}\right) \\ & = \underbrace{2(p-1)\,\alpha}_{\text{grows with } p} + \underbrace{\frac{2(p-1)}{p}\cdot\frac{n}{\beta}}_{\text{almost constant}} \end{aligned}
$$

$$p$$ is the number of GPUs, and $$n$$ is the size of the vector in bytes. $$\alpha$$ is the fixed cost of one step, and $$\beta$$ is the bandwidth at which a GPU sends.

**Try it by hand.** With 4 GPUs and a vector of 4 MB, each piece is 1 MB. Every GPU sends 6 pieces, so 6 MB, or 1.5 times the vector. That is the fraction $$2(p-1)/p$$. It is 1 for 2 GPUs and 1.75 for 8, and it never reaches 2.

The number of steps keeps growing. On 8 GPUs a ring takes 14 steps, and at every step each GPU waits for its neighbour. For Llama 3.1 70B at batch 1 on NVLink, each all-reduce carries 16 KiB:

- the bytes take $$\frac{14}{8}\times\frac{16{,}384}{450\times10^9}$$ s = 64 ns;
- the steps take $$14\alpha$$, which is 28 to 140 µs for $$\alpha$$ between 2 and 10 µs.

Times 160 all-reduces, that is **4.5 to 22.4 ms per token**, where the bytes alone need 0.01 ms. A ring is the wrong shape for tiny messages.

### Fewer steps for small messages

With NVSwitch, every GPU can reach every other directly. So each GPU can send each peer its piece in one step, and gather the finished pieces in one more. That is **two steps, whatever $$p$$ is**. NVIDIA's version in TensorRT-LLM is called MultiShot:

> "This process is repeated 2N-2 times where N is the number of GPUs working together ... This increases latency, as all GPUs need to stay synchronized at every step of the ring." ([NVIDIA technical blog, *3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot*, November 2024](https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/))

$$
T_{\text{two-step}} \approx 2\alpha + \frac{2(p-1)}{p}\cdot\frac{n}{\beta}
$$

The bytes are the same as in the ring, but only two delays are left. MultiShot saves bytes too: in its second step each GPU sends its piece once, and the switch copies it to all the others.

For the 70B example that is 160 × 2 × $$\alpha$$, or **0.65 to 3.2 ms per token** with the bytes. The ring waits 7 times longer. NVIDIA reports all-reduces up to about 3 times faster in practice. The two-step formula is the one in the [estimate for 70B](#what-tp-buys-on-70b).

| Llama 3.1 70B | Ring | Two steps | Bytes only |
|---|---|---|---|
| TP=2, batch 1, NVLink | 0.65 to 3.21 ms | 0.65 to 3.21 ms | 0.006 ms |
| TP=8, batch 1, NVLink | 4.49 to 22.41 ms | 0.65 to 3.21 ms | 0.010 ms |
| TP=8, batch 64, NVLink | 5.13 to 23.05 ms | 1.29 to 3.85 ms | 0.65 ms |
| TP=8, batch 64, PCIe Gen5 | 9.07 to 26.99 ms | 5.23 to 7.79 ms | 4.59 ms |
| TP=8, batch 64, one 400 Gb/s card | 10.35 to 28.27 ms | 6.51 to 9.07 ms | 5.87 ms |

Each row is the time for all 160 all-reduces of one decode step. The ranges are for a fixed cost of 2 to 10 µs, and the bandwidths are peaks in one direction. At batch 1 **only the number of steps matters**. At batch 64 the bytes start to count. On PCIe or a network they take 4.6 to 5.9 ms in every step, almost as long as reading the weights once.

## Expert parallelism for mixture-of-experts models

### Why MoE models need their own kind of parallelism

A **mixture of experts** (MoE) model replaces the one big MLP of a layer with many small ones, the **experts**. A small **router** picks a few experts for each token. DeepSeek-V3 has 256 experts in each of its 58 MoE layers and picks 8 for each token, plus one shared expert that every token uses. So it has 671 billion parameters, but any one token uses only 37 billion of them.

In symbols, the output of the layer for one token $$x$$ is a weighted sum of the experts it chose:

$$
y = E_{\text{shared}}(x) + \sum_{i\,\in\,\text{top-}k(x)} g_i(x)\,E_i(x)
$$

$$E_i(x)$$ is the output of expert $$i$$. The router gives each expert a score, and $$g_i(x)$$ is the weight that comes from it. The sum runs only over the $$k$$ experts that the router chose.

Say a token picks two experts with weights 0.7 and 0.3, and for one number of the vector they answer 10 and 20. Their part of that number is 0.7 × 10 + 0.3 × 20 = 13.

DeepSeek-V3 chooses in two stages. It keeps four of its eight groups of experts, and then the eight best experts inside them. For this choice only, a small correction to the scores spreads the load. The weights are the original scores divided by their sum, and then multiplied by 2.5. The shared expert is added on its own.

You could cut every expert with tensor parallelism. But a slice of an expert gets only a few tokens in each step. GPUs are bad at such tiny pieces of work. So do the opposite. **Keep each expert whole, and put different experts on different GPUs.** This is **expert parallelism**, or EP.

"EP=32" means that the experts are spread over 32 GPUs. As in a hospital, each specialist stays in one room, and the patients walk. An expert then gets the tokens of all GPUs in one larger batch.

{{FIG:moe_dispatch|Expert parallelism on four GPUs. Dispatch sends each token's activations to the GPUs holding its chosen experts; combine sends the expert outputs back to be added up.}}

1. Each GPU runs attention for its own tokens, and the router picks the experts.
2. **Dispatch:** an all-to-all sends each token to the GPUs that hold its experts.
3. Each GPU runs its experts on the tokens that arrived.
4. **Combine:** a second all-to-all sends the answers back, where the weighted sum is made.

Attention is usually copied, not spread. Each GPU, or each small TP group, holds all of the attention weights and serves its own conversations. This is **data-parallel attention**, written DP8 or DP80 for 8 or 80 copies. It is cheap for DeepSeek-V3, because MLA keeps the KV cache small.

### How many bytes

Each token goes out once for every chosen expert, and the answers come back the same way:

$$
\text{bytes per token per MoE layer} = k\,d\,(s_{\text{dispatch}} + s_{\text{combine}})
$$

$$k$$ is the number of experts for each token and $$d$$ the width of the model. $$s_{\text{dispatch}}$$ and $$s_{\text{combine}}$$ are the bytes for each number on the way out and back. DeepSeek sends 1 byte (FP8) out and 2 bytes (BF16) back.

That is $$8\times7{,}168\times(1+2) = 172{,}032$$ bytes for each token in each layer. Over 58 layers it is **10.0 MB per token**. A batch of 128 tokens on one GPU sends out $$128\times8\times7{,}168 = 7.34$$ MB in each layer.

This counts every choice of an expert. If the expert is on the same GPU, nothing travels. If the shared expert has its own GPU, there are 9 trips instead of 8, or 11.2 MB per token.

DeepSeek published times for this batch, for its library [DeepEP](https://github.com/deepseek-ai/DeepEP/tree/v1.2.1) on H800s with 400 Gb/s InfiniBand. One layer spends 77 µs on dispatch and 114 µs on combine at EP8, and 194 + 360 µs at EP256. Over 58 layers that is **11.1 ms for each decode step** at EP8 and 32.1 ms at EP256. DeepSeek hides it: two micro-batches run at the same time, and one calculates while the other sends.

<details>
<summary>Do the published times agree with the bytes?</summary>

The DeepEP benchmark counts bytes in almost the same way, so they should:

- **Dispatch at EP8:** 7.34 MB at the reported 98 GB/s is 75 µs, against **77 µs** reported.
- **Combine at EP8:** 14.68 MB at the reported 127 GB/s is 116 µs, against **114 µs** reported.

These rates are bytes over time, for all paths together. One 400 Gb/s card alone carries only 50 GB/s, but at EP8 all GPUs are in one server.

</details>

### The real problem: load imbalance

A layer is finished only when **the busiest GPU** is finished. If one GPU gets twice the average number of tokens, all the others wait. The number to watch is

$$
\begin{aligned} \rho & = \frac{\max_g\, n_g}{\frac{1}{G}\sum_g n_g} \\ U_{\max} & = \frac{\sum_g n_g}{G\,\max_g n_g} = \frac{1}{\rho} \end{aligned}
$$

$$G$$ is the number of GPUs, and $$n_g$$ is the work of GPU $$g$$. It counts each token once for each of its experts on that GPU. $$\rho$$ (rho) is the busiest GPU over the average. $$U_{\max}$$ is the part of the time that the GPUs can be useful at best, if every token costs the same.

With 4 GPUs that get 8, 1, 2 and 1 tokens, the average is 3. So $$\rho$$ = 8/3 = 2.67, and the GPUs are useful for at most 3/8 = 37.5% of the time.

How uneven is real routing? `moe_routing.py` records it. It runs the real model **OLMoE-1B-7B**, with 16 layers, 64 experts in each layer and 8 chosen per token. The text is 12,288 tokens of WikiText and 12,288 tokens of Python code, which gives about 3 million expert choices. The choices are measured. Nothing is timed.

{{FIG:moe_share|Measured: share of all expert slots each of the 64 experts receives in one layer of OLMoE-1B-7B, sorted. The dashed line is a perfectly fair 1/64.}}

In a typical layer, the busiest expert gets **3.1 times** its fair share on WikiText, and **6.9 times** on code. The idlest get almost nothing. That counts single experts over the whole text. The next table counts **GPUs** instead. The experts sit in order on them, the batches have 4,096 tokens, and each number is $$\rho$$:

| Routing | EP=8 | EP=16 | EP=64 |
|---|---|---|---|
| Random (chance only) | 1.02 | 1.04 | 1.10 |
| Real, WikiText | 1.32 | 1.57 | 3.18 |
| Real, Python code | 1.80 | 2.61 | 6.77 |

- **Big batches do not help.** At EP=8, random routing goes from 1.17 at 64 tokens to 1.02 at 4,096. Real routing only goes from 1.35 to 1.32, because the router really prefers some experts.
- **Wider EP makes it worse.** At EP=64 each GPU holds one expert, so the busiest GPU is the most popular expert. So $$U_{\max}$$ is 31% on WikiText and 15% on code.
- **The popular experts depend on the traffic.** WikiText and code share only **1** of their 8 busiest experts in the median layer. A placement tuned on chat traffic can be wrong for code.

<details>
<summary>How the choices were recorded, and the full output</summary>

A hook on the router of each layer saves the chosen expert numbers, its third output:

```python
for i, layer in enumerate(model.model.layers):
    hooks.append(layer.mlp.gate.register_forward_hook(
        lambda m, inp, out, i=i: buf.setdefault(i, []).append(out[2].cpu())))
with torch.no_grad():
    for s in seqs:
        model(torch.tensor(s, device=dev)[None])
```

Then plain Python asks what those choices would do to a group of GPUs:

```python
counts = np.bincount(picks[l, idx].ravel(), minlength=E)   # tokens sent to each expert in this batch
load = np.zeros(n_gpus)
np.add.at(load, expert_to_gpu, counts)                       # tokens each GPU must process
ratios.append(load.max() / load.mean())                      # 1.00 = perfectly even
```

[![Terminal output of moe_routing.py, for WikiText and Python code. It gives how much more than its fair share the hottest expert gets. Then it gives the busiest GPU over the average for EP = 8, 16 and 64 at three batch sizes, against random routing. The effect of balanced placement and redundant experts follows, and the hot experts that both kinds of text share.](/img/multigpu/moe_routing-run.png)](/img/multigpu/moe_routing-run.png)

[![Terminal output of collectives.py sections 3 and 4. The first table gives the all-reduce cost for Llama 3.1 70B, ring against two-step. The DeepSeek-V3 all-to-all arithmetic gives 57,344 bytes of dispatch and 114,688 of combine per token per layer, 10.0 MB per token. A 128-token batch takes 75 and 116 microseconds, against DeepEP's reported 77 and 114. One decode step takes 11.1 ms at EP8 and 32.1 ms at EP256.](/img/multigpu/collectives_cost-run.png)](/img/multigpu/collectives_cost-run.png)

</details>

### The fix: place experts by load, and copy the hot ones

DeepSeek describes what it does in production:

> [!PAPER] DeepSeek-AI, DeepSeek-V3 Technical Report · Section 3.4.1 · page 19
> [![DeepSeek-V3 report, 3.4.1 Prefilling: The minimum deployment unit of the prefilling stage consists of 4 nodes with 32 GPUs. The attention part employs 4-way Tensor Parallelism (TP4) with Sequence Parallelism (SP), combined with 8-way Data Parallelism (DP8). Its small TP size of 4 limits the overhead of TP communication. For the MoE part, we use 32-way Expert Parallelism (EP32), which ensures that each expert processes a sufficiently large batch size. To achieve load balancing among different experts, we introduce a deployment strategy of redundant experts, which duplicates high-load experts and deploys them redundantly. The high-load experts are detected based on statistics collected during the online deployment and are adjusted periodically (e.g., every 10 minutes). For the deployment of DeepSeek-V3, we set 32 redundant experts for the prefilling stage. For each GPU, besides the original 8 experts it hosts, it will also host one additional redundant expert.](/img/multigpu/paper-dsv3-prefill.png)](/img/multigpu/paper-dsv3-prefill.png)
>
> **What it says:** the attention part runs with TP4 and DP8, and the experts with EP32. "Redundant experts" are extra copies of the busiest ones. They are found "based on statistics collected during the online deployment" and "adjusted periodically (e.g., every 10 minutes)". Each GPU holds its 8 experts and one extra copy.
>
> **What it means:** measure the load, then copy the popular experts so that their queue is shared. "Sequence Parallelism" is a cut along the prompt: the GPUs of one TP group share out its tokens for a part of the work.
>
> [Read Section 3.4](https://arxiv.org/pdf/2412.19437#page=19)

I tried two ideas on OLMoE's recorded choices. Both learn from the **first half** of the tokens and are tested on the **second half**. A real server must also plan tomorrow's load from yesterday's:

1. **Place by load.** Take the busiest expert first, and put each one on the least busy GPU that still has room.
2. **Add copies.** Give each GPU a few spare places. Copy the busiest expert of the busiest GPU to a quiet GPU, and split its tokens between the copies.

So this table shows $$\rho$$ for the second half only, and its first column differs a little from the one above:

| Unseen tokens | In order | Placed by load | Plus copies |
|---|---|---|---|
| WikiText, EP=8 (8 copies) | 1.34 | 1.28 | 1.29 |
| WikiText, EP=16 (16 copies) | 1.58 | 1.47 | 1.47 |
| WikiText, EP=64 (64 copies) | 3.19 | 3.19 | 2.77 |
| Code, EP=8 (8 copies) | 1.81 | 1.12 | 1.12 |
| Code, EP=16 (16 copies) | 2.62 | 1.74 | 1.37 |
| Code, EP=64 (64 copies) | 6.75 | 6.75 | 1.67 |

When a GPU holds several experts, **placement** does most of the work: 1.81 to 1.12 for code at EP=8. When a GPU holds only one expert, placement cannot help, and **only copies do**: 6.75 to 1.67 at EP=64. They are not free. There, 64 copies beside 64 experts double the memory for the experts, and leave less for the KV cache.

{{SK:s7_hot|In short: a layer is as slow as its busiest GPU. When one expert is popular, a second copy shares its queue. A small example with 12 tokens on four GPUs, from the queues 8, 1, 2, 1 to 4, 1, 2, 5.}}

WikiText improves less, because its topics change between the two halves of the text. This is why DeepSeek refreshes its choice so often.

### DeepSeek-V3 in production

DeepSeek serves V3 with reading and writing on **separate** groups of machines, which is the subject of [the next section](#disaggregated-prefill-and-decode):

{{FIG:dsv3|DeepSeek-V3's deployment units as described in its technical report. Prefill uses 32 GPUs per unit; decode uses 320, with one expert per GPU.}}

The decode unit is ten times wider, with **one expert on each GPU**. A decode step is limited by reading weights, and here many GPUs read their own experts at the same time. It is also the case where only copies fix the imbalance. So 64 of the 320 GPUs hold copies and the shared expert.

The weights alone need 671 GB, so at least ten H100s with the usual 90%. A smaller setup is possible: SGLang's documentation shows prefill on two servers, with the experts spread over 16 GPUs.

<details>
<summary>The decode unit in the paper, and one day of real traffic</summary>

> [!PAPER] DeepSeek-AI, DeepSeek-V3 Technical Report · Section 3.4.2 · page 19
> [![DeepSeek-V3 report, 3.4.2 Decoding: During decoding, we treat the shared expert as a routed one, so each token will select 9 experts. The minimum deployment unit of the decoding stage consists of 40 nodes with 320 GPUs. The attention part employs TP4 with SP, combined with DP80, while the MoE part uses EP320. For the MoE part, each GPU hosts only one expert, and 64 GPUs are responsible for hosting redundant experts and shared experts. All-to-all communication of the dispatch and combine parts is performed via direct point-to-point transfers over IB to achieve low latency. Additionally, we leverage the IBGDA technology to further minimize latency and enhance communication efficiency.](/img/multigpu/paper-dsv3-decode.png)](/img/multigpu/paper-dsv3-decode.png)
>
> **What it says:** decode uses 320 GPUs with TP4, DP80 and EP320. "each GPU hosts only one expert, and 64 GPUs are responsible for hosting redundant experts and shared experts". Tokens move by direct transfers over InfiniBand "to achieve low latency".
>
> [Read Section 3.4.2](https://arxiv.org/pdf/2412.19437#page=19)

An [inference system overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) from February 2025 gives a slightly different layout. It uses **EP32 for prefill over 4 nodes and EP144 for decode over 18 nodes**, each with 32 redundant experts.

[![DeepSeek inference system overview, the deployment units. Prefill uses EP32 with DP32 over 4 nodes, and each GPU handles 9 routed experts and 1 shared expert. Decode uses EP144 with DP144 over 18 nodes, and each GPU manages 2 routed experts and 1 shared expert. Both have 32 redundant routed experts.](/img/multigpu/deepseek-day6-units.png)](/img/multigpu/deepseek-day6-units.png)

[![DeepSeek inference system overview, the statistics. Input is 608B tokens in total, of which 342B (56.3%) hit the on-disk KV cache. Output is 168B tokens, at an average speed of 20 to 22 tokens per second. Each H800 node delivers about 73.7k input tokens per second in prefill, including cache hits. In decode it delivers about 14.8k output tokens per second.](/img/multigpu/deepseek-day6-stats.png)](/img/multigpu/deepseek-day6-stats.png)

Each H800 node took in **about 73.7 thousand input tokens per second** in prefill and wrote **about 14.8 thousand output tokens per second** in decode. That is five times more. A part of it is not arithmetic: 56.3% of the input tokens came from a KV cache on disk.

</details>

## Disaggregated prefill and decode

### Why the two phases get in each other's way

Prefill is limited by arithmetic and decode by reading memory ([Part 1](llm-inference-1-prefill-and-decode.md)). When one GPU does both, a long prompt disturbs everyone who is waiting for the next word. Either the answers **stop** while the prompt is read. Or [chunked prefill](llm-inference-3-vllm.md#chunked-prefill) cuts the prompt into slices, and **every step gets a little slower** for longer.

Here is a user who reads an answer while a stranger's 2,000-token prompt arrives. The GPU is an H100 with Llama 3.1 8B, and 32 conversations are running:

{{FIG:interference|What one decoding user sees when someone else's long prompt arrives, from the simulator's cost model (roofline with assumed efficiencies, Llama 3.1 8B on an H100).}}

With the prompt first, a pause of 67.8 ms comes before the next step of 11.4 ms. So the user waits **79.2 ms** for one token. With 512-token slices, four steps in a row take 18.7, 19.0, 19.3 and 17.9 ms. (The last slice is only 464 tokens.) On a GPU that only writes, nothing happens at all.

So give the two phases different GPUs. A **prefill GPU** reads the prompt, makes the first token, and sends the KV cache away. A **decode GPU** receives the cache and writes the rest. This is **disaggregated serving**.

### The papers: Splitwise and DistServe

Two papers from 2024 made the case. **Splitwise** started from production traces. It saw that decode does not need the newest GPUs, and reported clusters with "up to 1.4x higher throughput at 20% lower cost".

**DistServe** counted **goodput**: the highest request rate at which 90% of the requests still meet their latency targets ([Part 6](llm-inference-6-serving-in-production.md)). On one A100 with a 13B model, a GPU that did both phases reached about 1.6. A GPU that only read prompts handled 5.6, and one that only wrote handled 10. In an ideal group, the slower side sets the rate:

$$
R_{\text{ideal}} = \frac{\min(n_P\,r_P,\ n_D\,r_D)}{n_P + n_D}
$$

$$R_{\text{ideal}}$$ is the best possible rate for each GPU. $$n_P$$ and $$n_D$$ are the numbers of prefill and decode GPUs. $$r_P$$ and $$r_D$$ are the requests per second that one of each can handle. Two prefill GPUs handle 11.2 and one decode GPU handles 10. The slower side is 10, over 3 GPUs: **3.3 for each GPU**.

A real system gets less. If 90% of the requests meet the first limit, and 90% meet the second independently, only 0.9 × 0.9 = 81% meet both. So measure the whole path.

The **ratio** matters as much. One prefill GPU and two decode GPUs handle min(5.6, 20) = 5.6 requests, which is only 1.9 for each GPU.

### The cost: moving the KV cache

The KV cache is built on one GPU and needed on another, before the second token. Its size is the bytes per token from the [start of this page](#memory-weights-plus-the-kv-cache), times the length of the prompt:

$$
t_{\text{transfer}} = \frac{2\,L\,H_{\mathrm{KV}}\,d_h\,b_{kv}\times T}{\beta}
$$

$$T$$ is the number of prompt tokens, and $$\beta$$ is the bandwidth of the path between the two GPUs. The other symbols are the ones from the memory formula: layers, KV heads, numbers per head and bytes per number.

Take Llama 3.1 70B and a prompt of 8,192 tokens. The cache is 320 KiB × 8,192 = **2.5 GiB**. One 400 Gb/s card moves it in **54 ms**. If both sides run TP=8, each GPU sends its own eighth over its own card, and all 8 cards together need 6.7 ms.

Is that long? Compare it with the time to read the prompt:

$$
t_{\text{prefill}} \approx \frac{2NT + 2LT^2d}{p\,F\,e}
$$

$$2NT$$ is the arithmetic of the weights for $$T$$ tokens, and $$2LT^2d$$ is the arithmetic of attention in $$L$$ layers of width $$d$$. $$p$$ GPUs share it at a peak of $$F$$, and $$e$$ is the part of the peak that they reach. I assume $$e = 0.5$$. For this prompt the two terms are 1,157 and 88 trillion operations, and 8 H100s need about **314 ms**.

{{FIG:kv_transfer|Moving the KV cache of one 8,192-token prompt, against the time to prefill it. Arithmetic with peak link bandwidths; prefill assumed at 50% of H100 peak.}}

### Hide the trip behind the reading

The transfer does not have to wait until the whole prompt is read. The cache of layer 1 is finished as soon as layer 1 is finished. So send it at once, while layer 2 is still working. Splitwise does exactly this.

What is left is the larger of two things:

$$
t_{\text{exposed}} \approx \max\!\left(\frac{t_{\text{transfer}}}{L},\ t_{\text{transfer}} - t_{\text{prefill}}\cdot\frac{L-1}{L}\right)
$$

The first part is the share of the last layer, which cannot leave before the reading ends. The second part counts when the link is too slow. The trip starts when layer 1 is ready, so it can hide only behind layers 2 to $$L$$.

In the example, the trip takes 53.69 ms and could hide behind 314.4 × 79/80 = 310.5 ms. So the second part is negative, and only one layer is left: 53.69 ÷ 80 = **0.67 ms**.

{{SK:s7_teams|In short: the two bars share one clock. Sent at the end, the KV cache makes the user wait for the whole trip. Sent layer by layer, the trip hides behind the reading, even on slow Ethernet. Arithmetic for Llama 3.1 70B on 8 H100s for each team, and an 8,192-token prompt.}}

Hiding the trip does not make the wire wider. If requests arrive faster than the link can carry their caches, a queue grows without end. So there is a second condition:

$$
R\,D < \beta
$$

$$R$$ is the number of requests per second and $$D$$ the bytes of cache for each one. For example, 10 requests of 1 GB need more than 10 GB/s. With 2.5 GiB for each 70B prompt, one card of 50 GB/s can carry at most 18.6 such prompts per second.

<details>
<summary>What the two papers say, and the full output</summary>

> [!PAPER] Zhong et al., DistServe · Section 1 · page 2
> [![DistServe: Under the SLO attainment of 90%, the maximum achievable goodput on a single A100 GPU, constrained by the more stringent one of TTFT and TPOT requirements, is about 1.6 requests per second. The performance contrasts sharply when each phase is served independently on a separate GPU, which achieve per-GPU goodput of 5.6 rps for the prefill phase and 10 rps for decoding. Ideally, by allocating 2 GPUs for prefill and 1 GPU for decoding, we can effectively serve the model with an overall goodput of 10 rps, or equally 3.3 rps per GPU, which is 2.1x higher than existing systems.](/img/multigpu/paper-distserve-goodput.png)](/img/multigpu/paper-distserve-goodput.png)
>
> **What it says:** two GPUs for prefill and one for decoding serve "an overall goodput of 10 rps, or equally 3.3 rps per GPU, which is 2.1x higher than existing systems".
>
> **What it means:** this is the ideal sum from above. The system in this example ran each prompt whole. Cutting prompts into slices was already known (SARATHI, 2023), and it matters for the simulation below.
>
> [Read Section 1](https://arxiv.org/pdf/2401.09670#page=2)

> [!PAPER] Patel et al., Splitwise · Section IV-C · page 7
> [![Splitwise: The time required for the transfer depends on the size of the KV cache and on the bandwidth of the interconnect between the prompt and the token machines. Even when using fast InfiniBand links, the transfer overhead for large prompt sizes could become a significant fraction of the TBT. In Splitwise, we optimize the KV-cache transfer by overlapping it with the computation in the prompt phase. As each layer in the LLM gets calculated in the prompt machine, the KV cache corresponding to that layer is also generated. At the end of each layer, we trigger an asynchronous transfer of the KV-cache for that layer while the prompt computation continues to the next layer.](/img/multigpu/paper-splitwise-layerwise.png)](/img/multigpu/paper-splitwise-layerwise.png)
>
> **What it says:** "At the end of each layer, we trigger an asynchronous transfer of the KV-cache for that layer while the prompt computation continues to the next layer."
>
> **What it means:** almost all of the trip happens while the prefill GPU is busy anyway.
>
> [Read Section IV-C](https://arxiv.org/pdf/2311.18677#page=7)

DistServe works out one example, and the formula above reproduces it. OPT-66B has 64 layers and full attention of width 9,216. One token takes $$2\times64\times9{,}216\times2 = 2{,}359{,}296$$ bytes, and 512 tokens take **1.125 GiB**. At 10 requests per second that is 90 Gibit/s.

> [!PAPER] Zhong et al., DistServe · Section 3.3 · page 6
> [![DistServe: Communication overhead. Transferring KV caches from prefill to decoding instances incurs notable overheads. For example, the KV cache size of a single 512-token request on OPT-66B is approximately 1.13GB. Assuming an average arrival rate of 10 rps, we need to transfer 11.3GB data per second, or equivalently 90Gbps bandwidth to render the overhead invisible. While many modern GPU clusters for LLMs are equipped with InfiniBand (e.g., 800 Gbps), in cases where cross-node bandwidth is limited, DistServe relies on the commonly available intra-node NVLINK, where the peak bandwidth between A100 GPUs is 600 GB/s, again rendering the transmission overhead negligible.](/img/multigpu/paper-distserve-kv.png)](/img/multigpu/paper-distserve-kv.png)
>
> **What it says:** "approximately 1.13GB" for one request, and "90Gbps bandwidth to render the overhead invisible".
>
> **What it means:** these are the same numbers, counted in powers of two. In the units of a network that is 97 Gb/s, so even a 100 Gb/s Ethernet link would be full. InfiniBand at 400 Gb/s or NVLink can carry it.
>
> [Read Section 3.3](https://arxiv.org/pdf/2401.09670#page=6)

Splitwise measured the effect on real hardware:

> [!PAPER] Patel et al., Splitwise · Section VI-A · page 9
> [![Splitwise: End-to-end impact. The latency impact of serially transferring the KV-cache grows up to 3% of the E2E with large prompts. However, Splitwise only incurs 0.8% of E2E. In a user-facing inference, the only visible impact of KV-cache transfer overhead is the latency for the second token. Splitwise adds a 16.5% latency to the second token, as compared to the 64% overhead from a serialized transfer. Overall, the transfer impact in Splitwise is hardly perceivable even in a user-facing inference.](/img/multigpu/paper-splitwise-result.png)](/img/multigpu/paper-splitwise-result.png)
>
> **What it says:** sending at the end costs up to 3% of the whole response time for large prompts, and sending layer by layer costs 0.8%. The second token comes 16.5% later, against 64% for sending at the end.
>
> [Read Section VI-A](https://arxiv.org/pdf/2311.18677#page=9)

For DeepSeek-V3 the script uses the simple formula for attention and gives 42.0 ms of prefill. Its heads are wider than that formula assumes: 128 heads with 192 numbers for queries and keys and 128 for values. The figure above uses these sizes and shows 48.9 ms.

[![Terminal output of kv_transfer.py. The DistServe check gives 1.125 GiB and 90 Gibit/s. For three models it lists KV size, prefill time and transfer time at 1,024, 8,192 and 32,768 tokens. The links are NVLink, eight 400G cards, one 400G card and 100G Ethernet. The last table gives the extra delay before the second token, sending at the end or layer by layer.](/img/multigpu/kv_transfer-run.png)](/img/multigpu/kv_transfer-run.png)

</details>

### Mooncake: build the system around the KV cache

Moonshot AI's **Mooncake**, the platform behind the Kimi assistant, goes one step further. If the caches travel anyway, make them the centre of the system. Mooncake keeps them in a pool in the spare CPU memory and on the SSDs of the cluster. It chooses the prefill GPU with the shortest expected wait for the first token. A GPU that already has a part of the prompt has less to read, but a long queue can cancel that.

So disaggregation and prefix caching (Parts [3](llm-inference-3-vllm.md) and [5](llm-inference-5-sglang-vs-vllm.md)) become one thing. The paper reports up to 525% more throughput in simulated long-context cases, and 75% more requests under real Kimi traffic.

<details>
<summary>Mooncake's architecture picture</summary>

> [!PAPER] Qin et al., Mooncake · Figure 1 · page 2
> [![Mooncake Figure 1, Mooncake Architecture: a KVCache-centric Conductor with a cache-aware prefill scheduler, a KVCache balance scheduler and a load-balance decoding scheduler; a prefill pool of instances with chunked prefill and paged KV cache in GPU memory; a distributed KVCache pool in CPU memory, DRAM and SSD connected by RDMA; and a decoding pool. The prefill stage optimises for maximum cache reuse subject to the TTFT SLO and MFU; the decoding stage optimises for maximum throughput subject to the TBT SLO.](/img/multigpu/paper-mooncake-fig1.png)](/img/multigpu/paper-mooncake-fig1.png)
>
> **What it says:** a global scheduler called Conductor chooses the prefill instance, the KV cache pool and the decode instance for each request. The pools are connected by RDMA.
>
> [Read the paper](https://arxiv.org/abs/2407.00079)

</details>

### A simulation: when is it worth it?

Engines have improved since those papers, mostly with chunked prefill. So `disagg_sim.py` compares the options on equal hardware: **4 H100s that serve Llama 3.1 8B**. One iteration of a GPU costs

$$
t_{\text{iter}} = \max\!\left(\frac{W + V}{0.7\,B_{\text{HBM}}},\ \frac{\text{FLOPs}}{0.5\,F}\right) + 1\ \text{ms}
$$

$$W$$ is the 16 GB of weights and $$V$$ the KV cache of all running conversations. FLOPs is the arithmetic for every token in the iteration. The 70%, the 50% and the 1 ms are assumptions. For 32 conversations of 2,000 tokens, $$V$$ is 8.4 GB, so the step takes 24.4 GB ÷ 2.345 TB/s + 1 ms = 11.4 ms.

The chat workload has prompts of 1,000 to 3,000 tokens and answers of 100 to 400. The long workload has prompts of 8,000 to 16,000 and answers of 50 to 200. I tried a list of request rates, for 120 simulated seconds each. Goodput is the highest rate I tried at which at least 90% of the requests meet both limits. The second limit is on the average time per token of one request (TPOT):

$$
\text{TPOT} = \frac{t_{\text{last}} - t_{\text{first}}}{O - 1}
$$

$$t_{\text{first}}$$ and $$t_{\text{last}}$$ are the times of the first and the last token, and $$O$$ is the number of tokens in the answer. An answer of 101 tokens that takes 1.2 s after its first token has a TPOT of 12 ms. Single gaps can be longer. The three pairs of limits are:

- **relaxed:** first token in 1 s, then 40 ms per token;
- **fast first token:** 0.5 s, then 15 ms;
- **fast streaming:** 1 s, then 12 ms.

{{FIG:goodput|Simulated share of requests that meet both limits, on 4 GPUs. Such a pair of limits is called an SLO, a service-level objective. The dots mark the last rate I tried where at least 90% pass. That rate is the goodput.}}

The simulated goodput of the four GPUs together, in requests per second. First the chat workload:

| Chat | Relaxed | Fast first token | Fast streaming |
|---|---|---|---|
| Shared, prefill first | 30 | 16 | 10 |
| Shared, chunked | **48** | **28** | 18 |
| Split, 1 + 3 | 12 | 10 | 12 |
| Split, 2 + 2 | 28 | 26 | **20** |
| Split, 3 + 1 | 26 | 14 | 8 |

Then the long prompts. (No layout gives them a fast first token, because one 12,000-token prompt alone takes about half a second to read.)

| Long prompts | Relaxed | Fast streaming |
|---|---|---|
| Shared, prefill first | 4 | 1 |
| Shared, chunked | **6** | 2 |
| Split, 1 + 3 | 1 | 1 |
| Split, 2 + 2 | 3 | **3** |
| Split, 3 + 1 | 5 | 2 |

"1 + 3" means one prefill GPU and three decode GPUs.

- **Splitting removes the freezes.** For chat at 16 requests per second, the longest 1% of the gaps between tokens start at 99 ms with prefill first. With chunked prefill it is 19 ms, and with 2 + 2 it is 12 ms.
- **On four GPUs, chunked prefill usually serves more.** A split of 4 GPUs is always a little wrong for the traffic, and one side waits. Chunked prefill uses every GPU for whatever work there is.
- **Splitting wins when the streaming must be fast.** With an average limit of 12 ms per token, 2 + 2 serves 20 chat requests per second against 18, and 3 long ones against 2.
- **The ratio decides.** The same four GPUs serve 12, 28 or 26 relaxed chat requests, depending only on the split.

The win on long prompts is a narrow one. At 3 long requests per second, 2 + 2 passes 328 of 360 requests, and it needs 324. Chunked prefill passes 310. So try several samples of your own traffic before you buy hardware.

vLLM's documentation agrees: "Disaggregated prefill DOES NOT improve throughput". Its reasons are separate control of the first token and the later ones, and of the slowest gaps. At a larger scale some teams do report more throughput. The [llm-d project](https://github.com/llm-d/llm-d) lists results from 10–30% up to 70% higher, on clusters of newer GPUs.

So split the two phases when:

- prompts are long, and the streaming must be fast;
- you have enough GPUs to choose the ratio finely;
- the phases need different layouts, like DeepSeek's EP32 and EP144;
- the network is fast enough for the KV cache.

For one or two servers of a mid-sized model, chunked prefill on every GPU is simpler, and often better.

<details>
<summary>The core of the simulator, its output, and vLLM's documentation page</summary>

```python
def iter_time(decode_reqs, prefill_tokens, extra_flops=0.0):
    kv = sum(r['ctx'] for r in decode_reqs) * KV_TOK          # every running sequence's cache is read
    toks = len(decode_reqs) + prefill_tokens
    return max((W_BYTES + kv) / HBM, (2 * P * toks + extra_flops) / PEAK) + OVH
```

A **prefill-first** GPU runs a whole prompt whenever one is waiting, and everyone who is decoding waits. A **chunked** GPU adds up to 512 prompt tokens to every decode iteration. A **prefill** GPU only reads, and the request reaches the least busy decode GPU after $$T \times 128\ \text{KiB} / 450\ \text{GB/s}$$.

[![Terminal output of disagg_sim.py, for the chat and long workloads. It gives the goodput of each layout under three SLOs. The script calls them loose (relaxed here), tight (fast first token) and strict (fast streaming). For several request rates it also gives the p90 of TTFT and TPOT, the p99 gap between tokens, and SLO attainment.](/img/multigpu/disagg_sim-run.png)](/img/multigpu/disagg_sim-run.png)

> [!PAPER] vLLM documentation · Disaggregated Prefilling (experimental) · Why disaggregated prefilling?
> [![vLLM docs: Why disaggregated prefilling? Two main reasons. Tuning time-to-first-token and inter-token-latency separately: disaggregated prefilling puts prefill and decode phase of LLM inference inside different vLLM instances, which gives you the flexibility to assign different parallel strategies (e.g. tp and pp) to tune TTFT without affecting ITL, or to tune ITL without affecting TTFT. Controlling tail ITL: without disaggregated prefilling, vLLM may insert some prefill jobs during the decoding of one request, which results in higher tail latency; chunked prefill with a proper chunk size also can achieve the same goal, but in practice it is hard to figure out the correct chunk size value. Note: Disaggregated prefill DOES NOT improve throughput.](/img/multigpu/vllm-disagg-doc.png)](/img/multigpu/vllm-disagg-doc.png)
>
> **What it says:** the two reasons are "Tuning time-to-first-token (TTFT) and inter-token-latency (ITL) separately" and "Controlling tail ITL".
>
> [Read the page](https://docs.vllm.ai/en/latest/features/disagg_prefill/)

</details>

## Real systems today

Everything above is a flag in the open-source engines. I checked these against the documentation on 31 December 2026. Flags change between releases, so check the pages for your version.

### vLLM and SGLang

| Idea | vLLM | SGLang |
|---|---|---|
| Tensor parallel | `--tensor-parallel-size 8` | `--tp-size 8` |
| Pipeline parallel | `--pipeline-parallel-size 2` | `--pp-size 2` |
| Copies, or data-parallel attention | `--data-parallel-size 8` | `--dp-size` for copies, `--attn-dp-size` for attention groups |
| Expert parallel | `--enable-expert-parallel` (EP = TP × DP, without context parallelism) | `--ep-size` |
| All-to-all method | `--all2all-backend`, default `auto` | `--moe-a2a-backend`, for example `deepep` |
| Move experts by load | `--enable-eplb` | `--enable-eplb` |
| Room for copies, here 8 | `--eplb-config '{"num_redundant_experts":8}'` | `--ep-num-redundant-experts 8` |
| Split prefill and decode | `--kv-transfer-config`, marked experimental | `--disaggregation-mode prefill` or `decode` |

In vLLM the rows about experts build on each other. `--enable-eplb` needs `--enable-expert-parallel` and a group of more than one GPU. It then moves experts by load. The row below it sets the number of extra places for copies.

vLLM's guide gives the rules of this page in the same order: one GPU, then TP inside a node, then PP across nodes. On GPUs without NVLink, "frequent tensor parallel collectives can be expensive", so compare TP and PP at your own load.

```bash
# Llama 3.1 70B on one 8-GPU node
vllm serve meta-llama/Llama-3.1-70B-Instruct --tensor-parallel-size 8

# A model too big for one node: TP inside each of 2 nodes, PP across them (after joining the nodes as the docs describe)
vllm serve <model> --tensor-parallel-size 8 --pipeline-parallel-size 2

# DeepSeek-V3 on one node of 8 H200s (141 GB each): attention copied 8 ways, experts spread over 8 GPUs
vllm serve deepseek-ai/DeepSeek-V3-0324 --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel
```

In SGLang, split prefill and decode is three commands, each in its own terminal, with one GPU for each phase. This example moves the cache with Mooncake, the default. It needs a working RDMA network card, so put the name of yours in place of `mlx5_roce0`:

```bash
sglang serve --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode prefill --port 30000 --disaggregation-ib-device mlx5_roce0
sglang serve --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode decode --port 30001 --base-gpu-id 1 --disaggregation-ib-device mlx5_roce0
sgl-router --model-id meta-llama/Llama-3.1-8B-Instruct --no-tokenizer \
  --worker-urls http://127.0.0.1:30000 http://127.0.0.1:30001 --host 0.0.0.0 --port 8000
```

The router (`pip install sgl-router`) sends each request to a prefill server, and the decode server takes the KV cache over RDMA. Wait until `http://127.0.0.1:8000/readiness` returns HTTP 200 before you send requests.

<details>
<summary>Two vLLM documentation pages, as they were in October 2026</summary>

> [!PAPER] vLLM documentation · Parallelism and Scaling
> [![vLLM docs: To choose a distributed inference strategy for a single-model replica: Single GPU (no distributed inference) if the model fits on a single GPU. Single-node multi-GPU using tensor parallel inference if the model is too large for a single GPU but fits on a single node with multiple GPUs, for example tensor_parallel_size=4 on a node with 4 GPUs. Multi-node multi-GPU using tensor parallel and pipeline parallel inference if the model is too large for a single node: set tensor_parallel_size to the number of GPUs per node and pipeline_parallel_size to the number of nodes, for example 8 and 2 for 2 nodes with 8 GPUs. Edge case: if the GPUs on the node do not have NVLINK interconnect (e.g. L40S), leverage pipeline parallelism instead of tensor parallelism for higher throughput and lower communication overhead.](/img/multigpu/vllm-parallelism-doc.png)](/img/multigpu/vllm-parallelism-doc.png)
>
> **What it says:** one GPU if the model fits, TP inside a node, and TP with PP across nodes. The "edge case" recommends PP on GPUs without NVLink. The current page is more careful, and asks you to compare both.
>
> [Read the page](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)

The all-to-all methods in vLLM. Since then a new default, `auto`, picks a method for your hardware:

[![vLLM docs, the communication backends for expert parallelism, selected with the all2all-backend option. The default is allgather_reducescatter, for general use. For multi-node prefill there is deepep_high_throughput, for prefill-dominated workloads. For multi-node decode there is deepep_low_latency, with CUDA graph support, for low-latency workloads.](/img/multigpu/vllm-ep-doc.png)](/img/multigpu/vllm-ep-doc.png)

</details>

### The orchestration layer: Dynamo and llm-d

In a cluster, something must know where each KV cache is, move it between machines, and give more GPUs to the phase that needs them. Two open-source projects do this around the engines:

- **[NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo)** is an "orchestration layer above inference engines" such as SGLang, TensorRT-LLM and vLLM. It scales the prefill and decode groups separately. It prefers a GPU that already has the KV cache of a request, if that GPU is not too busy. Its transfer library, [NIXL](https://github.com/ai-dynamo/nixl), also works inside vLLM and SGLang.
- **[llm-d](https://github.com/llm-d/llm-d)** does the same job on Kubernetes. Its [tested recipes](https://llm-d.ai/docs/well-lit-paths) cover cache-aware routing, split prefill and decode, and wide expert parallelism.

Neither replaces the parallelism inside an engine. They decide which engine gets a request and where its cache goes, like the routing in [Part 6](llm-inference-6-serving-in-production.md).

## Summary

> [!TAKEAWAYS]
> - More GPUs help in two ways: the model fits, and more memory bandwidth works on each token. The 70B step limit falls from **20.7 ms** on 2 H100s to **5.2 ms** on 8.
> - A message costs $$\alpha + n/\beta$$. Small messages are almost all fixed cost, so **count the messages first**.
> - **Tensor parallelism** cuts every layer and costs two all-reduces per layer. On 70B that is 160 stops per token, 23% of a TP=8 step for one user. Keep it inside one server.
> - **Pipeline parallelism** cuts between layers and hardly talks. It does not make one token faster. But 405B on two servers has room for **twice as many conversations** as with ordinary TP=16, which stores the KV cache twice.
> - A ring all-reduce needs $$2(p-1)$$ steps. Two-step versions cut the waiting about **7 times** on 8 GPUs.
> - **Expert parallelism** keeps experts whole and moves the tokens. Real routing makes the busiest GPU **1.3 to 6.8 times** as busy as the average. Copy the popular experts.
> - **Disaggregation** gives prefill and decode their own GPUs and moves the KV cache. For a long 70B prompt that is 2.5 GiB, with 0.67 ms of visible wait instead of 54. It pays when the streaming must be fast and the cluster is large, not by default.

**Next:** [Part 8](llm-inference-8-vllm-on-colab.md) starts a real vLLM server on a free GPU, and adds users until it breaks.

<details>
<summary>Run the code yourself</summary>

All the code is in [`code/multigpu`](https://github.com/ishwar6/ishwar-books/tree/main/code/multigpu). Nothing needs an NVIDIA GPU.

```bash
python code/multigpu/memory_math.py     # memory and the lowest step time
python code/multigpu/tp_demo.py         # split MLP, 2-process Qwen2.5-0.5B, all-reduce timings
python code/multigpu/measure_mps.py     # slice timings (needs an Apple GPU; edit dev for CUDA)
python code/multigpu/collectives.py     # ring trace, collectives, cost tables, MoE bytes
python code/multigpu/layout_model.py    # layouts for 70B and 405B
python code/multigpu/two_servers.py     # 405B on two servers, the table above
python code/multigpu/page_math.py       # the small sums: the opening, the refinements for 405B, the overlap
python code/multigpu/moe_routing.py     # records OLMoE routing (14 GB download), then simulates EP
python code/multigpu/kv_transfer.py     # KV transfer arithmetic
python code/multigpu/disagg_sim.py      # shared vs split goodput
```

On a machine with two or more NVIDIA GPUs, change the backend in `tp_demo.py` from `gloo` to `nccl`. Call `torch.cuda.set_device(local_rank)` in each process, and put its tensors on that GPU. Run each operation a few times first. Then call `torch.cuda.synchronize(local_rank)` before you start the clock and before you stop it.

Part C measures whole all-reduces, not single messages. For a ring, divide the fitted fixed part by $$2(p-1)$$ to get $$\alpha$$, and multiply the fitted bandwidth by $$2(p-1)/p$$ to get $$\beta$$.

</details>

## References

**Papers**

1. M. Shoeybi et al. [*Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*](https://arxiv.org/abs/1909.08053). arXiv 1909.08053, 2019.
2. Y. Huang et al. [*GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism*](https://arxiv.org/abs/1811.06965). NeurIPS 2019.
3. R. Pope et al. [*Efficiently Scaling Transformer Inference*](https://arxiv.org/abs/2211.05102). MLSys 2023.
4. Llama Team, AI @ Meta. [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783). 2024. Section 6, Inference.
5. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024. Sections 3.2.2 and 3.4.
6. N. Shazeer et al. [*Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*](https://arxiv.org/abs/1701.06538). ICLR 2017.
7. D. Lepikhin et al. [*GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*](https://arxiv.org/abs/2006.16668). 2020.
8. P. Patel et al. [*Splitwise: Efficient Generative LLM Inference Using Phase Splitting*](https://arxiv.org/abs/2311.18677). ISCA 2024.
9. Y. Zhong et al. [*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*](https://arxiv.org/abs/2401.09670). OSDI 2024.
10. R. Qin et al. [*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*](https://arxiv.org/abs/2407.00079). 2024.
11. A. Agrawal et al. [*SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills*](https://arxiv.org/abs/2308.16369). 2023.
12. N. Muennighoff et al. [*OLMoE: Open Mixture-of-Experts Language Models*](https://arxiv.org/abs/2409.02060). 2024. The model used for the routing experiment: [OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924).

**Documentation, specifications and engineering posts**

13. NVIDIA. [H100](https://www.nvidia.com/en-us/data-center/h100/), [H200](https://www.nvidia.com/en-us/data-center/h200/), [NVLink and NVLink Switch](https://www.nvidia.com/en-us/data-center/nvlink/), [DGX H100 user guide](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html), [InfiniBand adapters (ConnectX-7)](https://www.nvidia.com/en-us/networking/infiniband-adapters/).
14. NVIDIA. [*3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot*](https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/). Technical blog, November 2024.
15. NVIDIA. [nccl-tests performance notes](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) (algorithm and bus bandwidth).
16. vLLM. [Parallelism and Scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/), [Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/), [Context Parallel Deployment](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/), [Disaggregated Prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/).
17. SGLang. [Server Arguments](https://docs.sglang.io/docs/advanced_features/server_arguments), [PD Disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation).
18. DeepSeek. [DeepEP](https://github.com/deepseek-ai/DeepEP) (performance tables in the [v1.2.1 README](https://github.com/deepseek-ai/DeepEP/tree/v1.2.1)); [DeepSeek-V3/R1 inference system overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md), February 2025.
19. [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) and [documentation](https://docs.nvidia.com/dynamo/); [llm-d](https://github.com/llm-d/llm-d) and its [well-lit paths](https://llm-d.ai/docs/well-lit-paths).

**Companion results**

20. [Memory arithmetic](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/memory_math.json), [tensor-parallel demo](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/tp_demo.json), [shard timings](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/measure_mps.json), [collectives](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/collectives.json), [layouts](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/layout_model.json), [MoE routing](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/moe_routing.json), [KV transfer](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/kv_transfer.json), [disaggregation](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/disagg_sim.json), [two servers](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/two_servers.json), [small sums](https://github.com/ishwar6/ishwar-books/blob/main/code/multigpu/results/page_math.json).
