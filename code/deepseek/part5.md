---
title: "Sparse Attention in DeepSeek: NSA, DSA and V3.2"
description: "How DeepSeek stopped each new token from reading the whole conversation: a small scorer, the best 2,048 tokens, and the two equations worked by hand."
date: 2026-11-10
tags: [deepseek, sparse-attention, long-context, attention, inference]
series: "DeepSeek, From the Ground Up"
series_part: 5
motif: grid
accent: "#5fb3a1"
---

On 29 September 2025, DeepSeek released a model called V3.2-Exp and announced "API prices cut by 50%+". Output tokens went from $1.68 to $0.42 per million. The experts were the same as before, and so was the size class: about 671 billion parameters.

The only change to the architecture was in one place: how each new token looks back at the tokens before it.

That change is called **DeepSeek Sparse Attention**, or DSA. It grew out of a research paper from February 2025, **Native Sparse Attention** (NSA). Both answer one question. When a model has read 128,000 tokens, which of them does the next token really need to look at?

{{SK:d5_map|The path of this page and the two after it. This page covers stops 1 to 4. Stop 5 and the training of the indexer are the next page. The other three boxes are the page after that.}}

> [!TIP] The whole idea in one minute
> In normal attention, every new token compares itself with every earlier token. At 128K tokens of context, that is 128K comparisons per token, per layer. DSA adds a very small scorer, the **lightning indexer**, in front of the attention. It gives every earlier token a quick score and keeps only the best 2,048. The big attention then reads only those 2,048.
>
> The scorer still looks at everything. But per token pair it is 17 times cheaper than the attention it guards during decode, and it runs in 8-bit numbers. DeepSeek's measured cost per token at 128K fell by about 3.6 times for reading the prompt and about 8.6 times for writing the answer. The scorer keeps its own small record of every token. So at the same number format, the stored conversation is 20% larger, not smaller.

This page builds on two earlier pages. [Attention, Part 3](attention-3-sliding-window-sparse.md) explains sparse attention in general: windows, mixed layers and a first look at DSA. [The page on the V3 architecture](deepseek-2-the-v3-architecture.md) explains the MLA cache. This page explains DeepSeek's own design and works its two equations by hand. [The maths page](deepseek-10-the-maths-from-zero.md) builds the same equations from zero.

## Why attention gets expensive at long context

A model that answers a question works in two phases. First it reads the whole prompt in one pass. Then it writes the answer, one token at a time. The first phase is **prefill** and the second is **decode** ([LLM Inference, Part 1](llm-inference-1-prefill-and-decode.md) explains both).

In attention, each token makes a **query**. It compares the query with the **key** of every earlier token, and each comparison gives a score. A softmax turns the scores into weights that add up to 1. The weights then mix the **values** of the earlier tokens into one output. So the work grows with the number of (query, key) pairs.

### Prefill: the pairs grow with the square

Think of a meeting where each new person shakes hands with everyone who is already in the room, and with themselves. The tenth person makes ten handshakes. The room does not get a little busier with each guest: every guest costs more than the one before.

Count the pairs in a prompt of 4 tokens. Token 1 looks at 1 token (itself), token 2 at 2, token 3 at 3, token 4 at 4. That is 1 + 2 + 3 + 4 = 10 pairs. For a prompt of $$L$$ tokens the count is:

$$
P(L) = 1 + 2 + \dots + L = \frac{L\,(L+1)}{2}
$$

Here $$P(L)$$ is the number of (query, key) pairs and $$L$$ is the prompt length in tokens. For $$L = 4$$ it gives $$4 \times 5 / 2 = 10$$, as counted. For $$L = 8$$ it gives $$8 \times 9 / 2 = 36$$: twice the tokens, about four times the pairs.

Now the real length. For $$L = 131{,}072$$ (128K) it gives $$131{,}072 \times 131{,}073 / 2 = 8{,}590{,}000{,}128$$, about 8.6 billion pairs, in every layer. This is the **quadratic** cost of prefill.

### Decode: every new token reads the whole cache

Decode looks cheaper at first. One new token at position $$L$$ makes one query and compares it with $$L$$ keys. That is linear in $$L$$, not quadratic. But it happens for every token of the answer, and each comparison needs the earlier tokens' records from memory.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §3.1 · page 5
> [![The paragraph on arithmetic intensity, with auto-regressive decoding becomes memory-bandwidth constrained and requiring loading the entire key-value cache highlighted](/img/deepseek/papers/p5-nsa-decode-memory.png)](/img/deepseek/papers/p5-nsa-decode-memory.png)
>
> **What it says:** in training and prefill, attention has high arithmetic intensity and is compute-bound. In contrast, "auto-regressive decoding becomes memory-bandwidth constrained" because it makes one token per pass "while requiring loading the entire key-value cache".
>
> **What it means:**
>
> Think of a cook who reads a recipe book. In prefill, the cook reads one page and makes a hundred dishes from it, so the cooking is the slow part. In decode, the cook reads the whole book to make one dish. Now the reading is the slow part, and a faster stove does not help.
>
> So the two phases need different fixes. Prefill needs fewer multiplications. Decode needs fewer bytes read from memory. A good sparse attention must cut both. The NSA paper makes this point because many earlier methods cut only one of them.

> [!DEFINITION] Arithmetic intensity, compute-bound, memory-bound
> **Arithmetic intensity** is the number of arithmetic operations a program does per byte it moves to or from memory. When it is high, the chip's arithmetic units are the limit: the work is **compute-bound**. When it is low, the memory bus is the limit: the work is **memory-bound**.

### The real numbers for DeepSeek-V3

Now put in V3's real sizes. V3 uses **Multi-head Latent Attention** (MLA, see [the V3 architecture](deepseek-2-the-v3-architecture.md)). MLA does not store full keys and values per head. It stores one small **latent** vector per token per layer. The latent has 512 numbers, plus a 64-number key part that carries position (the RoPE key). All 128 query heads read that same 576-number entry.

MLA can run in two forms, and the DeepSeek-V3.2 paper draws them side by side.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · Appendix A, Figure 7 · page 20
> [![Figure 7 of the DeepSeek-V3.2 paper: the MHA mode of MLA on the left with per-head keys and values rebuilt from the latent, the MQA mode on the right with one shared latent and key, and the caption sentence MHA mode is used for training and prefilling, while the MQA mode is used for decoding highlighted](/img/deepseek/papers/p5-v32-mla-modes.png)](/img/deepseek/papers/p5-v32-mla-modes.png)
>
> **What it says:** MLA has an MHA mode and an MQA mode. For DeepSeek-V3.1-Terminus, "the MHA mode is used for training and prefilling, while the MQA mode is used for decoding."
>
> **What it means:**
>
> In **MHA mode** (left), the model rebuilds a full key and value for each of the 128 heads from the cached latent. A key has 192 numbers and a value 128. That costs work up front, but each comparison is then small. In **MQA mode** (right), it does the reverse. It folds the rebuilding matrices into the query and the output, so every head compares directly against the one 576-number latent. No per-head keys are ever made.
>
> Prefill handles many queries at once, so rebuilding keys once and reusing them is cheap: MHA mode wins. Decode has one query per step, so rebuilding a full set of keys for one query is waste: MQA mode wins. Keep this split in mind. DSA chooses MQA mode on purpose, and that choice explains a kink in DeepSeek's cost curves later.

> [!DEFINITION] MQA (multi-query attention)
> An attention layout where many query heads share one key and one value per token. The cache is small, and one memory read serves all heads. [Attention, Part 2](attention-2-mqa-gqa-mla.md) covers MQA, GQA and MLA.

How much arithmetic is one (query, key) pair? We count **multiply-adds**: one multiplication and one addition, the unit step of a dot product. Per pair and per layer, the two forms cost:

$$
c_{\text{MQA}} = 128 \times (576 + 512) = 139{,}264
\qquad
c_{\text{MHA}} = 128 \times (192 + 128) = 40{,}960
$$

Read the first one left to right. There are 128 heads. Each head takes a dot product of 576 numbers for the score. Then it adds the 512-number latent, scaled by its weight, into its output. The second one is the same with 192-number keys and 128-number values.

A check with small numbers: 2 heads, a key of 3 numbers and a value of 2 numbers cost $$2 \times (3 + 2) = 10$$ multiply-adds per pair.

For one new token at position $$L$$, the decode cost of attention over all 61 layers is then:

$$
F_{\text{decode}}(L) = 2 \times 61 \times 139{,}264 \times L
$$

$$F_{\text{decode}}$$ is in FLOPs (floating-point operations). The 2 turns one multiply-add into two FLOPs, and 61 is the number of layers. $$L$$ is the number of tokens that the new token can see, itself included. For $$L = 1$$ this is $$2 \times 61 \times 139{,}264 = 16{,}990{,}208$$, about 17 million FLOPs.

At $$L = 131{,}072$$ it is about 2,227 billion FLOPs. Compare it with the rest of the model. V3 activates about 37 billion parameters per token, and each costs about 2 FLOPs. So the experts and projections cost about 74 billion FLOPs. Our calculator (`part5_cost.py`) prints both:

```text
DECODE: one new token at position L, whole model (61 layers), attention core only
       L  dense GFLOP   DSA idx  DSA main   DSA tot dense/DSA  weights attn/weights
   8,192        139.2       8.2      34.8      43.0      3.2x       74         1.9x
  16,384        278.4      16.4      34.8      51.2      5.4x       74         3.8x
  32,768        556.7      32.7      34.8      67.5      8.2x       74         7.5x
  65,536      1,113.5      65.5      34.8     100.3     11.1x       74        15.0x
 131,072      2,226.9     131.0      34.8     165.8     13.4x       74        30.1x
Dense attention FLOPs equal the 2 x 37B weight FLOPs at L = 4,355 tokens
```

Look at the last column. At 8K tokens of context, dense attention already costs 1.9 times the whole rest of the model. At 128K it costs 30 times more. The mixture of experts made V3 cheap per token, but at long context attention eats that saving many times over. Above about 4,400 tokens, attention is the bigger bill.

The "DSA tot" column is where this page is going: 166 billion FLOPs at 128K, not 2,227 billion.

{{SK:d5_bars|In short: at 128K tokens, full attention costs 30 times the rest of the model for each new token. With DSA the attention costs 166 billion FLOPs, 13.4 times less.}}

{{FIG:decode_flops|Attention FLOPs for one new token of DeepSeek-V3, by context length (our calculator, attention core only). Dense MLA doubles each time the context doubles (the axis below is a log scale); DSA grows much more slowly; the expert and projection FLOPs stay at about 74 billion.}}

### The bytes matter even more in decode

FLOPs are only half of the decode story. Each new token must also read the cache of every earlier token from memory. For V3.2, DeepSeek's FlashMLA kernels store the cache in FP8, 8-bit floating-point numbers ([the page on training V3](deepseek-3-training-v3.md) explains FP8). In that layout one token's entry is 656 bytes per layer. The older dense kernel read plain BF16, with 2 bytes per number: 1,152 bytes. The table shows dense attention in both formats, so that DSA has a fair partner.

```text
DECODE: cache bytes read for one new token of one sequence (61 layers)
       L  dense FP8 MB  dense BF16 MB  DSA idx MB  DSA main MB  DSA tot MB dense/DSA
   8,192         327.8          575.7        66.0         82.0       147.9      2.2x
  16,384         655.6        1,151.3       131.9         82.0       213.9      3.1x
  32,768       1,311.2        2,302.7       263.8         82.0       345.8      3.8x
  65,536       2,622.5        4,605.3       527.7         82.0       609.6      4.3x
 131,072       5,245.0        9,210.7     1,055.4         82.0     1,137.3      4.6x
At 128K on one H200 (4.8 TB/s): reading the dense FP8 cache takes 1.09 ms per new token, the DSA reads 0.24 ms (one sequence, before any batching)
```

At 128K, one new token of one conversation reads 5.2 GB of cache in FP8, and 9.2 GB in BF16. On an H200, whose memory delivers 4.8 TB per second, 5.2 GB is about 1.1 ms of pure reading per token. A server decodes many conversations in one step, and each one brings its own cache. The weights are read once per step and shared by the whole batch, but the caches are not shared.

The 1.1 ms is a lower limit that comes from the memory alone. Whether memory or arithmetic sets the real speed depends on the batch and on the kernel. FlashMLA's own notes describe both cases.

{{FIG:decode_bytes|Cache bytes read for one new token of one sequence, by context length (our calculator). The dense lines grow in proportion to the context. DSA still grows, because the indexer reads a small key for every token, but about 4.6 times more slowly at 128K.}}

## The way out: most of the weight lands on a few tokens

Attention weights are not spread evenly. In a long document, a token often puts most of its weight on a few places. These are often the last few words, a name mentioned earlier, or the question at the top. The other tokens get tiny weights. If the model knew in advance which tokens matter, it could skip the rest. That is **sparse attention**: each query computes scores against only a part of the earlier tokens.

This is a pattern, not a law. It changes with the task, the layer and the head. A task that adds up facts from many places has less of it.

The hard part is the "in advance". To know which tokens get large weights, you normally have to compute all the scores, and that is the cost you wanted to avoid. [Attention, Part 3](attention-3-sliding-window-sparse.md) walks through the general answers. The picture shows four of them on 16 tokens.

{{FIG:patterns|Which (query, key) pairs get computed in four kinds of attention on 16 tokens. Dense computes every pair. A sliding window keeps the last few tokens. NSA's selection branch picks whole blocks. DSA picks single tokens anywhere.}}

A sliding window is cheap, but a token cannot read anything older than the window directly. Older facts reach it only step by step, through several layers. DeepSeek wanted to reach a fact 100,000 tokens back, so it needed selection that depends on the content.

There is a second trap. A model trained with full attention learns to rely on all its tokens. Cut most of them away after training, and quality drops.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §2.2 · page 4
> [![The paragraph on performance degradation, with top 20% attention can only cover 70% of the total attention scores highlighted](/img/deepseek/papers/p5-nsa-myth.png)](/img/deepseek/papers/p5-nsa-myth.png)
>
> **What it says:** applying sparsity after training "forces models to deviate from their pretrained optimization trajectory". Citing earlier work, the authors note that the "top 20% attention can only cover 70% of the total attention scores".
>
> **What it means:**
>
> Imagine a student who learned to answer exam questions with the whole textbook open. On exam day you give them only the 20% of pages they used most. Then 30% of the weight they used to give falls on pages that are gone, and some of those pages were needed. The model is the same. It was never trained to live with a cut-down view.
>
> The fix is in the paper's title. Train the model with the sparse attention from the start, or at least for a long time. Then the model learns to put its important information where the selection will find it. DeepSeek followed this rule twice: NSA trained a model from scratch, and DSA trained V3.2 for almost a trillion tokens with the selection switched on.

## DeepSeek Sparse Attention in V3.2-Exp

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.1 · page 3
> [![The opening of section 2.1, with the only architectural modification and is the introduction of DeepSeek Sparse Attention (DSA) through continued training highlighted](/img/deepseek/papers/p5-v32-same-arch.png)](/img/deepseek/papers/p5-v32-same-arch.png)
>
> **What it says:** V3.2 uses exactly the same architecture as V3.2-Exp. Compared with V3.1-Terminus, "the only architectural modification" of V3.2 "is the introduction of DeepSeek Sparse Attention (DSA) through continued training."
>
> **What it means:**
>
> This sentence makes V3.2 a clean experiment. The experts, the router, the multi-token prediction module, the tokenizer and the 128K context are all unchanged. So a change in cost should come from attention and from the kernels around it. The configuration files confirm it. The V3.2-Exp demo configuration is the V3.1 one plus three fields: `index_n_heads: 64`, `index_head_dim: 128` and `index_topk: 2048`.

{{FIG:block|Where DSA sits in one of DeepSeek-V3.2's 61 layers. The lightning indexer and top-k selector attach to the MLA attention and tell it which cached entries to read. Everything else is V3.1-Terminus. In the first 3 of the 61 layers the feed-forward block is a plain one, not a mixture of experts.}}

The new weights are small. By our count from the V3.2-Exp reference code, the indexer adds about 14 million weights per layer, about 0.85 billion over 61 layers. That is 0.13% on top of 671 billion. DSA has two parts: the lightning indexer, and the top-k selection that uses its scores.

### Part 1: the lightning indexer

Think of a librarian who cannot read every book for you. The librarian looks at the spine of each book for a moment and gives it a mark. You then read only the books with the best marks. The marks do not have to be exact. They only have to put the right books near the top.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.1 · page 3
> [![Equation 1 of the DeepSeek-V3.2 paper, the index score I as a sum over indexer heads of a weight times ReLU of a query-key dot product, with We choose ReLU as the activation function for throughput consideration and can be implemented in FP8 highlighted](/img/deepseek/papers/p5-v32-indexer.png)](/img/deepseek/papers/p5-v32-indexer.png)
>
> **What it says:** the index score between query token $$h_t$$ and earlier token $$h_s$$ is $$I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \mathrm{ReLU}(q^I_{t,j} \cdot k^I_s)$$. "We choose ReLU as the activation function for throughput consideration." The indexer "has a small number of heads and can be implemented in FP8".
>
> **What it means:**
>
> The indexer is a second, tiny attention that runs next to the real one. It does not mix any values. It only produces a score for each earlier token, to decide who gets in. Its job is ranking, so its scores never need to be exact. They only need to put the right tokens near the top.
>
> Every design choice serves speed. ReLU is a cheap function, unlike the exponentials of a softmax. FP8 numbers take half the space of 16-bit ones, so the same chip can move and multiply more of them each second. And the key $$k^I_s$$ has no head index: each earlier token stores **one** small indexer key, shared by all indexer heads.

> [!DEFINITION] Lightning indexer
> DSA's small scoring network. For each query token it computes one score per earlier token, with a few small FP8 heads and one cached key per earlier token. In V3.2: 64 heads of 128 numbers.

The index score, in full:

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \mathrm{ReLU}\big(q^I_{t,j} \cdot k^I_s\big)
$$

- $$I_{t,s}$$ is the score that query token $$t$$ gives earlier token $$s$$.
- $$H^I$$ is the number of indexer heads (64 in V3.2), and $$j$$ counts them.
- $$q^I_{t,j}$$ is head $$j$$'s query, a vector of 128 numbers made from token $$t$$.
- $$k^I_s$$ is the indexer key of token $$s$$, also 128 numbers, and the same for every head.
- $$q^I_{t,j} \cdot k^I_s$$ is their dot product: multiply the numbers in matching places and add the results.
- $$\mathrm{ReLU}(x)$$ keeps a positive number and turns a negative number into 0.
- $$w^I_{t,j}$$ is one number per head, also made from token $$t$$: how much this query trusts head $$j$$.

**A tiny example by hand.** Take 2 heads and vectors of 2 numbers. The query token makes $$q_1 = (1, 0)$$, $$q_2 = (0, 1)$$ and weights $$w = (2, 1)$$. There are three earlier tokens with keys $$k_A = (3, -1)$$, $$k_B = (-2, 2)$$ and $$k_C = (1, 1)$$.

For token A, head 1 gives $$1 \times 3 + 0 \times (-1) = 3$$ and head 2 gives $$0 \times 3 + 1 \times (-1) = -1$$. ReLU keeps the 3 and turns the -1 into 0. The score is $$2 \times 3 + 1 \times 0 = 6$$. The other two tokens work the same way:

| Token | $$q_1 \cdot k$$ | ReLU | $$q_2 \cdot k$$ | ReLU | $$I = 2 \times \text{ReLU}_1 + 1 \times \text{ReLU}_2$$ |
|---|---|---|---|---|---|
| A | 3 | 3 | -1 | 0 | 6 |
| B | -2 | 0 | 2 | 2 | 2 |
| C | 1 | 1 | 1 | 1 | 3 |

{{SK:d5_votes|In short: each head gives a vote for a token, and ReLU turns a dot product below zero into no vote. Token A gets 6, B gets 2, C gets 3. With k = 2, A and C are kept.}}

Head 1 liked A strongly. Head 2's dot product with A was negative, and ReLU cut it to 0, so it did not count. The weights then decide what each head's vote is worth.

A weight can also be negative, because nothing in the network keeps it above zero. With $$w = (2, -1)$$ the three scores would be 6, -2 and 1. Head 2 would then push B and C down.

**The real thing.** In V3.2 the sum has 64 heads, and each dot product has 128 numbers. So one score costs $$64 \times 128 = 8{,}192$$ multiply-adds. The V3.2-Exp reference code on Hugging Face shows how each piece is built. This is the core of its `Indexer.forward`, unchanged:

```python
q = self.wq_b(qr)                                   # qr: MLA's 1,536-number query latent
q = q.view(bsz, seqlen, self.n_heads, self.head_dim)  # 64 heads x 128
...
k = self.wk(x)                                      # x: the 7,168-number hidden state -> ONE 128-number key
k = self.k_norm(k)
...
q = rotate_activation(q)                            # a Hadamard rotation before 8-bit rounding
k = rotate_activation(k)
q_fp8, q_scale = act_quant(q, block_size, self.scale_fmt)
k_fp8, k_scale = act_quant(k, block_size, self.scale_fmt)
self.k_cache[:bsz, start_pos:end_pos] = k_fp8       # the indexer keeps its own FP8 key cache
...
weights = self.weights_proj(x.float()) * self.n_heads ** -0.5
...
topk_indices = index_score.topk(min(self.index_topk, end_pos), dim=-1)[1]
```

Four details are worth seeing. First, the indexer query is not made from scratch. It reuses MLA's compressed query, so it costs one extra matrix, 1,536 by 8,192 numbers. Second, the key is one 128-number vector per token, with a normalisation, and RoPE on its first 64 numbers (left out above).

Third, both are rotated by a Hadamard transform and then rounded to FP8. Our reading: the rotation spreads large outlier values over all 128 numbers, so 8-bit rounding loses less. Fourth, the indexer keeps its **own** key cache in FP8, next to MLA's cache. That cache comes back on the next page, when we count bytes.

> [!DEFINITION] Hadamard transform
> A fixed rotation of a vector made only of +1 and -1 entries (scaled). It keeps lengths and dot products the same, but mixes every number into every other.

### Part 2: top-k selection, shared by all heads

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.1 · page 3
> [![The fine-grained token selection paragraph, with retrieves only the key-value entries and corresponding to the top-k index scores highlighted](/img/deepseek/papers/p5-v32-topk.png)](/img/deepseek/papers/p5-v32-topk.png)
>
> **What it says:** the "fine-grained token selection mechanism retrieves only the key-value entries $$\{c_s\}$$ corresponding to the top-k index scores." The attention output is then computed between the query token and these selected entries only.
>
> **What it means:**
>
> "Fine-grained" is the contrast with NSA, the earlier research design. NSA picked blocks of 64 neighbours. DSA picks single tokens, anywhere in the past. If the 2,048 most useful tokens are scattered across 100,000, DSA can take exactly those 2,048 and nothing else.
>
> The entries $$c_s$$ are MLA's cached latents, the 576-number records. DSA does not change what is stored for the main attention. It only changes which stored entries get read.

> [!DEFINITION] Top-k selection
> Keep the $$k$$ items with the largest scores and drop the rest. In V3.2, $$k = 2{,}048$$ earlier tokens for each query token (`index_topk` in the configuration file).

With the selection in place, the attention of query token $$t$$ becomes:

$$
u_t = \mathrm{Attn}\big(h_t,\ \{\, c_s \mid I_{t,s} \in \text{Top-}k(I_{t,:}) \,\}\big)
$$

Here $$u_t$$ is the attention output for token $$t$$ and $$h_t$$ is its hidden state. $$I_{t,:}$$ is the list of the scores of all earlier tokens, and $$\text{Top-}k$$ picks its $$k$$ largest. The braces hold the cached entries $$c_s$$ of exactly those tokens. $$\mathrm{Attn}$$ is the normal MLA attention, run over that short list only.

**By hand.** In the example the scores are $$I = (6, 2, 3)$$ for A, B and C. With $$k = 2$$, the two largest are 6 and 3, so the set is $$\{c_A, c_C\}$$. The softmax of the main attention now runs over two entries, not three.

The index scores have now done their job. They only choose; they are not the attention weights. The main attention computes its own scores for the chosen tokens and takes a softmax over them alone. For one head:

$$
a_s = \frac{e^{z_s}}{\sum_{r \in S_t} e^{z_r}}
\qquad
u = \sum_{s \in S_t} a_s\, v_s
$$

$$S_t$$ is the set of chosen tokens, and $$r$$ runs over it. $$z_s$$ is the main attention's own score for token $$s$$, $$a_s$$ is its weight, and $$v_s$$ is its value. Say the head scores A with $$z_A = \ln 3$$ and C with $$z_C = 0$$, and the two values are the numbers 2 and 10. Then $$a_A = 3 / (3 + 1) = 0.75$$ and $$a_C = 0.25$$. The output is $$0.75 \times 2 + 0.25 \times 10 = 4$$. Token B is not in the sum at all.

**The real numbers.** At position 131,072 the set holds 2,048 of 131,072 entries, which is 1.56% of them. For a query at position $$t \le 2{,}048$$ the set holds every earlier token, so short contexts get dense attention.

{{SK:d5_funnel|In short: the indexer looks at all 131,072 earlier tokens, and the 128 heads read only the best 2,048 of them. That is 1.56%.}}

{{SCENE:ds_p5_pick|One new token and a row of 48 earlier tokens, in one layer. With DSA, the indexer passes over the row and gives every token a height, its score. Then the best 6 rise, and only they are read by the 128 heads. That costs 1,228,800 multiply-adds. With full attention all 48 are read, for 6,684,672. The heights are invented; the costs per token are the real ones.}}

The numbers of the scene come from two costs per token in one layer. To score a token costs 8,192 multiply-adds, and to read it costs 139,264. So DSA costs $$48 \times 8{,}192 + 6 \times 139{,}264 = 1{,}228{,}800$$, and full attention costs $$48 \times 139{,}264 = 6{,}684{,}672$$. That is 5.4 times less. The next page works this bill out in full.

Why can DSA pick single tokens that lie far apart? GPUs prefer to read memory in long continuous runs. The answer is the MQA mode.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.1 · page 3
> [![The paragraph Instantiate DSA Under MLA, with each key-value entry must be shared across multiple queries for computational efficiency and where each latent vector (the key-value entry of MLA) will be shared across highlighted](/img/deepseek/papers/p5-v32-mqa-mode.png)](/img/deepseek/papers/p5-v32-mqa-mode.png)
>
> **What it says:** "At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency", citing the NSA paper. So DSA is built on "the MQA mode of MLA", "where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token."
>
> **What it means:**
>
> The NSA paper found a rule: heads that share a cache must also share one selection. DSA pushes that rule to the end. In MQA mode, one selected entry is one 656-byte row that all 128 heads use. Fetching it once feeds 128 dot products. That is enough work per fetch to keep the GPU busy, even though the rows are scattered.
>
> In MHA mode, each head would need its own rebuilt key and value for each selected token. Selection would save reads but not much else. So DSA's kernels run the core attention in MQA mode, in long prefill as well as in decode. That is a change from V3.1-Terminus, which used MHA mode in prefill.

{{FIG:indexer|One query token through DSA in one layer of DeepSeek-V3.2. The indexer path is cheap but touches every earlier token. The core attention is expensive but touches only the 2,048 selected latents.}}

<details><summary>Research notes: the paper's own drawing of DSA</summary>

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · Figure 2 · page 4
> [![Figure 2 of the DeepSeek-V3.2 paper: MLA's query path, latent and RoPE key feed a multi-query core attention; in green, the indexer queries, key and weights feed the lightning indexer, whose scores go to a top-k selector in front of the core attention; the caption phrase green part illustrates how DSA selects the top-k key-value entries according to the indexer is highlighted](/img/deepseek/papers/p5-v32-figure2.png)](/img/deepseek/papers/p5-v32-figure2.png)
>
> **What it says:** the attention architecture of V3.2, where DSA is placed under MLA. "The green part illustrates how DSA selects the top-k key-value entries according to the indexer."
>
> **What it means:**
>
> Follow the green lines. The indexer query comes from $$c^Q_t$$, MLA's query latent. The indexer key and the weights come from the input hidden state $$h_t$$. The indexer's scores go to the top-k selector. The selector stands between the cached entries $$[c^{KV}_t; k^R_t]$$ and the core attention, like a gatekeeper.
>
> Everything in black is MLA in MQA mode, exactly as in V3.1-Terminus. That is why DeepSeek could start from V3.1-Terminus's weights. Nothing the old model learned had to be thrown away.

</details>

> [!TAKEAWAYS]
> - A prompt of $$L$$ tokens has $$L(L+1)/2$$ (query, key) pairs in each layer: 10 for 4 tokens, 8.6 billion for 128K.
> - At 128K context, dense MLA attention in DeepSeek-V3 costs about 2,227 billion FLOPs per new token. That is 30 times the 74 billion of the experts and projections.
> - At 128K one new token reads 5.2 GB of FP8 cache per conversation. That alone takes at least 1.1 ms on an H200.
> - DSA (V3.2-Exp, September 2025) is the only change of architecture from V3.1-Terminus. It adds about 0.85 billion weights, 0.13%.
> - The lightning indexer has 64 FP8 heads of 128 numbers. Its score is a weighted sum of ReLU dot products, with one cached 128-number key per token.
> - Each query keeps the top 2,048 tokens, which is 1.56% of a 128K context. Below 2,048 tokens, attention is dense.
> - All 128 heads share one selection, because DSA runs on MLA's MQA mode. That is why single scattered tokens are fast enough.

**Next:** [What sparse attention saves](deepseek-5-sparse-attention-and-v3-2.md#how-much-does-this-save). The cost of one token before and after, the break-even length, and DeepSeek's measured curves. Then the price cut, the larger cache, and the training of the indexer.

## References

1. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
2. J. Yuan et al. [*Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*](https://arxiv.org/abs/2502.11089). ACL 2025.
3. DeepSeek-AI. [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434) (MLA) and [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024.
4. Hugging Face: [DeepSeek-V3.2-Exp inference code](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference).
5. DeepSeek API: [V3.2-Exp release, 29 Sep 2025](https://api-docs.deepseek.com/news/news250929).
6. Our code, in `code/deepseek/`: `part5_cost.py` (the calculator).

<!--PAGE
slug: deepseek-what-sparse-attention-saves
title: "What DeepSeek Sparse Attention Saves, and How Its Indexer Was Trained"
description: "The bill for one token before and after DSA, by hand and with real sizes. DeepSeek's measured costs, the larger cache, and the two training stages."
-->

[The page before](deepseek-5-sparse-attention-and-v3-2.md) showed the mechanism of DeepSeek Sparse Attention (DSA). A small **lightning indexer** scores every earlier token, and the 128 attention heads read only the best $$k = 2{,}048$$. This page counts what that saves: first with our own arithmetic, then with DeepSeek's measured costs. It ends with the training that taught the indexer what to pick.

Three numbers from that page are used here. They are multiply-adds for one (query, key) pair in one layer of DeepSeek-V3.2. The main attention costs $$c_{\text{MQA}} = 139{,}264$$ in the form used for decode. It costs $$c_{\text{MHA}} = 40{,}960$$ in the form used for dense prefill. The indexer costs $$c_{\text{idx}} = 8{,}192$$.

## How much does this save?

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.3 · page 5
> [![Section 2.3, Inference Costs: DSA reduces the core attention complexity from O(L squared) to O(Lk); the phrases still has a complexity, estimated from benchmarking the actual service deployed on H800 GPUs at a rental price of 2 USD per GPU, masked MHA mode to and simulate DSA are highlighted](/img/deepseek/papers/p5-v32-costs.png)](/img/deepseek/papers/p5-v32-costs.png)
>
> **What it says:** "DSA reduces the core attention complexity of the main model from $$O(L^2)$$ to $$O(Lk)$$". The lightning indexer "still has a complexity of $$O(L^2)$$", but needs much less computation than MLA. For short prefills, DeepSeek implements "a masked MHA mode to simulate DSA".
>
> **What it means:**
>
> The expensive part, the 128-head attention, now does a fixed 2,048 comparisons per query, so its total grows only in proportion to $$L$$. The cheap part, the indexer, still compares every pair, so it still grows with $$L^2$$. DSA does not remove the quadratic term. It moves it to a component that is much cheaper per pair: 17 times cheaper than the decode form of MLA, and 5 times cheaper than the prefill form.
>
> The last sentence hides a real engineering decision, explained just below. For short prompts, DeepSeek does not run DSA as written. It runs the old dense MHA mode with a mask that gives the same result, because that is faster.

The bill for one new token now has two lines. The first is a small fee for **every** earlier token: the indexer. The second is the full fee, but for only $$k$$ of them: the main attention.

### One new token

$$
C_{\text{full}}(t) = c_{\text{main}} \times t
\qquad
C_{\text{DSA}}(t) = c_{\text{idx}} \times t \;+\; c_{\text{main}} \times \min(t, k)
$$

- $$t$$ is the number of tokens that the query can see: the earlier ones and itself.
- $$c_{\text{main}}$$ is the cost to read one token with the 128 heads: 139,264 multiply-adds (MQA mode).
- $$c_{\text{idx}}$$ is the cost to score one token: 8,192 multiply-adds.
- $$k$$ is the number of tokens kept, and $$\min(t, k)$$ says that a short context has fewer than $$k$$ tokens to keep.
- Both costs are for one layer.

**A tiny example by hand.** Take 48 earlier tokens and keep the best 6.

$$
C_{\text{full}} = 139{,}264 \times 48 = 6{,}684{,}672
$$

$$
C_{\text{DSA}} = 8{,}192 \times 48 + 139{,}264 \times 6 = 393{,}216 + 835{,}584 = 1{,}228{,}800
$$

The ratio is $$6{,}684{,}672 / 1{,}228{,}800 = 5.4$$. DSA does 5.4 times less work, and two thirds of what is left is the 6 full reads.

**The real numbers.** Now $$t = 131{,}072$$ and $$k = 2{,}048$$:

$$
C_{\text{full}} = 139{,}264 \times 131{,}072 = 18{,}253{,}611{,}008
$$

$$
C_{\text{DSA}} = 8{,}192 \times 131{,}072 + 139{,}264 \times 2{,}048 = 1{,}073{,}741{,}824 + 285{,}212{,}672 = 1{,}358{,}954{,}496
$$

The ratio is 13.4. Multiply both by 2 FLOPs per multiply-add and by the 61 layers. That gives 2,226.9 and 165.8 billion FLOPs for one new token. The rest of the model costs about 74 billion.

Two things follow from the formula. First, the indexer is now the larger part. At 128K it does 1,073,741,824 of the 1,358,954,496 multiply-adds, which is 79%. The two parts are equal where $$8{,}192 \times t = 139{,}264 \times 2{,}048$$, at $$t = 34{,}816$$ tokens. Beyond that, most of DSA's arithmetic is scoring.

Second, there is a ceiling. When $$t$$ gets very large, the fixed second term stops counting, and the ratio comes close to $$c_{\text{main}} / c_{\text{idx}} = 139{,}264 / 8{,}192 = 17$$. So by this count, DSA can never make decode attention more than 17 times cheaper. DSA does not remove the growth with $$t$$. It moves it to a part that is 17 times cheaper per pair.

The indexer also runs in FP8, and the main attention in BF16. If an 8-bit operation costs half of a 16-bit one, the indexer is about 34 times cheaper per pair than this decode attention. That factor of two is our assumption, not a number from the paper.

{{SCENE:ds_p5_cost|The attention work of DeepSeek-V3 against the context length, from 0 to 128K tokens, with all heights to scale. For one new token at 128K, full attention costs 2,226.9 billion FLOPs. DSA costs 131.0 for the indexer plus 34.8 for the selected tokens, 165.8 in all. The rest of the model costs 74. For a whole prompt of 128K, full attention costs 42,925.3 trillion FLOPs and DSA 13,110.2.}}

### A whole prompt

In prefill every token of the prompt is a query. So we add the cost of all positions. A prompt of $$L$$ tokens has $$P(L) = L(L+1)/2$$ (query, key) pairs: 10 for 4 tokens and 8,590,000,128 for 131,072. The indexer scores every one of them. For the main attention, each query reads at most $$k$$ tokens, and the pair count becomes:

$$
P_k(L) = \frac{k\,(k+1)}{2} + (L - k) \times k \qquad \text{for } L \ge k
$$

The first term is the first $$k$$ queries, which still read everything before them. The second term is the other $$L - k$$ queries, which read $$k$$ tokens each.

**By hand.** Take $$L = 4$$ and $$k = 2$$. Token 1 reads 1 token, token 2 reads 2, and tokens 3 and 4 read 2 each: 1 + 2 + 2 + 2 = 7. The formula gives $$2 \times 3 / 2 + (4 - 2) \times 2 = 3 + 4 = 7$$. Full attention needed 10.

**The real numbers.** With $$L = 131{,}072$$ and $$k = 2{,}048$$:

$$
P_k = \frac{2{,}048 \times 2{,}049}{2} + 129{,}024 \times 2{,}048 = 2{,}098{,}176 + 264{,}241{,}152 = 266{,}339{,}328
$$

That is 266 million pairs for the main attention, against 8.6 billion: 32 times fewer. The paper writes this as a drop from $$O(L^2)$$ to $$O(Lk)$$. The total attention work of a prompt, over 61 layers and in FLOPs, is then:

$$
F_{\text{full}}(L) = 2 \times 61 \times c_{\text{MHA}} \times P(L)
\qquad
F_{\text{DSA}}(L) = 2 \times 61 \times \big(c_{\text{idx}} \times P(L) + c_{\text{MQA}} \times P_k(L)\big)
$$

Note the two different costs per pair. Dense prefill runs in the cheap MHA mode, $$c_{\text{MHA}} = 40{,}960$$. DSA's selected attention runs in MQA mode, $$c_{\text{MQA}} = 139{,}264$$. For the tiny prompt of 4 tokens and one layer, without the factor $$2 \times 61$$, that is $$40{,}960 \times 10 = 409{,}600$$ against $$8{,}192 \times 10 + 139{,}264 \times 7 = 1{,}056{,}768$$. On a tiny prompt DSA loses. The calculator shows where that turns around:

```text
PREFILL: a whole prompt of L tokens, whole model, attention core only (TFLOP)
       L  dense MHA  dense MQA   DSA idx  DSA main   DSA tot  MHA/DSA  weights
   8,192      167.7      570.2      33.5     249.4     283.0     0.6x    606.2
  16,384      670.7    2,280.5     134.1     534.5     668.6     1.0x  1,212.4
  32,768    2,682.9    9,121.8     536.6   1,104.6   1,641.2     1.6x  2,424.8
  65,536   10,731.4   36,486.8   2,146.3   2,244.8   4,391.1     2.4x  4,849.7
 131,072   42,925.3  145,945.9   8,585.1   4,525.2  13,110.2     3.3x  9,699.3

Per-query break-even, dense MHA-mode vs DSA: t = 8,704 tokens (7,737 if the FP8 indexer counts half)
Per-query switch inside V3.2, masked MHA mode vs sparse: t = 6,963 tokens
Whole-prompt break-even, dense MHA-mode vs DSA: L = 16,315 tokens
```

Look at the 8K row. DSA costs **more** than dense prefill: 283 against 168 trillion FLOPs. Each selected pair costs 3.4 times more in MQA mode than a pair in MHA mode. And the indexer is only $$40{,}960 / 8{,}192 = 5$$ times cheaper per pair than this prefill form, not 17. At short lengths, the saving from skipping tokens is smaller than that penalty. At 128K, DSA's prefill is 3.3 times cheaper than dense MHA mode, by our count.

### Where DSA starts to pay

V3.2 has two ways to get the same answer for a query that sees $$t$$ tokens. The **sparse** way scores every token and reads 2,048 of them in MQA mode. The **masked** way also scores every token, to know the selection. Then it runs the old MHA pass over all tokens, with the others masked out. Set the two costs equal:

$$
(40{,}960 + 8{,}192) \times t = 8{,}192 \times t + 139{,}264 \times 2{,}048
\quad\Longrightarrow\quad
t = \frac{285{,}212{,}672}{40{,}960} = 6{,}963
$$

The indexer term $$8{,}192 \times t$$ is on both sides and drops out. A check with toy costs: let a cheap read cost 5, a full read 17, a score 1, and keep $$k = 2$$. Then $$(5 + 1) \times t = t + 17 \times 2$$ gives $$t = 34 / 5 = 6.8$$.

Below about 6,963 tokens the masked way is cheaper, and above it the sparse way is. This is the "masked MHA mode" of the paper. The paper gives no length for the switch. In DeepSeek's measured curves, shown below, the prefill line of V3.2 bends at about 6,700 tokens.

A second question is about the older model. V3.1-Terminus pays no indexer at all. From which position is a token cheaper on V3.2?

$$
40{,}960 \times t = 8{,}192 \times t + 139{,}264 \times 2{,}048
\quad\Longrightarrow\quad
t = \frac{285{,}212{,}672}{32{,}768} = 8{,}704
$$

The left side is plain dense MHA mode. The right side is the indexer plus 2,048 full reads. With the toy costs, $$5t = t + 34$$ gives $$t = 8.5$$. If an FP8 operation counts half, the indexer term becomes $$4{,}096 \times t$$, and the break-even moves to 7,737.

Both lengths are for one token at position $$t$$. A whole prompt wins later, because its early tokens have already cost more. The two totals $$F_{\text{full}}$$ and $$F_{\text{DSA}}$$ are equal at $$L = 16{,}315$$ tokens. The 16K row of the table shows it: 670.7 against 668.6.

{{SK:d5_line|In short: by our count, V3.2 changes from the masked pass to the sparse pass near 6,963 tokens. From 8,704 tokens on, a token costs less than on V3.1-Terminus. Up to 2,048 tokens there is nothing to select.}}

{{FIG:prefill_flops|Attention compute for a whole prompt of DeepSeek-V3 (our calculator). Dense MHA-mode prefill grows with the square of the length. DSA starts more expensive and wins from 16,315 tokens on. At 128K it is 3.3 times cheaper.}}

> [!WARNING] The reference code is not the fast path
> In the public V3.2-Exp `model.py`, the attention still computes **all** scores and then adds minus infinity to the unselected ones (`index_mask`). That gives the right answer for checking, but no speed. On 17 November 2025 DeepSeek also fixed a mistake in this demo code: the indexer applied RoPE in the wrong layout.
>
> The speed comes from separate kernels. FlashMLA's sparse attention kernels reach up to 640 TFLOPS in prefill and 410 TFLOPS in decode, by DeepSeek's report. DeepGEMM has the kernels for the indexer scores, and there are TileLang versions too. On 10 September 2026 DeepSeek released DeepSelect, a library of top-k kernels for DSA. Its README reports 2 to 20 times the speed of `torch.topk`.

## What it costs: the measured curves

The calculator counts operations. DeepSeek measured money.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · Figure 3 · page 6
> [![Figure 3 of the DeepSeek-V3.2 paper: cost per million tokens against token position from 0K to 128K; in prefilling, V3.1-Terminus rises in a straight line to about 0.67 dollars and V3.2 to about 0.19; in decoding, V3.1-Terminus rises to about 2.15 dollars and V3.2 stays near 0.25](/img/deepseek/papers/p5-v32-figure3.png)](/img/deepseek/papers/p5-v32-figure3.png)
>
> **What it says:** the inference costs of V3.1-Terminus and V3.2 on H800 clusters, per million tokens, by the token's position in the sequence. The text says the costs are "estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour".
>
> **What it means:**
>
> The x-axis is the position of a token, not the length of a request. The y-axis is what it costs to process a million tokens that sit at that position. For V3.1-Terminus, both lines climb straight up. A token at position 128K costs about 12 times more to prefill than one at the start.
>
> It costs about 30 times more to decode. That is the linear growth per token from the first section.
>
> For V3.2, both lines are almost flat after a short start. A token at 128K costs only two to three times more than one near the start. That flatness is DSA: the main attention reads 2,048 entries no matter where the token sits.

The figure has no table of numbers, but it is a vector drawing. The PDF stores each line as exact coordinates. So we do not read the plot by eye. We read the coordinates with `part5_fig3_read.py`. It finds the grid lines for the scale, finds the blue and orange paths, and converts their corner points.

```text
prefill  V3.1-Terminus  corner points (token position, $ per 1M tokens): [(0, 0.0529), (131072, 0.6657)]
prefill  V3.2           corner points (token position, $ per 1M tokens): [(0, 0.0611), (6746, 0.0999), (131072, 0.1871)]
prefill  at 128K: Terminus $0.666, V3.2 $0.187, ratio 3.6x; curves cross near 10,688 tokens
prefill  at 32K:  Terminus $0.206, V3.2 $0.118; at 64K: Terminus $0.359, V3.2 $0.141
decode   V3.1-Terminus  corner points (token position, $ per 1M tokens): [(2, 0.0706), (131070, 2.1543)]
decode   V3.2           corner points (token position, $ per 1M tokens): [(2, 0.0953), (2107, 0.1458), (104046, 0.2275), (131070, 0.2492)]
decode   at 128K: Terminus $2.154, V3.2 $0.249, ratio 8.6x; curves cross near 4,928 tokens
decode   at 32K:  Terminus $0.592, V3.2 $0.170; at 64K: Terminus $1.112, V3.2 $0.197
```

The corner points tell a story. Each curve has only two to four corner points, so it is one to three straight segments. They look like cost estimates fitted with lines, not raw measurements with noise. Three facts stand out.

1. **At 128K, V3.2 is 3.6 times cheaper in prefill and 8.6 times cheaper in decode.** Decode gains more. Our count gives one reason: dense decode pays 139,264 multiply-adds per pair and dense prefill only 40,960, so decode had more to lose.
2. **The decode curve of V3.2 bends at about 2,100 tokens.** That is $$k = 2{,}048$$. Below it, every token is selected anyway, and the cost rises like dense. Above it, the main attention stops growing.
3. **The prefill curve of V3.2 bends at about 6,700 tokens, and the two prefill curves cross near 10,700.** Below the bend, DeepSeek runs the masked MHA mode. Our count put that switch at 6,963 tokens, close to the bend. It put the crossing with Terminus at 7,737 to 8,704 tokens, below the measured 10,700. The real crossing depends on kernels, which our count ignores.

The decode line of V3.2 has a fourth stored point near 104,000 tokens. It lies on the straight line between its neighbours, so it is not a real bend.

For a token at position 128K, our count gives 13.4 times for decode. For prefill it gives $$40{,}960 \times 131{,}072 / 1{,}358{,}954{,}496 = 3.95$$ times. (The 3.3 above was for a whole prompt, not for its last token.) The measured 8.6 and 3.6 are for the whole model, with the experts and all overheads. So the two pairs of numbers do not have to agree.

{{FIG:fig3_ratio|How many times cheaper a token is on V3.2 than on V3.1-Terminus, by its position, read from the vector data of the paper's Figure 3. Prefill crosses 1x near 10,700 tokens; decode gains much more at long positions.}}

### What happened to the price

DeepSeek's release note for V3.2-Exp says it plainly: "DeepSeek API prices drop 50%+, effective immediately". DeepSeek also kept V3.1-Terminus on a temporary endpoint until 15 October 2025, so users could compare the two. The archived pricing pages give the exact prices in USD per million tokens:

| | V3.1 (from 5 Sep 2025) | V3.2-Exp (from 29 Sep 2025) | Cut |
|---|---|---|---|
| Input, cache hit | $0.07 | $0.028 | 60% |
| Input, cache miss | $0.56 | $0.28 | 50% |
| Output | $1.68 | $0.42 | 75% |

{{FIG:prices|DeepSeek API prices per million tokens for V3.1 and for V3.2-Exp, from the archived pricing pages before and after the launch on 29 September 2025.}}

The output price fell the most, and decode is where Figure 3 shows the biggest saving. That fits, but keep the two things apart. A price is a business decision; Figure 3 is DeepSeek's own cost estimate at an assumed rental price.

The price is flat across positions, while the cost saving depends on context length. Short chats save little; long agent sessions and long reasoning chains save a lot.

### DSA saves compute and reads, not storage

It is easy to read "sparse attention" as "smaller cache". For DSA, that is wrong. Every token's MLA latent must stay in memory, because any of them might be selected by a later query. And the indexer adds its own key per token per layer. In the FP8 layout that DeepSeek's kernels use for V3.2, one MLA row is 656 bytes per layer.

```text
KV cache per token (61 layers):
  V3, BF16 latent:            61 x 576 x 2 B = 70,272 B
  V3, FlashMLA FP8 row:       61 x 656 B     = 40,016 B
  V3.2, FP8 row + indexer:    61 x (656 + 132) B = 48,068 B (+20.1%)
  at 128K tokens: V3 FP8 5.24 GB, V3.2 6.30 GB per sequence
```

The middle line is a what-if: V3's latent in the same FP8 layout, with no indexer. DeepSeek's dense FlashMLA kernel did not read FP8. It read 16-bit caches, and the FP8 cache came with the sparse kernels of V3.2.

So there are two fair comparisons. At the same number format, the indexer makes the cache 20% larger: 48,068 bytes against 40,016. Against the 16-bit cache of the dense kernel, 70,272 bytes, the cache of V3.2 is 32% smaller. That saving comes from FP8, not from sparsity.

The indexer key is 128 FP8 bytes plus one 4-byte scale per layer: 132 bytes. Added to the 656-byte FP8 row of MLA, V3.2 stores 48,068 bytes per token. This number is not only ours. The DeepSeek-V4.1-Flash paper's Figure 1 shows a bar for "DeepSeek-V3.2" at exactly 48,068 bytes per token. Our sum from the code matches it to the byte.

{{FIG:kv|Bytes of cache per token. V3's BF16 latent, the same latent in DeepSeek's FP8 serving layout, and V3.2, which adds a 132-byte indexer key per layer. At the same format, DSA makes the cache 20% larger, not smaller.}}

So what does DSA save? The reads. For one new token and one layer, the same two-line bill holds in bytes:

$$
B_{\text{full}}(t) = 656 \times t
\qquad
B_{\text{DSA}}(t) = 132 \times t + 656 \times \min(t, k)
$$

$$B$$ is the number of bytes read, 656 is one MLA row, and 132 is one indexer key. With the 48 tokens and $$k = 6$$ of the tiny example, full attention reads $$656 \times 48 = 31{,}488$$ bytes. DSA reads $$132 \times 48 + 656 \times 6 = 6{,}336 + 3{,}936 = 10{,}272$$ bytes, 3.1 times less.

At 128K and over 61 layers, our calculator gives 1,055 MB of indexer keys and only 82 MB of selected latents. That is 1,137 MB in all, against 5,245 MB for dense attention in the same FP8 format. Reads fall 4.6 times. Against the 16-bit dense cache, 9,211 MB, they fall 8.1 times.

{{SK:d5_swap|In short: at the same FP8 format, DSA stores 20% more for each token, 48,068 bytes against 40,016. But a new token at 128K reads 1,137 MB, not 5,245 MB.}}

But 93% of what DSA still reads is the indexer's key cache, and that part still grows with the context. Decode with DSA is still linear in $$L$$; the slope is about 5 times smaller, because $$656 / 132 = 5.0$$.

> [!WARNING] More context does not fit in the same memory
> Sparse attention by itself does not let a GPU hold more conversations, or longer ones. The capacity limit of [LLM Inference, Part 2](llm-inference-2-kv-cache.md) is unchanged or slightly worse. What gets better is how fast each step runs once the caches are there. The indexer keys take extra room. What makes V3.2's cache smaller than the old 16-bit one is the FP8 format.

That remaining linear term, the full-length indexer pass, is exactly what DeepSeek attacked next. V4's compressed sparse attention shrinks the cache itself, and V4.1 goes further. [The page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) follows that path.

## Teaching the indexer: two stages of continued training

A new indexer starts with random weights. It must learn which tokens the model's own attention cares about. DeepSeek teaches it by imitation, in two stages, starting from the V3.1-Terminus checkpoint with its 128K context.

{{FIG:stages|The path from V3.1-Terminus to V3.2. A short dense warm-up trains only the indexer. A long sparse stage trains everything with top-2,048 selection switched on. Post-training then runs with DSA as well. The bar shows the tokens of the two stages to scale.}}

### Stage 1: dense warm-up

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.1.1 · page 4
> [![The dense warm-up stage: freeze all model parameters except for the lightning indexer, sum the main attention over heads, L1-normalise it, train the indexer with a KL loss (Equation 3), 1000 steps of 16 sequences of 128K tokens; freeze all model parameters except for the lightning and resulting in a total of 2.1B tokens are highlighted](/img/deepseek/papers/p5-v32-warmup.png)](/img/deepseek/papers/p5-v32-warmup.png)
>
> **What it says:** keep dense attention and "freeze all model parameters except for the lightning indexer". Sum the main attention scores over all heads and L1-normalise them into a target $$p_{t,:}$$. Train the indexer with the loss $$\mathcal{L}^I = \sum_t D_{\mathrm{KL}}(p_{t,:} \,\|\, \mathrm{Softmax}(I_{t,:}))$$. It runs for 1,000 steps of 16 sequences of 128K tokens, "resulting in a total of 2.1B tokens".
>
> **What it means:**
>
> The model is the teacher and the indexer is the student. For each query, the teacher shows where its 128 heads put their attention, added up into one distribution over earlier tokens. The student must predict that distribution from its own cheap scores. Nothing else in the model moves, so the teacher stays the same while the student learns.
>
> The check of the arithmetic: 1,000 steps times 16 sequences times 131,072 tokens is 2.1 billion tokens. That is tiny for a model of this size: V3's original pre-training used 14.8 trillion tokens. It works because the student is small and the target is clear.

The loss needs a way to say how far one distribution is from another.

> [!DEFINITION] KL divergence
> A number that says how badly a distribution $$q$$ stands in for a distribution $$p$$. It is 0 when the two are equal and grows as they move apart: $$D_{\mathrm{KL}}(p \,\|\, q) = \sum_s p_s \ln (p_s / q_s)$$.

The loss of the indexer, in full:

$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\big(p_{t,:} \,\big\|\, \mathrm{Softmax}(I_{t,:})\big)
\qquad
D_{\mathrm{KL}}(p \,\|\, q) = \sum_s p_s \ln \frac{p_s}{q_s}
$$

- $$\mathcal{L}^I$$ is the loss of the indexer, added up over all query tokens $$t$$.
- $$p_{t,:}$$ is the target: the main attention weights of token $$t$$, summed over the 128 heads and divided by their total, so they add up to 1.
- $$I_{t,:}$$ is the list of index scores of token $$t$$, and the softmax turns it into a distribution.
- $$p_s$$ and $$q_s$$ are the shares that the two distributions give to earlier token $$s$$, and $$\ln$$ is the natural logarithm.

**A tiny example.** Say the target over three tokens is $$p = (0.7, 0.2, 0.1)$$ and the indexer's softmax gives $$q = (0.5, 0.3, 0.2)$$. Then:

$$
D_{\mathrm{KL}}(p \,\|\, q) = 0.7 \ln\tfrac{0.7}{0.5} + 0.2 \ln\tfrac{0.2}{0.3} + 0.1 \ln\tfrac{0.1}{0.2} = 0.2355 - 0.0811 - 0.0693 = 0.0851
$$

The first term dominates: the token the teacher cares about most is under-scored. For this loss, the gradient on the score of token $$s$$ is $$q_s - p_s$$. For the first token that is $$0.5 - 0.7 = -0.2$$. Training moves against the gradient, so that score goes up. Note the direction of the KL. With $$p$$ first, missing a token the teacher needs costs a lot, while giving a little score to an unneeded token costs little. For a selector that keeps 2,048 tokens, that is the right bias.

Why does the indexer need its own loss at all? Because top-k is a hard cut. Change a score a little, and the same 2,048 tokens are picked. The output does not change, so no gradient comes back through the selection. The KL loss gives the indexer a direct signal instead.

**The real numbers.** The warm-up runs 1,000 steps of 16 sequences of 131,072 tokens: $$1{,}000 \times 16 \times 131{,}072$$ is 2.1 billion tokens. The learning rate is $$10^{-3}$$.

### Stage 2: sparse training

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.1.1 · page 4
> [![The sparse training stage, Equation 4 with the KL taken only over the selected set S_t; we detach the indexer input from the computational graph, select 2048 key-value tokens for each query token, and resulting in a total of 943.7B tokens are highlighted](/img/deepseek/papers/p5-v32-sparse-train.png)](/img/deepseek/papers/p5-v32-sparse-train.png)
>
> **What it says:** switch on token selection and train all parameters. The indexer loss now uses only the selected set $$S_t$$. "We detach the indexer input from the computational graph": the indexer learns only from its KL loss, and the main model only from the language-modelling loss. The run uses a learning rate of $$7.3 \times 10^{-6}$$, "2048 key-value tokens for each query token", and 15,000 steps of 480 sequences of 128K tokens, "a total of 943.7B tokens".
>
> **What it means:**
>
> Now the main model must learn to live with seeing only 2,048 tokens per query. This is NSA's lesson about native training, applied as a long continued run instead of from scratch. 943.7 billion tokens is a serious amount: about 6% of V3's original 14.8 trillion pre-training tokens.
>
> The "detach" matters. Without it, the main model could bend its hidden states to make the indexer's job easier. Or the indexer's loss could pull on the main model's weights. Keeping the two signals apart makes each one do one job. The very low learning rate tells the same story: $$7.3 \times 10^{-6}$$ is the rate V3 used at the very end of its pre-training. The model should adjust gently, not relearn.

The indexer's loss changes in one way. It now compares the two distributions only on the selected set $$S_t$$, the 2,048 tokens that the indexer picked for token $$t$$:

$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\big(p_{t,S_t} \,\big\|\, \mathrm{Softmax}(I_{t,S_t})\big)
$$

**By hand.** Take the example above and let the selection keep the first two tokens. We read $$p_{t,S_t}$$ as the target on those tokens, scaled to add up to 1; the paper does not spell this out. Then $$p = (0.7, 0.2) / 0.9 = (0.778, 0.222)$$ and $$q = (0.5, 0.3) / 0.8 = (0.625, 0.375)$$. The loss is $$0.778 \ln\tfrac{0.778}{0.625} + 0.222 \ln\tfrac{0.222}{0.375} = 0.170 - 0.116 = 0.054$$.

In this stage a token outside $$S_t$$ gets no signal from that query. That is one reason for the dense warm-up: the indexer must already pick well before the cut is switched on.

**The real numbers.** 15,000 steps times 480 sequences is 7.2 million sequences. Times 131,072 tokens, that is 943.7 billion tokens. The warm-up is 0.2% of the total, as the bar in the figure shows. The data in both stages is "totally aligned" with V3.1-Terminus's 128K long-context extension data. So the only new thing the model sees is the sparsity.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.2 · page 5
> [![Section 2.2, Parity Evaluation, with we do not observe substantial performance degradation highlighted](/img/deepseek/papers/p5-v32-parity.png)](/img/deepseek/papers/p5-v32-parity.png)
>
> **What it says:** V3.2-Exp was compared with V3.1-Terminus on a suite of benchmarks in September 2025, and "we do not observe substantial performance degradation compared with DeepSeek-V3.1-Terminus, on both short- and long-context tasks."
>
> **What it means:**
>
> This is the bar DeepSeek set: same quality, lower cost. It is a claim of no large loss, not of better quality, and not of zero loss on every benchmark. The same section adds outside checks. On the AA-LCR long-context benchmark, V3.2-Exp scored four points higher in reasoning mode.

**That is the main idea.** A cheap scorer looks at every earlier token, and the expensive attention reads only the best 2,048. The work and the reads fall, and the storage does not. The scorer learns by imitation, and then the whole model learns to live with it.

> [!TAKEAWAYS]
> - One new token costs $$c_{\text{idx}} \times t + c_{\text{main}} \times \min(t, k)$$ per layer. At 128K that is 13.4 times less arithmetic than full attention, and the ceiling is 17.
> - Above 34,816 tokens, most of DSA's arithmetic is the indexer. At 128K it is 79%.
> - The main attention drops from $$O(L^2)$$ to $$O(Lk)$$: 266 million pairs, not 8.6 billion, for a 128K prompt. The indexer stays $$O(L^2)$$.
> - By our count, a token at position 8,704 or later costs less than with dense attention, and a whole prompt wins from 16,315 tokens. Short prompts run a masked dense mode.
> - DeepSeek's measured cost at position 128K fell 3.6x in prefill and 8.6x in decode. The measured prefill curves cross near 10,700 tokens.
> - API prices fell 50% for input and 75% for output on 29 September 2025.
> - At the same FP8 format, DSA makes the KV cache 20% larger (48,068 bytes per token). It saves compute and reads, not storage.
> - The fast path is in separate kernels: FlashMLA, DeepGEMM and, since September 2026, DeepSelect.
> - Training starts from V3.1-Terminus. A dense warm-up trains the indexer alone with a KL loss (2.1B tokens). Sparse training then trains the whole model (943.7B tokens).

**Next:** [NSA, the parent of DSA](deepseek-5-sparse-attention-and-v3-2.md#native-sparse-attention-the-parent-of-dsa). The research design that came first, our own small test of an indexer, and the December 2025 models.

## References

1. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
2. DeepSeek-AI. [*DeepSeek-V3.2-Exp technical report (PDF)*](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf). 2025.
3. DeepSeek-AI. [*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*](https://arxiv.org/abs/2609.19969), Figure 1(b). 2026.
4. Hugging Face: [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp), with the note of 17 November 2025 on the demo code.
5. Kernels: [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [TileLang DSA examples](https://github.com/tile-ai/tilelang/tree/main/examples/deepseek_v32), [DeepSelect](https://github.com/deepseek-ai/DeepSelect).
6. DeepSeek API: [V3.2-Exp release, 29 Sep 2025](https://api-docs.deepseek.com/news/news250929). Pricing captures: [6 Sep 2025](https://web.archive.org/web/20250906202357/https://api-docs.deepseek.com/quick_start/pricing), [4 Oct 2025](https://web.archive.org/web/20251004112357/https://api-docs.deepseek.com/quick_start/pricing).
7. Our code, in `code/deepseek/`: `part5_cost.py` (the calculator), `part5_fig3_read.py` (Figure 3 from the PDF's vectors).

<!--PAGE
slug: deepseek-nsa-the-parent-of-sparse-attention
title: "NSA, the Parent of DSA, Our Own Indexer Test, and V3.2 Today"
description: "Native Sparse Attention and its three branches, what DSA kept from it, an indexer built from scratch on a laptop, and V3.2 and Speciale today."
-->

The two pages before this one covered DeepSeek Sparse Attention (DSA): [how it works](deepseek-5-sparse-attention-and-v3-2.md) and [what it saves](deepseek-5-sparse-attention-and-v3-2.md#how-much-does-this-save). In short, a small **lightning indexer** scores every earlier token, and the 128 attention heads read only the best 2,048. DSA arrived in DeepSeek-V3.2-Exp on 29 September 2025.

This page goes behind that design. It starts with the research paper that came first, and then tests the idea of an indexer on a laptop. It ends with the models that shipped in December 2025 and where they are today.

{{SK:d5_time|In short: the idea took seven months from a research paper to the production model, and the next generation kept it.}}

## Native Sparse Attention, the parent of DSA

NSA is a research paper by DeepSeek-AI and Peking University, posted on 16 February 2025 and published at ACL 2025. No released DeepSeek model used NSA exactly as published. But its ideas are the direct parents of DSA, and of the compressed attention in [V4](deepseek-6-v4-and-v4-1.md).

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · Figure 2 · page 3
> [![Figure 2 of the NSA paper: keys and values split into continuous blocks feed three branches, compression, selection with top-n block selection, and a sliding window, whose outputs are combined into a gated output; on the right, the attention masks of the three branches; the phrase three parallel attention branches is highlighted](/img/deepseek/papers/p5-nsa-figure2.png)](/img/deepseek/papers/p5-nsa-figure2.png)
>
> **What it says:** NSA processes the input "through three parallel attention branches". Earlier keys and values become compressed attention "for coarse-grained patterns", selected attention "for important token blocks", and sliding attention "for local context".
>
> **What it means:**
>
> Think of how you search a long book for one fact. First you skim the chapter titles (compression). Then you open the two or three chapters that look right and read them closely (selection). All the while you remember the last page you read (sliding window). NSA gives each query these three views and lets it mix them.

{{SK:d5_fan|In short: one query looks at the past in three ways at once, and three gates decide how much of each view goes into the output.}}

{{FIG:nsa|NSA in one picture. The past is cut into blocks. Compression turns each block into one summary key. Selection reads a few whole blocks in full. A sliding window keeps the most recent tokens. Learned gates mix the three outputs.}}

### The gated sum

Each branch runs its own ordinary attention over its own small set of keys and values. Then a tiny network looks at the current token and decides how much to trust each branch:

$$
o^*_t = \sum_{c \,\in\, \{\text{cmp},\, \text{slc},\, \text{win}\}} g^c_t \cdot \mathrm{Attn}\big(q_t,\ \tilde K^c_t,\ \tilde V^c_t\big)
$$

- $$o^*_t$$ is the output of NSA for token $$t$$.
- $$c$$ names a branch: compression (cmp), selection (slc) or the sliding window (win).
- $$\tilde K^c_t$$ and $$\tilde V^c_t$$ are the keys and values that branch $$c$$ lets token $$t$$ see.
- $$\mathrm{Attn}$$ is normal attention of the query $$q_t$$ over those keys and values.
- $$g^c_t$$ is the **gate** of branch $$c$$, a number between 0 and 1. A small MLP with a sigmoid makes it from token $$t$$. The sigmoid, $$\sigma(x) = 1 / (1 + e^{-x})$$, turns any number into one between 0 and 1, and $$x = 0$$ gives 0.5. Each gate is computed on its own, so the three need not add up to 1.

**By hand.** Let each branch output one number: compression 2.0, selection 5.0, window 1.0. Let the gates be 0.1, 0.8 and 0.5. Then $$o^* = 0.1 \times 2.0 + 0.8 \times 5.0 + 0.5 \times 1.0 = 0.2 + 4.0 + 0.5 = 4.7$$. This token trusts the selected blocks most. The paper does not publish gate values of its trained model, so there are no real numbers to put in here.

The gates are numbers between 0 and 1, not a choice of one branch. So the model can blend the three views, and gradients flow through all of them during training. That last point is what "natively trainable" means.

### Branch 1: compression

Take a block of consecutive keys, feed them to a small network, and get one key that stands for the whole block. It works like a chapter summary:

$$
\tilde K^{\text{cmp}}_t = \Big\{\, \varphi\big(k_{id+1\,:\,id+l}\big) \;\Big|\; 0 \le i \le \Big\lfloor \frac{t - l}{d} \Big\rfloor \Big\}
$$

- $$\varphi$$ is a small learned network (an MLP that also knows each key's place inside the block).
- $$k_{id+1\,:\,id+l}$$ is one block: the keys from number $$id+1$$ to number $$id+l$$.
- $$l$$ is the block length, and $$d$$ is the stride, the distance between the starts of two blocks.
- $$i$$ counts the blocks, and the floor brackets $$\lfloor\ \rfloor$$ round down.

**By hand.** Take $$t = 8$$ keys, blocks of $$l = 4$$ and a stride of $$d = 2$$. The index $$i$$ runs from 0 to $$\lfloor (8 - 4) / 2 \rfloor = 2$$. The three blocks are keys 1 to 4, keys 3 to 6 and keys 5 to 8. So 8 keys become 3 compressed keys, and the blocks overlap by half.

**The real numbers.** NSA uses $$l = 32$$ and $$d = 16$$. At $$t = 65{,}536$$ that gives $$\lfloor 65{,}504 / 16 \rfloor + 1 = 4{,}095$$ summary keys. The query attends to these summaries, so it sees the whole past at low resolution.

### Branch 2: selection, in whole blocks

The compression branch does more than give a coarse view. Its attention scores already say which parts of the past matter. NSA reuses them as importance scores for **selection blocks** of 64 tokens. It then reads the top 16 blocks in full. So NSA needs no separate scorer: the scores are a by-product of the compression branch.

The two kinds of blocks do not line up. Compression blocks are 32 tokens long and start every 16 tokens. Selection blocks are 64 tokens long and lie side by side. So each selection block adds up the weights of the compression blocks that overlap it. With NSA's sizes, for one head and a selection block $$j$$ away from the edges:

$$
b_j = p_{4j-4} + 2\,p_{4j-3} + 2\,p_{4j-2} + 2\,p_{4j-1} + p_{4j}
$$

$$p_i$$ is the attention weight that the query gave to compressed key $$i$$, and $$b_j$$ is the importance of selection block $$j$$. In this formula both kinds of block are counted from 1. This is the paper's Equation 9, a double sum, with $$l' = 64$$, $$l = 32$$ and $$d = 16$$ put in. By hand: the five weights 0.1, 0.2, 0.3, 0.2 and 0.1 give $$0.1 + 0.4 + 0.6 + 0.4 + 0.1 = 1.6$$. The paper prints no weights of its trained model.

Of the 16 blocks, three are fixed: the very first block and the two most recent ones. The other 13 go to the blocks with the largest importance.

Why whole blocks and not single tokens? The answer is the hardware.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §3.3.2 · page 7
> [![The blockwise selection paragraph, with significantly higher throughput for continuous block accesses compared to random index-based reads highlighted](/img/deepseek/papers/p5-nsa-blockwise.png)](/img/deepseek/papers/p5-nsa-blockwise.png)
>
> **What it says:** "Blockwise selection is crucial to achieve efficient computation on modern GPUs", because GPUs show "significantly higher throughput for continuous block accesses compared to random index-based reads". Blocks also suit the GPU's Tensor Cores.
>
> **What it means:**
>
> GPU memory works like a warehouse where a forklift carries a full pallet in one trip. Ask for 64 boxes that sit next to each other and you get them in one trip. Ask for 64 boxes scattered over the warehouse and you need many trips for the same amount of goods. Reading contiguous blocks keeps the memory bus full.
>
> This is what "hardware-aligned" in the title means. The method is designed around how the chip moves data, not only around how many multiplications it saves. DSA, a few months later, would drop the blocks and pick single tokens. It could do that only because its latent entries are large and shared by all heads.

A second hardware rule decides **who** chooses the blocks. When heads share one cache, as in GQA or MQA ([Attention, Part 2](attention-2-mqa-gqa-mla.md)), NSA adds up the importance scores of all heads in a group. So the whole group picks the same blocks. If 16 heads each picked their own 16 blocks, the group could load 256 blocks, and the saving would be gone. DSA takes this rule to the end: in V3.2, all 128 heads of a layer share one selection.

### Branch 3: the sliding window

The nearest words are the easiest signal in language, and a model learns them first. The paper's worry is that this easy signal takes over the learning of the other two branches. So NSA gives the last 512 tokens their own branch, with its own keys and values. The paper says this lets the other two branches learn "without being shortcutted by local patterns". The selection branch still reads the two most recent blocks, so the recent tokens are not hidden from it. The window is a training trick, not a cost trick.

### How many keys one query reads

Add the three branches:

$$
N_t = \frac{t}{d} + n\,l' + w
$$

- $$N_t$$ is the number of keys that one query at position $$t$$ reads.
- $$t/d$$ counts the compressed keys, one per stride of $$d = 16$$ tokens.
- $$n\,l'$$ counts the selected keys: $$n = 16$$ blocks of $$l' = 64$$ tokens.
- $$w = 512$$ is the sliding window.

Start with the shortest length of the paper, $$t = 8{,}192$$:

$$
N_t = \frac{8{,}192}{16} + 16 \times 64 + 512 = 512 + 1{,}024 + 512 = 2{,}048
$$

Full attention reads 8,192 keys there, so NSA reads 4 times fewer. Now the longest, $$t = 65{,}536$$:

$$
N_t = \frac{65{,}536}{16} + 16 \times 64 + 512 = 4{,}096 + 1{,}024 + 512 = 5{,}632
$$

Full attention reads 65,536 keys at that position, so NSA reads 11.6 times fewer. The paper rounds the compressed keys to $$t/d$$. The exact count from the compression formula is 4,095, one fewer, and our calculator prints both.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · Table 4 · page 14
> [![Table 4 of the NSA paper: full attention reads 8192, 16384, 32768 and 65536 tokens; NSA reads 2048, 2560, 3584 and 5632; expected speedup 4x, 6.4x, 9.1x, 11.6x; the caption phrase expected speedup is approximately linear with the volume of memory access is highlighted](/img/deepseek/papers/p5-nsa-table4.png)](/img/deepseek/papers/p5-nsa-table4.png)
>
> **What it says:** memory access per decoding step, in tokens: 2,048 to 5,632 for NSA against 8,192 to 65,536 for full attention. Because decoding is memory-bound, "the expected speedup is approximately linear with the volume of memory access".
>
> **What it means:**
>
> If decode is limited by reading, then reading 11.6 times less should make the attention step about 11.6 times faster. Note the word "expected". The 11.6 in the abstract and in Figure 1 comes from this count, not from a timed decoding kernel. It is a sound estimate, but it is an estimate.
>
> The ratio also grows with the context. At 8K the fixed part (1,024 selected plus 512 window keys) is a large share of the reads. At 64K it is small, and the compressed keys, one per 16 tokens, dominate. NSA's decode cost still grows in proportion to $$t$$, only 16 times more slowly.

{{FIG:nsa_reads|Keys read per decoding step by full attention and by NSA, at 8K to 64K tokens (our calculator with the paper's settings; the same numbers as the paper's Table 4).}}

The training kernels were timed for real, on a machine with 8 A100 GPUs. Against FlashAttention-2 written in the same language (Triton), the NSA forward pass is 2.1, 3.8, 6.3 and 9.0 times faster at 8K, 16K, 32K and 64K. The backward pass gains less: 1.1, 2.0, 3.4 and 6.0 times. The paper does not explain the gap. At 8K the backward pass is barely faster. Sparse attention pays off only at lengths where the skipped work outweighs the fixed overheads, and DSA meets the same rule.

And quality? The test model was a 27-billion-parameter mixture of experts with 3 billion active parameters, trained from scratch. NSA matched or beat the same model with full attention. It scored higher on 7 of 9 general benchmarks and got perfect retrieval in a 64K needle-in-a-haystack test. On the LongBench long-context suite it averaged 0.469 against 0.437 for full attention.

These are the authors' own results on their own model. They show that native training works at that scale, not that NSA beats full attention in general.

<details><summary>Research notes: more passages of the NSA paper</summary>

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §3.2 · page 6
> [![Equation 5 of the NSA paper, the output as a sum over strategies of a gate times attention over remapped keys and values, with compression, selection, and sliding window and derived from input features via an MLP and sigmoid activation highlighted](/img/deepseek/papers/p5-nsa-framework.png)](/img/deepseek/papers/p5-nsa-framework.png)
>
> **What it says:** the output is $$o^*_t = \sum_{c \in C} g^c_t \cdot \mathrm{Attn}(q_t, \tilde K^c_t, \tilde V^c_t)$$ with $$C$$ = {cmp, slc, win}, "compression, selection, and sliding window". Each gate $$g^c_t \in [0, 1]$$ is "derived from input features via an MLP and sigmoid activation".
>
> **What it means:**
>
> The gates let each token choose its own mix. A token that continues a sentence may turn up the sliding window. A token that answers a question about page 3 may turn up selection. These two cases are our examples, not results from the paper.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §3.3.1 · page 6
> [![Equation 7 of the NSA paper, compressed keys as a learnable map phi applied to blocks of keys, with phi is a learnable MLP with intra-block position encoding to map keys in a block to a single compressed key highlighted](/img/deepseek/papers/p5-nsa-compression.png)](/img/deepseek/papers/p5-nsa-compression.png)
>
> **What it says:** compressed keys are $$\varphi(k_{id+1:id+l})$$ for each block, where $$l$$ is the block length, $$d$$ the stride between blocks, and "φ is a learnable MLP with intra-block position encoding to map keys in a block to a single compressed key".
>
> **What it means:**
>
> Take 32 consecutive keys, feed them to a small network, and get one key that stands for the whole block. It works like a chapter summary. The query attends to these summaries, so it sees the whole past at low resolution. With blocks of 32 starting every 16 tokens, 64K tokens become about 4,096 summary keys.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §3.3.3 · page 8
> [![The sliding window paragraph, with without being shortcutted by local patterns highlighted](/img/deepseek/papers/p5-nsa-sliding.png)](/img/deepseek/papers/p5-nsa-sliding.png)
>
> **What it says:** local patterns "adapt faster and can dominate the learning process". A dedicated window branch lets the other two branches learn "without being shortcutted by local patterns". Each branch also gets its own keys and values.
>
> **What it means:**
>
> The nearest words are the easiest signal in language, and a model learns them first. A separate window branch, with its own keys and values, keeps that easy signal away from the learning of the other two branches. It is a training trick, not a cost trick, and it shows why "trained natively" matters.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §4.1 · page 10
> [![The NSA settings: compression block size 32, sliding stride 16, selected block size 64, selected block count 16 and sliding window size 512, with three phrases highlighted](/img/deepseek/papers/p5-nsa-hparams.png)](/img/deepseek/papers/p5-nsa-hparams.png)
>
> **What it says:** "compression block size $$l$$ = 32, sliding stride $$d$$ = 16, selected block size $$l'$$ = 64, selected block count $$n$$ = 16 (including fixed activating the 1 initial block and 2 local blocks), and sliding window size $$w$$ = 512."
>
> **What it means:**
>
> These five numbers fix how many keys one query reads. The 16 selected blocks always include the very first block and the two most recent ones.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §5.1 · page 13
> [![The training speed paragraph, with up to 9.0x forward and 6.0x backward speedup at 64k context-length highlighted](/img/deepseek/papers/p5-nsa-speed.png)](/img/deepseek/papers/p5-nsa-speed.png)
>
> **What it says:** against Triton-based FlashAttention-2, NSA "achieves progressively greater speedups as context length increases, up to 9.0× forward and 6.0× backward speedup at 64k context-length."
>
> **What it means:**
>
> This is measured, on an 8-GPU A100 machine, with both kernels written in the same language (Triton). The forward pass is 2.1, 3.8, 6.3 and 9.0 times faster at 8K, 16K, 32K and 64K. The backward pass gains less: 1.1, 2.0, 3.4 and 6.0 times. The paper does not explain the gap.
>
> At 8K the backward pass is barely faster. Sparse attention pays off only at lengths where the skipped work outweighs the fixed overheads. DSA meets the same rule.

</details>

### From NSA to DSA: what DeepSeek kept and what it dropped

Seven months after the NSA paper, DSA appeared in DeepSeek-V3.2-Exp. It is not NSA with new numbers. It keeps one idea, drops two, and adds one.

| | NSA (Feb 2025) | DSA (Sep 2025) |
|---|---|---|
| What is selected | whole blocks of 64 tokens | single tokens |
| Who scores | the compression branch, for free | a separate lightning indexer |
| Branches | compression + selection + window, gated | one: attention over the top-k |
| Shared selection | per group of heads | all 128 heads of a layer |
| How trained | from scratch | continued training of an existing model |
| Tested on | 27B research model | the 671B production model |

The biggest change is the last two rows. DeepSeek did not want to train a new 671B model from scratch to try sparse attention. It wanted to add sparsity to V3.1-Terminus, a model already trained with dense MLA. That decided the design. The new parts had to fit around MLA without changing it, and they had to learn in continued training.

## Our experiment: a lightning indexer from scratch

[Attention, Part 3](attention-3-sliding-window-sparse.md) trained an indexer on a real 0.5B model. Here we do something smaller and more controlled. We build the whole DSA path from scratch on random tensors, with V3.2's shape in miniature, and measure everything. The script is `part5_indexer.py` and runs on a laptop CPU in under a minute.

The setting has 4,096 cached tokens and 16 query heads that share one 32-number latent per token (MQA mode). The indexer has 16 heads of 16 numbers. Each query keeps $$k = 64$$ tokens. That is 1.56% of the cache, the same share as 2,048 of 131,072 in V3.2. The "main model" is two fixed random matrices. The hidden states are 64 numbers drawn from a normal distribution. One fixed random vector, drawn the same way, is added to all of them, because real hidden states are not centred on zero. The scores of the main attention are multiplied by 3 before the softmax, so that a few tokens stand out. The random seed is 0.

The indexer is the formula, line for line:

```python
class Indexer(torch.nn.Module):
    """I[t,s] = sum_j w[t,j] * ReLU(q_I[t,j] . k_I[s])."""
    def __init__(self):
        super().__init__()
        self.wq = torch.nn.Linear(D, HI * DI, bias=False)          # query token -> HI small queries
        self.wk = torch.nn.Linear(D, DI, bias=False)               # earlier token -> ONE small key
        self.ww = torch.nn.Linear(D, HI, bias=False)               # query token -> one weight per head

    def forward(self, h_q, h_kv, fp8=False):
        B = h_q.shape[0]
        q = self.wq(h_q).view(B, T, HI, DI)                        # (B,T,HI,DI)
        k = self.wk(h_kv)                                          # (B,L,DI)
        if fp8:                                                    # round to 8-bit floats (the maths stays in FP32)
            q = q.to(torch.float8_e4m3fn).float()
            k = k.to(torch.float8_e4m3fn).float()
        w = self.ww(h_q)                                           # (B,T,HI)
        dots = torch.einsum('btjd,bsd->btjs', q, k)                # (B,T,HI,L)
        return torch.einsum('btj,btjs->bts', w, F.relu(dots))      # (B,T,L): the index scores
```

The sparse attention gathers the 64 selected latents and attends over them only:

```python
def sparse_attention(q, c, idx):
    """Method 1: gather the k selected latents and attend over them only. idx: (B,T,K)."""
    B = q.shape[0]
    sel = torch.gather(c.unsqueeze(1).expand(B, T, L, DC), 2, idx.unsqueeze(-1).expand(B, T, K, DC))  # (B,T,K,DC)
    s = TEMP * torch.einsum('bhtc,btkc->bhtk', q, sel) / math.sqrt(DC)
    a = torch.softmax(s, -1)
    return torch.einsum('bhtk,btkc->bthc', a, sel)                 # (B,T,H,DC)
```

Then the script runs a dense warm-up. That is the first of DeepSeek's two training stages, which [the page before](deepseek-5-sparse-attention-and-v3-2.md#teaching-the-indexer-two-stages-of-continued-training) explains. The main model is frozen, and only the indexer trains, with $$D_{\mathrm{KL}}(p \,\|\, \mathrm{Softmax}(I))$$, for 400 steps on fresh random sequences. It tests on a fixed batch that it never trained on. Here is the full output:

```text
Setup: 4,096 cached tokens, 32 queries per sequence, 16 heads sharing one 32-dim latent, indexer 16 heads x 16 dims, keep k = 64 (1.56%)
Dense attention: the best 64 tokens hold 90.1% of the head-summed attention on average

warm-up step    1: KL loss 11.653 per query
warm-up step   25: KL loss 4.727 per query
warm-up step  100: KL loss 2.308 per query
warm-up step  200: KL loss 1.855 per query
warm-up step  400: KL loss 1.134 per query
warm-up took 37 s on CPU

selector                attention kept  recall of true top-k  output error
random tokens                     1.5%                  1.6%         71.9%
untrained indexer                 2.0%                  2.0%         74.1%
trained indexer                  77.1%                 56.6%         17.2%
oracle (true top-k)              90.1%                100.0%          5.0%

k =    16 ( 0.39% of tokens): attention kept, trained indexer  52.9%, oracle  73.2%, random   0.4%
k =    32 ( 0.78% of tokens): attention kept, trained indexer  65.6%, oracle  83.0%, random   0.8%
k =    64 ( 1.56% of tokens): attention kept, trained indexer  77.1%, oracle  90.1%, random   1.6%
k =   128 ( 3.12% of tokens): attention kept, trained indexer  86.2%, oracle  94.8%, random   3.1%
k =   256 ( 6.25% of tokens): attention kept, trained indexer  92.8%, oracle  97.7%, random   6.2%
k =   512 (12.50% of tokens): attention kept, trained indexer  97.0%, oracle  99.1%, random  12.5%
k =  1024 (25.00% of tokens): attention kept, trained indexer  99.0%, oracle  99.8%, random  25.0%

FP8 indexer (float8_e4m3fn q and k): 95.2% of the selected tokens are the same as in FP32
Method 1 (gather 64 latents) vs Method 2 (SDPA with a mask over all 4,096): max difference 4.8e-06

Multiply-adds per query token:
  dense attention:          16 x (32+32) x 4,096 = 4,194,304
  DSA indexer:              16 x 16 x 4,096      = 1,048,576
  DSA main (top-64):        16 x (32+32) x 64     = 65,536
  DSA total:                1,114,112  (3.8x fewer than dense)
```

"Attention kept" is the share of the true head-summed attention that falls on the selected tokens. "Recall" is the share of the true top 64 that the selector also picked. "Output error" is the length (L2 norm) of the difference between the sparse and the dense output, divided by the length of the dense output. Both lengths are taken over the whole test batch.

- **Random tokens** keep 1.5% of the attention, as expected from picking 1.56% of tokens blindly. The output is badly wrong (72% error).
- **The untrained indexer** is no better than random.
- **The trained indexer** keeps 77.1% of the attention after 37 seconds of warm-up. The output error falls to 17.2%. It finds only 56.6% of the exact top 64. But the tokens it misses have small weights, so most of the attention mass is still covered.
- **The oracle**, the true top 64, keeps 90.1% with a 5.0% error. No selector can keep more attention at this $$k$$. A different choice could still give a smaller output error, because the error also depends on the values.

{{FIG:toy|Share of the true attention held by the selected tokens, against k, in our toy (4,096 cached tokens). The trained indexer closes most of the gap to the oracle as k grows. Random selection keeps only k divided by 4,096.}}

Three more lines answer three more questions. FP8: rounding the indexer's queries and keys to 8 bits changes only 4.8% of the selected tokens. Our script rounds the numbers and then multiplies in 32 bits; it has no FP8 kernel. So this shows that a ranking survives coarse numbers, which is what lets DeepSeek run the indexer in FP8. It says nothing about speed. Method 2: PyTorch's own `scaled_dot_product_attention`, given a mask that allows only the selected tokens, gives the same output as our gather to within $$4.8 \times 10^{-6}$$. So the from-scratch sparse attention is correct. And the multiply-adds: 3.8 times fewer than dense here.

Why only 3.8 times, against 13.4 for V3.2 at 128K by our count? Our toy indexer is large next to its main attention: a ratio of 4 per pair, against 17 in V3.2. Both keep the same share of the tokens, 1 in 64. So the saving is $$1 / (1/4 + 1/64) = 3.8$$ here and $$1 / (1/17 + 1/64) = 13.4$$ for V3.2.

> [!WARNING] What the toy cannot show
> Random hidden states have no meaning, so the toy shows the mechanism, not the quality of a language model. Our "main model" never trains, so there is no Stage 2. Real attention has structure that our random matrices lack, such as recent tokens and repeated names. And our hidden states needed a shared mean direction. With pure zero-mean noise, the per-query weights $$w$$ flip sign at random, and the indexer failed to learn. Real hidden states have such shared directions, but this is a property of our toy data, not a claim about DeepSeek's.

## DeepSeek-V3.2 and V3.2-Speciale (December 2025)

On 1 December 2025 DeepSeek released **V3.2** and **V3.2-Speciale**, both under the MIT license, and the arXiv paper followed the next day. The architecture is the same as V3.2-Exp: DSA on MLA, 671B parameters, 37B active, 128K context. The difference is post-training. The paper says post-training also "employs sparse attention in the same way as the sparse continued pre-training stage".

Specialist models for maths, coding, reasoning and agent tasks generate training data. Then one mixed reinforcement-learning stage with GRPO trains reasoning, agent skills and alignment together. DeepSeek says its RL budget now "exceeds 10% of the pre-training cost". [The page on R1 and reasoning by RL](deepseek-4-r1-and-reasoning-by-rl.md) covers that training in detail.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §3 · page 6
> [![The paragraph on DeepSeek-V3.2 and DeepSeek-V3.2-Speciale, with trained exclusively on reasoning data with a reduced length penalty during RL highlighted](/img/deepseek/papers/p5-v32-speciale.png)](/img/deepseek/papers/p5-v32-speciale.png)
>
> **What it says:** V3.2-Speciale is "an experimental variant" built to explore extended thinking. It "was trained exclusively on reasoning data with a reduced length penalty during RL", and it also uses the dataset and reward method of DeepSeekMath-V2 for mathematical proofs.
>
> **What it means:**
>
> A length penalty tells a model in RL training that long answers cost something. Reduce it, and the model learns to think for much longer before it answers. Speciale is the same network as V3.2, trained to think for much longer.
>
> Long thinking means long decode. On the AIME 2025 maths contest, Speciale used about 23,000 output tokens per problem on average, and about 77,000 on Codeforces problems. Every one of those tokens is a decode step at a growing position. That is the right side of the decode curve in Figure 3, where DSA cuts cost the most.

The paper reports Speciale at gold-medal level in four 2025 competitions. It scored 35 of 42 points at the IMO and 492 of 600 at the IOI. It also reached gold at the Chinese Mathematical Olympiad and solved 10 of 12 problems at the ICPC World Finals. It scored 96.0 on AIME 2025.

The competition scores came with a large budget at test time. For the IOI, the team sampled 500 solutions per problem and filtered them down to the 50 submissions that the rules allow. For the ICPC it sampled 32 per problem. For the IMO and the CMO, the model ran a loop of generate, verify and refine.

Speciale had no tool calls. It was served only through a temporary API endpoint until 15 December 2025, at the same price as V3.2.

### Where V3.2 and DSA are today

From 1 December 2025, the API names `deepseek-chat` and `deepseek-reasoner` served V3.2 without and with thinking. On 24 April 2026 DeepSeek moved both names to V4-Flash, by its own change log. In January 2027 the pricing page lists only `deepseek-flash` (V4.1-Flash) and `deepseek-v4-pro`. So DeepSeek's API no longer lists V3.2.

The weights of V3.2-Exp, V3.2 and V3.2-Speciale are still on Hugging Face under the MIT license. And DSA itself lives on. On 10 September 2026 DeepSeek released DeepSelect, a library of top-k kernels. Its README names V3.2, V4 and V4.1 as models that use DeepSeek Sparse Attention. [The page on V4](deepseek-6-v4-and-v4-1.md) shows how V4 runs the same kind of indexer over a compressed cache. [The page on the late-2026 releases](deepseek-late-2026-releases.md) covers the newest kernels and models.

> [!TIP] In production
> DeepSeek's V3.2-Exp page lists SGLang images for H200, AMD MI350 and NPUs, launched with `--tp 8 --dp 8 --enable-dp-attention`. The vLLM recipe uses 8 H200, H20 or B200 GPUs with `-dp 8 --enable-expert-parallel` and an FP8 KV cache. Each GPU runs the attention of its own requests, and the experts are spread across GPUs. [The page on running DeepSeek](deepseek-7-running-deepseek.md) explains these setups.

<details><summary>Research notes: sources, versions and loose ends</summary>

- **Which document.** V3.2-Exp came with its own technical report as a PDF in the GitHub repository (29 September 2025), "DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention". The arXiv paper 2512.02556 (2 December 2025, one version) repeats its DSA sections and extends them. All quotes and page numbers here are from the arXiv version.
- **NSA training tokens.** The NSA paper says the 27B model was pre-trained on "260B tokens" in §1 (page 3) and on "270B tokens of 8k-length texts" in §4.1 (page 10). We do not know which is right.
- **NSA decode speed.** The 11.6x for decoding is the memory-access ratio of Table 4 ("expected speedup"), not a timed kernel. The forward (9.0x) and backward (6.0x) numbers are timed, on A100 GPUs with Triton kernels.
- **Indexer size.** From the V3.2-Exp `model.py` shapes: `wq_b` 1,536 x 8,192, `wk` 7,168 x 128, `weights_proj` 7,168 x 64, plus a LayerNorm of 128. About 14.0M weights per layer, 0.85B over 61 layers. Exactly 851,524,864 with the LayerNorm. DeepSeek still describes V3.2 as a 671B model, and the Hugging Face page counts 685B stored parameters, which includes the multi-token prediction module.
- **The 48,068 bytes.** The indexer key cache layout (128 FP8 bytes + one float32 scale per 128 numbers) comes from the `k_cache` and `k_scale_cache` buffers in `model.py`. The MLA row (512 FP8 bytes, 16 bytes of scales, 128 bytes of BF16 RoPE key) comes from FlashMLA's README at commit ba89a34. The sum matches the V4.1-Flash paper's Figure 1(b). The same README says that the dense decoding kernel reads BF16 or FP16 caches, so the 40,016-byte dense FP8 cache in our table is a what-if.
- **FlashMLA today.** The FlashMLA release of 30 September 2026 removed support for Hopper GPUs and for V3, V3.2 and V4.0. Its current README describes only the newer layouts. The V3.2 kernels and the 656-byte row are in the earlier history of the repository.
- **The demo code fix.** The V3.2-Exp model card notes on 17 November 2025 that earlier demo code applied RoPE in the indexer with an interleaved layout, where a non-interleaved layout is needed. The card says this could lower quality and is now fixed.
- **Figure 3 values.** Read from the PDF's vector paths, not by eye. The strokes of the decode panel stop 2 tokens short of the axis ends; we clamp to the drawn range.
- **Our calculator's limits.** It counts the attention core only, in multiply-adds. It ignores the indexer's projections, softmax, top-k sorting, and kernel efficiency. It treats FP8 and BF16 operations as equal unless stated. "Weights" uses 2 x 37B FLOPs per token.
- **The API cut.** Verified on DeepSeek's release note (news250929): "API prices cut by 50%+". The exact prices come from Wayback Machine captures of the pricing page on 6 September 2025 and 4 October 2025.
- **The API names.** From DeepSeek's change log (api-docs.deepseek.com/updates), read on 1 January 2027: V3.2-Exp from 29 September 2025, V3.2 from 1 December 2025, V4-Flash from 24 April 2026. The log planned to end the two old names on 24 July 2026; we could not confirm that it happened.
- **DeepSelect.** Version 1.0.0 is dated 10 September 2026 and version 1.1.0 is dated 26 November 2026 in its README. The "2 ~ 20x" speed claim is DeepSeek's own.

</details>

> [!TAKEAWAYS]
> - NSA (February 2025) mixes three gated branches: compressed block summaries, 16 selected blocks of 64 tokens, and a 512-token window.
> - At 64K, NSA reads 5,632 keys, not 65,536. Its training kernels ran up to 9.0 times faster forward on A100s. No released model used it as published.
> - DSA kept the shared selection, dropped the blocks and the branches, and added a separate indexer, so that an existing model could learn it.
> - In our toy, a trained indexer that keeps 1.56% of the tokens keeps 77.1% of the attention; the best possible choice keeps 90.1%.
> - V3.2 and V3.2-Speciale (December 2025) keep the V3.2-Exp architecture. Speciale's very long reasoning is the kind of decode that DSA makes cheap.
> - DeepSeek's API moved on to V4 on 24 April 2026, and V4 still uses DSA.

**Next:** [V4 and V4.1](deepseek-6-v4-and-v4-1.md). DSA left the cache as large as before and the indexer still reading every token. V4 compresses the cache itself with hybrid compressed and sparse attention, and reaches a million tokens of context.

## References

1. J. Yuan et al. [*Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*](https://arxiv.org/abs/2502.11089). ACL 2025.
2. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
3. DeepSeek-AI. [*DeepSeek-V3.2-Exp technical report (PDF)*](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) and [repository](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp). 2025.
4. Hugging Face: [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp), [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2), [DeepSeek-V3.2-Speciale](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Speciale).
5. DeepSeek API: [V3.2 release, 1 Dec 2025](https://api-docs.deepseek.com/news/news251201), [change log](https://api-docs.deepseek.com/updates) and [pricing](https://api-docs.deepseek.com/quick_start/pricing).
6. Kernels: [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [DeepSelect](https://github.com/deepseek-ai/DeepSelect).
7. vLLM recipe: [DeepSeek-V3.2-Exp](https://docs.vllm.ai/projects/recipes/en/latest/DeepSeek/DeepSeek-V3_2-Exp.html).
8. Our code, in `code/deepseek/`: `part5_indexer.py` (the from-scratch indexer), `part5_cost.py` (the NSA key counts).
