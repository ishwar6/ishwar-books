---
title: "Attention, Part 2: MQA, GQA and MLA"
description: "How today's models remember a long chat in less memory: MQA, GQA and MLA from zero, worked by hand, checked against a real model's layer, and measured. Why DeepSeek-V3 stores less per token than a small Llama."
date: 2026-10-04
tags: [attention, kv-cache, llm]
series: "Attention, From the Ground Up"
series_part: 2
motif: kv
accent: "#5fd4b0"
---

A chatbot keeps a record of every token it has read. Each new token adds to the record, and the model reads the whole record again for every word it writes. Engineers call it the **KV cache**.

Here is a surprise. DeepSeek-V3 has about 80 times as many weights as Llama 3.1 8B. Yet each token adds *less* to its record: **68.6 KiB**, against **128 KiB** for the small Llama. (A KiB is 1,024 bytes. Both use 2 bytes per number.)

How can a much larger model remember a chat in less space? There are two ways. The heads of [Part 1](attention-1-self-attention.md) can **share** what they store, or they can store a **compressed** version of it.

{{SK:a2_map|The path of this page. The first four stops are the main idea. The last two show the algebra that makes the fourth one work.}}

> [!TIP] The whole idea in one minute
> While a model writes, it keeps a **key** and a **value** of every earlier token, for every head. That store is large, and every step must read all of it. The **queries** are not stored, so a model can keep all its query heads and save on the rest.
>
> **MQA** keeps one key/value pair for all heads. **GQA** keeps one for each group of heads. **MLA** keeps one short, compressed note, and every head reads it in its own way.

## The memory problem: the KV cache

A chatbot writes one token at a time. The newest token makes a query, a key and a value. The query is compared with its own key and with the key of every earlier token, and the values are mixed. The mask of Part 1 stops an earlier token from seeing anything that comes later. So its keys and values never change, and the model computes them once and keeps them. That store is the **KV cache**.

{{SK:a2_notes|In short: the newest word uses its query once. Its key and its value stay in memory for every word that comes later.}}

The query is **not** in the cache, and that is the opening for this whole page. A model can ask with many heads and still store little.

### How big is it?

In the multi-head attention of Part 1 (**MHA**), every head stores one key and one value for every token. Count the numbers, then multiply by the bytes per number:

$$
\text{bytes per token} = L \times H \times (d_k + d_v) \times b
$$

$$L$$ is the number of layers, and $$H$$ is the number of key/value heads in each layer. $$d_k$$ and $$d_v$$ are how many numbers one key and one value have, and $$b$$ is the bytes per number, usually 2. In most models keys and values are equally long. Call that length $$d_h$$, and the equation becomes

$$
\text{bytes per token} = 2 \times L \times H \times d_h \times b
$$

Here the 2 counts one key and one value. Try a toy model with 1 layer, 8 heads and 4 numbers per key: 2 × 1 × 8 × 4 × 2 = **128 bytes** per token.

Now Llama 2 7B, with 32 layers, 32 heads and 128 numbers per key: 2 × 32 × 32 × 128 × 2 = 524,288 bytes.

| Llama 2 7B | KV cache |
|---|---|
| One token | 512 KiB |
| One chat of 4,096 tokens | 2 GiB |
| Thirty such chats | 60 GiB |

### Why reading the cache is the real cost

The cache does not only fill memory. To write one token, the GPU must **read** all the weights and the whole cache. So a step takes at least about this long:

$$
t_{\text{step}} \;\geq\; \frac{\text{bytes of weights} + \text{bytes of KV cache}}{\text{memory bandwidth}}
$$

$$t_{\text{step}}$$ is the time for one step, and the bandwidth is how many bytes per second the memory can deliver. An H100 (the SXM version) delivers at most 3.35 TB/s. The weights of Llama 2 7B are about 14 GB in 16-bit numbers. (1 GB is a billion bytes, so 1 GiB is 1.07 GB.)

- **One chat:** the cache is 2.1 GB, and the weights are most of the reading.
- **Seven chats:** the caches are 15 GB together, already more than the weights.
- **Thirty chats:** the caches are 64.4 GB. The reads alone take (14 + 64.4) ÷ 3,350 = 0.023 seconds, and 82% of those bytes are cache.

This is an estimate for perfect reading, not a measurement. [Part 1 of the inference series](llm-inference-1-prefill-and-decode.md) shows why the arithmetic is much faster than this reading. (A mixture-of-experts model reads only a part of its weights at each step, so for it the first term is smaller.)

Two parts of the formula for the bytes can change without a smaller model. One is the number of key/value heads $$H$$. The other is what each head stores. MQA and GQA change the first. MLA changes the second.

{{SCENE:attn_store|What each token leaves in memory. Every new word brings eight query heads, which are used and gone, and leaves its keys and values behind. Change the design and watch the store that grows. This is a toy model with 8 heads. The more heads a model has, the more it can save.}}

## Multi-query attention (MQA): one key/value head for everyone

In 2019 Noam Shazeer gave the most extreme answer. Keep all the query heads, but let the whole layer share **one key head and one value head**. Think of eight people with eight different questions who all search the same single card index.

> [!PAPER] Shazeer (2019), Fast Transformer Decoding: One Write-Head is All You Need · Section 3, Multi-Query Attention · page 5
> [![The definition of multi-query attention: identical to multi-head attention except that the heads share a single set of keys and values](/img/attention/papers/shazeer-definition.png)](/img/attention/papers/shazeer-definition.png)
>
> **What it says:** Multi-query attention "is identical except that the different heads share a single set of keys and values". In the code, you simply delete the head letter "h" from the key and value shapes.
>
> **What it means:**
>
> Each head still has its own query, so eight heads can still look at eight different places. But all of them see each earlier word through the same key, and take the same value from it.
>
> One deleted letter makes the cache as many times smaller as there are heads.

In the formula, $$H$$ becomes 1:

$$
\text{MQA bytes per token} = 2 \times L \times 1 \times d_h \times b
$$

Our toy model drops from 128 bytes to 2 × 1 × 1 × 4 × 2 = 16. A real example is Falcon-7B, where 71 query heads of length 64 share one pair. That gives 2 × 32 × 1 × 64 × 2 = 8,192 bytes, or **8 KiB per token**.

The paper measured what this costs in quality, on English-to-German translation.

> [!PAPER] Shazeer (2019) · Section 4, Experiments · page 8, Tables 1 and 2
> [![Table 1 of the multi-query paper: translation quality of multi-head and multi-query models, with the multi-query row highlighted](/img/attention/papers/shazeer-table1.png)](/img/attention/papers/shazeer-table1.png)
> [![Table 2 of the multi-query paper: training and inference costs in microseconds per output token, with the multi-query row highlighted](/img/attention/papers/shazeer-table2.png)](/img/attention/papers/shazeer-table2.png)
>
> **What it says:** Quality barely moves: BLEU 26.5 against 26.7 on the dev set. But the decoder's time per token drops from **46 to 3.8 microseconds**, about **12 times faster**, and beam search from 203 to 32.
>
> **What it means:**
>
> BLEU is a translation score, and higher is better. The time for training does not change (13.2 against 13.0). The gain is only in writing, where the cache is read again and again.
>
> These are not the waiting times of one user. The test wrote 1,024 sentences at once. One step took 47 ms, and 47 ms ÷ 1,024 = 46 microseconds for each token.
>
> On this small task the loss was tiny. In other models and tasks it was larger, and that is why the next idea exists.

The DeepSeek-V2 paper sums up the later experience: MQA and GQA "require a smaller magnitude of KV cache, but their performance does not match MHA."

<details>
<summary>The abstract that named the real bottleneck</summary>

> [!PAPER] Shazeer (2019) · Abstract · page 1
> [![The abstract of the multi-query attention paper, highlighting that incremental inference is slow because of memory bandwidth, and the proposal to share keys and values across heads](/img/attention/papers/shazeer-abstract.png)](/img/attention/papers/shazeer-abstract.png)
>
> **What it says:** Training is fast because it runs in parallel, but writing ("incremental inference") is slow "due to the memory-bandwidth cost of repeatedly loading the large keys and values tensors". The fix: share one set of keys and values across all heads.
>
> **What it means:**
>
> In 2019 most people counted the arithmetic of a model. This short paper counts the bytes that must be read. Every idea in Parts 2 to 4 follows from that change of view.

</details>

## Grouped-query attention (GQA): the compromise everyone adopted

In 2023 Ainslie et al. put a dial between the two extremes. Split the query heads into **groups**, and give each group its own key/value head. With 8 query heads and 2 pairs, heads 0 to 3 use pair 0, and heads 4 to 7 use pair 1. The bytes follow from the number of pairs:

$$
\text{GQA bytes per token} = 2 \times L \times H_{kv} \times d_h \times b
$$

$$
g = \frac{H_q}{H_{kv}}
$$

$$H_q$$ is the number of query heads, $$H_{kv}$$ is the number of key/value heads, and $$g$$ is how many query heads share a pair. In the toy model, 8 query heads and 2 pairs make groups of 4. The cache is 2 × 1 × 2 × 4 × 2 = 32 bytes. Llama 3.1 8B has 32 query heads and 8 pairs: 2 × 32 × 8 × 128 × 2 = 131,072 bytes, or **128 KiB per token**.

Turn the dial all the way to $$H_{kv} = H_q$$ and you have MHA. Turn it to $$H_{kv} = 1$$ and you have MQA.

The attention itself is the equation of Part 1. Only the key and the value come from the group:

$$
\text{head}_h = \operatorname{softmax}\!\left(\frac{Q_h K_r^\top}{\sqrt{d_h}} + M\right) V_r
$$

$$
r = \lfloor h / g \rfloor
$$

$$Q_h$$ holds the queries of head $$h$$, counted from 0. $$K_r$$ and $$V_r$$ are the keys and values of group $$r$$, and $$M$$ is the mask that hides the future. The brackets $$\lfloor\ \rfloor$$ mean: divide and drop the rest. With groups of 4, heads 0 to 3 use pair 0, and heads 4 to 7 use pair 1.

> [!PAPER] Ainslie et al. (2023), GQA · Section 3.2, Main results · page 3, Figure 3
> [![Figure 3 of the GQA paper: performance against inference time for MHA-Large, MHA-XXL, MQA-XXL and GQA-XXL](/img/attention/papers/gqa-figure3.png)](/img/attention/papers/gqa-figure3.png)
>
> **What it says:** Three versions of the same large model, T5-XXL, were tested on seven tasks. Ordinary attention (MHA) scores **47.2**. GQA scores **47.1**. Sharing one pair (MQA) scores **46.6**.
>
> **What it means:**
>
> The score is an average over summaries, translation and question answering, and higher is better. GQA loses almost nothing. The difference is speed: 0.28 seconds per sample against 1.51, so GQA is **5.4 times faster**. MQA is a little faster still, at 0.24.
>
> These are seconds of one chip per sample, with many samples running together. The axis of the figure says milliseconds. Table 1 and Figure 6 of the same paper say seconds, and that fits texts of up to 512 new tokens.
>
> The averages are the ones the paper reports. The seven MQA scores in its Table 1 average to 46.8, not 46.6. The order of the three does not change.

{{SK:a2_dial|In short: GQA is a dial between MHA and MQA. Numbers from the paper, for T5 XXL.}}

The paper also made the change cheap. You do not need to train a new model. Take a finished MHA model, replace each group of key matrices by their average, and train a little more:

$$
\begin{aligned}
W_k^{\text{group}} &= \frac{1}{g} \sum_{i \in \text{group}} W_k^{(i)} \\
W_v^{\text{group}} &= \frac{1}{g} \sum_{i \in \text{group}} W_v^{(i)}
\end{aligned}
$$

$$W_k^{(i)}$$ and $$W_v^{(i)}$$ are the key and value matrices of head $$i$$ in the finished model. If two heads have the numbers 0.2 and 0.6 in the same place, the shared matrix starts with 0.4. The extra training repairs what the average broke. The paper calls it *uptraining*, and it used 5% of the compute of the original training.

Llama 3.1 8B, Qwen2.5, Gemma 3 4B and Mistral 7B all use GQA. Qwen2.5-0.5B, for example, has 14 query heads and 2 pairs. (The smallest Gemma 3 models, 270M and 1B, have a single pair. That is MQA.)

### Does a smaller cache make writing faster?

I measured one attention step on an Apple M5 Pro GPU. It served 8 chats at once, each with 4,096 tokens of history, and used 32 query heads.

{{FIG:p2_speed|From 32 key/value heads to 8, the cache is 4 times smaller. The step goes from 3.08 to 1.85 ms, so it is 1.66 times faster, not 4 times.}}

| Key/value heads | Keys and values in this layer | Time per attention step |
|---|---|---|
| 32 (MHA) | 537 MB | 3.08 ms |
| 8 (GQA) | 134 MB | 1.85 ms |
| 1 (MQA) | 17 MB | 1.24 ms |

The numbers in the cache were random, and each time is the median of 20 runs. It is faster, but not 4 or 32 times faster. The arithmetic of the 32 query heads and the start of the work on the GPU stay the same, whatever the cache.

The larger gain is **memory**. A cache that is 4 times smaller holds 4 times more chats. Or it holds chats that are 4 times longer, up to the longest text that the model supports.

### GQA in code, checked on a real model

The simple way to build GQA copies each key/value head once for every query head in its group and then runs normal attention. While the step runs, the copies take the memory again that was just saved. It is better to group the *queries* and to read the small cache as it is:

```python
def gqa(q, k, v, causal=True):
    """q: (B, Hq, Tq, d); k, v: (B, Hkv, Tk, d) with Hq a multiple of Hkv.
    Each group of Hq/Hkv query heads shares one key/value head. No copy of K or V is made."""
    B, Hq, Tq, d = q.shape
    Hkv, Tk = k.shape[1], k.shape[2]
    g = Hq // Hkv
    qg = q.view(B, Hkv, g, Tq, d)                                      # group the query heads
    scores = torch.einsum('bhgqd,bhkd->bhgqk', qg, k) / math.sqrt(d)
    if causal:                                                         # the whole text at once: Tq = Tk
        mask = torch.triu(torch.ones(Tq, Tk, dtype=torch.bool, device=q.device), 1)
        scores = scores.masked_fill(mask, float('-inf'))
    out = torch.einsum('bhgqk,bhkd->bhgqd', torch.softmax(scores, -1), v)
    return out.reshape(B, Hq, Tq, d)
```

`B` is the number of texts and `d` the count of numbers per head. `Tq` counts the tokens that ask, and `Tk` the tokens that are stored. `Hq` and `Hkv` count the query heads and the key/value heads. The mask here is for a whole text at once. While a model writes, there is one query, and it may see every stored key, so it needs no mask (`causal=False`).

The function still writes down the whole table of scores. For a prompt of 4,096 tokens and 32 heads, that table alone takes 1 GiB in 16-bit numbers. Fast versions work through it in blocks and never store it.

I checked it twice. First against PyTorch's own attention with copied keys and values: the largest difference was between 4.4 × 10⁻¹⁶ and 6.7 × 10⁻¹⁶ for MHA, GQA and MQA. That is rounding.

Then on a real model. Qwen2.5-0.5B shares 2 key/value heads between 14 query heads. I took the input of its first attention layer and computed the layer again from the model's own weights. The steps are the matrices with their added constants, RoPE, the function above, and the output matrix.

```text
Qwen2.5-0.5B layer 0 (14 query heads share 2 KV heads): our GQA vs the model's own output,
max |diff| = 6.6e-07 (outputs are up to 0.5)
```

A difference of $$6.6 \times 10^{-7}$$ is the rounding of 32-bit numbers. The real layer does what the function above does.

<details>
<summary>Two more passages from the GQA paper</summary>

> [!PAPER] Ainslie et al. (2023), GQA · Abstract · page 1
> [![The abstract of the GQA paper, highlighting uptraining with 5% of the pre-training compute and the definition of grouped-query attention](/img/attention/papers/gqa-abstract.png)](/img/attention/papers/gqa-abstract.png)
>
> **What it says:** (1) An existing multi-head model can be "uptrained" into MQA using 5% of its original pre-training compute. (2) Grouped-query attention, "a generalization of multi-query attention which uses an intermediate (more than one, less than number of query heads) number of key-value heads".
>
> **What it means:**
>
> Point (1) meant that nobody had to train a model from the start to get the speed. Point (2) gave a dial instead of a switch.

> [!PAPER] Ainslie et al. (2023) · Section 2.2 · page 2, Figure 2
> [![Figure 2 of the GQA paper: diagrams of multi-head, grouped-query and multi-query attention showing how query heads share key and value heads](/img/attention/papers/gqa-figure2.png)](/img/attention/papers/gqa-figure2.png)
>
> **What it says:** Multi-head: 8 keys and 8 values. Grouped-query: 4 of each, shared by pairs of queries. Multi-query: 1 of each, shared by all 8. In the caption's words, GQA is "interpolating between multi-head and multi-query attention".
>
> **What it means:**
>
> Count only the keys and values. They are what stays in memory. The queries take no place in the cache.

</details>

## Multi-head latent attention (MLA): compress instead of share

In MQA and GQA, the heads of one group must see every earlier word through the same key. Some information can get lost.

DeepSeek-V2 (2024) asked another question. The keys and values of all heads are made from the *same* word. Do they really hold thousands of independent numbers? If not, write **one short note** about the word, and let every head read that note in its own way.

{{SK:a2_zip|In short: MLA stores one note of 512 numbers and a small key for the position. The 128 heads of DeepSeek-V3 all read the same note, each through its own matrix.}}

### The MLA equations

DeepSeek-V3 stores two small things for each token: 512 numbers that say what the word is about, and 64 numbers that say where it stands. We follow the 512 first. The 64 become clear in [Why position needs its own key](#why-position-needs-its-own-key).

For a word with vector $$x$$:

$$
c = x\,W_{dkv} \qquad k^{R} = \operatorname{RoPE}(x\,W_{kr})
$$

- $$c$$ is the note, called the **latent**. The matrix $$W_{dkv}$$ squeezes the long vector $$x$$ down to $$d_c$$ numbers: 512 in DeepSeek-V3, from a vector of 7,168.
- $$k^R$$ is a small **position key** with $$d_r$$ numbers, 64 in DeepSeek-V3, shared by all heads. The matrix $$W_{kr}$$ makes it, and the function RoPE then turns it by its position.

When head $$h$$ needs its key and its value, it opens the note with two matrices of its own:

$$
k_h = c\,W_{uk}^{(h)} \qquad v_h = c\,W_{uv}^{(h)}
$$

A tiny example: the note is $$c = [2, 1]$$. Head 1 has a matrix with the rows [1, 0] and [1, 1]. Its key is 2 × [1, 0] + 1 × [1, 1] = **[3, 1]**. Head 2 has the rows [0, 1] and [2, 0], so its key is 2 × [0, 1] + 1 × [2, 0] = **[2, 2]**. One stored note, two different keys.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V2 · Section 2.1.2, Low-Rank Key-Value Joint Compression · page 7
> [![Equations 9 to 11 of the DeepSeek-V2 paper: the down-projection to a compressed latent and the up-projections to keys and values](/img/attention/papers/deepseek-mla-equations.png)](/img/attention/papers/deepseek-mla-equations.png)
>
> **What it says:** $$c_t^{KV} = W^{DKV} h_t$$ compresses the token into a latent of size $$d_c$$ ("much smaller than" all heads' keys together, $$d_h n_h$$). $$W^{UK}$$ and $$W^{UV}$$ rebuild the keys and values. "During inference, MLA only needs to cache $$c_t^{KV}$$".
>
> **What it means:**
>
> The paper writes vectors as columns ($$W h_t$$), and this page writes them as rows ($$x W$$). It is the same calculation.
>
> "Low-rank" is the bet behind the whole idea. A matrix has low rank when it is the product of two thin matrices, $$W = A\,B$$. Here $$A = W_{dkv}$$ squeezes a vector to $$d_c$$ numbers, and $$B$$ expands those to the keys and values of all heads. So the keys and values of all heads together can hold at most $$d_c$$ independent numbers.
>
> The bet is that this is enough. The model is trained with the squeeze from the start, so it learns to put what matters into the note.
>
> This page of the paper shows the squeeze alone. The position key comes on the next page, so the full store is $$c$$ and $$k^R$$.

What stays in memory for each token is then:

$$
\text{MLA bytes per token} = L \times (d_c + d_r) \times b
$$

There is no 2, because one note serves both the key and the value, and there is no $$H$$. For DeepSeek-V3: 61 × (512 + 64) × 2 = 70,272 bytes, or **68.6 KiB per token**.

{{FIG:p2_mla|Multi-head latent attention. Only the latent c and the small position key are stored. The latent gives every head its value and the content part of its key. The position key gives the rest.}}

(DeepSeek also squeezes the *queries* through a latent, which saves weights and training memory. Queries are never stored, so this does not change the cache. The released model also normalises the note before it stores it. The equations here leave that out.)

## How big is the difference?

Four real models, with their published settings and 2 bytes per number:

{{FIG:p2_kv|KV cache per token for four real models: Llama 2 7B with MHA, Llama 3.1 8B with GQA, DeepSeek-V3 with MLA and Falcon 7B with MQA.}}

| Model | Attention | Formula | Stored per token |
|---|---|---|---|
| Llama 2 7B | MHA | 2 × 32 layers × 32 heads × 128 × 2 B | 512 KiB |
| Llama 3.1 8B | GQA | 2 × 32 layers × 8 heads × 128 × 2 B | 128 KiB |
| DeepSeek-V3 (671B) | MLA | 61 layers × (512 + 64) × 2 B | 68.6 KiB |
| Falcon 7B | MQA | 2 × 32 layers × 1 head × 64 × 2 B | 8 KiB |

How much would DeepSeek-V3 store without the compression? Each of its 128 heads works with a key of 128 + 64 = 192 numbers and a value of 128. Put them into the first equation of this page:

$$
61 \times 128 \times (192 + 128) \times 2 = 4{,}997{,}120
$$

That is **4,880 KiB per token**, and MLA is **71 times** smaller. DeepSeek's own reference code has this simple version next to the compressed one. It stores a copy of the position key for every head. Keep that key only once, and the count is 3,912 KiB, still 57 times more than MLA.

The DeepSeek-V2 paper compares the designs with formulas.

> [!PAPER] DeepSeek-V2 · Section 2.1.4, Comparison of Key-Value Cache · page 9, Table 1
> [![Table 1 of the DeepSeek-V2 paper: KV cache per token and capability for MHA, GQA, MQA and MLA, with the MLA row highlighted](/img/attention/papers/deepseek-table1.png)](/img/attention/papers/deepseek-table1.png)
>
> **What it says:** MHA $$2 n_h d_h l$$ "Strong"; GQA $$2 n_g d_h l$$ "Moderate"; MQA $$2 d_h l$$ "Weak"; MLA $$(d_c + d_h^R) l \approx \frac{9}{2} d_h l$$ "Stronger".
>
> **What it means:**
>
> These are the formulas of this page, counted in numbers and not in bytes. Here $$l$$ is the number of layers, $$n_h$$ the number of heads and $$n_g$$ the number of groups.
>
> "Stronger" is DeepSeek's own result from its own tests: MLA "achieves better performance than MHA". DeepSeek-V3, R1, Kimi K2 and Kimi Linear use it too.

The paper adds that MLA stores as little as GQA with only **2.25 groups**. You can check it. DeepSeek-V2 sets the latent to $$d_c = 4 d_h$$ and the position key to $$d_h^R = d_h / 2$$. Make the two caches equal and solve for $$n_g$$:

$$
\left(4 + \tfrac{1}{2}\right) d_h\, l = 2\, n_g\, d_h\, l
$$

$$
n_g = 2.25
$$

### Which one to use?

| | Stored per token | Quality | How hard to build | Used by |
|---|---|---|---|---|
| **MHA** | largest | the baseline | simplest | Llama 2 7B, GPT-2 |
| **MQA** | very small | can be lower, depends on the model and the task | simple | Falcon 7B, PaLM |
| **GQA** | in between, a dial | close to MHA in its paper | simple | Llama 3.1 8B, Qwen2.5, Gemma 3 4B, Mistral 7B |
| **MLA** | small | as good as MHA or better, says DeepSeek | harder | DeepSeek-V2, V3 and R1, Kimi K2 |

GQA is still the most common choice, partly because MLA is harder to build and to serve.

If you *use* a model, this choice is already made for you. The number of key/value heads is part of the trained weights. You can pick a model with a small cache, but changing a finished model needs more training.

**That is the main idea.** Queries take no place in the cache. So save on keys and values: share them, or compress them. The next two sections show what makes MLA hard, and why it is fast in spite of it.

## Never rebuild the keys

There is a catch. If every head must open every stored note at every step, the model saves memory and pays with a lot of extra work. MLA avoids that with one line of algebra.

The score of a head is its query times a key. Put in the rebuilt key, and move the matrix to the other side:

$$
q_h \cdot k_h \;=\; q_h \cdot \big(c\,W_{uk}^{(h)}\big) \;=\; \big(q_h\,W_{uk}^{(h)\top}\big) \cdot c
$$

The sign $$^\top$$ turns the rows of the matrix into columns. Check it with the note [2, 1] and head 1 from above. Take the query [1, 2].

- **Left side:** the rebuilt key is [3, 1], so the score is 1 × 3 + 2 × 1 = **5**.
- **Right side:** the new query is [1 × 1 + 2 × 0, 1 × 1 + 2 × 1] = [1, 3]. Its score with the note is 1 × 2 + 3 × 1 = **5**.

The score is the same, but the work is not. On the left, the matrix is used once for every stored word. On the right, it is used once for the one new query. This is called **absorption**.

{{SK:a2_absorb|In short: do not open thousands of notes. Change the question once, and compare it with the closed notes directly.}}

The values work the same way. The output of a head is a weighted sum, with the shares $$a_j$$ from softmax:

$$
\sum_j a_j\, v_{h,j} \;=\; \sum_j a_j\, c_j\, W_{uv}^{(h)} \;=\; \Big(\sum_j a_j\, c_j\Big)\, W_{uv}^{(h)}
$$

So mix the short notes first, and use the matrix once at the end. With two notes [2, 1] and [0, 3] and shares of 0.5 each, the mix is [1, 2]. Only that one vector goes through the matrix. The full keys and values are never built.

While a model **reads** a prompt, the choice can be different. There are many new queries at once, and rebuilding the keys can be cheaper. DeepSeek's code has both ways, and they give the same answer.

It is not free. A score now multiplies 512 + 64 = 576 numbers, and a normal head of DeepSeek-V3 would multiply 192. So MLA does 3 times more arithmetic for each score. The mix also grows, from 128 numbers to 512. In return, the store is 71 times smaller than full keys and values. While a model writes, reading is the limit, so this is a good trade.

I built both paths and compared them, with the same random weights:

```text
MLA: full path vs compressed-cache path, max |diff| = 3.9e-16
numbers cached per token per layer: full K and V 640, latent + RoPE key 80 (8.0x smaller)
```

The answers are the same up to rounding. This test model is small: 8 heads, each with 32 content numbers, 16 position numbers and 32 value numbers. That is 8 × 80 = 640 numbers for full keys and values, against 64 + 16 = 80. With 128 heads the saving is much larger.

## Why position needs its own key

MLA stores a second small key beside the note. The reason is the order of the words. As [Part 1](attention-1-self-attention.md#what-attention-cannot-see-the-order) showed, attention does not see the order by itself.

Most models today add it with **RoPE**, rotary position embedding. Before the comparison, RoPE turns each query and each key by an angle that grows with the position of the word.

{{SCENE:attn_rope|RoPE in space. The same arrow is turned by 30 degrees more at each position, like the steps of a spiral stair. Slide a query and a key along the text together, and the angle between them stays the same. So the score stays the same.}}

RoPE cuts a vector into pairs of numbers and turns each pair. For the pair $$(x_1, x_2)$$ of a word at position $$m$$:

$$
\begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}
$$

$$\theta$$ is the angle for one step. By hand, take θ = 30° and the pair (1, 0). At position 1 it becomes (cos 30°, sin 30°) = (0.87, 0.50). At position 3 it becomes (0, 1).

Each pair $$i$$ of a vector with $$d$$ numbers has its own angle, in radians:

$$
\theta_i = 10000^{-2(i-1)/d}, \qquad i = 1, 2, \dots, d/2
$$

For $$d = 4$$ there are two pairs. The first turns by $$10000^0 = 1$$ at each step and the second by $$10000^{-1/2} = 0.01$$. The fast pair tells close words apart, and the slow pair measures long distances. (10000 is the value in the paper. Many newer models use a larger one.)

Now the useful part. Compare a query at position $$m$$ with a key at position $$n$$. Write $$R_m$$ for the turn by $$m\theta$$:

$$
(R_m\, q) \cdot (R_n\, k) = q \cdot (R_{n-m}\, k)
$$

$$q$$ and $$k$$ say what the two words are about. The positions enter only through their **distance** $$n - m$$. In our example, take the pair (1, 0) for both. With the key at position 1 and the query at position 3, the angle between them is 60°, so the score is cos 60° = 0.5. At positions 7 and 9 it is again 0.5.

> [!PAPER] Su et al. (2021), RoFormer · Section 3.2 · page 5, Figure 1
> [![Figure 1 of the RoFormer paper: each pair of numbers in a query or key is rotated by an angle m theta that depends on the token position m](/img/attention/papers/roformer-figure1.png)](/img/attention/papers/roformer-figure1.png)
>
> **What it says:** Top: a pair of numbers $$(x_1, x_2)$$ is rotated by the angle $$m\theta_1$$, where $$m$$ is the position. Bottom: a whole query or key is split into pairs, each pair with its own angle $$\theta_1, \theta_2, \dots$$, and each token (Enhanced, Transformer, with, ...) is rotated according to its position 1, 2, 3, ...
>
> **What it means:**
>
> This is the paper that introduced RoPE. A vector of 64 numbers has 32 pairs, so it is like a row of 32 clock hands that turn at different speeds. Together they give each position its own pattern.

### The clash with absorption

Imagine a cache with 4,096 notes. Without RoPE, a head changes its query once and compares it with all 4,096 notes. That is the whole saving.

Now turn every rebuilt key by its position. The first key gets one turn, the second gets another, and so on. Write it for the query at position $$m$$ and the note at position $$j$$, with $$W$$ for the matrix $$W_{uk}$$ of one head:

$$
s_{m,j} = \underbrace{q_m\, R_m^\top R_j\, W^\top}_{\text{new for every } j}\; c_j^\top
$$

$$R_m$$ and $$R_j$$ are the turns of the two positions. Without them, $$q_m W^\top$$ is one vector for all notes. With them, $$R_j$$ sits in the middle, so the query must be changed again for each of the 4,096 notes. Nor can you move $$R_j$$ out of the way, because the order of a matrix multiplication matters: in general $$AB \ne BA$$.

{{SK:a2_split|In short: a turn that changes with the position blocks the shortcut. So the note carries what the word means, a small separate key carries where it stands, and the two scores are added.}}

So DeepSeek split the job. The note carries the **content** and is never turned. A small separate key carries the **position**, and only that one gets RoPE. Each head makes two queries, one for the content and one for the position:

$$
q_h = x\,W_q^{(h)} \qquad q^R_h = \operatorname{RoPE}(x\,W_{qr}^{(h)})
$$

Here $$x$$ is the vector of the word that asks, and $$W_q^{(h)}$$ and $$W_{qr}^{(h)}$$ are two learned matrices of head $$h$$. The two parts are added in the score:

$$
\text{score}_{h,j} = \frac{\big(q_h W_{uk}^{(h)\top}\big)\cdot c_j \;+\; q^R_h \cdot k^R_j}{\sqrt{d_n + d_r}}
$$

$$c_j$$ is the note of word $$j$$ and $$k^R_j$$ is its stored position key. $$q^R_h$$ is the small position query of head $$h$$. $$d_n$$ and $$d_r$$ count the numbers of the content part and the position part, 128 and 64 in DeepSeek-V3.

Why divide by √192, when the score now multiplies 576 numbers? Because absorption does not change the score. It is still the dot product of a query and a key with 128 + 64 = 192 numbers, only computed in another order.

Now finish the example by hand. The new query [1, 3] meets the two notes [2, 1] and [0, 3]. Say that the position part is 1 for both, and that the lengths are 2 and 2.

1. **Score:** the content parts are 5 and 1 × 0 + 3 × 3 = 9. So the scores are (5 + 1) ÷ √4 = 3 and (9 + 1) ÷ √4 = 5.
2. **Share:** softmax of 3 and 5 gives $$1 / (1 + e^{2}) = 0.12$$ and $$1 - 0.12 = 0.88$$.
3. **Mix the notes:** 0.12 × [2, 1] + 0.88 × [0, 3] = [0.24, 2.76].
4. **Open once:** if the value matrix has the rows [1] and [2], the output is 0.24 × 1 + 2.76 × 2 = **5.76**.

(When DeepSeek-V3 is set up for long texts, its code also multiplies all scores by one fixed number. The equation leaves it out.)

<details>
<summary>The fast path in code</summary>

This version gets the whole text at once, to check the algebra. A real server keeps `c` and `kr` from step to step and computes them only for the newest token.

```python
def absorbed(self, x):
    """Inference path: cache only c (d_c) and the RoPE key (d_r) per token; never rebuild K or V."""
    T = x.shape[0]; pos = torch.arange(T)
    c, kr = self.W_dkv(x), rope(self.W_kr(x), pos)                     # <- the entire KV cache
    W_uk = self.W_uk.weight.view(self.h, self.dn, self.dc)
    W_uv = self.W_uv.weight.view(self.h, self.dv, self.dc)
    q_nope = self.W_q(x).view(T, self.h, self.dn)
    q_lat = torch.einsum('qhd,hdc->qhc', q_nope, W_uk)                  # absorb W_uk into the query
    q_rope = torch.stack([rope(t, pos) for t in self.W_qr(x).view(T, self.h, self.dr).unbind(1)], 1)
    scores = (torch.einsum('qhc,kc->hqk', q_lat, c) + torch.einsum('qhd,kd->hqk', q_rope, kr)) / math.sqrt(self.dn + self.dr)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    A = torch.softmax(scores.masked_fill(mask, float('-inf')), -1)
    o_lat = torch.einsum('hqk,kc->qhc', A, c)                            # attend in latent space
    o = torch.einsum('qhc,hvc->qhv', o_lat, W_uv)                        # then up-project once
    return self.W_o(o.reshape(T, -1))
```

`torch.einsum` writes a matrix multiplication with letters. A letter that is missing after the arrow is the one that is added up.

</details>

I also tested the mistake. I turned the content queries and the rebuilt keys with RoPE, and left the shortcut as it was. With random weights, the two answers then differ by up to 0.03. The largest output is 0.53, so that is about 6% of it.

> [!PAPER] DeepSeek-V2 · Section 2.1.3, Decoupled Rotary Position Embedding · page 8
> [![The DeepSeek-V2 paragraph explaining that RoPE is incompatible with low-rank KV compression and proposing the decoupled RoPE strategy](/img/attention/papers/deepseek-rope.png)](/img/attention/papers/deepseek-rope.png)
>
> **What it says:** "RoPE is incompatible with low-rank KV compression". With RoPE on the keys, $$W^{UK}$$ "cannot be absorbed into $$W^Q$$ any more". A position-dependent RoPE matrix "will lie between $$W^Q$$ and $$W^{UK}$$", and matrix multiplication "does not obey a commutative law". The fix is "the decoupled RoPE strategy": extra small queries and one shared key that carry RoPE alone.
>
> **What it means:**
>
> This is the clash above, in the words of the authors. The second key exists only because of algebra: a turn in the middle cannot be moved out of the way.

## Where you meet it

- **Chat services:** a cache that is 4 times smaller gives room for up to 4 times more users on the same GPU. Or each chat can be much longer.
- **Long documents and code:** at 128K tokens the cache can need as much memory as the model. Llama 3.1 8B needs 128 KiB × 131,072 = 16 GiB for one such chat.
- **Phones and laptops:** memory is small, so the cache decides how long a chat can be.
- **Reasoning models:** they write thousands of tokens before the answer, and every one of those steps reads the cache.

> [!PAPER] DeepSeek-V2 · Abstract · page 1
> [![The DeepSeek-V2 abstract: compared with DeepSeek 67B it saves 42.5% of training costs, reduces the KV cache by 93.3% and boosts maximum generation throughput to 5.76 times](/img/attention/papers/deepseek-abstract.png)](/img/attention/papers/deepseek-abstract.png)
> [![Figure 1 of the DeepSeek-V2 paper: accuracy against activated parameters, and bar charts of training cost, KV cache per token and generation throughput](/img/attention/papers/deepseek-figure1.png)](/img/attention/papers/deepseek-figure1.png)
>
> **What it says:** The KV cache drops by **93.3%** and the maximum generation throughput rises to **5.76 times**. In Figure 1(b), the middle bar chart is the KV cache per token: a long grey bar for the old model, a tiny blue one for V2.
>
> **What it means:**
>
> The older model, DeepSeek 67B, is the comparison. Version 2 changed other things too, above all a mixture-of-experts design, so not all of the gain comes from MLA.
>
> The 93.3% has two causes. With 16-bit numbers in both models, the store falls from 389,120 to 69,120 bytes per token, which is 82%. The rest comes from storing each number of V2 in about 6 bits (Section 3.2.3 of the paper).
>
> Throughput is the number of tokens per second for all users together. A smaller cache lets more chats run at once, and that raises it.

<details>
<summary>Two more passages: Llama 2 adopts GQA, and the four designs in one figure</summary>

> [!PAPER] Touvron et al. (2023), Llama 2 · Section 2 · page 5
> [![The Llama 2 paper's list of changes from Llama 1, highlighting the adoption of grouped-query attention to improve inference scalability](/img/attention/papers/llama2-gqa.png)](/img/attention/papers/llama2-gqa.png)
>
> **What it says:** Alongside more data and longer context, Llama 2 "used grouped-query attention (GQA) to improve inference scalability for our larger models".
>
> **What it means:**
>
> GQA went from a paper into one of the most used model families within a few months. "Inference scalability" is the subject of this page: more users on each GPU. The small Llama 2 models kept MHA, which is why Llama 2 7B stands in the first row of our table.

> [!PAPER] DeepSeek-V2 · Section 2.1 · page 7, Figure 3
> [![Figure 3 of the DeepSeek-V2 paper: MHA, GQA, MQA and MLA side by side, with the parts cached during inference shaded](/img/attention/papers/deepseek-figure3.png)](/img/attention/papers/deepseek-figure3.png)
>
> **What it says:** MHA caches every key and value; GQA caches a few; MQA caches one. MLA caches only a single small "compressed latent KV" (far right) and rebuilds the keys and values from it by a projection.
>
> **What it means:**
>
> The shaded boxes are what stays in memory. The figure asks the question of this whole page: how little can you store and still let every query head see what it needs? The small position key is not drawn here.

</details>

## Summary

- While a model writes, it stores the **keys and values** of every earlier token. Queries are used once and never stored.
- MHA stores $$2 \times L \times H \times d_h \times b$$ bytes per token: 512 KiB for Llama 2 7B. Every step reads all of it.
- **MQA** shares one key/value head between all query heads: 8 KiB for Falcon 7B, but quality can drop.
- **GQA** shares in groups. In its paper it kept 47.1 of 47.2 points and ran more than 5 times faster. It is the usual choice today.
- **MLA** stores one compressed note and a small position key: 68.6 KiB for DeepSeek-V3, against 4,880 with full keys and values for every head.
- While it writes, MLA does not rebuild the keys. It moves the matrix to the query (**absorption**), with the same result.
- **RoPE** turns queries and keys by position, so the positions enter a score only through their distance. That turn blocks absorption, and so position gets its own key.

All four designs change what is *stored*. On this page, **every token still looks at every earlier token**. The next part changes that.

<details>
<summary>Run it yourself</summary>

All measurements come from [`code/attention/part2_kv_variants.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part2_kv_variants.py). It also holds the full `MLA` class, with the slow path that rebuilds and the fast path that absorbs.

```bash
pip install torch transformers
python part2_kv_variants.py     # writes results/part2.json
```

</details>

**Next:** [Part 3](attention-3-sliding-window-sparse.md) lets each token look at fewer tokens.

## References

1. N. Shazeer. [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150). 2019.
2. J. Ainslie et al. [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245). EMNLP 2023.
3. DeepSeek-AI. [*DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*](https://arxiv.org/abs/2405.04434). 2024.
4. J. Su et al. [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864). 2021.
5. Model configurations: [Llama 2 7B](https://huggingface.co/meta-llama/Llama-2-7b-hf), [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [Falcon 7B](https://huggingface.co/tiiuae/falcon-7b), [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).
