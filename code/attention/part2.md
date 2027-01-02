---
title: "The KV Cache and Multi-Query Attention"
description: "Why a chat costs memory for every word, how large the bill is, and the 2019 idea that let all heads share one key and one value."
date: 2026-10-04
tags: [attention, kv-cache, llm]
series: "Attention, From the Ground Up"
series_part: 2
motif: kv
accent: "#5fd4b0"
---

A chatbot keeps a record of every token it has read. Each new token adds to the record, and the model reads the whole record again for every word it writes. Engineers call it the **KV cache**.

Here is a surprise. DeepSeek-V3 has about 80 times as many weights as Llama 3.1 8B. Yet each token adds *less* to its record: **68.6 KiB**, against **128 KiB** for the small Llama. (A KiB is 1,024 bytes. Both use 2 bytes per number.)

How can a much larger model remember a chat in less space? There are two ways. Its [attention heads](attention-many-heads.md) can **share** what they store, or they can store a **compressed** version of it. This page counts the bill and tells the first idea, MQA. The next pages tell the others.

{{SK:a2_map|The four designs of these pages, and three more savings that can be added to each of them.}}

> [!TIP] The whole idea in one minute
> While a model writes, it keeps a **key** and a **value** of every earlier token, for every head. That store is large, and every step must read all of it. The **queries** are not stored, so a model can keep all its query heads and save on the rest.
>
> **MQA** keeps one key/value pair for all heads. **GQA** keeps one for each group of heads. **MLA** keeps one short, compressed note, and every head reads it in its own way.

| Design | What a layer stores for one token | A real model, per token | Its page |
|---|---|---|---|
| **MHA** | a key and a value for each head | Llama 2 7B: 512 KiB | [Many heads](attention-many-heads.md) |
| **MQA** | one key and one value | Falcon 7B: 8 KiB | this page |
| **GQA** | one pair for each group of heads | Llama 3.1 8B: 128 KiB | [Grouped-query attention](attention-gqa.md) |
| **MLA** | one short note and a position key | DeepSeek-V3: 68.6 KiB | [Latent attention](attention-mla.md), [its position key](attention-mla-position-key.md) |

Three more savings work with every row: layers share a store, numbers get fewer bits, and old tokens are thrown away. They have [their own page](attention-smaller-caches.md).

## The memory problem: the KV cache

A chatbot writes one token at a time. The newest token makes a query, a key and a value. The query is compared with its own key and with the key of every earlier token, and the values are mixed. The [causal mask](attention-all-words-at-once.md) stops an earlier token from seeing anything that comes later. So its keys and values never change, and the model computes them once and keeps them. That store is the **KV cache**.

{{SK:a2_notes|In short: the newest word uses its query once. Its key and its value stay in memory for every word that comes later.}}

Without the store, every step would compute the keys and values of all tokens again. Six tokens would cost 1 + 2 + 3 + 4 + 5 + 6 = 21 pairs. Only 6 of those are new, and the other 15 repeat earlier work.

{{SCENE:attn_cache|Six words, one row for each step. A tall pair was computed in that step, and a flat pair was read from memory. Play it without a cache, then with one, and compare the two pictures.}}

The query is **not** in the cache, and that is the opening for every design here. A model can ask with many heads and still store little.

### How big is it?

In ordinary multi-head attention (**MHA**), every head stores one key and one value for every token. Count the numbers, then multiply by the bytes per number:

$$
\text{bytes per token} = L \times H \times (d_k + d_v) \times b
$$

$$L$$ is the number of layers, and $$H$$ is the number of key/value heads in each layer. $$d_k$$ and $$d_v$$ are how many numbers one key and one value have, and $$b$$ is the bytes per number, usually 2. In most models keys and values are equally long. Call that length $$d_h$$, and the equation becomes

<!--EQ: Bytes of the KV cache | how much memory one token adds to the store of a chat-->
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

The cache does not only fill memory. In a dense model with full attention, each step must **read** all the weights and the whole cache. So a step takes at least about this long:

<!--EQ: Time of one step | the least time to write one token, when reading memory is the limit-->
$$
\begin{aligned}
&t_{\text{step}} \;\geq \\[2pt]
&\frac{\text{bytes of weights} + \text{bytes of KV cache}}{\text{memory bandwidth}}
\end{aligned}
$$

$$t_{\text{step}}$$ is the time for one step, and the bandwidth is how many bytes per second the memory can deliver. An H100 (the SXM version) delivers at most 3.35 TB/s. The weights of Llama 2 7B are about 14 GB in 16-bit numbers. (1 GB is a billion bytes, so 1 GiB is 1.07 GB.)

{{SK:a2_bill|The bytes that one step reads. Lengths are to scale.}}

- **One chat:** the cache is 2.1 GB, and the weights are most of the reading.
- **Seven chats:** the caches are 15 GB together, already more than the weights.
- **Thirty chats:** the caches are 64.4 GB. The reads alone take (14 + 64.4) ÷ 3,350 = 0.023 seconds, and 82% of those bytes are cache. Such a step writes one token for each chat, 30 together.

This is an estimate for perfect reading, not a measurement. [Prefill and decode](llm-inference-1-prefill-and-decode.md) shows why the arithmetic is much faster than this reading. (A mixture-of-experts model reads only the experts that its tokens choose. For one chat the first term is smaller. Many chats together can need all the experts.)

Two parts of the formula for the bytes can change without a smaller model. One is the number of key/value heads $$H$$. The other is what each head stores. MQA and GQA change the first. MLA changes the second. The [inference page on the KV cache](llm-inference-2-kv-cache.md) shows how a server finds room for many such stores.

{{SCENE:attn_store|What each token leaves in memory. Every new word brings eight query heads, which are used and gone, and leaves its keys and values behind. Change the design and watch the store that grows. This is a toy model with 8 heads. The more heads a model has, the more it can save.}}

## Multi-query attention (MQA): one key/value head for everyone

In 2019 Noam Shazeer gave the most extreme answer. Keep all the query heads, but let the whole layer share **one key head and one value head**. Think of eight people with eight different questions who all search the same single card index.

{{SK:a2_index|Eight questions, one card. The card holds one key and one value for each word, in each layer.}}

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

<!--EQ: Multi-query attention | the bytes per token when all heads share one key and one value-->
$$
\begin{aligned}
&\text{MQA bytes per token} \\
&\quad = 2 \times L \times 1 \times d_h \times b
\end{aligned}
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
> BLEU is a translation score, and higher is better. Both models have the same number of weights: what MQA saved went into a wider feed-forward layer. The time for training is nearly the same (13.2 against 13.0). The large gain is in writing, where the cache is read again and again.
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
> In 2019 most people counted the arithmetic of a model. This short paper counts the bytes that must be read. Every design on the next pages follows from that change of view.

</details>

### Where one pair is in use in 2026

For some years most large models chose more than one pair. At the end of 2026 MQA is back in three places:

- **Small models for phones.** Gemma 4 E2B has 8 query heads and one pair, as Gemma 3 1B had with 4 query heads.
- **Hybrid models**, where only a few layers use attention. NemoChonk Flash, a preview from Mistral of December 2026, has 32 query heads and one pair in those layers. ([Hybrid models](attention-hybrid-models.md) explains the other layers.)
- **A very large model.** MiniMax-M4 goes one step further than MQA.

> [!PAPER] MiniMax (2026), MiniMax Sparse Attention 2 · Section 1 · page 3
> [![The MiniMax paper: all 128 query heads read a single cached vector that serves as both the key and the value](/img/attention/papers/p2-msa2-shared.png)](/img/attention/papers/p2-msa2-shared.png)
>
> **What it says:** "all 128 query heads read a single cached vector serving as both the key and the value".
>
> **What it means:**
>
> Not one key and one value, but one vector $$c_j$$ of 256 numbers for both jobs. The key is the whole vector, with its first 64 numbers turned by [the position](attention-rope.md). The value is the other 192 numbers.
>
> The team first tested short vectors of 128 numbers, and quality fell. With 256 numbers the loss was gone in their tests. So one pair can be enough, if it is wide.

Without the 2 in the formula, a layer stores this much for each token:

$$
1 \times d_h \times b = 256 \times 2 = 512 \text{ bytes}
$$

The model before it, MiniMax-M3, has 4 pairs of 128 numbers: 2 × 4 × 128 × 2 = 2,048 bytes, **4 times** more. (Both also store small index keys for [sparse attention](attention-sparse-attention-dsa.md).)

## Summary

- While a model writes, it stores the **keys and values** of every earlier token. Queries are used once and never stored.
- MHA stores $$2 \times L \times H \times d_h \times b$$ bytes per token: 512 KiB for Llama 2 7B. Every step reads all of it.
- With thirty chats of 4,096 tokens, 82% of the bytes that Llama 2 7B reads are cache.
- **MQA** shares one key/value head between all query heads: 8 KiB for Falcon 7B. In the paper of 2019 a translation model wrote about 12 times faster. Quality can drop.

MQA and the designs on the next pages change what is *stored*. Alone, they do not change who sees whom: **every token can still look at every earlier token**.

**Next:** [Grouped-query attention](attention-gqa.md) keeps a few pairs instead of one, and loses almost nothing.

## References

1. N. Shazeer. [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150). 2019.
2. DeepSeek-AI. [*DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*](https://arxiv.org/abs/2405.04434). 2024.
3. Model configurations: [Llama 2 7B](https://huggingface.co/meta-llama/Llama-2-7b-hf), [Falcon 7B](https://huggingface.co/tiiuae/falcon-7b), [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it), [NemoChonk Flash preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
4. MiniMax. [*MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale*](https://arxiv.org/abs/2612.07395). 2026.

<!--PAGE
slug: attention-gqa
title: "Grouped-Query Attention: the Compromise Most Models Use"
description: "A dial between many key heads and one: why a few are enough, how to change a finished model, and what the models of 2026 chose."
-->

One key and one value for all heads is fast, but it cost a large translation and summary model 0.6 of its 47.2 points. Eight pairs for its 64 query heads cost only 0.1, and the model still ran 5.4 times faster. That small dial is now a part of most open models.

This page builds on [the KV cache and multi-query attention](attention-2-mqa-gqa-mla.md), which counts the bytes of the store.

> [!TIP] The whole idea in one minute
> Split the query heads into groups. Each group shares one key head and one value head. The store shrinks by the size of the group, and each group still has its own view of the text.
>
> You do not need a new model. Replace the key matrices of a group by their average, do the same for the values, and train a little more.

## Grouped-query attention (GQA): a dial between two extremes

In 2023 Ainslie et al. put a dial between MHA and MQA. Split the query heads into **groups**, and give each group its own key/value head. With 8 query heads and 2 pairs, heads 0 to 3 use pair 0, and heads 4 to 7 use pair 1.

{{SK:a2_groups|Eight query heads and two pairs. The rule that finds the pair is one division.}}

The bytes follow from the number of pairs:

<!--EQ: Grouped-query attention | the bytes per token when each group of query heads shares one pair-->
$$
\begin{aligned}
&\text{GQA bytes per token} \\
&\quad = 2 \times L \times H_{kv} \times d_h \times b
\end{aligned}
$$

$$
g = \frac{H_q}{H_{kv}}
$$

$$H_q$$ is the number of query heads, $$H_{kv}$$ is the number of key/value heads, and $$g$$ is how many query heads share a pair. In the toy model, 8 query heads and 2 pairs make groups of 4. The cache is 2 × 1 × 2 × 4 × 2 = 32 bytes. Llama 3.1 8B has 32 query heads and 8 pairs: 2 × 32 × 8 × 128 × 2 = 131,072 bytes, or **128 KiB per token**.

Turn the dial all the way to $$H_{kv} = H_q$$ and you have MHA. Turn it to $$H_{kv} = 1$$ and you have MQA.

{{SCENE:attn_groups|The dial of the toy model. Follow a line from a query head to the pair that it uses. Then turn from 8 pairs to 1 and watch the bytes. The pairs slide together because a shared pair can start as the average of its group, as [the next section](#change-a-finished-model) shows.}}

The attention itself is [the same equation as before](attention-1-self-attention.md). Only the key and the value come from the group:

<!--EQ: One head of grouped-query attention | the answer of a query head that borrows the key and the value of its group-->
$$
\text{head}_h = \operatorname{softmax}\!\left(\frac{Q_h K_r^\top}{\sqrt{d_h}} + M\right) V_r
$$

$$
r = \lfloor h / g \rfloor
$$

$$Q_h$$ holds the queries of head $$h$$, counted from 0. $$K_r$$ and $$V_r$$ are the keys and values of group $$r$$. $$M$$ is the mask: 0 where a token may look, and −∞ in the future. The brackets $$\lfloor\ \rfloor$$ mean: divide and drop the rest. The number of query heads must be a multiple of the number of pairs.

By hand, with groups of 4: head 6 uses pair 1. Let each key be a single number. The query is 1, pair 1 has the keys 0 and 1.1 for two words, and their values are 2 and 6. Softmax of 0 and 1.1 gives 0.25 and 0.75, so the head answers 0.25 × 2 + 0.75 × 6 = **5**. Heads 4, 5 and 7 use the same keys and values with their own queries, and get other answers.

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
> The averages are the ones the paper reports. The seven MQA scores in its Table 1 average to 46.8, not 46.6, and the GQA scores to 47.16. The order of the three does not change.
>
> T5 has an encoder and a decoder. The paper did not test models that only have a decoder, like most chat models.

{{SK:a2_dial|In short: GQA is a dial between MHA and MQA. Numbers from the paper, for T5 XXL.}}

## Change a finished model

The paper also made the change cheap. You do not need to train a new model. Take a finished MHA model, replace each group of key matrices by their average, and train a little more:

<!--EQ: From many heads to groups | the first key and value matrix of a group, made from the heads of a finished model-->
$$
\begin{aligned}
W_k^{\text{group}} &= \frac{1}{g} \sum_{i \in \text{group}} W_k^{(i)} \\
W_v^{\text{group}} &= \frac{1}{g} \sum_{i \in \text{group}} W_v^{(i)}
\end{aligned}
$$

$$W_k^{(i)}$$ and $$W_v^{(i)}$$ are the key and value matrices of head $$i$$ in the finished model. If two heads have the numbers 0.2 and 0.6 in the same place, the shared matrix starts with 0.4. The extra training repairs what the average broke. The paper calls it *uptraining*, and it used 5% of the compute of the original training.

### Why the average?

Every query head of the group learned to work with its own key matrix. Now all of them get the same one. Which matrix $$W$$ is closest to all the old ones together? Add up the squared changes, and look for the smallest sum:

$$
\min_W \; \sum_{i \in \text{group}} \big\lVert W - W^{(i)} \big\rVert^2
$$

The bars $$\lVert\ \rVert^2$$ mean: square every number of the matrix and add them up. At the smallest point the slope is zero:

$$
\begin{aligned}
2 \sum_{i \in \text{group}} \big(W - W^{(i)}\big) &= 0 \\
\Rightarrow\quad W &= \frac{1}{g} \sum_{i \in \text{group}} W^{(i)}
\end{aligned}
$$

So the average is the answer. With 0.2 and 0.6, the average 0.4 costs 0.2² + 0.2² = **0.08**. To keep 0.2 and drop 0.6 costs 0 + 0.4² = **0.16**, twice as much.

{{SK:a2_average|The average is the one start that changes the old heads least.}}

This explains a good start, not a perfect one. A small change in the numbers is not always a small change in the answers of the model. So the paper tested three starts.

> [!PAPER] Ainslie et al. (2023), GQA · Section 3.3, Checkpoint conversion · page 3, and Figure 4 · page 4
> [![The paragraph on checkpoint conversion, with the sentence that mean pooling works best highlighted](/img/attention/papers/p2-gqa-mean.png)](/img/attention/papers/p2-gqa-mean.png)
> [![Figure 4 of the GQA paper: the score of T5-Large after conversion with the mean, the first head, or random numbers](/img/attention/papers/p2-gqa-convert.png)](/img/attention/papers/p2-gqa-convert.png)
>
> **What it says:** "Mean pooling appears to work best, followed by selecting a single head and then random initialization."
>
> **What it means:**
>
> Three starts, then the same extra training (5%) of a T5-Large model that becomes MQA. This score is the average of three tasks, not seven. The differences are small: about 55.5 for the average and about 55.2 for random numbers, read from the picture. The authors see a pattern: the more a start keeps of the old model, the better it ends.
>
> Figure 5 of the paper adds a second fact. GQA already works reasonably well straight after the average, but MQA needs the extra training. After 5% the results are good, and from 5% to 10% the gain is already smaller. For this large model, 5% was still about 600 chip-days.

### The same test on a small model

I gave the 12 heads of GPT-2 only 3 different pairs, in the same three ways. (The program keeps 12 copies and forces each group to stay equal. So it tests the quality, not the memory.) Then I trained each version for 300 short steps, 614,400 tokens of Wikipedia text for each. The measure is [perplexity](attention-3-sliding-window-sparse.md) on other Wikipedia text, and lower is better.

{{FIG:p2_uptrain|Perplexity of GPT-2 with three pairs during the extra training. The blue line is GPT-2 with its own 12 pairs and the same extra training.}}

| Start | Before the training | After 300 steps |
|---|---|---|
| the average | 1,006 | **102** |
| the first head of each group | 56,720 | 123 |
| random numbers | 99,041 | 229 |
| nothing changed, 12 pairs | 37 | 24 |

The order is the order of the paper, and the average is far ahead at the start. But look at the last row. After this short training, even the best version is nowhere near the unchanged model. "A little more training" means little compared with the first training, which is still a lot. (GPT-2 is small and was never made for this. Each version was trained once, so small differences would not count.)

## Does a smaller cache make writing faster?

I measured one attention step on an Apple M5 Pro GPU. It served 8 chats at once, each with 4,096 tokens of history. It used 32 query heads of 128 numbers, with 2 bytes per number.

{{FIG:p2_speed|From 32 key/value heads to 8, the cache is 4 times smaller. The step goes from 3.30 to 1.14 ms, so it is 2.9 times faster, not 4 times.}}

| Key/value heads | Keys and values in this layer | Time per attention step |
|---|---|---|
| 32 (MHA) | 537 MB | 3.30 ms |
| 8 (GQA) | 134 MB | 1.14 ms |
| 1 (MQA) | 17 MB | 0.36 ms |

The numbers in the cache were random, and each time is the median of 8 rounds of 60 steps. (An earlier, shorter test gave 1.66 times for GQA. It was not reliable, and I replaced it.) With one pair of heads, the cache is 32 times smaller and the step is 9 times faster. So the time falls, but less than the cache. The arithmetic stays the same, whatever the cache: 32 query heads are compared with 4,096 keys in each of 8 chats. That is about 537 million multiplications and additions in every row of the table.

The larger gain is **memory**. In the same room, a cache that is 4 times smaller holds 4 times more chats of equal length. Or it holds chats that are 4 times longer, up to the longest text that the model supports.

## GQA in code, checked on a real model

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
    if causal:                                                         # queries: the last Tq tokens
        mask = torch.triu(torch.ones(Tq, Tk, dtype=torch.bool, device=q.device), Tk - Tq + 1)
        scores = scores.masked_fill(mask, float('-inf'))
    out = torch.einsum('bhgqk,bhkd->bhgqd', torch.softmax(scores, -1), v)
    return out.reshape(B, Hq, Tq, d)
```

`B` is the number of texts and `d` the count of numbers per head. `Tq` counts the tokens that ask, and `Tk` the tokens that are stored. `Hq` and `Hkv` count the query heads and the key/value heads. The stored keys include those of the tokens that ask. The mask lets each of these see itself and everything before it. While a model writes, there is one query, and it may see every stored key, so it needs no mask (`causal=False`).

The function still writes down the whole table of scores. For a prompt of 4,096 tokens and 32 heads, that table alone takes 1 GiB in 16-bit numbers. Fast versions work through it in blocks and never store it.

I checked it twice. First against PyTorch's own attention with copied keys and values, on random numbers of 64 bits: the largest difference was between 4.4 × 10⁻¹⁶ and 6.7 × 10⁻¹⁶ for MHA, GQA and MQA. That is rounding.

Then on a real model. Qwen2.5-0.5B shares 2 key/value heads between 14 query heads. I took the input of its first attention layer and computed the layer again from the model's own weights. The steps are the matrices with their added constants, the turn by [position](attention-rope.md), the function above, and the output matrix.

```text
Qwen2.5-0.5B layer 0 (14 query heads share 2 KV heads): our GQA vs the model's own output,
max |diff| = 6.6e-07 (outputs are up to 0.5)
```

A difference of $$6.6 \times 10^{-7}$$ is the rounding of 32-bit numbers. The real layer does what the function above does.

<details>
<summary>More from the papers: the abstract, the three designs, and Llama 2</summary>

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

> [!PAPER] Touvron et al. (2023), Llama 2 · Section 2 · page 5
> [![The Llama 2 paper's list of changes from Llama 1, highlighting the adoption of grouped-query attention to improve inference scalability](/img/attention/papers/llama2-gqa.png)](/img/attention/papers/llama2-gqa.png)
>
> **What it says:** Alongside more data and longer context, Llama 2 "used grouped-query attention (GQA) to improve inference scalability for our larger models".
>
> **What it means:**
>
> GQA went from a paper into one of the most used model families within a few months. "Inference scalability" is the subject of these pages: more users on each GPU. The small Llama 2 models kept MHA, which is why Llama 2 7B is the MHA example of these pages.

</details>

## What the models of 2025 and 2026 chose

Llama 3.1 8B, Qwen2.5, Gemma 3 4B and Mistral 7B all use GQA. Qwen2.5-0.5B, for example, has 14 query heads and 2 pairs. (The smallest Gemma 3 models, 270M and 1B, have a single pair. That is MQA.)

Newer models turned the dial in both directions. These numbers come from their published config files:

| Model | Released | Query heads | Pairs | Group | Head size | Growing layers | KiB |
|---|---|---|---|---|---|---|---|
| Llama 3.1 8B | Jul 2024 | 32 | 8 | 4 | 128 | 32 of 32 | 128 |
| Qwen3-235B | Apr 2025 | 64 | 4 | 16 | 128 | 94 of 94 | 188 |
| GLM-4.5 | Jul 2025 | 96 | 8 | 12 | 128 | 92 of 92 | 368 |
| gpt-oss-120b | Aug 2025 | 64 | 8 | 8 | 64 | 18 of 36 | 36 |
| Olmo 3 7B | Nov 2025 | 32 | 32 | 1 | 128 | 8 of 32 | 128 |
| MiniMax-M2.5 | Feb 2026 | 48 | 8 | 6 | 128 | 62 of 62 | 248 |
| Qwen3.5-397B | Feb 2026 | 32 | 2 | 16 | 256 | 15 of 60 | 30 |
| MiniMax-M3 | Jun 2026 | 64 | 4 | 16 | 128 | 60 of 60 | 120 |
| Qwen4-35B | Dec 2026 | 16 | 2 | 8 | 256 | 10 of 40 | 20 |

"Group" is the number of query heads per pair, and "head size" is $$d_h$$. "Growing layers" are those whose store gets longer with the whole text. The other layers use [a sliding window](attention-3-sliding-window-sparse.md) or [linear attention](attention-4-linear-hybrid.md), and their store stops at a fixed size. The last column is the KiB per token for the keys and values of the growing layers, at 2 bytes per number. It leaves out the small index keys that MiniMax-M3 and Qwen4 store for [sparse attention](attention-sparse-attention-dsa.md).

Three things stand out:

- **The number of pairs stays small.** In this list a larger model gets more query heads and more layers, but mostly 2 to 8 pairs. (Others take more: Gemma 4 31B has 16 in its window layers and 4 in its full layers.)
- **From one model to the next, the groups can grow.** MiniMax went from 8 pairs to 4, and the keys and values per token fell by half. MiniMax-M4 then went to [a single shared vector](attention-2-mqa-gqa-mla.md#where-one-pair-is-in-use-in-2026).
- **Sharing is not the only way.** Olmo 3 7B keeps all 32 pairs, which is plain MHA. It saves with a window in 24 of its 32 layers. Count the 8 others: 2 × 8 × 32 × 128 × 2 = 131,072 bytes, exactly the 128 KiB of Llama 3.1 8B. The windows come on top: 384 KiB for each of the last 4,096 tokens, 1.5 GiB in all.

If you *use* a model, this choice is already made for you. The number of pairs is part of the trained weights. You can pick a model with a small cache, but changing a finished model needs more training.

## Summary

- **GQA** gives each group of query heads one key/value pair. The store shrinks by the size of the group.
- In its paper, T5-XXL kept 47.1 of 47.2 points and ran more than 5 times faster. It is the usual choice today.
- A finished MHA model can become a GQA model. The average of the old matrices changes them least. The rest needs more training: 5% of the first training was enough for T5, and 300 steps were far too few for GPT-2.
- In my test a store that was 4 times smaller made one attention step 2.9 times faster. The larger gain is memory.
- Most new models on the list keep 2 to 8 pairs, also with 64 or 96 query heads.

**Next:** [Latent attention](attention-mla.md) stores one compressed note, and each head makes its own key from it.

<details>
<summary>Run it yourself</summary>

The speed test and the check against Qwen2.5-0.5B are in [`part2_kv_variants.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part2_kv_variants.py). The test of the three starts is in `part2_uptrain.py`, and the table comes from `part2_counts.py`, in the same folder.

```bash
pip install torch transformers datasets
python part2_kv_variants.py     # writes results/part2.json
python part2_uptrain.py         # writes results/part2_uptrain.json
```

</details>

## References

1. J. Ainslie et al. [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245). EMNLP 2023.
2. H. Touvron et al. [*Llama 2: Open Foundation and Fine-Tuned Chat Models*](https://arxiv.org/abs/2307.09288). 2023.
3. Model configurations: [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B), [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), [Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B), [GLM-4.5](https://huggingface.co/zai-org/GLM-4.5), [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b), [Olmo 3 7B](https://huggingface.co/allenai/Olmo-3-7B-Instruct), [MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5), [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3), [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

<!--PAGE
slug: attention-mla
title: "Multi-Head Latent Attention: One Short Note for All Heads"
description: "How DeepSeek stores 576 numbers for a token instead of 40,960, and how it can write without rebuilding the keys."
-->

In each layer, the 128 heads of DeepSeek-V3 work with 40,960 numbers of keys and values for every token. The model stores **576**. All 128 heads still have a key and a value of their own, and the model can write without rebuilding them. This page shows how that is possible.

It builds on [grouped-query attention](attention-gqa.md), where heads share their keys. Here they share something smaller.

> [!TIP] The whole idea in one minute
> The keys and values of all heads come from the same word. So store **one short note** about the word. Each head has two small matrices that open the note: one gives its key, one gives its value.
>
> While the model writes, it does not open the notes at all. It changes the *question* once and compares it with the closed notes. The scores are the same, and the work is much smaller.
>
> A second small key carries the position of the word. It has [its own page](attention-mla-position-key.md).

## Multi-head latent attention (MLA): compress instead of share

In MQA and GQA, the heads of one group must see every earlier word through the same key. Some information can get lost.

DeepSeek-V2 (2024) asked another question. The keys and values of all heads are made from the *same* word. Do they really hold thousands of independent numbers? If not, write **one short note** about the word, and let every head read that note in its own way.

{{SK:a2_zip|In short: MLA stores one note of 512 numbers and a small key for the position. The 128 heads of DeepSeek-V3 all read the same note, each through its own matrix.}}

### The MLA equations

DeepSeek-V3 stores two small things for each token: 512 numbers that say what the word is about, and 64 numbers that say where it stands. We follow the 512 first. The 64 become clear in [Why MLA needs a second key](attention-mla-position-key.md).

For a word with vector $$x$$:

<!--EQ: The note of latent attention | the two small things that MLA stores for one word-->
$$
c = x\,W_{dkv} \qquad k^{R} = \operatorname{RoPE}(x\,W_{kr})
$$

- $$c$$ is the note, called the **latent**. For example, the vector [1, 2, 1] and a matrix with the rows [1, 0], [0, 0.5] and [1, 0] give the note [2, 1]. The matrix $$W_{dkv}$$ squeezes the long vector $$x$$ down to $$d_c$$ numbers: 512 in DeepSeek-V3, from a vector of 7,168.
- $$k^R$$ is a small **position key** with $$d_r$$ numbers, 64 in DeepSeek-V3, shared by all heads. The matrix $$W_{kr}$$ makes it, and the function RoPE then turns it by its position.

When head $$h$$ needs its key and its value, it opens the note with two matrices of its own:

<!--EQ: Opening the note | how each head gets its own key and value from the one stored note-->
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

<!--EQ: Multi-head latent attention | the bytes per token when a layer stores one note and one position key-->
$$
\text{MLA bytes per token} = L \times (d_c + d_r) \times b
$$

$$L$$ counts the layers and $$b$$ the bytes per number. There is no 2, because one note serves both the key and the value, and there is no $$H$$. For DeepSeek-V3: 61 × (512 + 64) × 2 = 70,272 bytes, or **68.6 KiB per token**.

{{FIG:p2_mla|Multi-head latent attention. Only the latent c and the small position key are stored. The latent gives every head its value and the content part of its key. The position key gives the rest.}}

<details>
<summary>The four designs in one figure of the DeepSeek-V2 paper</summary>

> [!PAPER] DeepSeek-V2 · Section 2.1 · page 7, Figure 3
> [![Figure 3 of the DeepSeek-V2 paper: MHA, GQA, MQA and MLA side by side, with the parts cached during inference shaded](/img/attention/papers/deepseek-figure3.png)](/img/attention/papers/deepseek-figure3.png)
>
> **What it says:** MHA caches every key and value; GQA caches a few; MQA caches one. MLA caches only a single small "compressed latent KV" (far right) and rebuilds the keys and values from it by a projection.
>
> **What it means:**
>
> The shaded boxes are what stays in memory. The figure asks the question of all these pages: how little can you store and still let every query head see what it needs? The small position key is not drawn here.

</details>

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

How much would DeepSeek-V3 store without the compression? Each of its 128 heads works with a key of 128 + 64 = 192 numbers and a value of 128. Put them into the [equation for the store](attention-2-mqa-gqa-mla.md#how-big-is-it):

$$
61 \times 128 \times (192 + 128) \times 2 = 4{,}997{,}120
$$

That is **4,880 KiB per token**, and MLA is **71 times** smaller. DeepSeek's own reference code has this simple version next to the compressed one. It stores a copy of the position key for every head. Keep that key only once, and the count is 3,912 KiB, still 57 times more than MLA. (These are counts for one copy of the store. When several GPUs split the heads, each GPU holds a part of full keys, but the whole note. So the gain on each GPU is smaller.)

The DeepSeek-V2 paper compares the designs with formulas.

> [!PAPER] DeepSeek-V2 · Section 2.1.4, Comparison of Key-Value Cache · page 9, Table 1
> [![Table 1 of the DeepSeek-V2 paper: KV cache per token and capability for MHA, GQA, MQA and MLA, with the MLA row highlighted](/img/attention/papers/deepseek-table1.png)](/img/attention/papers/deepseek-table1.png)
>
> **What it says:** MHA $$2 n_h d_h l$$ "Strong"; GQA $$2 n_g d_h l$$ "Moderate"; MQA $$2 d_h l$$ "Weak"; MLA $$(d_c + d_h^R) l \approx \frac{9}{2} d_h l$$ "Stronger".
>
> **What it means:**
>
> These are the formulas of these pages, counted in numbers and not in bytes. Here $$l$$ is the number of layers, $$n_h$$ the number of heads and $$n_g$$ the number of groups.
>
> "Stronger" is DeepSeek's own result from its own tests: MLA "achieves better performance than MHA". DeepSeek-V3, R1, Kimi K2 and Kimi Linear use it too.

The paper adds that MLA stores as little as GQA with only **2.25 groups**. You can check it. DeepSeek-V2 sets the latent to $$d_c = 4 d_h$$ and the position key to $$d_h^R = d_h / 2$$. Make the two caches equal and solve for $$n_g$$:

$$
\left(4 + \tfrac{1}{2}\right) d_h\, l = 2\, n_g\, d_h\, l
$$

$$
n_g = 2.25
$$

### It also saves weights

Squeeze and open need more matrices, but thinner ones. Count one attention layer of DeepSeek-V3, with vectors of 7,168 numbers and 128 heads:

| Matrices | Without MLA | With MLA |
|---|---|---|
| for the queries | 7,168 × 24,576 = 176.2 million | 7,168 × 1,536 + 1,536 × 24,576 = 48.8 million |
| for the keys and values | 7,168 × 40,960 = 293.6 million | 7,168 × 576 + 512 × 32,768 = **20.9 million** |
| for the output | 16,384 × 7,168 = 117.4 million | the same, 117.4 million |
| **together** | 587.2 million | **187.1 million** |

24,576 is 128 heads × 192 numbers, 32,768 is 128 × (128 + 128), and 16,384 is 128 × 128. The keys and values need 14 times fewer weights, and the whole layer 3.1 times fewer. This compares with the same 128 wide heads and full matrices. An MHA layer with heads of 7,168 ÷ 128 = 56 numbers would need 205.5 million, only 1.1 times more than MLA. So MLA pays for much wider heads with its thin matrices. The query row shows the second squeeze, through 1,536 numbers. (Small normalisation weights are left out. The [DeepSeek page on MLA](deepseek-mla-multi-token-prediction-and-the-count.md) counts the whole model.)

### Which one to use?

| | Stored per token | Quality | How hard to build | Used by |
|---|---|---|---|---|
| **MHA** | largest | the baseline | simplest | Llama 2 7B, GPT-2 |
| **MQA** | very small | can be lower, depends on the model and the task | simple | Falcon 7B, PaLM |
| **GQA** | in between, a dial | close to MHA in its paper | simple | Llama 3.1 8B, Qwen2.5, Gemma 3 4B, Mistral 7B |
| **MLA** | small | as good as MHA or better, says DeepSeek | harder | DeepSeek-V2, V3 and R1, Kimi K2 and K2.5, GLM-5, Mistral Large 3 and 4 |

GQA is still the most common choice, partly because MLA is harder to build and to serve.

The models in the last row span two years. Mistral Large 3 (December 2025) has the same 61 layers of 512 + 64 numbers as DeepSeek-V3, so the same 68.6 KiB. GLM-5 (February 2026) has 78 such layers: 78 × 576 × 2 = 89,856 bytes, or 87.8 KiB. It also stores an index key of 128 numbers in each layer for [sparse attention](attention-sparse-attention-dsa.md), which makes 107.3 KiB with 2 bytes per number.

> [!PAPER] GLM-5 Team (2026), GLM-5: from Vibe Coding to Agentic Engineering · pages 4 and 5, Table 1
> [![The GLM-5 report says that MLA with a 576-dimension latent cache cannot match GQA with 8 groups under the Muon optimizer](/img/attention/papers/p2-glm5-mla.png)](/img/attention/papers/p2-glm5-mla.png)
> [![Table 1 of the GLM-5 report: seven tests for GQA-8, MLA, MLA with Muon Split, and MLA-256 with Muon Split](/img/attention/papers/p2-glm5-table1.png)](/img/attention/papers/p2-glm5-table1.png)
>
> **What it says:** "MLA with a 576-dimension latent KV-cache cannot match the performance of GQA with 8 query groups". On HumanEval, a coding test, GQA scores 38.5 and MLA 33.5.
>
> **What it means:**
>
> MLA is not better in every recipe. This team trained with the Muon optimizer, which treats each weight matrix as one unit. The matrices of MLA hold all heads together. So the team split them and treated the part of each head on its own ("Muon Split"). HumanEval rose to 36.7, and four of the seven tests then beat GQA.
>
> The report also names the cost while writing: a dot product of 576 numbers against 128 for GQA. So GLM-5 uses fewer and larger heads: 64 heads, and 256 numbers in each.

## Never rebuild the keys

There is a catch. If every head must open every stored note at every step, the model saves memory and pays with a lot of extra work. MLA avoids that with one line of algebra.

The score of a head is its query times a key. Put in the rebuilt key, and move the matrix to the other side:

<!--EQ: Absorption | why the query can be changed once, so that no key is ever rebuilt-->
$$
q_h \cdot k_h \;=\; q_h \cdot \big(c\,W_{uk}^{(h)}\big) \;=\; \big(q_h\,W_{uk}^{(h)\top}\big) \cdot c
$$

The sign $$^\top$$ turns the rows of the matrix into columns. Check it with the note [2, 1] and head 1 from above. Take the query [1, 2].

- **Left side:** the rebuilt key is [3, 1], so the score is 1 × 3 + 2 × 1 = **5**.
- **Right side:** the new query is [1 × 1 + 2 × 0, 1 × 1 + 2 × 1] = [1, 3]. Its score with the note is 1 × 2 + 3 × 1 = **5**.

The score is the same, but the work is not. On the left, the matrix is used once for every stored word. On the right, it is used once for the one new query. This is called **absorption**.

{{SK:a2_absorb|In short: do not open thousands of notes. Change the question once, and compare it with the closed notes directly.}}

{{SCENE:attn_absorb|Eight stored notes and one query. First the matrix visits every note and opens it. Then the query visits the matrix once, and all notes stay closed. The third mode shows the trouble of the next page: a turn that is new for each note.}}

The values work the same way. The output of a head is a weighted sum, with the shares $$a_j$$ from softmax:

$$
\begin{aligned}
\sum_j a_j\, v_{h,j} &= \sum_j a_j\, c_j\, W_{uv}^{(h)} \\
&= \Big(\sum_j a_j\, c_j\Big)\, W_{uv}^{(h)}
\end{aligned}
$$

{{SK:a2_mix|The mix of two closed notes, by hand.}}

So mix the short notes first, and use the matrix once at the end. With two notes [2, 1] and [0, 3] and shares of 0.5 each, the mix is [1, 2]. Only that one vector goes through the matrix. The full keys and values are never built.

While a model **reads** a prompt, the choice can be different. There are many new queries at once, and rebuilding the keys can be cheaper. DeepSeek's code has both ways, and they give the same answer.

It is not free. A score now multiplies 512 + 64 = 576 numbers, and a normal head of DeepSeek-V3 would multiply 192. So MLA does 3 times more arithmetic for each score. The mix also grows, from 128 numbers to 512. In return, the store is 71 times smaller than full keys and values. This is a good trade when reading the store is the limit, which is common while a model writes. On some hardware it is not, and then a server may rebuild the keys after all. The Transformers library chooses between the two.

I built both paths and compared them, with the same random weights:

```text
MLA: full path vs compressed-cache path, max |diff| = 3.9e-16
numbers cached per token per layer: full K and V 640, latent + RoPE key 80 (8.0x smaller)
```

The answers are the same up to rounding. This test model is small: 8 heads, each with 32 content numbers, 16 position numbers and 32 value numbers. That is 8 × 80 = 640 numbers for full keys and values, against 64 + 16 = 80. With 128 heads the saving is much larger.

## Turn a finished model into MLA

DeepSeek trained its squeeze from the start. TransMLA (2025) does it with a finished model. The first step needs no approximation at all. Put the stored keys and values of all $$H_{kv}$$ pairs side by side, and call that the note:

$$
c = \big[\,k_1, \dots, k_{H_{kv}},\; v_1, \dots, v_{H_{kv}}\,\big]
$$

Each head "opens" it with a matrix of zeros and ones that picks its own slice. For two pairs with one number each, the note is [$$k_1$$, $$k_2$$, $$v_1$$, $$v_2$$]. The matrix with the column [0, 1, 0, 0] gives $$k_2$$. So a GQA model already is an MLA model, with a long note.

{{SK:a2_convert|Step one only changes the names. Step two saves the memory.}}

The second step shortens the note. Numbers that move together across many tokens can be stored as one, which is what a principal component analysis finds. The position is in the way again, so the method has three parts:

1. **Turn the axes.** The keys and queries get the same change of axes, which keeps every score and moves most of the work of the position into a few numbers.
2. **Drop the turn** for the other numbers. This is the first approximation.
3. **Squeeze** the rest of the keys together with the values, after both are scaled to the same size. This is the second one.

> [!PAPER] Meng et al. (2025), TransMLA · Section 1 · page 3
> [![The TransMLA paper: the KV cache of LLaMA-2 compressed by 68.75% with a 1.65% performance drop, and restored after training with 6B tokens](/img/attention/papers/p2-transmla.png)](/img/attention/papers/p2-transmla.png)
>
> **What it says:** "we compressed the KV cache of LLaMA-2 by 68.75%, with only a 1.65% performance drop across 6 benchmarks for training free". At 93%, "after training with just 6B tokens, its performance was mostly restored".
>
> **What it means:**
>
> Llama 2 7B stores 32 heads × 2 × 128 = 8,192 numbers per token in each layer. A cut of 68.75% leaves 2,560, and the average score falls from 59.85 to 58.20. (That is 1.65 points, or 2.8% of the score.) With 1,024 numbers it is 51.19, and with 576 it is 43.26, both before any training.
>
> So this model gives up two thirds of its store for a small loss. Others lose more: SmolLM-1.7B falls from 55.90 to 51.95 with the same cut, and training brings it back to 55.24. A note as short as DeepSeek's always needs more training.

## Summary

- **MLA** stores one compressed note and a small position key for each token: 68.6 KiB for DeepSeek-V3, against 4,880 with full keys and values for every head.
- Each head opens the note with its own matrices, so 128 heads still get 128 different keys.
- The keys and values of a layer need 14 times fewer weights, and the whole attention layer 3.1 times fewer, compared with full matrices for the same heads.
- While it writes, MLA does not have to rebuild the keys. It can move the matrix to the query (**absorption**), with the same result.
- The price is 3 times more arithmetic for each score. With some training recipes MLA needs extra care to match GQA.

**Next:** [Why MLA needs a second key for the position](attention-mla-position-key.md).

<details>
<summary>Run it yourself</summary>

The comparison of the two paths comes from [`part2_kv_variants.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part2_kv_variants.py). It holds the full `MLA` class, with the slow path that rebuilds and the fast path that absorbs. The count of the weights is in `part2_counts.py`, in the same folder.

</details>

## References

1. DeepSeek-AI. [*DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*](https://arxiv.org/abs/2405.04434). 2024.
2. GLM-5 Team. [*GLM-5: from Vibe Coding to Agentic Engineering*](https://arxiv.org/abs/2602.15763). 2026.
3. F. Meng et al. [*TransMLA: MLA Is All You Need*](https://arxiv.org/abs/2502.07864). 2025.
4. Model configurations: [Llama 2 7B](https://huggingface.co/meta-llama/Llama-2-7b-hf), [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [Falcon 7B](https://huggingface.co/tiiuae/falcon-7b), [GLM-5](https://huggingface.co/zai-org/GLM-5), [Kimi K2.5](https://huggingface.co/moonshotai/Kimi-K2.5), [Mistral Large 3](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-BF16).

<!--PAGE
slug: attention-mla-position-key
title: "Why MLA Needs a Second Key for the Position"
description: "The clash between one shared note and keys that turn with their position, shown with algebra and small numbers, and how DeepSeek solved it."
-->

DeepSeek-V3 stores 576 numbers for a token in each layer. 512 of them are a note about the word. The other 64 look like a waste: a second, small key of the same word, turned by its position. Why not turn the keys that come out of the note? I tried that in a small test and kept the fast path of MLA as it was. The answers were then wrong, by up to 6% of the largest output.

This page builds on [latent attention](attention-mla.md), and above all on its shortcut: change the query once, and never rebuild the keys.

> [!TIP] The whole idea in one minute
> Most models tell attention the order of the words by *turning* each key by an angle that depends on its position. MLA is fast because one changed query fits all notes. A turn that is different for each note breaks that.
>
> So MLA splits the job. The note says **what** the word is about, and it is never turned. A small extra key helps to say **where** the word stands, and only that one is turned. The two scores are added.

## Why position needs its own key

MLA stores a second small key beside the note. The reason is the order of the words, which [attention does not see by itself](attention-position-before-rope.md).

Most models today add it with [**RoPE**](attention-rope.md), rotary position embedding. Before the comparison, RoPE turns each query and each key by an angle that grows with the position of the word. That page builds it step by step. Here is what we need from it.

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

$$q$$ and $$k$$ say what the two words are about. The positions enter only through their **distance** $$n - m$$. The turn can also move to the query, with the opposite sign: $$q \cdot (R_{n-m}\, k) = (R_{m-n}\, q) \cdot k$$. In our example, take the pair (1, 0) for both. With the key at position 1 and the query at position 3, the angle between them is 60°, so the score is cos 60° = 0.5. At positions 7 and 9 it is again 0.5.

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

<!--EQ: A turn in the middle | why a turned key blocks the shortcut of latent attention-->
$$
s_{m,j} = \underbrace{q_m\, R_m^\top R_j\, W^\top}_{\text{new for every } j}\; c_j^\top
$$

$$R_m$$ and $$R_j$$ are the turns of the two positions. Without them, $$q_m W^\top$$ is one vector for all notes. With them, $$R_j$$ sits in the middle, so the query must be changed again for each of the 4,096 notes. Nor can you move $$R_j$$ out of the way, because the order of a matrix multiplication matters: in general $$AB \ne BA$$. Here the sizes do not even fit. $$R_j$$ turns a key of 128 numbers, and the note has 512. To swap them, the note would need a turn of its own that fits the matrix of every head, and learned matrices do not have one.

Try it by hand, with a turn of 90° for each step. Take the matrix $$W$$ with the rows [1, 0] and [1, 1], and the query [2, 1]. Multiplying a pair by $$W^\top$$ keeps its first number and replaces the second by the sum of both.

- **No turn:** the new query is [2, 2 + 1] = [2, 3], for every note.
- **The note one step back:** its key is turned by 90° less than the query. That is the same as a query turned by 90° more, [−1, 2]. The new query is [−1, 1].
- **The note two steps back:** the turn by 180° makes [−2, −1]. The new query is [−2, −3].

Three notes, three different queries. The shortcut has saved nothing.

{{SK:a2_turns|The same query, with and without a turn. With a turn, every distance needs its own version of it.}}

{{SK:a2_split|In short: a turn that changes with the position blocks the shortcut. So the note carries what the word means, a small separate key carries where it stands, and the two scores are added.}}

So DeepSeek split the job. The note carries the **content** and is never turned. A small separate key carries the **position**, and only that one gets RoPE. (That key is made from the word too, so it is not a pure position. But it is the only part that is turned.) Each head makes two queries, one for the content and one for the position:

$$
q_h = x\,W_q^{(h)} \qquad q^R_h = \operatorname{RoPE}(x\,W_{qr}^{(h)})
$$

Here $$x$$ is the vector of the word that asks, and $$W_q^{(h)}$$ and $$W_{qr}^{(h)}$$ are two learned matrices of head $$h$$. (DeepSeek-V3 first squeezes $$x$$ to 1,536 numbers and normalises it. Both queries are then made from that.) The full key of a head is the two parts side by side, and so is the full query:

$$
K_{h,j} = \big[\,c_j W_{uk}^{(h)},\; k^R_j\,\big] \qquad Q_h = \big[\,q_h,\; q^R_h\,\big]
$$

A dot product of two such pairs is the sum of two dot products. So the two parts are added in the score:

<!--EQ: The score of latent attention | what it means and where it stands, added in one score-->
$$
\text{score}_{h,j} = \frac{\big(q_h W_{uk}^{(h)\top}\big)\cdot c_j \;+\; q^R_h \cdot k^R_j}{\sqrt{d_n + d_r}}
$$

$$c_j$$ is the note of word $$j$$ and $$k^R_j$$ is its stored position key. $$q^R_h$$ is the small position query of head $$h$$. $$d_n$$ and $$d_r$$ count the numbers of the content part and the position part, 128 and 64 in DeepSeek-V3.

Why divide by √192, when the score now multiplies 576 numbers? Because absorption does not change the score. It is still the dot product of a query and a key with 128 + 64 = 192 numbers, only computed in another order.

Softmax turns the scores into shares, over the word $$m$$ that asks and all words before it. The note mix and the output matrix finish the layer:

$$
\begin{aligned}
a_{h,j} &= \frac{e^{\text{score}_{h,j}}}{\sum_{i \le m} e^{\text{score}_{h,i}}} \\
o_h &= \Big(\sum_{j \le m} a_{h,j}\, c_j\Big) W_{uv}^{(h)} \\
y &= \big[\,o_1, \dots, o_H\,\big] W_o
\end{aligned}
$$

$$a_{h,j}$$ is the share of word $$j$$ in head $$h$$, $$o_h$$ is the output of the head, and $$W_o$$ joins all $$H$$ heads.

Now finish [the example of the page before](attention-mla.md#never-rebuild-the-keys) by hand. There the query [1, 2] became [1, 3], and the two notes are [2, 1] and [0, 3]. Say that the position part is 1 for both, and that $$d_n = d_r = 2$$.

1. **Score:** the content parts are 5 and 1 × 0 + 3 × 3 = 9. So the scores are (5 + 1) ÷ √4 = 3 and (9 + 1) ÷ √4 = 5.
2. **Share:** softmax of 3 and 5 gives $$1 / (1 + e^{2}) = 0.12$$ and $$1 - 0.12 = 0.88$$.
3. **Mix the notes:** 0.12 × [2, 1] + 0.88 × [0, 3] = [0.24, 2.76].
4. **Open once:** if the value matrix has the rows [1] and [2], the output is 0.24 × 1 + 2.76 × 2 = **5.76**.

{{SK:a2_finish|The whole calculation of one head, with two notes.}}

(For long texts, DeepSeek-V3 uses [YaRN](attention-longer-than-trained.md). It slows down the turns of the slow pairs, and its code multiplies all scores by one fixed number, about 1.87. The equation leaves both out.)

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

PyTorch stores the weight of a linear layer as (outputs, inputs). So `W_uk` in the code already has the shape of $$W_{uk}^\top$$ in the equation, and it can be used on the query as it is. `torch.einsum` writes a matrix multiplication with letters. A letter that is missing after the arrow is the one that is added up.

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

### Layers without a position key

The split has a second use. A layer without RoPE can leave the second key out. Mistral Large 4 (October 2026) does this. By its config file and its code in the Transformers library, 54 of its 72 layers store a note of 512 numbers and a position key of 64. The other 18 layers use no RoPE, so they need no position key. (They still know the position a little: each query is scaled by the logarithm of its place.)

Half of those 18 do not even store a note. They read one of an earlier layer. [Smaller caches](attention-smaller-caches.md#layers-that-share-one-store) tells that story. Together the notes and position keys are 2 × (54 × 576 + 9 × 512) = 71,424 bytes, or 69.8 KiB per token. Index keys for [sparse attention](attention-sparse-attention-dsa.md) come on top.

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
> The 93.3% has two causes. The old model stores 2 × 95 layers × 8 pairs × 128 numbers × 2 bytes = 389,120 bytes per token. V2 stores 60 layers × 576 × 2 = 69,120, which is 82% less. The rest comes from storing each number of V2 in about 6 bits (Section 3.2.3 of the paper). That makes 25,920 bytes, and 1 − 25,920 ÷ 389,120 = 93.3%.
>
> Throughput is the number of tokens per second for all users together. A smaller cache lets more chats run at once, and that raises it.

## Summary

- **RoPE** turns queries and keys by position, so the positions enter a score only through their distance.
- That turn blocks **absorption**: every note would need its own version of the query.
- So MLA stores a note without a turn, and a small shared key with one. The two scores are added and divided by $$\sqrt{d_n + d_r}$$.
- With two notes, the example gives the shares 0.12 and 0.88 and the output 5.76, and the value matrix is used once.
- A layer without RoPE needs no second key.

**Next:** [Three more ways to shrink the cache](attention-smaller-caches.md): share between layers, round, forget.

<details>
<summary>Run it yourself</summary>

All measurements come from [`code/attention/part2_kv_variants.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part2_kv_variants.py). It also holds the full `MLA` class, with the slow path that rebuilds and the fast path that absorbs.

```bash
pip install torch transformers
python part2_kv_variants.py     # writes results/part2.json
```

</details>

## References

1. DeepSeek-AI. [*DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*](https://arxiv.org/abs/2405.04434). 2024.
2. J. Su et al. [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864). 2021.
3. Mistral AI. [*Mistral Large 4*: model card, config file and technical report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B). 2026.
4. Model configurations: [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B).

<!--PAGE
slug: attention-smaller-caches
title: "Three More Ways to Shrink the Cache: Share, Round, Forget"
description: "Layers that share one cache, keys and values in 2 to 4 bits, and rules that throw old tokens away."
-->

Qwen2.5-0.5B reads 1,024 tokens of text. I rounded its stored keys and values to 2 bits, so that each number has only four possible levels. Grouped in one way, the model still guesses the next words well. Grouped the other way, it does *worse than with almost no memory of the text*. The number of bits was the same.

This page builds on [the KV cache](attention-2-mqa-gqa-mla.md) and the designs that store fewer numbers in each layer. It adds three savings that work on top of them.

> [!TIP] The whole idea in one minute
> The size of a chat is a product: layers that store × numbers in each layer × bits for each number × tokens that stay. GQA and MLA lower the second factor. This page lowers the other three.
>
> **Share:** neighbouring layers read one store. **Round:** 2 to 4 bits for a number instead of 16. **Forget:** keep only the tokens that matter.
>
> Savings on different factors multiply. The losses do not follow such a rule. They must be measured together, and some of them show only in hard tasks.

## Four factors

For a chat of $$T$$ tokens, with $$B$$ bits for each number:

<!--EQ: Four factors of a cache | the bytes of a whole chat as a product, so that savings on different factors multiply-->
$$
\begin{aligned}
&\text{bytes of a chat} \\
&\quad = \underbrace{L_{\text{own}}}_{\text{layers}} \times \underbrace{2\, H_{kv}\, d_h}_{\text{numbers}} \\
&\qquad \times \underbrace{\frac{B}{8}}_{\text{bytes each}} \times \underbrace{T_{\text{keep}}}_{\text{tokens}}
\end{aligned}
$$

$$L_{\text{own}}$$ counts the layers that keep a store of their own, and $$T_{\text{keep}}$$ the tokens that stay. $$H_{kv}$$ is the number of key/value pairs and $$d_h$$ their length. For MLA the second factor is $$d_c + d_r$$, the note and the position key. If the layers differ, count each one on its own and add them up.

{{SK:a2_dials|Four factors, and the idea that lowers each of them.}}

[Share, compress, round](inference-smaller-kv-cache.md#smaller-notes-share-compress-round) shows what a server can switch on today. This page shows why these ideas work, and where they break.

## Layers that share one store

GQA shares a pair between heads of one layer. **Cross-layer attention** (CLA) shares it between layers. One layer computes keys and values. The next layer makes only its own query, and reads the store of the layer below.

{{SK:a2_layers|Left: every layer stores. Middle: two layers share. Right: a real model, where the last 20 layers store nothing.}}

Only the first factor changes. If $$k$$ layers share one store, then $$L_{\text{own}} = L / k$$, rounded up. Take the 1B test model of the paper: 20 layers and one pair (MQA) of 128 numbers. That is 20 × 2 × 128 × 2 = 10,240 bytes per token. With pairs of layers, 10 layers store, and it is 5,120.

> [!PAPER] Brandon et al. (2024), Reducing Transformer Key-Value Cache Size with Cross-Layer Attention · page 4, Figure 2
> [![Figure 2 of the cross-layer attention paper: layers that compute their own keys and values, and layers that reuse them](/img/attention/papers/p2-cla-figure2.png)](/img/attention/papers/p2-cla-figure2.png)
> [![The paper says that cross-layer attention has no direct effect on memory bandwidth](/img/attention/papers/p2-cla-latency.png)](/img/attention/papers/p2-cla-latency.png)
>
> **What it says:** CLA "has no direct effect on the memory bandwidth consumed by the attention mechanism". The shared caches "must be separately re-read from main memory in each attention layer".
>
> **What it means:**
>
> The store takes less room, so more chats fit. But each layer still reads it, so the attention of one chat has as many bytes to read as before.

The models of 1 billion weights were trained from the start, once for each design. The score is [perplexity](attention-3-sliding-window-sparse.md): a 4 means that the model is as unsure as in a choice between 4 equally good tokens. Lower is better:

| Design | Bytes per token | Perplexity |
|---|---|---|
| MHA, 16 pairs | 163,840 | 13.15 |
| GQA, 4 pairs | 40,960 | 13.36 |
| MQA, 1 pair | 10,240 | 13.54 |
| MQA, two layers share | 5,120 | 13.60 |
| MQA with half-size heads | 5,120 | 13.81 |
| MQA, four layers share | 2,560 | 13.95 |

At the same 5,120 bytes, sharing between layers beats smaller heads. (A [MiniMax paper](https://arxiv.org/abs/2612.07395) of 2026 compared it with fewer key/value heads at equal size, and there sharing between layers was worse.) With a better learning rate for each design, the loss from sharing was 0.04 (12.43 against 12.39). At 3 billion weights, tuned in the same way, the shared model was even a little better than MQA: 9.34 against 9.52.

### Real models that do it

- **Gemma 4 E2B** has 35 layers, and only the first 15 store. The last 20 read a store of the same kind, a window or the whole text. Of the 15, 3 look at the whole text and add 2 × 1 × 512 × 2 = 2,048 bytes each. So a long chat grows by **6 KiB per token**, against 14 KiB if all 7 such layers stored. The other 12 keep a window of 512 tokens, 2 × 1 × 256 × 2 = 1,024 bytes each, which is 6 MiB together. At 131,072 tokens the chat needs 768 + 6 = 774 MiB. Without sharing it would be 1,806.
- **DeepSeek-V4.1-Flash** keeps its long store in 4 of its 40 layers, 890 bytes per token together. Every layer also has a small window of its own. [One cache for many layers](deepseek-one-cache-for-many-layers.md) tells how.
- **Mistral Large 4** started with two kinds of sharing and a window, and then removed most of them.

> [!PAPER] Mistral AI (2026), Mistral Large 4 technical report · Section 3.1 · pages 4 and 6
> [![The report: SWE-bench scores decreased from full attention to sliding windows, and regressed further with cross-layer sharing](/img/attention/papers/p2-ml4-score.png)](/img/attention/papers/p2-ml4-score.png)
> [![The report: models with equal language-modeling loss can perform very differently on agentic tasks](/img/attention/papers/p2-ml4-penalty.png)](/img/attention/papers/p2-ml4-penalty.png)
>
> **What it says:** "models that perform equally well on language-modeling loss can nevertheless perform very differently on downstream agentic tasks". The coding score "decreased as we moved from full attention to SWA, and regressed further when applying CLA".
>
> **What it means:**
>
> The first design made the cache 16 times smaller than full attention. Perplexity looked fine. Long tasks, where a model works on a code base in many steps, did not.
>
> The team then gave most layers their own full store again, in the middle of the training. Today 63 of 72 layers store. The other 9 still read the note of layer 35. So a small loss in perplexity, like the one in the table above, does not prove that a saving is free.

## Fewer bits for each number

A group of $$n$$ numbers shares one lowest value $$z$$ and one step $$s$$. Each number $$x$$ of the group becomes a small whole number $$q$$:

<!--EQ: Rounding a group of numbers | store each number as a small whole number, with one step and one lowest value for the group-->
$$
\begin{aligned}
s &= \frac{\max x - \min x}{2^B - 1} \\
q &= \operatorname{round}\!\left(\frac{x - z}{s}\right) \\
x' &= q\,s + z
\end{aligned}
$$

The largest and the smallest number are taken over the group, $$z$$ is the smallest, and $$x'$$ is what the model gets back. (If all numbers are equal, the step is 0, and every $$q$$ is 0.) With $$B = 2$$ bits there are four levels. Take the group 1.2, 0, 0.9, 0.4. The lowest value is 0 and the step is 1.2 ÷ 3 = 0.4. So 0.9 ÷ 0.4 = 2.25 becomes 2, and comes back as 0.8. The other three come back exactly.

The step and the lowest value need room too. If they have 16 bits each, a group of 32 numbers costs

$$
B + \frac{2 \times 16}{32} = B + 1 \quad \text{bits per number}
$$

So "2 bits" means 3, and the store is 16 ÷ 3 = 5.3 times smaller, not 8.

### Which numbers belong in one group?

A store of keys is a table: a row for each token, a column for each place of the vector. A group can be a piece of a row (**per token**) or of a column (**per channel**). Here are four keys with three places:

{{SK:a2_round|Two bits for each number in both cases. Only the groups are different.}}

The first place is large in every key. Group by token, and for the first key the step is (8 − 0.4) ÷ 3 ≈ 2.53. Both small numbers fall to 0.4, and their difference is gone. Group by place, and the small places get a small step of 0.4.

Now ask with the query [0, 1, −1], which compares the last two places. The exact dot products are −0.8, 1.2, −0.9 and 0.4. By place they are −0.8, 1.2, −0.8 and 0.4. By token they are all **0**, so softmax gives every key the same share.

{{SCENE:attn_round|The same twelve numbers, in two kinds of groups. An orange line is a level, and every bar must move to the nearest one. Watch the small bars beside a tall one.}}

Real keys look like this. I took the mean size of the stored keys of Qwen2.5-0.5B, once for each place and once for each token. The largest place is 12 times the median place, but the largest token is only 1.3 times the median token. (These keys are already turned by RoPE. I left the first token out of the count by token, because it is special.)

**Values** are different. They are not compared, they are added up, $$\sum_j a_j v_j$$, and a few tokens get most of the share. A token with large values would set the step for all its neighbours in the column. Grouped by token, its error stays its own.

> [!PAPER] Liu et al. (2024), KIVI · Section 3 · page 3, Table 1, and page 4, Figure 2
> [![Table 1 of the KIVI paper: accuracy of Llama-2-13B with a 2-bit cache, for four ways to group keys and values](/img/attention/papers/p2-kivi-table1.png)](/img/attention/papers/p2-kivi-table1.png)
> [![Figure 2 of the KIVI paper: rounding per token and per channel](/img/attention/papers/p2-kivi-figure2.png)](/img/attention/papers/p2-kivi-figure2.png)
>
> **What it says:** Llama 2 13B scores 66.37 on CoQA with 16 bits. With 2 bits, keys per channel and values per token give 63.53. Both per token give 52.93. With values per channel, the score is below 3.
>
> **What it means:**
>
> "C" is channel and "T" is token. The same four levels give a working model or a broken one.
>
> KIVI adds one more rule: the newest tokens stay exact, up to 128 of them. Keys have to wait in any case, until 32 of them fill a group. On the maths test GSM8K that lifts the 2-bit score from 12.21 to 20.77, against 22.67 with 16 bits.

### My own test

{{FIG:p2_round|Perplexity of Qwen2.5-0.5B on 8,128 tokens of Wikipedia text, after its store of 1,024 tokens was rounded. Lower is better. The dashed line is the model with nothing in its store but the first token.}}

| Keys / values, in groups of 32 | 8 bits | 4 bits | 2 bits |
|---|---|---|---|
| per channel / per token | 11.29 | **11.33** | **13.24** |
| per channel / per channel | 11.29 | 11.36 | 14.76 |
| per token / per token | 11.30 | 17.29 | 105.91 |
| per token / per channel | 11.29 | 17.01 | 93.49 |

The model read 1,024 tokens, and then guessed the next 127, in 64 pieces of text. The exact store gives 11.29. A store with only the first token gives 27.53. At 8 bits the grouping does not matter. At 4 bits the right one costs almost nothing. At 2 bits the wrong one does more harm than an almost empty store. With the keys in the right groups, values per token are better, as in KIVI, but the gap is much smaller here.

### Three ways to go further

- **KVQuant** (2024) rounds the keys *before* [RoPE](attention-rope.md) turns them, because a turn mixes two places of a vector. It also keeps the 1% most extreme numbers apart. At 3 bits LLaMA-7B goes from 5.68 to 5.75 perplexity.
- **TurboQuant** (Google, 2025) multiplies each vector by one random rotation. That spreads a large place over all places, so levels can be chosen in advance. On a test of long texts, Llama 3.1 8B keeps its score of 50.06 at 3.5 bits and gets 49.44 at 2.5.
- **OSCAR** (2026) learns a rotation for each layer in advance, for 2 bits. The loss depends on the model: 3.8 points for Qwen3-4B-Thinking, 1.2 for Qwen3-8B, and none for Qwen3-32B.

## Forget tokens that nobody reads

The last factor is the number of tokens. A [sliding window](attention-3-sliding-window-sparse.md) keeps the newest. But the attention shares tell which old tokens are really read, so why not use them?

**H2O** (2023) adds up the share that each stored token $$j$$ has received so far, and drops the token with the smallest sum. The newest tokens are protected. **SnapKV** (2024) waits until the whole prompt is read, and lets only the last $$w$$ tokens vote:

<!--EQ: Which token may go | the attention that a stored token received, from all later tokens (H2O) or only from the last ones (SnapKV)-->
$$
s_j^{\text{H2O}} = \sum_{t \ge j} a_{t,j}, \qquad s_j^{\text{SnapKV}} = \sum_{t > T - w} a_{t,j}
$$

$$a_{t,j}$$ is the share that token $$t$$ gives to token $$j$$, and $$T$$ is the length of the prompt. (SnapKV also gives each token the largest vote among its close neighbours, so that whole phrases stay. The example leaves that out.) By hand, with four tokens and room for three. Each row is one token that asks:

| | to 1 | to 2 | to 3 | to 4 |
|---|---|---|---|---|
| token 1 | 1 | | | |
| token 2 | 0.5 | 0.5 | | |
| token 3 | 0.5 | 0.4 | 0.1 | |
| token 4, the question | 0.4 | 0.1 | 0.4 | 0.1 |

The newest token is protected. H2O adds the other columns: 2.4, 1.0 and 0.5, so token 3 goes. SnapKV with $$w = 1$$ reads only the last row: 0.4, 0.1 and 0.4, so token 2 goes. Token 3 was unpopular until the question came, and then it was needed.

{{SK:a2_forget|Three rules with the same room. The star is a fact that nobody needed until the question came.}}

{{SCENE:attn_forget|Twelve tokens and room for six. With a window or H2O, a token is dropped as soon as the room is full. SnapKV reads everything first. Then the question looks for the fact.}}

> [!PAPER] Zhang et al. (2023), H2O: Heavy-Hitter Oracle · page 8, Table 2
> [![Table 2 of the H2O paper: OPT-30B with a full cache, with only local tokens, and with heavy hitters](/img/attention/papers/p2-h2o-table2.png)](/img/attention/papers/p2-h2o-table2.png)
>
> **What it says:** OPT-30B on the COPA test scores 85.00 with the full store. With a store of 20%, it scores 48.00 with only recent tokens, and 84.00 when the most-read tokens stay too.
>
> **What it means:**
>
> A small group of tokens gets most of the attention, and it is enough for this test.

> [!PAPER] Li et al. (2024), SnapKV · page 2, Figure 1
> [![Figure 1 of the SnapKV paper: the last tokens of the prompt vote for the keys and values that stay](/img/attention/papers/p2-snapkv-figure1.png)](/img/attention/papers/p2-snapkv-figure1.png)
>
> **What it says:** the tokens that the vote selects and the last tokens of the prompt together "constitute the new KV cache utilized for the generation".
>
> **What it means:**
>
> The end of the prompt usually holds the question, so it knows what will be needed. On one GPU, the paper reports prompts that are 8.2 times longer before the memory is full. At 16,000 tokens, writing was 3.6 times faster.

### My own test, and its warning

I kept 256 of 1,024 tokens in Qwen2.5-0.5B, chosen for each key/value head by the mean attention of its 7 query heads. SnapKV votes with the last 16 tokens, and my H2O protects the last 128. Two things were measured: how well the text goes on, and whether the model can still find one of eight hidden facts, like "The secret code of the red lamp is 4821."

{{FIG:p2_forget|Left: perplexity of the text that follows. Right: how many of 200 questions about a hidden fact were answered correctly.}}

| What stays | Perplexity | Question comes after the cut | Question is read before the cut |
|---|---|---|---|
| everything | 11.29 | 195 of 200 | |
| H2O, in one cut | 12.61 | 14 | 26 |
| SnapKV | 13.47 | 1 | **178** |
| first 4 and last 252 | 14.25 | 0 | |
| 256 at random | 215.03 | 0 | |

By perplexity, three quarters of the store can go for a small loss. The facts say something else. If the question comes later, nearly all are lost. If SnapKV has seen the question, it finds 178 of 200, close to the 195 of the full store. So a store may be cut for *one* question, not for a whole chat.

(Random tokens fail badly. One likely reason is the first token: it is gone in three cases of four, and much of the attention [rests on it](attention-3-sliding-window-sparse.md). I did not test that alone. My H2O makes one cut at the end, the paper one at each step.)

Models that reason write their own long text, and there the vote can be repeated. The study *Hold Onto That Thought* (version of December 2026) gave Nemotron-Nano-8B room for 512 tokens on GSM8K. H2O reached 0.78, the score of the full store, and a window with the first tokens 0.64. With 128 tokens it was 0.53 against 0.14.

## What multiplies

Take the sizes of Llama 3.1 8B and one chat of 131,072 tokens:

{{FIG:p2_product|The same chat after each saving, in GiB. Each row keeps the savings of the rows above it.}}

- **8 pairs instead of 32:** 64 GiB becomes 16.
- **4 bits, which are 5 with the steps:** × 5/16 gives 5 GiB.
- **One store for two layers:** × 1/2 gives 2.5 GiB. This needs a model that was trained for it.
- **A quarter of the tokens:** × 1/4 gives **0.625 GiB**, 102 times less than the start.

This is arithmetic about bytes, not a test of quality. It also assumes that layers with one store keep the same tokens, and that the kept tokens are packed into full groups again. Four things do not multiply:

1. **Two ideas for the same factor.** MLA replaces GQA. H2O replaces the window.
2. **The steps and index lists.** They do not shrink with the bits.
3. **The reading.** Layers that share still read the store, once each.
4. **The safety.** A store that is already small has less to spare. Falcon 7B has one pair. At 2 bits it fell from 59.83 to 57.48 on CoQA in the KIVI paper, and the authors advise 4 bits for such models.

DeepSeek-V4.1-Flash shows that a real model can combine them: few layers that store, a compressed note, 4 bits, and one entry for two tokens in three of the four layers. Its layers were designed that way before the training, and the 4 bits were trained in afterwards.

## Summary

- The bytes of a chat are a product of four factors, and savings on different factors multiply.
- **Sharing between layers** halves the store of an MQA model for 0.04 to 0.06 perplexity at 1B weights. Mistral Large 4 found losses in long tasks that perplexity did not show.
- **Rounding** works when keys are grouped per channel and values per token. At 4 bits my test lost 0.04 perplexity, at 2 bits 1.95.
- **Forgetting** works when the rule has seen the question. Without it, 195 correct answers became 0 to 14.

**Next:** [The sliding window](attention-3-sliding-window-sparse.md) lets each token look at fewer tokens from the start.

<details>
<summary>Run it yourself</summary>

The scripts are in [`code/attention`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention). The tests ran on an Apple M5 Pro GPU with Wikipedia text (WikiText-2).

```bash
pip install torch transformers datasets
python part2_round_cache.py     # rounding
python part2_forget.py          # forgetting
python part2_counts.py          # the counts
```

</details>

## References

1. W. Brandon et al. [*Reducing Transformer Key-Value Cache Size with Cross-Layer Attention*](https://arxiv.org/abs/2405.12981). 2024.
2. Gemma Team. [*Gemma 4 Technical Report*](https://arxiv.org/abs/2607.02770). 2026. Sizes from the [config file of Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it).
3. Mistral AI. [*Mistral Large 4*: technical report and config file](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B). 2026.
4. Z. Liu et al. [*KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*](https://arxiv.org/abs/2402.02750). ICML 2024.
5. C. Hooper et al. [*KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*](https://arxiv.org/abs/2401.18079). NeurIPS 2024.
6. A. Zandieh et al. [*TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*](https://arxiv.org/abs/2504.19874). 2025.
7. Z. Zhou et al. [*OSCAR: Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache Quantization*](https://arxiv.org/abs/2605.17757). 2026.
8. Z. Zhang et al. [*H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*](https://arxiv.org/abs/2306.14048). NeurIPS 2023.
9. Y. Li et al. [*SnapKV: LLM Knows What You are Looking for Before Generation*](https://arxiv.org/abs/2404.14469). 2024.
10. M. Liu et al. [*Hold Onto That Thought: Assessing KV Cache Compression On Reasoning*](https://arxiv.org/abs/2512.12008v2). 2025, version 2 of December 2026.
