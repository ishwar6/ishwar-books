---
title: "DeepSeek-V4: A Million Tokens of Context"
description: "Why one token of context cost 389,120 bytes in 2023, and how the two attention layers of DeepSeek-V4 cut the bill to 3,514 on the way to 890."
date: 2026-11-10
tags: [deepseek, attention, kv-cache, llm, long-context]
series: "DeepSeek, From the Ground Up"
series_part: 6
motif: kv
accent: "#7c9cff"
---

A coding agent opens a large repository and reads every file. It must keep what it read in memory: about one million tokens. DeepSeek's first large model, from 2023, stored 389,120 bytes for each token of context. DeepSeek-V4.1-Flash, released in September 2026, stores 890 bytes in DeepSeek's packed serving format. That is 437 times less.

{{SCENE:ds_p6_token|The memory of one token of context, in five DeepSeek models. One slab is one layer, and its area is the bytes that the layer stores. The 67B model of 2023 has 95 slabs of 4,096 bytes: 389,120 bytes. DeepSeek-V3 has 61 slabs of 1,152 bytes: 70,272. DeepSeek-V3.2 has 61 slabs of 788 bytes: 48,068. In V4-Flash, 41 of 43 layers store, and most of them very little: 3,514. In V4.1-Flash only 4 of 40 layers store: 890 bytes.}}

This number decides what a server can do. Take one conversation of 1,048,576 tokens. With the design of DeepSeek-V3, its stored context would take 73.7 GB, almost all of a GPU of 80 GB. With V4.1-Flash it takes 0.93 GB. This page and the next explain where each of those bytes went.

[The page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md) ended with V3.2, which made long-context attention cheap to compute but not cheap to store. This page starts there.

> [!TIP] The whole idea in one minute
> To answer, a model reads a stored summary of every earlier token, the **KV cache**. At one million tokens that cache, not the arithmetic, is the wall. **V4** (April 2026) shrinks it along the sequence. One layer type merges every 4 tokens into one stored entry and reads only the best 512 or 1,024 entries. The other merges every 128 tokens into one and reads them all.
>
> **V4.1-Flash** (September 2026) shrinks it along the layers. Only 4 of its 40 layers store long-range entries, in 4 bits for each number. The other layers read those entries, and keep only a short window of their own. Its top half takes its entries from the bottom half, which halves the work of reading a prompt.
>
> Our script rebuilds every bar of DeepSeek's chart from the config files: 389,120, 70,272, 48,068, 3,514 and 890 bytes per token. This page covers V4. The next covers V4.1-Flash and its **Engram** memory. The third covers **mHC**, 4-bit expert weights, Muon and the DSpark drafter.

{{SK:d6_map|The path of this page and the two after it. Steps 1 to 3 are here. Step 4 and Engram are on the next page. mHC, FP4 and DSpark are on the third.}}

## Why a million tokens needs a new attention

### What one token of context costs

When a model writes a token, attention compares the new token with every earlier token. For this, each earlier token has a key and a value in every layer. They never change, so the model stores them and does not compute them again. This store is the **KV cache** ([LLM inference, Part 2](llm-inference-2-kv-cache.md) explains it from zero).

We measure it in **bytes per token**: how much memory each token of context costs. The idea is a plain product. Count the numbers that one token leaves in one layer, multiply by the layers, and multiply by the bytes of one number. The simplest case is a model where every layer stores a key and a value for each of its KV heads:

$$
\text{bytes per token} = 2 \times L \times H_{kv} \times d_h \times b
$$

Read it left to right. The $$2$$ counts one key and one value. $$L$$ is the number of layers. $$H_{kv}$$ is the number of key-value heads per layer. $$d_h$$ is the length of each head's vector. $$b$$ is the bytes per stored number.

> [!DEFINITION] BF16, FP8 and FP4
> Number formats with 16, 8 or 4 bits for each value, so $$b$$ is 2 bytes, 1 byte or half a byte. Fewer bits mean less memory and a coarser value. FP4 has only 16 bit patterns, so a group of values shares one **scale**: a factor that sets the range of the group.

DeepSeek prints the same count, without the bytes, in Table 1 of the [DeepSeek-V2 paper](https://arxiv.org/abs/2405.04434). It follows step by step. One head keeps $$2 \times d_h$$ numbers, all heads of a layer keep $$H_{kv}$$ times that, and all layers keep $$L$$ times that. Each number takes $$b$$ bytes.

A tiny example first. A 2-layer model with 1 KV head of 4 numbers in BF16 stores $$2 \times 2 \times 1 \times 4 \times 2 = 32$$ bytes per token. A 10-token prompt costs 320 bytes.

Now the real models. DeepSeek LLM 67B (2023) has 95 layers and 8 KV heads of 128 numbers in BF16. Its `config.json` gives the counts, and the head length is $$8{,}192 / 64 = 128$$:

$$
2 \times 95 \times 8 \times 128 \times 2 = 389{,}120 \text{ bytes}
$$

Check it in steps: one key and one value of one head are $$2 \times 128 = 256$$ numbers. Eight heads make 2,048 numbers, or 4,096 bytes in BF16. Ninety-five layers make $$95 \times 4{,}096 = 389{,}120$$ bytes.

DeepSeek-V3 uses multi-head latent attention (MLA). A layer does not store a key and a value for each head. It stores one shared vector, the latent, and a short key for position ([the page on the V3 architecture](deepseek-2-the-v3-architecture.md); [attention, Part 2](attention-2-mqa-gqa-mla.md)). So the formula changes shape:

$$
\text{bytes per token} = L \times (d_c + d_r) \times b
$$

The factor $$2 \times H_{kv}$$ is gone, because one latent serves every head as both key and value. This is the MLA row of the same table. $$d_c$$ is the length of the latent and $$d_r$$ is the length of the position key. In V3, $$L = 61$$, $$d_c = 512$$ and $$d_r = 64$$, in BF16:

$$
61 \times (512 + 64) \times 2 = 70{,}272 \text{ bytes}
$$

That is $$389{,}120 / 70{,}272 = 5.5$$ times less than the 67B model. [The maths page](deepseek-10-the-maths-from-zero.md) builds these products up from single numbers.

### What 70,272 bytes means at one million tokens

The cache of a conversation is the bytes per token times its length $$N$$ in tokens:

$$
\text{cache} = \text{bytes per token} \times N
$$

A tiny example: 32 bytes per token and 10 tokens give 320 bytes. For V3 at 128K tokens ($$N = 131{,}072$$) the cache is 9.21 GB. At one million tokens ($$N = 1{,}048{,}576$$) it is $$70{,}272 \times 1{,}048{,}576 = 73.69$$ GB, with 1 GB as $$10^9$$ bytes. V3 itself stops at 128K tokens; the larger number shows what its design would cost.

{{SK:d6_gpu|In short: one conversation of one million tokens would fill a GPU of 80 GB with the design of V3 (73.7 GB). With V4.1-Flash it takes 0.93 GB.}}

Memory is only the first problem. To write each new token, the model must also **read** the cache, and reading memory is slow compared with arithmetic.

V3.2 attacked the reading cost with DeepSeek Sparse Attention ([the page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md)). A small scoring network, the **lightning indexer**, gives every earlier token a score. The main attention then reads only the best 2,048 tokens. But V3.2 still **stores** every token, and the indexer adds its own key per token. DeepSeek's serving format stores 656 bytes for the latent: 512 in FP8, 128 of position in BF16 and 16 of scales. The indexer key adds 128 bytes in FP8 and a 4-byte scale, so 132 bytes per layer:

$$
61 \times (656 + 132) = 48{,}068 \text{ bytes}
$$

So V3.2 at one million tokens would still need 50.4 GB (V3.2 itself only supports 128K). To make a million tokens routine, the model must store fewer entries, not only read fewer.


> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · Figure 1 · page 1
> [![Figure 1 of the V4 paper: benchmark bars on the left; on the right, single-token FLOPs and accumulated KV cache versus context length for V3.2, V4-Pro and V4-Flash](/img/deepseek/papers/p6-v4-fig1.png)](/img/deepseek/papers/p6-v4-fig1.png)
>
> **What it says:** at one million tokens, per-token FLOPs (counted as FP8-equivalent operations, page 5) are "3.7x lower" for V4-Pro and "9.8x lower" for V4-Flash than for V3.2; the accumulated KV cache is "9.5x smaller" and "13.7x smaller".
>
> **What it means:**
>
> Look at the lower right plot. The V3.2 line climbs straight to about 50 GB at 1,024K tokens; the V4 lines barely leave the floor. A straight line means "a fixed cost per token". V4 did not bend the line; it made the slope about ten times flatter.
>
> The upper plot shows the same for compute: V3.2's indexer scores every earlier token, V4's scores compressed entries. Our script below reproduces the 13.7x and the 9.5x from the configs.

## V4's hybrid attention: CSA and HCA

DeepSeek-V4 came in April 2026 as two models. Both read one million tokens.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence · Abstract · page 1
> [![The V4 abstract with the sizes of V4-Pro and V4-Flash, the one-million-token context and the 27 percent FLOPs and 10 percent KV cache claim highlighted](/img/deepseek/papers/p6-v4-abstract.png)](/img/deepseek/papers/p6-v4-abstract.png)
>
> **What it says:** two MoE models, "1.6T parameters (49B activated)" and "284B parameters (13B activated)", both with a "context length of one million tokens". At that length V4-Pro needs "27% of single-token inference FLOPs and 10% of KV cache" of V3.2.
>
> **What it means:**
>
> Notice the odd pair: V4-Pro is more than twice the size of V3, yet it is cheaper to run at long context. The saving does not come from the experts. It comes from attention, the one part of a Transformer whose cost grows with the length of the conversation.
>
> The paper calls these models a "preview". The official V4-Flash-0731 and V4-Pro-0813 keep the same backbone.

Both models are Mixture-of-Experts models: each token uses only a few of many small networks, the experts ([the page on the V3 architecture](deepseek-2-the-v3-architecture.md)). That is why "activated" is so much smaller than the total.

### The idea: store summaries, not every token

Think of minutes of a long meeting. You could keep a recording of every sentence. Or you could write one line for every four sentences, and one paragraph for every hour. The paragraphs are few, so you can read all of them. The lines are many, so you look up only the few that matter. The last few sentences you keep word for word.

V4 keeps both kinds of notes, in two kinds of attention layer. The two do not feed each other: a layer of one kind follows a layer of the other.

> [!DEFINITION] Compressed KV entry and compression ratio
> A **compressed entry** is one stored vector that stands for a group of consecutive tokens. It is a learned weighted mix of their keys and values. The **compression ratio** is how many tokens go into one entry: 4 for CSA, 128 for HCA. A ratio of $$m$$ divides the number of stored entries by $$m$$.

{{SCENE:ds_p6_strip|A strip of 48 tokens and the entries that one layer stores for them. In V3.2 every token keeps its own entry: 1,048,576 entries for a million tokens, and a query reads the best 2,048. In a CSA layer 4 tokens share one entry: 262,144 entries, and a query reads the best 512 and the last 128 tokens. In an HCA layer 128 tokens share one entry: 8,192 entries, and a query reads all of them and the last 128 tokens. The drawing uses a window of 4 tokens and 16 tokens for one HCA entry.}}

The counts in the scene are divisions. A context of 1,048,576 tokens gives $$1{,}048{,}576 / 4 = 262{,}144$$ entries at a ratio of 4, and $$1{,}048{,}576 / 128 = 8{,}192$$ entries at a ratio of 128.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.3 · page 9
> [![The V4 paper introduces CSA and HCA; highlighted: CSA compresses every m tokens into one entry and applies DeepSeek Sparse Attention, HCA consolidates every m-prime tokens into one entry](/img/deepseek/papers/p6-v4-hybrid.png)](/img/deepseek/papers/p6-v4-hybrid.png)
>
> **What it says:** CSA "first compresses the Key-Value (KV) cache of every m tokens into one entry, and then applies DeepSeek Sparse Attention (DSA)". HCA "aims for extreme compression by consolidating the KV cache of every m' (≫ m) tokens into a single entry".
>
> **What it means:**
>
> These answer two needs. CSA keeps fine detail but cannot afford to read all of it, so it borrows V3.2's indexer to pick the best entries. HCA keeps only a coarse view, small enough to read entirely. Because the layers are "interleaved", the network gets a sharp but partial view and a blurry but complete view, again and again.

> [!DEFINITION] Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA)
> **CSA**: merge every 4 tokens into one stored entry. A lightning indexer scores the entries, and the query reads only the top-k (512 in V4-Flash, 1,024 in V4-Pro). **HCA**: merge every 128 tokens into one entry; the query reads all of them, with no indexer. Both also read the last 128 tokens uncompressed.

{{FIG:csa_hca|What one query can read. In a CSA layer, groups of 4 tokens become entries and the indexer picks a few; in an HCA layer, 128 tokens become one entry and all entries are read. Both layers add a window of recent tokens. Drawn small; real sizes in the note.}}

### CSA, step by step

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.3.1, Figure 3 · page 9
> [![Figure 3 of the V4 paper: hidden states pass through a token-level compressor to compressed KV entries; a lightning indexer with its own compressor scores them; a top-k selector picks entries, which are joined with sliding-window entries for shared key-value multi-query attention](/img/deepseek/papers/p6-v4-csa-fig.png)](/img/deepseek/papers/p6-v4-csa-fig.png)
>
> **What it says:** CSA "compresses the number of KV entries to 1/m times, and then applies DeepSeek Sparse Attention for further acceleration". A small set of sliding-window entries joins the selected compressed entries.
>
> **What it means:**
>
> Follow the picture from the bottom. One compressor turns the earlier tokens into compressed KV entries. A second one, inside the dashed "Lightning Indexer" box, makes small keys for scoring. The top-k selector keeps the best entries, and only those reach the main attention.
>
> Compare it with V3.2 on the page on sparse attention. The indexer is the same idea, but it now ranks entries that each stand for 4 tokens. V4-Flash keeps 512 entries. Counted at 4 tokens for an entry, that is $$512 \times 4 = 2{,}048$$ positions, the count that V3.2 reads one by one. But an entry is a blend, and it also mixes in the group before it. That last point is our reading of the numbers, not a sentence in the paper.

How does the compressor turn 4 tokens into one entry? The idea is a weighted average, where the model learns the weights. The compressor computes two candidate vectors for every token, series $$a$$ and series $$b$$, and a score for each. Entry $$i$$ looks at the $$m = 4$$ tokens of its own group through series $$a$$. It looks at the 4 tokens of the previous group through series $$b$$.

First, the scores become weights. A **softmax** does this: raise $$e$$ to each score, then divide by the sum, so the weights are positive and sum to 1. The model could also use a plain average, with 1/8 for every slot. But then a comma would count as much as a name. With learned scores, the entry can keep more of the tokens that matter:

$$
S_j = \frac{e^{Z_j + B_j}}{\sum_{k=1}^{2m} e^{Z_k + B_k}}
$$

$$Z_j$$ is the score of slot $$j$$, and $$B_j$$ is a learned bias for that slot. The sum in the denominator runs over all $$2m = 8$$ slots: 4 own tokens and 4 previous tokens. The paper does this separately for each of the 512 channels of the vector.

Then the entry is the weighted sum:

$$
C^{\text{Comp}}_i = \sum_{j \in \text{own } m} S^a_j \odot C^a_j \; + \sum_{j \in \text{previous } m} S^b_j \odot C^b_j
$$

Here $$C^a_j$$ and $$C^b_j$$ are the two candidate vectors of token $$j$$, each 512 numbers long. $$S^a_j$$ and $$S^b_j$$ are the weights from the softmax above. The symbol $$\odot$$ means "multiply number by number", so each of the 512 channels gets its own weights. These are equations 11 and 12 of the V4 paper (page 10). The paper numbers the tokens from $$mi$$ to $$m(i+1)-1$$; we write "own" and "previous" for the two ranges. It also has two biases, $$B^a$$ and $$B^b$$, which are the two halves of our $$B$$.

The very first entry has no previous group, so those slots get the score minus infinity, which is a weight of 0.

A tiny example with $$m = 2$$, one channel and no bias. Own tokens have values 4 and 8 with scores 0 and $$\ln 3$$. The previous tokens have values 2 and 6 with scores 0 and 0. The softmax turns $$e^0, e^{\ln 3}, e^0, e^0 = 1, 3, 1, 1$$ into weights $$\tfrac16, \tfrac12, \tfrac16, \tfrac16$$. The entry is $$\tfrac16 \cdot 4 + \tfrac12 \cdot 8 + \tfrac16 \cdot 2 + \tfrac16 \cdot 6 = 6$$. The token with the highest score dominates, but every token contributes.

{{FIG:csa_overlap|CSA builds entry i from its own 4 tokens and the 4 tokens before them. Neighbouring entries overlap, but there is still one entry per 4 tokens.}}

Why read 8 tokens to make an entry that replaces 4? A hard cut every 4 tokens would split phrases at random: "New" could land in one group and "York" in the next. With the overlap, a phrase that crosses a boundary still reaches one entry whole. The paper notes that CSA "in fact compresses the sequence length to 1/m times": the overlap costs compute, and a small buffer of fixed size, but no extra stored entries.

### Inside one stored entry

Two more details make the stored entries small. First, CSA and HCA use one shared KV head, as in multi-query attention. All 64 or 128 query heads read the same entry.

V4 goes one step further than classic multi-query attention: the same 512-number entry serves as both the key and the value ([attention, Part 2](attention-2-mqa-gqa-mla.md)).

Second, V4 stores the entry in mixed precision. The 448 numbers that carry content go in FP8, one byte each. The 64 numbers that carry position stay in BF16, two bytes each. With 8 bytes for the scales (7 scales and 1 byte of padding), one entry takes $$448 + 64 \times 2 + 8 = 584$$ bytes. This layout is documented in the README of FlashMLA, DeepSeek's attention kernels.

{{SK:d6_entry|In short: one stored entry of V4 has 584 bytes: 448 bytes of content in FP8, 128 bytes of position in BF16 and 8 bytes of scales.}}

> [!DEFINITION] RoPE (rotary position embedding)
> A way to tell attention where each token sits. Part of every query and key vector is rotated by an angle that depends on the token's position. The match between a query and a key then depends on their distance. V4 applies it to the last 64 of the 512 numbers.

### HCA: read everything, because there is little to read

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.3.2, Figure 4 · page 11
> [![Figure 4 of the V4 paper: HCA has one token-level compressor that produces heavily compressed KV entries, joined with sliding-window entries, and no indexer](/img/deepseek/papers/p6-v4-hca-fig.png)](/img/deepseek/papers/p6-v4-hca-fig.png)
>
> **What it says:** HCA "performs heavier compression, where the KV entries of m' (≫ m) tokens will be consolidated into one", and adds sliding-window entries.
>
> **What it means:**
>
> Compared with CSA, the whole right half is gone: no indexer, no top-k. With $$m' = 128$$, a million-token context becomes $$1{,}048{,}576 / 128 = 8{,}192$$ entries, cheap enough to read in full.
>
> Each entry mixes exactly its own 128 tokens, with no overlap. The formula is the one of CSA without the second sum: one softmax over 128 scores, one weighted sum (paper, equations 22 and 23). That is blurry: it can say "the test file is around here" but not which line. So HCA never works alone; CSA layers and the window supply the detail.

### The window, and why it is needed

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.3.3 · page 13
> [![The V4 paper on the additional sliding-window branch; highlighted: a query cannot access other tokens within its own compressed block, and recent tokens usually possess greater relevance](/img/deepseek/papers/p6-v4-swa.png)](/img/deepseek/papers/p6-v4-swa.png)
>
> **What it says:** because a query reads only completed compressed blocks, "a query cannot access information from other tokens within its own compressed block", and "recent tokens usually possess greater relevance". So each query also reads the last $$n_{\text{win}}$$ tokens uncompressed.
>
> **What it means:**
>
> Without the window, a token in the middle of an HCA block could not see the sentence it is writing. Its neighbours become an entry only when the block is complete.
>
> The window is 128 tokens in every V4 layer. It costs a fixed amount per conversation, not per token. For V4-Flash our script estimates $$128 \times 43 \times 584 = 3{,}214{,}336$$ bytes, about 3.2 MB, whatever the length.

V4 adds two smaller tricks to the core attention. The first is an **attention sink**. Attention weights come from a softmax, so they always sum to 1: a head must look at something. The sink is one learned score $$z$$ for each head, added to the denominator only:

$$
a_j = \frac{e^{s_j}}{e^{z} + \sum_k e^{s_k}}
$$

$$s_j$$ is the score of entry $$j$$ and $$a_j$$ is its weight. A tiny example: two entries with scores 0 and 0, and a sink of $$z = \ln 2$$. The denominator is $$2 + 1 + 1 = 4$$, so each entry gets $$\tfrac14$$. The weights sum to $$\tfrac12$$, not 1.

This is equation 27 of the V4 paper (page 13), where the entry scores are called $$z_{h,i,j}$$ and the sink $$z'_h$$. The name comes from [Xiao et al. (2023)](https://arxiv.org/abs/2309.17453), who saw models give a lot of attention to the first tokens, whatever those tokens say. To see what the sink does, add up all the weights. Write $$T$$ for $$\sum_k e^{s_k}$$. Every weight has the same denominator, so the sum is

$$
\sum_j a_j = \frac{T}{T + e^{z}}
$$

Without the sink, the fraction is $$T / T = 1$$, always. With it, the sum can be any number between 0 and 1. If no entry is relevant, every $$s_k$$ is low, $$T$$ is small next to $$e^z$$, and the head stays almost silent. Without the sink, that head would have to add noise to the stream.

The second trick repairs a side effect of the shared entry. RoPE turns the last 64 numbers of a vector by an angle that grows with its position. Write $$R(p)$$ for the turn at position $$p$$. In classic attention the queries and keys are turned, but not the values. In V4 the key is also the value, so the values come out turned too. Entry $$j$$ is turned by $$p_j$$, the position of the first token of its group.

V4 therefore turns the output of the query at position $$i$$ back by $$-i$$:

$$
R(-i) \sum_j a_j \, R(p_j) \, v_j = \sum_j a_j \, R(p_j - i) \, v_j
$$

$$v_j$$ is entry $$j$$ before its turn. The step uses one fact: two turns in a row add their angles, so $$R(-i) R(p_j) = R(p_j - i)$$. For example, entry 3 of a CSA layer starts at token 12. For a query at token 20, the result is a turn for position $$12 - 20 = -8$$. Only the distance is left.

So a pattern means the same at token 100 and at token 900,000.

The paper describes this in words (page 13); the equation is ours, and $$p_j$$ is from the released code.

### How the layers combine

{{FIG:layers|The layer plans, read from compress_ratios in the configs. V4-Flash starts with two window-only layers, V4-Pro with two HCA layers; then both alternate CSA and HCA. V4.1-Flash is covered further down.}}

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §4.2.1 · page 24
> [![The V4-Flash model setup: 43 layers, d 4096, the first two layers use pure sliding window attention, then CSA and HCA interleave; CSA top-k 512; 284B total and 13B activated parameters](/img/deepseek/papers/p6-v4-flash-setup.png)](/img/deepseek/papers/p6-v4-flash-setup.png)
>
> **What it says:** "For the first two layers, we use pure sliding window attention. For the subsequent layers, CSA and HCA are used in an interleaved manner." CSA uses $$m = 4$$ and "attention top-k) to 512"; HCA uses $$m' = 128$$.
>
> **What it means:**
>
> The first layers of a Transformer mostly build local features, so V4-Flash gives them only the window. V4-Pro uses HCA there instead.
>
> The config file says the same thing in numbers. V4-Flash's `compress_ratios` list starts `[0, 0, 4, 128, 4, 128, ...]`: 0 means window only, 4 means CSA, 128 means HCA. Counting the list gives 2 window-only layers, 21 CSA layers and 20 HCA layers. The last entry of the list belongs to the MTP module, not to the 43 main layers.

## Counting the bytes of V4

Now we can write V4's bytes per token. The idea: an entry that stands for $$m$$ tokens costs each of them a share of $$1/m$$. Each layer stores entries of $$e$$ bytes, one per $$m$$ tokens, so it costs $$e / m$$ bytes per token:

$$
\text{bytes per token} = \sum_{\text{layers}} \frac{e_{\text{main}} + e_{\text{indexer}}}{m}
$$

$$e_{\text{main}}$$ is the size of the main entry. $$e_{\text{indexer}}$$ is the size of the indexer's key for that entry. $$m$$ is the compression ratio of the layer. Layers with only a window are left out of the sum. A tiny example: a model has two layers with 100-byte entries, one at a ratio of 4 and one at a ratio of 50. It costs $$100/4 + 100/50 = 27$$ bytes per token.

For a CSA layer, $$e_{\text{main}} = 584$$ bytes. The indexer key is 128 numbers in MXFP4: 64 bytes of 4-bit values plus one 1-byte scale per 32 values, so $$e_{\text{indexer}} = 68$$. For an HCA layer, $$e_{\text{indexer}} = 0$$.

The papers do not print this formula. It is our count, and the test of it is the published total below. The formula gives the rate at which the cache grows. A group that is not yet complete waits in a small buffer, and that buffer does not grow with the length.

> [!DEFINITION] MXFP4
> An open standard for FP4. The 4-bit format is called E2M1: 1 sign bit, 2 exponent bits, 1 mantissa bit. Every block of 32 values shares one 8-bit scale. The scales cost $$8 / 32 = 0.25$$ extra bits per value, so a value takes 4.25 bits.

Worked by hand for V4-Flash. One CSA layer costs $$(584 + 68) / 4 = 163$$ bytes per token, and one HCA layer costs $$584 / 128 = 4.56$$ bytes. The 21 CSA layers give $$21 \times 163 = 3{,}423$$ bytes, and the 20 HCA layers give $$20 \times 4.5625 = 91.25$$ bytes. The total is 3,514.25, and DeepSeek prints **3,514 bytes** for V4-Flash.

The indexer layout of 68 bytes is our reading of the MXFP4 format; DeepSeek does not print it. The match with the published total is good evidence that it is right.

Here is the part of our script that does this from the config:

```python
V4_MAIN = 448 * 1 + 64 * 2 + 8               # 448 FP8 + 64 BF16 RoPE + 8-byte scale row = 584
FP4_INDEX = 128 // 2 + 128 // 32             # 128 MXFP4 values (64 B) + 4 one-byte scales = 68

def v4(name):
    c = cfg(name)
    L = c['num_hidden_layers']
    ratios = c['compress_ratios'][:L]          # the last entry belongs to the MTP layer
    csa, hca, swa = ratios.count(4), ratios.count(128), ratios.count(0)
    b_csa = csa * (V4_MAIN + FP4_INDEX) / 4
    b_hca = hca * V4_MAIN / 128
```

```text
  DeepSeek-V4-Flash: 43 layers = 2 sliding-window only + 21 CSA (ratio 4) + 20 HCA (ratio 128)
     CSA: 21 x (584 + 68) B / 4  = 3,423.00 B
     HCA: 20 x 584 B / 128       = 91.25 B
  DeepSeek-V4-Pro: 61 layers = 0 sliding-window only + 30 CSA (ratio 4) + 31 HCA (ratio 128)
     CSA: 30 x (584 + 68) B / 4  = 4,890.00 B
     HCA: 31 x 584 B / 128       = 141.44 B
V4-Pro (not in the chart): 5,031 B per token; V3.2 / V4-Pro = 9.55x, V3.2 / V4-Flash = 13.68x  (V4 paper Figure 1: "9.5x smaller", "13.7x smaller")
```

{{FIG:bytes_split|Where the bytes come from. In V4 the CSA layers hold almost everything; twenty or more HCA layers add under 150 bytes per token together. V4.1-Flash stores KV in only four layers (explained below).}}

The ratios match the paper's Figure 1: 48,068 / 3,514 is 13.68, and 48,068 / 5,031 is 9.55 (the paper prints 9.5). Notice what the split shows. The HCA layers are almost free to store, so the 128-token view of the whole context costs nearly no memory.

They are not free to read. At one million tokens the main attention reads 8,192 entries in an HCA layer and 512 in a CSA layer. The CSA indexer must also score all 262,144 of its small keys. The real budget is the CSA layers, and that is where V4.1 will cut next.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.3.4 · page 13
> [![The V4 efficiency discussion; highlighted: BF16 for the RoPE dimensions, FP8 for the remaining dimensions, the indexer computes in FP4, and the KV cache is about 2 percent of a BF16 GQA8 baseline at 1M context](/img/deepseek/papers/p6-v4-efficiency.png)](/img/deepseek/papers/p6-v4-efficiency.png)
>
> **What it says:** "BF16 precision is used for the rotary positional embedding" dimensions while "FP8 precision is applied to the remaining dimensions"; the indexer's attention is "performed in FP4 precision"; against a BF16 GQA8 model with head dimension 128 the KV cache is "approximately 2% times of that baseline in the 1M-context setting".
>
> **What it means:**
>
> Why keep the position part in BF16? The rotation angles of RoPE encode distance, and small rounding errors there turn into errors of position. The content part tolerates FP8, so it gets half the bytes.
>
> The 2% claim checks out. A GQA8 model with V4-Flash's 43 layers stores $$2 \times 8 \times 128 \times 2 \times 43 = 176{,}128$$ bytes per token. V4-Flash's 3,514 bytes are 2.0% of that; V4-Pro's 5,031 bytes are also 2.0% of its 61-layer baseline.

Our script counts the same way for V4-Pro: 5,031 bytes per token. For both models the bill is far below the 48,068 bytes of V3.2. But the CSA layers still hold 3,423 of the 3,514 bytes of V4-Flash, and that is where the next model cuts.

<details><summary>Research notes: assumptions and what we could not check</summary>

- The main entry layouts (656 B for V3.2, 584 B for V4) are from the FlashMLA README at commit ba89a34. The 68-byte indexer key is our reading of MXFP4 (128 four-bit values plus one 8-bit scale per 32). The V4 reference code uses an FP4 block size of 32 (`fp4_block_size = 32`). This assumption reproduces the published 3,514 to within a quarter of a byte, which is strong but indirect evidence.
- V4-Pro's 5,031 bytes per token is our number; DeepSeek does not print it. It gives a ratio of 9.55, close to the paper's "9.5x smaller".
- The sliding-window estimate (3.2 MB per request for V4-Flash) assumes the window uses the same 584-byte layout as the compressed entries.
- The arXiv identifier of the V4 paper starts with 2606, but arXiv shows "Submitted on 26 Apr 2026".
- The numbers for V3 and the 67B model at one million tokens are what their designs would cost. V3 supports 128K tokens, and the 67B model 4,096.

</details>

> [!TAKEAWAYS]
> - The memory of context is a sum over the layers that store. Each layer adds the bytes of one entry, divided by the tokens it stands for.
> - DeepSeek LLM 67B stores 389,120 bytes per token, V3 70,272 and V3.2 48,068. At 1,048,576 tokens the design of V3 would need 73.7 GB for one conversation.
> - V4 (April 2026): V4-Pro has 1.6T parameters and 49B active, V4-Flash 284B and 13B. Both read one million tokens.
> - CSA merges every 4 tokens into one entry and reads only the best 512 or 1,024 entries. HCA merges every 128 tokens and reads all entries. Every layer also reads the last 128 tokens exactly.
> - One V4 entry has 584 bytes: 448 of content in FP8, 128 of position in BF16 and 8 of scales. A CSA layer adds a 68-byte indexer key.
> - V4-Flash: 21 CSA layers at 163 bytes and 20 HCA layers at 4.56 bytes give 3,514 bytes per token, 13.7 times less than V3.2. V4-Pro: 5,031 bytes.

## Next

[DeepSeek-V4.1-Flash: one cache for many layers](deepseek-one-cache-for-many-layers.md) follows the same count down to 890 bytes, and rebuilds DeepSeek's chart of all generations. After that, [mHC and 4-bit weights](deepseek-mhc-and-four-bit-weights.md) covers the other new parts of V4.

## References

- DeepSeek-AI (2026). DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. [arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- Model configs and cards: [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro), [deepseek-llm-67b-base](https://huggingface.co/deepseek-ai/deepseek-llm-67b-base), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)
- Xiao et al. (2023). Efficient Streaming Language Models with Attention Sinks. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
- DeepSeek-AI (2024). DeepSeek-V2. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- KV cache byte layouts: [FlashMLA README (commit ba89a34)](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7)
- Our script: `part6_kv_per_token.py` in `code/deepseek/`

<!--PAGE
slug: deepseek-one-cache-for-many-layers
title: "DeepSeek-V4.1-Flash: One Cache for Many Layers"
description: "How V4.1-Flash stores context in only 4 of its 40 layers, at 890 bytes per token, and what its two halves, Engram and the December update add."
-->

[The page before this one](deepseek-6-v4-and-v4-1.md) counted the memory that one token of context costs in DeepSeek-V4-Flash: 3,514 bytes. V4 got there with fewer stored entries: one for 4 tokens, or one for 128. This page follows the next cut, to 890 bytes. Then it rebuilds DeepSeek's chart of all generations and covers the other new parts of V4.1-Flash.

## V4.1-Flash: 890 bytes per token

V4 cut the cache along the sequence. Its CSA layers still hold 3,423 of the 3,514 bytes. V4.1-Flash, released on 10 September 2026, cuts along the layers.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression · Abstract · page 1
> [![The V4.1-Flash abstract; highlighted: 552B backbone parameters, 16B parameters active per token in decode and 8B in prefill, and a global KV cache of 890 bytes per token, about 1/4 of V4-Flash](/img/deepseek/papers/p6-v41-abstract.png)](/img/deepseek/papers/p6-v41-abstract.png)
>
> **What it says:** "552B backbone parameters"; the model "activates 16B parameters per token during decode but only 8B parameters during prefill"; its global KV cache is "890 bytes per token, roughly 1/4 of the corresponding footprint of DeepSeek-V4-Flash".
>
> **What it means:**
>
> The first sentence of this abstract names the workload: agents. An agent calls a tool, gets a long result, and the model must read it before writing a few tokens. The input is huge and the output is small. So V4.1 attacks prefill cost and stored cache, more than writing speed.
>
> Note the two active counts: V4.1 uses half its layers to read most of a prompt.

> [!DEFINITION] Prefill and decode
> **Prefill** is the pass in which the model reads the prompt. **Decode** is the loop that writes the answer, one token for each pass ([LLM inference, Part 1](llm-inference-1-prefill-and-decode.md)).

### One cache, many layers

Recall the words of the page before. A **compressed entry** is one stored vector that stands for a group of tokens. A **CSA** layer stores one entry for every 4 tokens, and a small **indexer** picks the entries that a query reads. Each layer also reads the last 128 tokens exactly, its **window**.

V4 stored a separate cache in every layer. V4.1 asks a sharper question: do neighbouring layers need different caches at all? Its attention is called **CSA2**.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · Figure 4 · page 10
> [![Figure 4 of the V4.1 paper: three CSA2 modes. Full mode computes main KV, indexer K and top-k indices itself; Reindex mode reuses main KV and indexer K but computes new indices; Reuse mode reuses KV and indices](/img/deepseek/papers/p6-v41-modes.png)](/img/deepseek/papers/p6-v41-modes.png)
>
> **What it says:** "Green blocks indicate quantities computed in the current layer; yellow blocks indicate main KV and indexer K reused from the most recent Full Mode layer; while red blocks indicate Top-K indices reused". Every mode computes its own query and window KV.
>
> **What it means:**
>
> A **Full** layer is a complete CSA layer: it builds and stores the cache, and its indexer picks the top-k. A **Reindex** layer reads the cache of the last Full layer but asks its own question: new indexer query, new top-k. A **Reuse** layer copies both the cache and the choice of entries from an earlier layer, and only brings its own query.
>
> Only Full layers add bytes. In V4.1-Flash, 4 of the 40 layers are Full: encoder layers 2, 8 and 14 (ratio 2), and decoder layer 20 (ratio 1). The config lists them as `kv_source_layer_ids: [2, 8, 14, 20]`. V4.1 also drops HCA entirely: every global layer is CSA2.

{{SK:d6_layers|In short: of the 40 layers of V4.1-Flash, only layers 2, 8, 14 and 20 store entries. They add 178, 178, 178 and 356 bytes for each token: 890 bytes.}}

CSA2 is also simpler than CSA. An entry of CSA mixed its own tokens with the tokens of the group before it. The paper says CSA2 "removes this overlap": an entry is made from its own tokens only. The indexer key is a projection of the main entry, not a second compression of the hidden states (V4.1 paper, page 10).

The last cut is precision. V4 stored the main entry in FP8, one byte for a number, with BF16 for the position part. V4.1 stores all of it in FP4, half a byte for a number.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · §2.4.4 · page 14
> [![The V4.1 paper's FP4 main KV cache; highlighted: E2M1 with one E4M3 scale per 16 channels, FP8 kept for the SWA KV cache, and the format nearly halves the storage footprint](/img/deepseek/papers/p6-v41-fp4kv.png)](/img/deepseek/papers/p6-v41-fp4kv.png)
>
> **What it says:** the main KV cache uses "E2M1 with one E4M3 scale per 16 channels". "We retain FP8 for the SWA KV cache". Compared with V4's FP8 main cache, this "nearly halves the storage footprint".
>
> **What it means:**
>
> 512 FP4 values take 256 bytes, and 32 scales of one byte take 32 more: 288 bytes per entry, against V4's 584. The paper also explains why one scale level is enough. The entry is RMS-normalized, so no value can exceed about $$\sqrt{512} \approx 22.6$$, and the largest value seen in training was about 10. A format that reaches 2,688 has plenty of room.
>
> The window stays in FP8 because, in the paper's words, it is sensitive to quantization. That fits the design: the window holds the exact recent text, and errors there show up right away in the next token.

Where does $$\sqrt{512}$$ come from? RMS normalization makes the average square of the 512 numbers equal to 1, so their squares add up to 512. The extreme case is one number that holds all of it: its square is 512, and every other number is 0. The learned weight of the norm could stretch this, but the paper reports that it stays near 1.

The range check in the paper is one product. The largest FP4 value is 6 and the largest FP8 scale is 448, so the format reaches $$6 \times 448 = 2{,}688$$.

### Counting the bytes of V4.1

The count is the same as for V4. An entry of $$e$$ bytes that stands for $$m$$ tokens costs each token $$e / m$$ bytes, and we sum over the layers that store:

$$
\text{bytes per token} = \sum_{\text{Full layers}} \frac{e_{\text{main}} + e_{\text{indexer}}}{m}
$$

$$e_{\text{main}}$$ is the size of the main entry. $$e_{\text{indexer}}$$ is the size of the indexer's key. $$m$$ is the compression ratio of the layer. A tiny example: one layer with 100-byte entries at a ratio of 4 costs $$100 / 4 = 25$$ bytes per token.

In V4.1 the main entry is $$512 / 2 = 256$$ bytes of values plus $$512 / 16 = 32$$ bytes of scales: 288 bytes. The indexer key is 68 bytes, as in V4. Our script reads the rest from the config:

```python
def v41():
    c = cfg('DeepSeek-V4.1-Flash')
    L = c['num_hidden_layers']
    ratios = c['compress_ratios'][:L]
    src = c['kv_source_layer_ids']
    total = 0
    for l in src:
        m = ratios[l]
        b = (V41_MAIN_FP4 + FP4_INDEX) / m
        total += b
```

```text
  V4.1-Flash: 40 layers, compress ratios [0, 1, 2], KV stored only in layers [2, 8, 14, 20]
     layer  2 (encoder, ratio 2): (288 + 68) B / 2 = 178.0 B
     layer  8 (encoder, ratio 2): (288 + 68) B / 2 = 178.0 B
     layer 14 (encoder, ratio 2): (288 + 68) B / 2 = 178.0 B
     layer 20 (decoder, ratio 1): (288 + 68) B / 1 = 356.0 B
```

By hand: one encoder Full layer costs $$(288 + 68) / 2 = 178$$ bytes per token, and three of them cost 534. The decoder Full layer costs $$(288 + 68) / 1 = 356$$. The total is $$534 + 356 = 890$$ **bytes**: the paper's number exactly. The 288 bytes are documented by DeepSeek. The 68-byte indexer key is our reading of the format.

{{SCENE:ds_p6_share|The 40 layers of V4.1-Flash in two halves. Only the four green layers store entries, 890 bytes for each token. Press “Read the prompt” and “Write a token” to see which layers each of them needs; the next section explains why a prompt can stop halfway.}}

The word **global** matters. The 890 bytes count the cache that grows with the length. Each of the 40 layers also keeps its own window of the last 128 tokens, in FP8. By FlashMLA's 528-byte layout that is $$40 \times 128 \times 528 = 2{,}703{,}360$$ bytes, about 2.7 MB for a conversation of any length. The 890 bytes are also the packed layout of DeepSeek's serving kernels; the small reference code keeps its cache in BF16, so it needs more.

Notice that the compression ratios went **down**, from 4 to 2 and even 1. V4.1 stores finer detail than V4's CSA layers. It still uses a quarter of the memory, because it stores it in 4 layers, where V4-Flash stores in 41.

## The causal encoder-decoder

The four storing layers sit in a model that is split in two halves.

{{FIG:ced|In the causal encoder-decoder, the decoder layers project their long-range KV from the output of the last encoder layer. A long prompt mostly needs only the encoder half during prefill.}}

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · §2.2, Eq. 1 · page 9
> [![The V4.1 paper's CED section; highlighted: decoder KV entries are projected directly from the hidden state of layer L/2, so CED computes only the first half of the layers during prefill](/img/deepseek/papers/p6-v41-ced.png)](/img/deepseek/papers/p6-v41-ced.png)
>
> **What it says:** for decoder layers ($$l > L/2$$) the KV entries "are projected directly from the hidden state of" layer $$L/2$$: $$C_l = H_{L/2} W^{KV}_l$$. This lets CED "compute only the first half of the layers during the prefill phase".
>
> **What it means:**
>
> In a normal model, layer 30's cache comes from layer 30's own hidden state, which needs layers 0 to 29 first. Here, the long-range cache of the decoder is a projection of the last encoder layer's output. So for a prompt token, running the 20 encoder layers is enough to fill every long-range cache. The decoder layers run only for the tokens the model writes, and for a short recent stretch of the prompt.
>
> The recent stretch remains because each decoder layer keeps its own sliding window. Its exact content would need up to $$20 \times 128$$ tokens, since each layer looks 128 tokens further back. "SWA Bounded Replay" runs the decoder over only the last 128, an approximation. The idea builds on [YOCO](https://arxiv.org/abs/2405.05254), where the top half of a model shares one cache built by the bottom half.

Read the equation $$C_l = H_{L/2} W^{KV}_l$$ symbol by symbol. The paper counts layers from 1, and the config counts from 0. $$C_l$$ is the cache of decoder layer $$l$$. $$H_{L/2}$$ is the output of layer $$L/2$$, the last encoder layer, for all prompt tokens. $$W^{KV}_l$$ is a matrix that belongs to layer $$l$$. So the cache of a decoder layer needs the encoder's output and one matrix product, not the layers below it. The paper has a second product of the same form for the compression scores. In V4.1-Flash only one decoder layer does this: layer 20, the Full layer of the grid above. The other decoder layers reuse its cache.

The paper gives the saving as a count of layer passes. A normal model runs $$N$$ prompt tokens through $$L$$ layers. CED runs them through $$L/2$$ layers, plus the last $$n_{\text{win}}$$ tokens through the other half (V4.1 paper, page 9). The $$\min$$ is ours; it covers prompts shorter than the window:

$$
N \times L \quad \longrightarrow \quad N \times \frac{L}{2} + \min(N, n_{\text{win}}) \times \frac{L}{2}
$$

A tiny example: 10 tokens, 4 layers and a window of 2 give $$40$$ passes before and $$10 \times 2 + 2 \times 2 = 24$$ after. With the real sizes, $$N = 100{,}000$$, $$L = 40$$ and $$n_{\text{win}} = 128$$: 4,000,000 passes become $$2{,}000{,}000 + 2{,}560 = 2{,}002{,}560$$. That is half, to within 0.1%. This is why the abstract counts 8B active parameters in prefill and 16B in decode.

The saving needs a prompt much longer than the window. A prompt of 64 tokens fits inside the window, so all 40 layers run for all of it: $$64 \times 40 = 2{,}560$$ passes, the same as before. A count of passes is also only a rough measure of compute.

The decoder adds one more trick, the **Hierarchical Sparse Indexer**. The first decoder layer scores every position. It ranks blocks of 8 positions by the highest score inside each block, and keeps the 2,048 best blocks: a pool of $$2{,}048 \times 8 = 16{,}384$$ candidates. Later Reindex layers choose only from that pool, so their cost per query need not grow with the context. The small reference code still scores everything and then masks the rest.

<details><summary>Research notes: the full picture of V4.1-Flash from the paper</summary>

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · Figure 3 · page 7
> [![Figure 3 of the V4.1 paper: a causal encoder of SWA and CSA2 layers with Engram, text and vision embeddings, feeding its hidden states to a decoder of CSA2 layers in Full, Reindex and Reuse modes, with a candidate pool and DSpark on top](/img/deepseek/papers/p6-v41-arch.png)](/img/deepseek/papers/p6-v41-arch.png)
>
> **What it says:** "The 40-layer network is divided into a causal encoder and a decoder, each with 20 layers." All feed-forward layers are DeepSeekMoE. The model also uses Single-Pass mHC, Engram, DSpark and a Hierarchical Sparse Indexer.
>
> **What it means:**
>
> Read the picture from the bottom left. Text and image embeddings, and Engram, enter the encoder. The encoder's output, "Enc. Hidden States", crosses to the right and feeds the decoder's first layer. Inside each half, labels like "CSA2(2, Reuse) x5" mean five layers with compression ratio 2 that reuse an earlier layer's cache.
>
> "Causal" matters: unlike a translation encoder, every layer here still looks only backwards. It remains a normal left-to-right language model.

</details>

## The headline chart

Now every number in DeepSeek's own chart has an explanation, and a line of arithmetic behind it.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · Figure 1 · page 1
> [![Figure 1 of the V4.1 paper: agentic benchmark bars on the left; on the right, global KV cache per token in bytes for DeepSeek-V1 389,120, V3.2 48,068, V4-Flash 3,514 and V4.1-Flash 890, with 8.1x, 13.7x and 3.9x smaller steps](/img/deepseek/papers/p6-v41-fig1.png)](/img/deepseek/papers/p6-v41-fig1.png)
>
> **What it says:** global KV cache per token: "DeepSeek-V1" 389,120 bytes (2023.11), V3.2 48,068, V4-Flash 3,514, V4.1-Flash 890; overall "437-fold reductions in per-token global KV cache size" relative to V1.
>
> **What it means:**
>
> "DeepSeek-V1" here is the 67B model of November 2023. The word "global" is precise: the chart counts the cache that grows with length and leaves out the fixed sliding-window cache, as our script does.
>
> Each step used a different lever. 67B to V3.2 changed **what** each layer stores (MLA's shared latent, then FP8). V3.2 to V4-Flash changed **how many** tokens get an entry (compression). V4-Flash to V4.1-Flash changed **how many layers** store one, and the bits per number. The V4.1 paper calls these the entry size, the sequence and the layer dimension.

{{FIG:kvgen|Our script's reconstruction of the chart, with V3 added. Every bar comes from config.json and the published cache layouts; four of the five match the paper's figure to the byte.}}

```text
model                  date      bytes/token   paper Fig 1b   x smaller   GB at 128K   GB at 1M
DeepSeek LLM 67B       2023-11      389,120        389,120                   51.00     408.02
DeepSeek-V3            2024-12       70,272              -        5.5x        9.21      73.69
DeepSeek-V3.2          2025-12       48,068         48,068        1.5x        6.30      50.40
DeepSeek-V4-Flash      2026-04        3,514          3,514       13.7x        0.46       3.68
DeepSeek-V4.1-Flash    2026-09          890            890        3.9x        0.12       0.93

V4-Pro (not in the chart): 5,031 B per token; V3.2 / V4-Pro = 9.55x, V3.2 / V4-Flash = 13.68x  (V4 paper Figure 1: "9.5x smaller", "13.7x smaller")
67B / V3.2 = 8.1x  (V4.1 paper Figure 1b: "8.1x smaller")
67B / V4.1-Flash = 437.2x  (V4.1 paper: "437-fold");  V4-Flash / V4.1-Flash = 3.95x  ("approximately 4-fold")
```

V3 is not in DeepSeek's chart; we added it because it is the model most readers know. At one million tokens, 67B would need 408 GB per conversation, V3 73.7 GB, and V4.1-Flash 0.93 GB.

> [!TIP] In production
> A small cache changes what a GPU can hold. At 890 bytes per token, 100 users with 128K-token contexts need about 12 GB of global cache, plus a fixed window cache per user.
>
> DeepSeek also keeps caches on SSD, so a repeated prefix is read back instead of computed again. V4.1's SSD cache is about 1/8 of V4-Flash's. The paper gives two factors: the global cache is a quarter, and the window cache, about half of the old SSD store, is no longer kept there (page 19). [The page on running DeepSeek](deepseek-7-running-deepseek.md) does the full memory arithmetic for running these models.

The main idea is now complete. A token of context costs bytes in every layer that stores it. V4 stores fewer entries, and V4.1 stores them in fewer layers. The sections below cover the other new parts of V4.1-Flash.

## Go deeper: Engram, memory you look up

Some knowledge is a fixed fact about a short phrase. After "Alexander the", "Great" is very likely. After "import numpy as", "np" is almost certain. A Transformer stores such facts in its weights, and finds them by running several layers of attention and MoE. Engram asks: why compute a lookup?

> [!PAPER] Cheng et al. (2026), Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models · Figure 1 · page 3
> [![Figure 1 of the Engram paper: before attention and MoE, an Engram block hashes the 2-gram "the Great" and the 3-gram "Alexander the Great", looks up embeddings, and gates them with the hidden state](/img/deepseek/papers/p6-engram-fig1.png)](/img/deepseek/papers/p6-engram-fig1.png)
>
> **What it says:** Engram "augments the backbone by retrieving static N-gram memory and fusing it with dynamic hidden states via context-aware gating". It sits only in some layers.
>
> **What it means:**
>
> At the token "Great", Engram takes the last two tokens ("the Great") and the last three ("Alexander the Great"). A hash turns each into a row number, and the row holds a learned vector for that exact phrase.
>
> The paper frames this as a second kind of sparsity. MoE is sparse **computation**: only a few experts run. Engram is sparse **memory**: only a few table rows are read.

> [!PAPER] Cheng et al. (2026), Engram · §2.2, Eq. 1 · page 4
> [![The Engram paper's multi-head hashing; highlighted: parameterizing all possible N-grams is intractable, so K hash heads for each N-gram order map the context to a row of a prime-sized table with a lightweight multiplicative-XOR hash](/img/deepseek/papers/p6-engram-hash.png)](/img/deepseek/papers/p6-engram-hash.png)
>
> **What it says:** "Directly parameterizing the combinatorial space of all possible" N-grams is impossible, so Engram uses several "hash heads for each" N-gram order. Each head maps the N-gram to a row of a table of prime size with "a lightweight multiplicative-XOR hash".
>
> **What it means:**
>
> With about 100,000 tokens there are $$10^{10}$$ possible 2-grams and $$10^{15}$$ 3-grams. A hash folds them into a fixed-size table, and some share a row. Two N-grams may collide in one table, but rarely in all of them at once, so the joined vector still tells them apart.

Here is the hash from our toy, written like the official Engram demo code. It multiplies each token ID by a fixed random odd number, combines with XOR, and takes the remainder modulo a prime.

```python
def rows_for(seq, t, n):
    """The suffix n-gram ending at position t -> one row number per hash head."""
    gram = seq[max(0, t - n + 1): t + 1]
    gram = [0] * (n - len(gram)) + gram                                  # pad at the start of the text
    mix = 0
    for k, tok in enumerate(reversed(gram)):                             # offset 0 = current token
        mix ^= int(tok) * int(mult[k])
    return [mix % p for p in PRIMES[n]], gram
```

```text
1) tokenizer compression
   raw IDs      : [0, 1, 2, 3, 4, 5, 2, 6, 7, 8, 9, 6, 10, 1, 2, 3]   (11 distinct)
   canonical IDs: [0, 1, 2, 3, 4, 5, 2, 6, 7, 8, 2, 6, 9, 1, 2, 3]   (10 distinct; "The" and "the" now share one ID)

2) lookups for the last tokens of "... obeyed Alexander the Great"
   2-gram "the Great" -> canonical IDs [2, 3] -> rows [283, 142] in tables of size [1009, 1013]
   3-gram "Alexander the Great" -> canonical IDs [1, 2, 3] -> rows [83, 847] in tables of size [1019, 1021]
   memory vector e_t = concatenation of 4 rows x 4 = 16 numbers
   "Alexander the Great" at position 3 and at the end give the same rows: [83, 847] and [83, 847]: same memory, both times

3) 50,000 distinct 2-grams hashed into tables of 65,537 and 65,539 rows
   share a row with another 2-gram in head 1: 53.3%   in head 2: 53.7%
   share BOTH rows with the same other 2-gram:  0.000%
```

A hash you can do by hand: take the 2-gram with IDs 2 and 3, multipliers 3 and 5, and a table of 7 rows. The current token gives $$3 \times 3 = 9$$ and the token before gives $$2 \times 5 = 10$$. In binary, 9 is 1001 and 10 is 1010. XOR keeps the bits that differ: 0011, which is 3. The row is $$3 \bmod 7 = 3$$. Our toy does the same with large random odd multipliers.

Step 1 is the tokenizer compression from the paper. IDs that differ only in case or spacing map to one canonical ID, so "The" and "the" share their memory. Step 2 shows the key property: the same phrase always lands on the same rows, at any position, with no search. Step 3 shows why there are several heads. We packed 50,000 2-grams into tables of about 65,000 rows, much tighter than a real table. More than half share a row in one head, but none share both rows with the same partner.

The share of 53% can be computed. Call the table size $$M$$ and the number of 2-grams $$n$$. One other 2-gram misses my row with chance $$1 - 1/M$$. All $$n - 1$$ others must miss it for me to be alone, and for a good hash these chances multiply:

$$
P(\text{share a row}) = 1 - \left(1 - \frac{1}{M}\right)^{n-1}
$$

A tiny case: with 3 phrases and 4 rows, $$1 - (3/4)^2 = 0.44$$. For $$n = 50{,}000$$ and $$M = 65{,}537$$ it gives 0.534, and the toy measured 53.3%. To share both rows with the same partner, that partner must hit my row twice, with a chance of about $$1/M^2$$. Over all partners that is $$50{,}000 / 65{,}537^2$$, about 1 in 86,000. So a second table does not halve the confusion. It almost removes it. The formula is a textbook count of collisions, not one from the Engram paper.

{{SK:d6_funnel|In short: Engram hashes every possible short phrase into tables with 768 million rows in total, and reads only 48 rows for one token.}}

{{FIG:engram|Engram at one position. Hash the last two and three tokens with two heads each, read one row from each table, join the rows, gate the result with the hidden state, and add it to the stream.}}

The retrieved vector is a guess made without context, so Engram checks it against the hidden state before use. In the Engram paper the gate is a scaled dot product passed through a sigmoid, a function that squashes any number into the range 0 to 1:

$$
\alpha_t = \sigma\!\left(\frac{\text{RMSNorm}(h_t)^\top \, \text{RMSNorm}(k_t)}{\sqrt{d}}\right)
$$

$$h_t$$ is the hidden state at position $$t$$, which already carries the context. $$k_t$$ is a key projected from the retrieved memory. RMSNorm scales each vector so that its numbers have an average square of 1. $$\sigma$$ squashes the result into the range 0 to 1. The gated output is $$\alpha_t$$ times a value projected from the memory. The Engram paper adds a short convolution after it (equation 5); V4.1 leaves that out. Our toy with $$d = 16$$:

```text
4) gate alpha = sigmoid(RMSNorm(h) . RMSNorm(k) / sqrt(16))
   hidden state agrees with the memory (h = k)   : alpha = 0.982
   unrelated hidden state (random h)             : alpha = 0.451
   hidden state contradicts the memory (h = -k)  : alpha = 0.018
```

When the memory fits the context, it passes almost whole. When it contradicts the context, for example "Great" in "the Great Barrier Reef", the gate closes. With $$h = k$$ the dot product of the normalized vectors is exactly $$d = 16$$, so the sigmoid sees $$16 / 4 = 4$$ and gives 0.982.

This is equation 4 of the Engram paper. Dividing by $$\sqrt{d}$$ is the habit of ordinary attention, from [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762). The reason is size. For two unrelated vectors, each of the $$d$$ products has mean 0 and an average square of 1. Average squares of unrelated numbers add up, so the sum has an average square of $$d$$. Its typical size is $$\sqrt{d}$$, and the division brings it back to 1 for any $$d$$. The largest case is $$h = k$$, which gives $$d / \sqrt{d} = \sqrt{d}$$.

The code released with V4.1-Flash changes this step. Call the scaled dot product $$s$$; in the code it also has a learned weight for each number. The code takes the square root of its size and keeps its sign, then applies the sigmoid:

$$
\alpha_t = \sigma\!\left(\text{sign}(s)\sqrt{|s|}\right)
$$

For $$s = 4$$ this gives $$\sigma(2) = 0.881$$, and for $$s = -4$$ it gives $$\sigma(-2) = 0.119$$. So large scores are softened, while scores below 1 count more: 0.25 becomes 0.5 (`inference/model.py` in the V4.1-Flash repository). This matters in a wide model. With $$d = 5{,}120$$ and learned weights near 1, $$s$$ can reach $$\sqrt{5{,}120} = 71.6$$, where a sigmoid is completely flat and learns nothing. The square root brings that down to 8.5. That reason is our reading; the code only says that the step matches the training kernel.

### Why 196B parameters are not "active"

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · §2.4.2 · page 13
> [![The V4.1 paper's Engram configuration; highlighted: 196B Engram parameters evenly across two modules, 8 hash heads, tables of approximately 16M entries, and deterministic addressing that lets embeddings be prefetched from host memory](/img/deepseek/papers/p6-v41-engram.png)](/img/deepseek/papers/p6-v41-engram.png)
>
> **What it says:** "We allocate 196B Engram parameters evenly across two modules." Each uses N-gram orders 2, 3 and 4, "with 8 hash heads", and each head's table has "approximately 16M entries". The modules sit at layers 1 and 14. "Deterministic addressing enables embeddings to be prefetched from host" memory.
>
> **What it means:**
>
> The config lets us check the 196B. It lists the rows of the two modules, 384,006,168 and 384,016,682, and a head width of 256. Multiply and you get 196.6B parameters. Each module has $$3 \times 8 = 24$$ tables, so each table averages 16,000,476 rows: the "approximately 16M".
>
> The last sentence is the important one. Engram's row numbers depend only on the input tokens, which are known before the first layer runs. So the server can fetch the needed rows from CPU memory while the GPU is busy with layer 0. A learned MoE router cannot do this: which expert a token needs is known only when that layer's router has run.

```text
Engram (V4.1-Flash): layers [1, 14], 3 n-gram orders x 8 hash heads per module
  table rows  = 384,006,168 + 384,016,682 = 768,022,850
  parameters  = 768,022,850 rows x 256 dims = 196.6B   (paper: "196B Engram parameters")
  per table   = 16,000,476 rows on average   (paper: "approximately 16M entries")
  read per token = 48 rows x 256 = 12,288 numbers = 12,288 bytes in FP8 (0.0000062% of the tables)
```

Here is why "active" is the wrong word. Per token, Engram reads 48 rows: 2 modules x 3 orders x 8 heads. That is 12,288 numbers, about 12 KB in FP8 before the scales, out of 196.6B. The projections after the lookup are ordinary dense weights: by our count from the code, about 0.31B for the two modules. A dense layer with 196.6B weights would need about 393 GFLOPs per token. So DeepSeek counts the 196B separately from both the 552B backbone and the 8B or 16B active.

Does a lookup really cost the same in a huge table? On our CPU, gathering 8,192 rows took the same time from a table of a thousand rows as from one of four million:

```text
5) gather 8,192 rows of 64 FP16 numbers (CPU, best of 20 runs)
   table of     1,000 rows (    0.1 MB): 0.113 ms
   table of   100,000 rows (   12.8 MB): 0.118 ms
   table of 4,000,000 rows (  512.0 MB): 0.080 ms
```

The time did not grow with the table. This is a best-of-20 timing on a laptop, not a careful benchmark, so read no more into the differences. The number of rows read does not depend on the table's size. The size costs memory, and that memory can be cheap CPU memory. The Engram paper reports that a 100B-parameter table in host memory costs "negligible overhead (< 3%)". Its own test model, Engram-27B, swapped part of its experts for a 5.7B-parameter table at equal size and compute. Its Table 1 reports MMLU from 57.4 to 60.4 and BBH +5.0. Its Table 2 reports long-context retrieval (Multi-Query NIAH) from 84.2 to 97.0. The abstract says MMLU +3.4; in the table that gain belongs to MMLU-Redux.

## Go deeper: images, and a new residual kernel

V4.1-Flash is DeepSeek's first main model trained on images from the start. A vision encoder trained from scratch, DeepSeek-ViT (32 layers, 14-pixel patches), turns an image into features. A 3 x 3 "pixel-unshuffle" folds each 3 x 3 neighbourhood into one token, so an image costs about nine times fewer tokens. The pre-training corpus is 45T tokens, 7 parts text-only to 1 part multimodal. Image and text tokens also keep separate load-balancing biases for the experts ([the page on the V3 architecture](deepseek-2-the-v3-architecture.md)), because they prefer different experts.

V4.1 also changes how its residual stream is read and written, with a kernel called Single-Pass mHC. That needs mHC first, so it is on [the page on mHC and 4-bit weights](deepseek-mhc-and-four-bit-weights.md). The drafter that speeds up decoding, DSpark, is on the same page.

## Go deeper: the 2026 models side by side

DeepSeek published two model generations in 2026, and several updates of each. The table shows what changed in the shape of the network.

{{FIG:releases|The 2026 releases. V4 came as a preview in April and as official releases in July and August. V4.1-Flash followed in September, with updates in October and December (dates from DeepSeek's change log and Hugging Face).}}

| Model | Released | Total parameters | Active per token | Context | Routed experts (top-k) | Layers |
|---|---|---|---|---|---|---|
| V3 / V3.2 (for comparison) | Dec 2024 / Dec 2025 | 671B | 37B | 128K | 256 (8) | 61 |
| V4-Flash | Apr 2026 | 284B | 13B | 1M | 256 (6) | 43 |
| V4-Pro | Apr 2026 | 1.6T | 49B | 1M | 384 (6) | 61 |
| V4.1-Flash | Sep 2026 | 552B backbone + 196B Engram | 8B in prefill, 16B in decode | 1M | 384 (6) | 40 |

The totals and active counts are the papers' own numbers (V4 paper pages 1, 24 and 25; V4.1 paper pages 1 and 7). The layer and expert counts come from the `config.json` files on Hugging Face.

Two updates of V4.1-Flash followed, in October and December. We compared the three `config.json` files: they are identical. So the structure, and the 890 bytes per token, did not change. Only the training did, and [the page on the late-2026 models](deepseek-late-2026-releases.md) explains what that teaches.

> [!WARNING] Engram is not part of V4
> Many articles written before the V4 release said V4 would use Engram, DeepSeek's January 2026 memory module. It does not. The V4 paper never mentions Engram, and the V4-Flash and V4-Pro configs have no Engram fields. Engram first appears in **V4.1-Flash** (`engram_layer_ids: [1, 14]` in its config). The same holds for the causal encoder-decoder and CSA2 (both explained above): they are V4.1 only.

<details><summary>Research notes: assumptions and what we could not check</summary>

- The 68-byte indexer key is not printed by DeepSeek for V4 or for V4.1. In CSA2 the paper says the indexer key is projected from the main entry. We assume it is still stored, because 288 + 68 reproduces 890 exactly.
- The byte sizes of an entry are not in the two papers. They come from the FlashMLA README at commit ba89a34, which lists 584 (V4), 528 (V4.1) and 288 (V4.1 fp4) bytes. We use 288, the FP4 layout that the V4.1 paper describes.
- V4.1-Flash-1017 and V4.1-Flash-1214: we compared their config.json files with V4.1-Flash's on 2027-01-01 (saved in results/part6_configs). They are identical. We did not test the weights.
- DeepSeek-V4-Flash-Vision-Exp exists on Hugging Face; we did not read its config, and there is no paper for it.
- Our Engram toy uses tiny tables. It shows the mechanism, not model behaviour.

</details>

> [!TAKEAWAYS]
> - V4.1-Flash (September 2026): 552B backbone plus 196B Engram, 8B active in prefill and 16B in decode, one million tokens of context.
> - It stores KV in only 4 of 40 layers (CSA2 Full mode), in FP4: 178 + 178 + 178 + 356 = 890 bytes per token. The other CSA2 layers read those entries.
> - Its decoder takes its long-range KV from the encoder's output, so a prompt token needs only the first 20 layers. That halves prefill work.
> - Global KV cache per token, rebuilt from configs: 389,120 B (67B), 70,272 (V3), 48,068 (V3.2), 3,514 (V4-Flash), 890 (V4.1-Flash). At 1M tokens: 408 GB down to 0.93 GB.
> - Engram is in V4.1 only, not in V4. It reads 48 hashed table rows per token out of 196.6B parameters. So its parameters are stored but not "active", and they can live in CPU memory.
> - The updates V4.1-Flash-1017 and V4.1-Flash-1214 keep the same config, so the same 890 bytes.

## Next

[mHC and 4-bit weights](deepseek-mhc-and-four-bit-weights.md) covers the parts of V4 that are not attention: the wide residual stream, the 4-bit experts and the DSpark drafter.

## References

- DeepSeek-AI (2026). DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. [arXiv:2609.19969](https://arxiv.org/abs/2609.19969)
- DeepSeek-AI (2026). DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. [arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- Cheng et al. (2026). Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models (Engram). [arXiv:2601.07372](https://arxiv.org/abs/2601.07372); code: [github.com/deepseek-ai/Engram](https://github.com/deepseek-ai/Engram)
- Sun et al. (2024). You Only Cache Once (YOCO). [arXiv:2405.05254](https://arxiv.org/abs/2405.05254)
- Vaswani et al. (2017). Attention Is All You Need. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Model cards and configs: [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813); API dates: [DeepSeek change log](https://api-docs.deepseek.com/updates)
- KV cache byte layouts: [FlashMLA README (commit ba89a34)](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7)
- Our scripts: `part6_kv_per_token.py`, `part6_engram_toy.py` in `code/deepseek/`

<!--PAGE
slug: deepseek-mhc-and-four-bit-weights
title: "mHC and 4-Bit Weights: The Rest of DeepSeek-V4"
description: "Why V4 keeps four copies of its residual stream, how Sinkhorn-Knopp stops them from exploding, and how 4-bit expert weights shrink the files."
-->

The two pages before this one followed the attention of DeepSeek-V4 and V4.1-Flash, and the memory it stores ([V4](deepseek-6-v4-and-v4-1.md), [V4.1-Flash](deepseek-one-cache-for-many-layers.md)). Attention is one of three upgrades in V4. This page covers a second one, a new residual connection called mHC. Then it covers the 4-bit expert weights and the DSpark drafter. The third upgrade, the Muon optimizer, changes training and not the model's shape. A short section near the end explains it.

## mHC: a wider residual stream with a bypass that cannot explode

### Residual connections

This page has the most matrix arithmetic of the series so far. [The maths page](deepseek-10-the-maths-from-zero.md) explains matrix products and row sums from zero.

Every Transformer layer has a bypass around it. The layer's input skips past the layer and is added to its output.

> [!DEFINITION] Residual connection
> The rule $$x_{l+1} = x_l + F(x_l)$$: the output of layer $$l$$ is its input plus what the layer computes. The stream $$x$$ that runs through all layers is the **residual stream**. Because the input passes through untouched, a signal from layer 1 reaches layer 60 without being multiplied by anything.

Unroll the rule over many layers and the first input is still there, unchanged, in the last layer: $$x_L = x_l + \sum F(\ldots)$$. Gradients flow back the same way. The mHC paper calls this the **identity mapping** property.

### Hyper-connections: four streams instead of one

In 2024, [Zhu et al.](https://arxiv.org/abs/2409.19606) proposed widening the stream: keep $$n$$ copies of it, and let each layer mix them.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.2 · page 7
> [![The V4 paper's description of standard hyper-connections; highlighted: the residual stream is expanded by a factor n_hc, with an input mapping A, a residual transformation B and an output mapping C, and the update X_l+1 = B X_l + C F(A X_l)](/img/deepseek/papers/p6-v4-hc.png)](/img/deepseek/papers/p6-v4-hc.png)
>
> **What it says:** standard HC "expands the width of the residual stream by a factor of" $$n_{hc}$$, with an "input mapping" $$A_l$$, a "residual transformation" $$B_l$$ and an "output mapping" $$C_l$$, and updates $$X_{l+1} = B_l X_l + C_l F_l(A_l X_l)$$.
>
> **What it means:**
>
> The layer itself does not get wider; only the bypass does. V4 uses $$n_{hc} = 4$$ (`hc_mult: 4` in the config). The mixing weights are produced from the current hidden state, so each token gets its own mixing. The extra arithmetic is tiny, because 4 is tiny next to a hidden size of 4,096 or 7,168.

{{FIG:residual_hc|A residual connection adds the layer's output to an untouched input. Hyper-connections keep four copies of the stream; B mixes them on the bypass, A reads one input from them and C writes the output back.}}

Read the update rule symbol by symbol:

$$
X_{l+1} = B_l X_l + C_l \, F_l(A_l X_l)
$$

$$X_l$$ is the residual state before layer $$l$$: $$n$$ rows of $$d$$ numbers. $$A_l X_l$$ is one row of $$d$$ numbers, the input that layer $$F_l$$ sees. $$C_l F_l(\cdot)$$ copies the layer's output into the $$n$$ streams with $$n$$ weights. $$B_l X_l$$ is the bypass, now a mix of streams instead of a plain copy. With $$n = 1$$ and $$B = C = A = 1$$, the rule is the ordinary residual connection.

Try it with two streams of one number, 4 and 2. Let $$A = (0.5, 0.5)$$, let every entry of $$B$$ be 0.5, let $$C$$ be 1 and 0.5, and let the layer double its input. The layer reads $$0.5 \times 4 + 0.5 \times 2 = 3$$ and returns 6. The bypass gives 3 and 3. The new streams are $$3 + 6 = 9$$ and $$3 + 0.5 \times 6 = 6$$.

This is equation 1 of the V4 paper. The paper of Zhu et al. has the same rule in other letters (equation 2), and the mHC paper writes $$H^{pre}$$, $$H^{res}$$ and $$H^{post}$$ for $$A$$, $$B$$ and $$C$$. The rule is a design choice, so it has no proof. Its reason is freedom: a layer can read from one mix of streams and write to another, at almost no cost.

### Why unconstrained mixing explodes

The bypass is now a matrix. Follow the stream through two layers. Put $$X_{l+1} = B_l X_l + C_l F_l$$ into the rule for the next layer, and multiply out:

$$
X_{l+2} = B_{l+1} B_l X_l + B_{l+1} C_l F_l + C_{l+1} F_{l+1}
$$

$$F_l$$ is short for the output of layer $$l$$. The old state $$X_l$$ now carries two matrices, and the output of layer $$l$$ carries one. Each further layer puts one more matrix in front. So the state reaches layer $$L$$ multiplied by the **product** $$B_{L-1} \cdots B_{l+1} B_l$$ (mHC paper, equation 4). Products of matrices are dangerous.

A tiny example. Let every layer use $$B = \begin{pmatrix} 1.1 & 0.1 \\ 0.1 & 1.1 \end{pmatrix}$$. Each row sums to 1.2, so a signal $$[1, 1]$$ grows by 1.2 per layer. After 40 layers it is $$1.2^{40} \approx 1{,}470$$:

```text
1) A 2 x 2 matrix that is a little too big: H = [[1.1, 0.1], [0.1, 1.1]], every row sums to 1.2
   after  1 layers the signal [1, 1] becomes [1.2, 1.2]
   after 10 layers the signal [1, 1] becomes [6.2, 6.2]
   after 20 layers the signal [1, 1] becomes [38.3, 38.3]
   after 40 layers the signal [1, 1] becomes [1,469.8, 1,469.8]
```

Each matrix looks harmless, yet 20% too much per layer becomes a factor of a thousand over depth.

To measure this danger, the mHC paper uses one number for a matrix $$M$$, the gain. It is the largest row sum, taken without its sign:

$$
\text{gain}(M) = \max_i \Big| \sum_j M_{ij} \Big|
$$

$$M_{ij}$$ is the entry in row $$i$$ and column $$j$$. The gain says how much the matrix amplifies a signal whose entries are all 1. The reason is direct: output $$i$$ is $$\sum_j M_{ij} x_j$$, and with every $$x_j = 1$$ that is the row sum. The mHC paper defines this in words (page 6). For the matrix $$B$$ above, both rows give $$1.1 + 0.1 = 1.2$$, so the gain is 1.2. The paper applies it to the product of all the mixing matrices. The same sum over columns gives the gain for gradients, which flow backwards.

> [!PAPER] Xie et al. (2025), mHC: Manifold-Constrained Hyper-Connections · §3.1 · page 6
> [![The mHC paper's instability evidence; highlighted: HC exhibits an unexpected loss surge around the 12k step](/img/deepseek/papers/p6-mhc-amax.png)](/img/deepseek/papers/p6-mhc-amax.png)
>
> **What it says:** in a 27B model, "HC exhibits an unexpected loss surge around the 12k step", which tracks the gradient norm. To measure the cause, the authors take the product of the mixing matrices and compute the largest row sum (forward gain) and the largest column sum (backward gain), which they call the "Amax Gain Magnitude".
>
> **What it means:**
>
> A row sum of 3 means that equal streams of 1 come out as 3 in some place. It is a sign, not a strict limit: with entries of both signs, another signal can grow more. For a plain residual connection the answer is always 1.

> [!PAPER] Xie et al. (2025), mHC · Figure 3 · page 7
> [![Figure 3 of the mHC paper: single-layer gains of HC stay near 1, but the composite backward gain climbs to about 3,000 around layer 45 on a log scale](/img/deepseek/papers/p6-mhc-fig3.png)](/img/deepseek/papers/p6-mhc-fig3.png)
>
> **What it says:** the single-layer gain (left) stays near 1 for most layers. The composite gain (right) rises on a log scale, with "peaks of 3000" (page 6).
>
> **What it means:**
>
> This is the 2 x 2 example at full scale. The danger appears only in the product, on the right.

We reproduced the effect with random matrices: 4 streams, 120 mixing layers and 5 random seeds. A 60-block model has an attention and an MoE layer per block, so 120 mixing layers. HC uses $$I + 0.2\,G$$, a matrix near the identity with random noise $$G$$. mHC uses the projected matrix described next.

```text
3) n = 4 streams, 120 mixing layers (a 60-block model: attention + MoE per block), noise scale 0.2, 5 seeds
   layer   HC gain (median / max of seeds)   mHC gain (median / max)
       1            1.5 /          1.9         1.000 /  1.000
      10            3.1 /          4.7         1.000 /  1.000
      30            4.3 /         14.1         1.000 /  1.000
      60           15.8 /         37.1         1.000 /  1.000
      90           55.5 /        211.6         1.000 /  1.000
     120          210.6 /        420.5         1.000 /  1.000
   largest single-layer spectral norm: HC 1.824, mHC 1.000104
   NumPy Sinkhorn vs PyTorch log-domain Sinkhorn: largest difference 4.4e-16
```

{{FIG:mhc_gain|Our toy, on a log scale: the larger of the forward and the backward gain. Unconstrained mixing matrices reach hundreds over 120 layers; the projected (mHC) matrices stay within 0.0004 of 1 in every seed.}}

The noise in our toy is random, not learned. It shows only the mechanism: small errors per layer compound. The paper's 3,000 comes from a real 27B run.

### The constraint: doubly stochastic mixing

mHC keeps the four streams and the mixing, but restricts what $$B_l$$ can be.

> [!DEFINITION] Doubly stochastic matrix
> A square matrix with no negative entries in which **every row sums to 1 and every column sums to 1**. Example: $$\begin{pmatrix} 0.366 & 0.634 \\ 0.634 & 0.366 \end{pmatrix}$$. The set of all of them is called the Birkhoff polytope.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.2 · page 8
> [![The V4 paper's mHC section; highlighted: HC training frequently exhibits numerical instability when stacking layers; the residual mapping is constrained to doubly stochastic matrices; its spectral norm is bounded by 1; the set is closed under multiplication](/img/deepseek/papers/p6-v4-mhc-constraint.png)](/img/deepseek/papers/p6-v4-mhc-constraint.png)
>
> **What it says:** with HC, DeepSeek finds "the training will frequently exhibit numerical instability when stacking multiple layers". mHC constrains $$B_l$$ to "doubly stochastic matrices"; the spectral norm "is bounded by 1", and the set "is closed under multiplication".
>
> **What it means:**
>
> Two facts, and both are about products. The spectral norm of a matrix is the most that it can stretch the length of any vector. "At most 1" means one matrix can never make any signal longer. "Closed under multiplication" means the product of many doubly stochastic matrices is itself doubly stochastic. The 2 x 2 example cannot happen.
>
> A third fact: because every column sums to 1, the **sum** of the streams is kept exactly. With one stream, the only doubly stochastic "matrix" is the number 1, so the bypass is the plain one.
>
> Note what the guarantee covers: the bypass. The layer outputs $$C_l F_l(\cdot)$$ are still added at every layer, as in any residual network, and the constraint says nothing about their size. V4 only keeps the weights in $$A$$ between 0 and 1, and in $$C$$ between 0 and 2, with a sigmoid (equations 6 and 7).

In symbols, with $$\mathbf{1}$$ for a column of ones, the constraint is (V4 paper, equation 2):

$$
B \mathbf{1} = \mathbf{1}, \qquad \mathbf{1}^\top B = \mathbf{1}^\top, \qquad B_{ij} \ge 0
$$

$$B \mathbf{1}$$ is the list of row sums, and $$\mathbf{1}^\top B$$ is the list of column sums. The papers state the two facts without a proof. Both proofs are short.

**The product stays in the set.** Take two such matrices, $$P$$ and $$Q$$. Work from the right, one matrix at a time:

$$
(PQ)\mathbf{1} = P(Q\mathbf{1}) = P\mathbf{1} = \mathbf{1}
$$

So every row of $$PQ$$ sums to 1. The same steps from the left give the columns. Its entries are sums of products of numbers that are not negative, so they are not negative either. Repeat this for 120 matrices: the whole product is one doubly stochastic matrix.

**No signal gets longer.** Let $$y = Bx$$. Output $$y_i$$ is an average of the inputs with the weights of row $$i$$. The square of an average is never more than the average of the squares. For 4 and 2 with equal weights, $$3^2 = 9$$ and $$(16 + 4)/2 = 10$$. The difference is the variance, which is never negative. Use this for each row, then add up the rows:

$$
\sum_i y_i^2 \;\le\; \sum_i \sum_j B_{ij} x_j^2 \;=\; \sum_j x_j^2 \sum_i B_{ij} \;=\; \sum_j x_j^2
$$

The first step needs the row sums, and the last step needs the column sums. That is why the matrix must have both. With rows alone, a matrix could send stream 1 to all four places: $$[1, 0, 0, 0]$$ becomes $$[1, 1, 1, 1]$$, which is twice as long.

Here are both facts on numbers from our script. Mix the streams $$[4, 2]$$ (mean 3) with the matrix above:

$$
\begin{pmatrix} 0.366 & 0.634 \\ 0.634 & 0.366 \end{pmatrix} \begin{pmatrix} 4 \\ 2 \end{pmatrix} = \begin{pmatrix} 2.732 \\ 3.268 \end{pmatrix}
$$

The streams changed; their mean is still 3.000. Each output is a weighted average of the inputs, with weights that sum to 1, so no output can be bigger than the biggest input. The length also obeys the proof: the sum of squares falls from $$16 + 4 = 20$$ to $$7.46 + 10.68 = 18.14$$.

{{SCENE:ds_p6_streams|Two streams of 4 and 2 pass 40 mixing layers. One step up is a factor of ten. With rows that sum to 1.2 both streams reach about 4,400. With rows and columns that sum to 1 they meet at their mean, 3. Press both buttons. The layer outputs are left out.}}

### Getting a doubly stochastic matrix: Sinkhorn-Knopp

The network produces a raw matrix of any numbers. It is a learned table plus a small part computed from the current state (V4 paper, equation 4). An algorithm published by [Sinkhorn and Knopp in 1967](https://msp.org/pjm/1967/21-2/p14.xhtml) turns it into a doubly stochastic one:

$$
M^{(0)} = \exp(\tilde B), \qquad M^{(t)} = T_r\big(T_c(M^{(t-1)})\big), \qquad B = M^{(20)}
$$

$$\tilde B$$ is the raw matrix, and $$\exp$$ works on each entry. $$T_c$$ divides every column by its sum, and $$T_r$$ divides every row by its sum. The number in brackets counts the rounds. Sinkhorn and Knopp proved that for a matrix of positive entries the loop always converges, to exactly one limit.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §2.2, Eq. 8 · page 8
> [![The V4 paper's projection step; highlighted: the Sinkhorn-Knopp algorithm, which applies an exponential and then alternates column and row normalization, with t_max = 20 as a practical value](/img/deepseek/papers/p6-v4-sinkhorn.png)](/img/deepseek/papers/p6-v4-sinkhorn.png)
>
> **What it says:** the "Sinkhorn-Knopp algorithm" first applies an exponential, $$M^{(0)} = \exp(\tilde B_l)$$, "and then iteratively performs column and row normalization". "We choose" $$t_{max} = 20$$ "as a practical value".
>
> **What it means:**
>
> The exponential makes every entry positive. Then divide each column by its sum, then each row by its sum, and repeat. Each step fixes one kind of sum and slightly breaks the other, but the error shrinks every round.
>
> Twenty rounds is a trade. The result is close to, not exactly, doubly stochastic. Our toy measured the largest spectral norm after 20 rounds at 1.000104, not 1. The mHC paper reports the same effect at scale: the composite gain reaches about 1.6 instead of 1, far below HC's 3,000. It is the backward gain, the column sums, that moves away from 1. Rows are divided last, so they are exact up to rounding.

Run it by hand on $$\exp(\text{raw}) = \begin{pmatrix} 1 & 3 \\ 1 & 1 \end{pmatrix}$$. The column sums are 2 and 4. Dividing gives $$\begin{pmatrix} 0.5 & 0.75 \\ 0.5 & 0.25 \end{pmatrix}$$, whose rows sum to 1.25 and 0.75. Dividing each row by its sum gives $$\begin{pmatrix} 0.4 & 0.6 \\ 0.667 & 0.333 \end{pmatrix}$$. Now the columns are off a little: 1.067 and 0.933. Keep going:

```python
def sinkhorn(raw, iters=20):
    """Method 1 (NumPy). exp() makes every entry positive; then alternate column and row normalisation.
    Same order as the paper's Eq. 8/9: M(t) = T_r(T_c(M(t-1)))."""
    M = np.exp(raw)
    for _ in range(iters):
        M = M / M.sum(axis=0, keepdims=True)     # T_c: every column sums to 1
        M = M / M.sum(axis=1, keepdims=True)     # T_r: every row sums to 1
    return M
```

```text
2) Sinkhorn-Knopp on raw = [[0, ln 3], [0, 0]], so exp(raw) = [[1, 3], [1, 1]]
   step 1 columns: [[0.500, 0.750], [0.500, 0.250]]  row sums [1.25, 0.75]
   step 1 rows   : [[0.400, 0.600], [0.667, 0.333]]  column sums [1.067, 0.933]
   step 2 columns: [[0.375, 0.643], [0.625, 0.357]]  row sums [1.018, 0.982]
   step 2 rows   : [[0.368, 0.632], [0.636, 0.364]]  column sums [1.005, 0.995]
   step 3 columns: [[0.367, 0.635], [0.633, 0.365]]  row sums [1.001, 0.999]
   step 3 rows   : [[0.366, 0.634], [0.634, 0.366]]  column sums [1.0, 1.0]
   after 20 steps: [[0.3660, 0.6340], [0.6340, 0.3660]], rows [1.0, 1.0], columns [1.0, 1.0]
   mixing the streams [4, 2]: [2.732, 3.268], mean before 3.000, mean after 3.000
```

{{FIG:sinkhorn|Sinkhorn-Knopp on a 2 x 2 matrix. Three rounds already give sums within 0.001 of 1; V4 runs 20 rounds for every 4 x 4 matrix, at every layer, for every token.}}

{{SK:d6_loop|In short: Sinkhorn-Knopp is a loop of two steps, columns then rows. The row sums of the example go from 1.25 and 0.75 to 1.001 and 0.999 in three rounds.}}

The limit can be found without the loop. Dividing a row or a column by a number never changes the ratio $$\frac{M_{11} M_{22}}{M_{12} M_{21}}$$, because each divisor appears once on top and once below. It starts at $$\frac{1 \times 1}{3 \times 1} = \frac13$$. In the limit, both diagonal entries are $$p$$ and the other two are $$1 - p$$. So

$$
\frac{p^2}{(1-p)^2} = \frac13 \quad\Rightarrow\quad \frac{p}{1-p} = \frac{1}{\sqrt3} \quad\Rightarrow\quad p = \frac{1}{1 + \sqrt3} = 0.366
$$

The speed can be found too. Near the limit, let the column sums be off by a small $$\varepsilon$$: $$1 + \varepsilon$$ and $$1 - \varepsilon$$. Divide the columns. Row 1 now sums to about $$p(1 - \varepsilon) + (1-p)(1 + \varepsilon) = 1 + (1 - 2p)\varepsilon$$. So the error moved to the rows and shrank by the factor $$1 - 2p$$. Dividing the rows moves it back and shrinks it by the same factor again. One full round gives

$$
\varepsilon_{\text{new}} \approx (1 - 2p)^2 \, \varepsilon
$$

Here $$(1 - 0.732)^2 = 0.072$$, so the error falls about 14 times per round. The row sums show it: they are off by 0.25, then 0.018, then 0.001. This is our derivation for a 2 x 2 matrix, and it also shows when the loop is slow. If the matrix almost copies each stream, $$p$$ is near 1 and the factor is near 1. We started from $$M^{(0)} = \begin{pmatrix} 100 & 3 \\ 1 & 100 \end{pmatrix}$$. There $$p = 0.983$$ and the factor is 0.93. After 20 rounds a column is still off by 0.005. This fits the small error that the mHC paper sees after 20 rounds.

The script also checks this NumPy version against a PyTorch version written in log space, the safe form for large exponents: they agree to $$4.4 \times 10^{-16}$$.

> [!PAPER] Xie et al. (2025), mHC · §4.1 · page 8
> [![The mHC paper's list of properties; highlighted: norm preservation, the spectral norm is bounded by 1; compositional closure, closed under matrix multiplication; and the mapping acts as a convex combination of permutations](/img/deepseek/papers/p6-mhc-props.png)](/img/deepseek/papers/p6-mhc-props.png)
>
> **What it says:** "Norm Preservation", "Compositional Closure", and a geometric view: the residual mapping "acts as a convex combination of permutations".
>
> **What it means:**
>
> A permutation matrix just reorders the streams: stream 1 goes to slot 3, and so on. A doubly stochastic matrix is always a weighted average of such reorderings (Birkhoff's theorem). So mHC's bypass can shuffle and blend the streams, but never amplify them.
>
> The same property has a cost that the paper states gently: repeated averaging makes the streams more and more alike. In our toy, after 120 layers of pure mixing the four streams $$[3, -1, 2, 0]$$ all became 1.000, their mean. In a real model the layer outputs $$C_l F_l(\cdot)$$ keep adding new differences, so the streams stay useful.

### What mHC costs and what it buys

Four streams mean four times more data on the bypass, and the 20 Sinkhorn rounds run at every layer.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §3.4.2 · page 20
> [![The V4 paper's mHC engineering: fused kernels, selective recomputation and an adjusted DualPipe schedule; highlighted: the wall-time overhead of mHC is only 6.7 percent of the overlapped 1F1B pipeline stage](/img/deepseek/papers/p6-v4-mhc-cost.png)](/img/deepseek/papers/p6-v4-mhc-cost.png)
>
> **What it says:** with fused kernels, recomputation and a changed pipeline schedule, "the wall-time overhead of mHC" is "only 6.7% of the overlapped 1F1B pipeline stage".
>
> **What it means:**
>
> The arithmetic of mHC is small; the memory traffic is not. The 6.7% is measured against one stage of the training pipeline, not against the whole run. DeepSeek pays it because the mHC paper's 27B tests showed clear gains over a plain residual baseline. Examples: BBH 43.8 to 51.0 and DROP 47.0 to 53.9 (mHC paper, Table 4). V4.1 later cuts the traffic further (Single-Pass mHC, below).

### Single-Pass mHC in V4.1

V4.1 keeps mHC but changes one index in the formula, to save memory traffic at inference.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · §2.4.1, Eq. 6 · page 13
> [![The V4.1 paper's Single-Pass mHC: every block consumes the mixing coefficients produced by the previous one, so X_l+1 = B_l X_l + C_l F_l(A_l-1 X_l)](/img/deepseek/papers/p6-v41-single-pass.png)](/img/deepseek/papers/p6-v41-single-pass.png)
>
> **What it says:** in Single-Pass mHC "every block consumes the mixing coefficients produced by the previous one": the input uses $$A_{l-1}$$ instead of $$A_l$$. The fused Mega-mHC kernel reads and writes the residual once, "halving the activation memory traffic of our original implementation".
>
> **What it means:**
>
> The problem was a wait. To compute $$A_l$$, the kernel must read all of $$X_l$$ first. Only then can it read $$X_l$$ again to mix the input. Using last layer's $$A_{l-1}$$ removes the wait, so one pass is enough. The paper reports negligible quality loss. The traffic falls from $$(4n + 4)d$$ to the lower bound $$(2n + 2)d$$ values per layer. With $$n = 4$$ that is 20d down to 10d.

The count behind "halving" is short. The stream has $$n$$ copies of $$d$$ numbers, and there is one layer output of $$d$$ numbers. The least a layer can do is read all of them once and write all of them once. That is $$(n + 1)d$$ reads and $$(n + 1)d$$ writes, so $$(2n + 2)d$$. V4's kernels moved $$(4n + 4)d$$. With $$n = 4$$ and V4.1's $$d = 5{,}120$$, that is 102,400 numbers per layer and token before, and 51,200 after.

## FP4 expert weights

Most of a V4 model's parameters sit in its routed experts. In V4-Flash they are $$43 \times 256 \times 3 \times 4{,}096 \times 2{,}048 = 277.0$$ billion of the 284 billion, by our count from the config. The factors are the layers, the experts in a layer, the three matrices of an expert, and the two sides of a matrix. Shrinking the experts shrinks the model. V4 stores them in FP4. On the chips of that time, the paper says, an FP4 x FP8 product has the same peak speed as FP8 x FP8 (page 5). So the sure gain is memory: smaller files, and fewer bytes to move for each token.

> [!DEFINITION] FP4 and MXFP4
> **FP4** is a number format with 4 bits for each value, against 8 for FP8 and 16 for BF16. A block of values shares one **scale**, a factor that sets their range. **MXFP4** is the open standard: one 8-bit scale for every 32 values, so a value takes $$4 + 8/32 = 4.25$$ bits.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §5.2.1 · page 33
> [![The V4 paper's FP4 quantization-aware training; highlighted: MoE expert weights are a major source of GPU memory occupancy, the FP4-to-FP8 dequantization is lossless, and FP8 has 2 additional exponent bits](/img/deepseek/papers/p6-v4-qat.png)](/img/deepseek/papers/p6-v4-qat.png)
>
> **What it says:** FP4 (MXFP4) is applied to "MoE expert weights, which are a major source of GPU memory occupancy", and to the indexer's query-key path, during post-training. "Our FP4-to-FP8 dequantization is lossless" because FP8 has "2 additional exponent bits".
>
> **What it means:**
>
> In post-training, the full-precision weights are rounded to FP4 at every step, and the model learns to work well with the rounded version. This is **quantization-aware training**: the model sees its own rounding errors while it can still adapt to them.
>
> "Lossless" means an FP4 value with its scale converts into FP8 exactly, because FP8 has more exponent range. The paper adds one condition: the scales inside one FP8 block must not differ by too much. DeepSeek reports that its weights meet it. So the FP8 matrix units compute with exactly the FP4 weights the model was trained on.

The size follows from the bits. A weight in MXFP4 takes 4.25 bits, so $$P$$ weights take:

$$
\text{bytes} = P \times \frac{4.25}{8}
$$

A tiny example: 32 weights take $$32 \times 4.25 / 8 = 17$$ bytes, which is 16 bytes of values and 1 byte of scale. For the 277.0 billion routed weights of V4-Flash this gives 147.2 GB. Our script adds the rest:

```text
V4-Flash routed experts: 43 layers x 256 x 3 x 4096 x 2048 = 277.0B parameters
  in FP4 with one 1-byte scale per 32 values: 147.2 GB;  the other ~7B in FP8: ~7 GB;  estimate 154 GB  (published files: 159.6 GB)
  the same 284B in BF16 would be 568 GB
```

Our estimate of 154 GB is close to the 159.6 GB of the published V4-Flash files. Part of the gap has a known cause. The files also hold the MTP block, so Hugging Face counts 290.9B parameters, not 284B. The routed experts of that block alone are $$256 \times 3 \times 4{,}096 \times 2{,}048 = 6.44$$ billion weights, or 3.4 GB in MXFP4. Other weights are stored in BF16, such as the output head, which adds 0.5 GB. We did not account for the rest. The point is the other line: in BF16 the same model would be 568 GB. [The page on running DeepSeek](deepseek-7-running-deepseek.md) turns these sizes into GPU counts.

{{SK:d6_bars|In short: two bars drawn to scale. The 284B parameters of V4-Flash would need 568 GB in BF16. The published files, with the experts in FP4 and the MTP block included, are 159.6 GB.}}

## Muon: equal steps in every direction

V4 trains most of its matrices with the Muon optimizer. [An earlier page](racing-adamw-on-a-laptop.md) explains it with a scene. In short, a gradient matrix pushes hard along a few directions and weakly along the rest. Those strengths are its **singular values**. Muon keeps the directions and brings the strengths close to 1, so weak directions also learn.

To compute the strengths exactly is slow. V4 applies a polynomial ten times instead (V4 paper, equation 28):

$$
M_k = a M_{k-1} + b \, (M_{k-1} M_{k-1}^\top) M_{k-1} + c \, (M_{k-1} M_{k-1}^\top)^2 M_{k-1}
$$

$$M_0$$ is the momentum (a running sum of gradients) divided by the root of the sum of its squared entries, so no strength is above 1. The numbers $$a$$, $$b$$ and $$c$$ are fixed. Why does this change only the strengths? Write $$M = U \Sigma V^\top$$, where $$U$$ and $$V$$ hold the directions and $$\Sigma$$ the strengths. In $$M M^\top M$$ the middle parts $$V^\top V$$ and $$U^\top U$$ are the identity and vanish. What is left is $$U \Sigma^3 V^\top$$. The last term becomes $$U \Sigma^5 V^\top$$ in the same way. So each strength $$s$$ follows its own small rule:

$$
s \;\rightarrow\; a s + b s^3 + c s^5
$$

The first 8 steps use $$(3.4445, -4.7750, 2.0315)$$. A weak strength grows about 3.4 times in each step: 0.1 becomes $$0.34445 - 0.00478 + 0.00002 = 0.3397$$. These steps are fast but rough. By our calculation they leave every strength that started above 0.001 between about 0.68 and 1.13. A much weaker one needs more steps, and 0 stays 0.

The last 2 steps use $$(2, -1.5, 0.5)$$. Put in $$s = 1$$: $$2 - 1.5 + 0.5 = 1$$, so 1 stays 1. The slope there is $$2 - 4.5 + 2.5 = 0$$, so an error of $$e$$ shrinks to about $$e^2 / 2$$. After these two steps, every such strength is within 0.001 of 1. The original Muon stops after a rough stage; the exact finish is V4's addition, which it calls "hybrid". The result is then multiplied by a fixed factor and the learning rate (Algorithm 1).

## DSpark and the official V4 releases

DSpark is V4's new draft model for speculative decoding. In speculative decoding a small, fast model drafts the next tokens, and the large model checks them in one pass ([LLM inference, Part 4](llm-inference-4-speculative-decoding.md)). [The page on the V3 architecture](deepseek-2-the-v3-architecture.md) shows how V3 drafted one token with its MTP module. DSpark replaces that one-token drafter.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · §2.4.3 · page 14
> [![The V4.1 paper's description of DSpark; highlighted: three Transformer blocks, logits for five draft positions in parallel, a lightweight Markov head, and a confidence head](/img/deepseek/papers/p6-v41-dspark.png)](/img/deepseek/papers/p6-v41-dspark.png)
>
> **What it says:** the drafter has "three Transformer blocks" with a 128-token window. One pass gives base logits for "five draft positions in parallel", a "lightweight Markov head" models dependencies between the draft tokens, and a "confidence head predicts" how likely each draft token is to be accepted.
>
> **What it means:**
>
> Drafting five tokens at once is fast, but each position guesses without knowing the guesses before it. The Markov head is a small sequential layer that lets each draft position look at the previous one.
>
> The confidence head serves the server. When it is busy, checking drafts that will probably fail wastes batch space. So DSpark verifies only as far as a draft is likely to survive.
>
> The rule is a running product. The head gives each draft position $$i$$ a confidence $$c_i$$: the chance that it is accepted if all positions before it were. The chance that the draft survives up to position $$j$$ is
>
> $$
> a_j = c_1 \times c_2 \times \cdots \times c_j
> $$
>
> With confidences 0.9, 0.8 and 0.7, the third token survives with $$0.9 \times 0.8 \times 0.7 = 0.504$$. The scheduler compares these chances across all requests and picks how far to verify each (DSpark paper, Algorithm 1, page 8). It must not look at a later guess to decide about an earlier one, or the output probabilities change. [The page on DeepInfer, deeper](deepseek-deepinfer-deeper-and-compared.md) shows the full rule.

How many draft tokens survive on average? Let $$N$$ be the number that is accepted. Count it token by token: token $$j$$ adds 1 if the draft survives to position $$j$$, and 0 if not. The average of such a 0-or-1 count is its chance, $$a_j$$. Averages add up, even when the events depend on each other. So for $$k$$ draft tokens

$$
E[N] = \sum_{j=1}^{k} P(N \ge j) = a_1 + a_2 + \cdots + a_k
$$

$$E$$ means the average over many rounds. For the three confidences above, $$E[N] = 0.9 + 0.72 + 0.504 = 2.124$$. Check it the long way. The draft stops at 0, 1, 2 or 3 accepted tokens with chances 0.1, 0.18, 0.216 and 0.504. They add up to 1, and $$0.18 + 2 \times 0.216 + 3 \times 0.504 = 2.124$$. The large model adds one token of its own in every round, so a round gives 3.124 tokens on average.

If every confidence is the same number $$c$$, the sum has a short form:

$$
1 + E[N] = 1 + c + c^2 + \cdots + c^k = \frac{1 - c^{k+1}}{1 - c}
$$

To see it, multiply the sum by $$1 - c$$: all terms cancel in pairs except the first and the last. This is the formula of [Leviathan et al. (2022)](https://arxiv.org/abs/2211.17192), equation 1. With $$c = 0.8$$ and 5 tokens it gives $$(1 - 0.262)/0.2 = 3.69$$ tokens a round. With 50 tokens it gives almost 5, and it can never pass $$1/(1-c) = 5$$. So a long draft is soon useless, and better late guesses are worth more than extra ones.

> [!PAPER] Cheng et al. (2026), DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation · Abstract · page 1
> [![The DSpark abstract; highlighted: compared with the MTP-1 production baseline, DSpark accelerates per-user generation speeds by 60 to 85 percent at matched throughput levels](/img/deepseek/papers/p6-dspark-abstract.png)](/img/deepseek/papers/p6-dspark-abstract.png)
>
> **What it says:** in the DeepSeek-V4 serving system, under live traffic, compared with the MTP-1 baseline, DSpark "accelerates per-user generation speeds by 60%–85% at matched throughput levels".
>
> **What it means:**
>
> A server can always make one user faster by serving fewer users. Here the total tokens per second stays the same, and each user still sees text 1.6 to 1.85 times faster.

The 60 to 85% is for V4-Flash. For V4-Pro the same paper reports 57 to 78% (page 3).

DeepSeek first shipped DSpark checkpoints for the V4 preview in June. Then came the official releases. **V4-Flash-0731** "is the official release of DeepSeek-V4-Flash, superseding the preview version", with "a speculative decoding module attached" (model card). **V4-Pro-0813** is "built on the DeepSeek-V4-Pro (Preview) model structure, with a DSpark speculative decoding module attached". Its config adds DSpark fields such as `dspark_block_size: 5`. In V4.1-Flash, DSpark replaces MTP completely, and it trains after the backbone (V4.1 paper, page 14).

<details><summary>Research notes: assumptions and what we could not check</summary>

- Our size estimate for V4-Flash (154 GB) takes one byte for every weight outside the routed experts. Some of them are stored in BF16. The 159.6 GB is the size of the published files.
- The DSpark speed-up is DeepSeek's own measurement on its own service. We found no outside measurement of it.

</details>

> [!TAKEAWAYS]
> - A residual connection passes its input on unchanged. Hyper-connections keep 4 copies of the stream and mix them with a matrix in every layer.
> - Free mixing matrices multiply over depth. In a 27B model the gain of their product reached 3,000, and the loss jumped near step 12,000.
> - mHC forces each mixing matrix to be doubly stochastic: every row and every column sums to 1. A product of such matrices cannot amplify, so the bypass stays stable. With 20 rounds the matrices are only close to this, and the paper measures a gain of about 1.6.
> - Sinkhorn-Knopp makes such a matrix by dividing columns, then rows, 20 times. On our 2 x 2 example three rounds already give sums within 0.001 of 1. The loop is slower when the matrix is close to a plain copy.
> - In V4, mHC adds 6.7% to the time of one pipeline stage in training. V4.1's Single-Pass mHC halves its memory traffic at inference.
> - Routed experts are stored in FP4 (MXFP4), trained with quantization-aware training. V4-Flash's files are 159.6 GB, where BF16 would need 568 GB.
> - DSpark drafts 5 tokens per pass with a Markov head and a confidence head. The average number accepted is the sum of the survival chances. DeepSeek measured 60 to 85% faster per-user generation than MTP-1 at the same throughput.

## Next

[The page on running DeepSeek](deepseek-7-running-deepseek.md) turns all these numbers into hardware. It counts the GPUs each model needs, and what fits on one machine or on a CPU with lots of RAM. It also covers the quantized files, and how vLLM, SGLang, llama.cpp and DeepSeek's own serving system run them.

## References

- Xie et al. (2025). mHC: Manifold-Constrained Hyper-Connections. [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)
- Zhu et al. (2024). Hyper-Connections. [arXiv:2409.19606](https://arxiv.org/abs/2409.19606)
- Sinkhorn and Knopp (1967). Concerning nonnegative matrices and doubly stochastic matrices. [Pacific Journal of Mathematics 21(2)](https://msp.org/pjm/1967/21-2/p14.xhtml)
- Leviathan et al. (2022). Fast Inference from Transformers via Speculative Decoding. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
- DeepSeek-AI (2026). DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. [arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- DeepSeek-AI (2026). DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. [arXiv:2609.19969](https://arxiv.org/abs/2609.19969)
- Cheng et al. (2026). DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation. [arXiv:2607.05147](https://arxiv.org/abs/2607.05147)
- Model cards and configs: [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731), [DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813)
- Our scripts: `part6_mhc_toy.py`, `part6_kv_per_token.py` in `code/deepseek/`
