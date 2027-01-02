---
title: "Attention, Block by Block: Equation 4"
description: "Attention adds up over all earlier tokens, and a sum can be grouped in any way. We derive Equation 4, work it by hand with two blocks, and check it against PyTorch on a real model: same numbers, same 48 tokens."
part: 3.2
covers: "§4.1, Equation 4, Figure 5"
date: 2026-10-24
tags: [llm-serving, pagedattention, kv-cache, gpu-memory, block-table]
---
You want the total of six bills, but they lie in two drawers. You add up each drawer, then you add the two sums. The total is the same as if all six had been on the table.

PagedAttention rests on this small fact. **Attention** compares the query of a new token with the keys of all earlier tokens, and mixes their values. Now these keys lie in scattered blocks. One step of attention, the softmax, needs all the scores at once. Does the sum over drawers still work there? This page derives the answer and tests it on a real model.

## PagedAttention {§4.1}

> [!PAPER] · §4.1 · page 5
> [![The opening of §4.1, with of paging, continuous keys and values in non-contiguous memory space, KV blocks and vectors for a fixed number of highlighted](/img/papers/vllm/p3-s41.png)](/img/papers/vllm/p3-s41.png)
>
> **What it says:** PagedAttention is an attention algorithm inspired by the classic idea "of paging" in operating systems. It allows storing "continuous keys and values in non-contiguous memory space". It splits the cache of each sequence into "KV blocks", each holding the key and value "vectors for a fixed number of" tokens.
>
> **What it means:**
>
> Look at the two words "continuous" and "non-contiguous". The keys and values of a sequence are continuous in meaning: token 1, token 2, token 3, in order. They do not need to be contiguous in memory: token 5 can sit far from token 4. The order lives in a table, not in the addresses.
>
> A book in a library is a good picture. A long novel can be printed in four volumes that stand on four different shelves. The story still runs from volume 1 to volume 4, because the catalogue tells you where each volume is. The volumes are the KV blocks. The catalogue is the block table.

> [!DEFINITION] KV block and block size
> A **KV block** is a fixed-size piece of memory that holds the keys and values of a fixed number of tokens. That number is the **block size**, written $$B$$. The figures of the paper use $$B = 4$$; vLLM's default is $$B = 16$$.

The mapping to an operating system is short: blocks for pages, tokens for bytes, requests for programs. Here we need one extra fact. A key and a value exist for every token in every layer and every attention head. The footnote says how vLLM groups them.

> [!PAPER] · §4.1, footnote 1 · page 5
> [![Footnote 1, with separate block, no performance difference and choose the second one highlighted](/img/papers/vllm/p3-footnote.png)](/img/papers/vllm/p3-footnote.png)
>
> **What it says:** all keys and values of a token, across layers and heads, could live in one block. Or the keys and values of each head and layer could each have a "separate block" and block table. The two designs have "no performance difference", and the authors "choose the second one" for easy implementation.
>
> **What it means:**
>
> OPT-125M has 12 layers with 12 heads each, so every token makes 144 keys and 144 values. A block of 4 tokens can be cut along the layers or not. Either way, a block covers the same 4 token positions, and the same rule decides when a new block is needed. Only the bookkeeping differs, which is why the speed does not.
>
> Our own code keeps one pool of blocks per layer, and each slot of a block holds all 12 heads of one token. The block numbers are shared by all layers.

## Eq. 4: attention, block by block {§4.1}

Attention, as [The KV Cache](background-the-kv-cache-and-paging.md) works it, has three moves. The query of the new token gets a score against every earlier key. A **softmax** turns the scores into weights: take the exponential of each score, then divide each one by the sum of all of them. The output mixes the values with those weights. Eq. 4 writes the same three moves for keys and values in blocks.

> [!PAPER] · §4.1, Eq. 4 · page 5
> [![The block definitions and Equation 4, with block size, block wise computation and row vector of attention score on highlighted](/img/papers/vllm/p3-eq4.png)](/img/papers/vllm/p3-eq4.png)
>
> **What it says:** with "block size" $$B$$, the key block $$K_j$$ holds the keys of tokens $$(j-1)B+1$$ to $$jB$$, and the value block $$V_j$$ their values. Ordinary attention can be rewritten as a "blockwise computation" (Eq. 4). $$A_{ij}$$ is the "row vector of attention score on" the $$j$$-th block.
>
> **What it means:**
>
> Attention adds up over all earlier tokens, and addition does not care how you group the terms. You can add 1 + 2 + 3 + 4 + 5 + 6 as (1 + 2 + 3) + (4 + 5 + 6). Eq. 4 is the same attention as before, with the sums grouped by block. Nothing about the result changes. Only the way the computer reaches the numbers changes: one block at a time.
>
> The grouping has a catch, and Eq. 4 shows it. The softmax needs one denominator for all tokens, so the scores of every block must be known before any weight is final. A block cannot be finished on its own.

Here is Eq. 4. The bold $$\mathbf{1}$$ is a column of ones, which adds up the numbers of a row:

$$
A_{ij} = \frac{\exp\left(q_i^\top K_j / \sqrt{d}\right)}{\sum_{t=1}^{\lceil i/B \rceil} \exp\left(q_i^\top K_t / \sqrt{d}\right) \mathbf{1}}, \qquad o_i = \sum_{j=1}^{\lceil i/B \rceil} V_j A_{ij}^\top
$$

Read it from left to right. The query $$q_i$$ belongs to token $$i$$, the newest one. Its output helps to choose the next token. The key block $$K_j$$ is a small matrix: the keys of the $$B$$ tokens in block $$j$$. So $$q_i^\top K_j$$ is not one number but a row of $$B$$ numbers, one score per token of the block. Dividing by $$\sqrt{d}$$ and taking the exponential works on each number of the row.

Here $$d$$ is how many numbers a key has. The last block may be partly empty. Then only its filled slots count: for $$i = 10$$ and $$B = 4$$, block 3 gives 2 scores, not 4. Eq. 4 counts blocks and tokens from 1. The paper's figures and our code count from 0.

The denominator adds up those exponentials over all blocks $$t$$ from 1 to $$\lceil i/B \rceil$$. The bold $$\mathbf{1}$$ is a column of ones: multiplying a row by it adds up the row. The symbol $$\lceil i/B \rceil$$ means "$$i/B$$ rounded up", the number of blocks that token $$i$$ needs. With $$B = 4$$ and $$i = 10$$, that is 3 blocks.

(The paper prints the $$\mathbf{1}$$ inside the exponential. Read word for word, that would add up the scores first. For the scores 0.707 and 0 it gives $$e^{0.707} = 2.028$$, but the softmax needs $$e^{0.707} + e^{0} = 3.028$$. So we write the $$\mathbf{1}$$ outside, where the sum belongs.)

The result $$A_{ij}$$ is the row of attention weights for the tokens of block $$j$$. On the right, $$V_j A_{ij}^\top$$ mixes the values of block $$j$$ with those weights. The output $$o_i$$ adds up the mixes of all blocks. (The paper's text calls the attention it rewrites "Eq. 4" too; it means its Eq. 3.)

> [!DEFINITION] Ceiling
> $$\lceil x \rceil$$, "the ceiling of $$x$$", is the smallest whole number that is not less than $$x$$. $$\lceil 2.5 \rceil = 3$$ and $$\lceil 3 \rceil = 3$$. Seven tokens in blocks of 4 need $$\lceil 7/4 \rceil = 2$$ blocks.

### Why splitting the softmax gives the exact answer

A softmax over blocks sounds risky. Each weight depends on every score, and the scores now live in different places. The trick is that the denominator is only a sum. Each block can add up its own exponentials, and the block sums can then be added together. The total is the same number that one long sum would give, because addition does not care about grouping.

A tiny example you can check by hand. Take a query $$(1, 0)$$ and three tokens with keys $$(1, 0)$$, $$(0, 1)$$ and $$(1, 1)$$ and values $$(1, 0)$$, $$(0, 1)$$ and $$(1, 1)$$. Ordinary attention gives the weights 0.401, 0.198 and 0.401, and the output $$(0.802, 0.599)$$. Now store the same tokens in blocks of $$B = 2$$. Block 1 holds tokens 1 and 2, block 2 holds token 3, with one empty slot.

Our script does Eq. 4 on these numbers, one block at a time, and prints every middle result:

```text
== 9. Eq. 4 by hand: the Background example (query (1, 0), three tokens) in blocks of 2
block 1: scores 0.707, 0.000; exp 2.028, 1.000; block sum 3.028; weights 0.401, 0.198; adds (0.401, 0.198)
block 2: scores 0.707; exp 2.028; block sum 2.028; weights 0.401; adds (0.401, 0.401)
shared denominator 3.028 + 2.028 = 5.056; output (0.802, 0.599); torch softmax over all three tokens: (0.802, 0.599)
```

<figure class="fig"><svg viewBox="0 0 720 340" role="img" aria-label="Block 1 holds tokens 1 and 2, with exponentials 2.028 and 1.000, sum 3.028. Block 2 holds token 3, exponential 2.028. The block sums add up to the shared denominator 5.056. Each block then turns its exponentials into weights and adds its values; the output is (0.802, 0.599)."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Attention over two blocks: query (1, 0), three tokens, blocks of 2</text><text class="t-label" x="150.0" y="52.0" text-anchor="middle">1. each block alone</text><text class="t-label" x="400.0" y="52.0" text-anchor="middle">2. one addition</text><text class="t-label" x="600.0" y="52.0" text-anchor="middle">3. each block again</text><text class="t-tick t-strong" x="20.0" y="88.0" text-anchor="start">block 1</text><rect class="box-1" x="80.0" y="70.0" width="56.0" height="28.0" rx="6"/><text class="t-tick" x="108.0" y="88.5" text-anchor="middle">token 1</text><text class="t-tick" x="146.0" y="88.0" text-anchor="start">score 0.707</text><text class="t-tick" x="232.0" y="88.0" text-anchor="start">exp 2.028</text><rect class="box-1" x="80.0" y="104.0" width="56.0" height="28.0" rx="6"/><text class="t-tick" x="108.0" y="122.5" text-anchor="middle">token 2</text><text class="t-tick" x="146.0" y="122.0" text-anchor="start">score 0.000</text><text class="t-tick" x="232.0" y="122.0" text-anchor="start">exp 1.000</text><rect class="box-2" x="80.0" y="142.0" width="220.0" height="26.0" rx="6"/><text class="t-tick t-strong" x="190.0" y="159.5" text-anchor="middle">block sum 3.028</text><line class="edge" x1="304.0" y1="155.0" x2="340.0" y2="160.0" marker-end="url(#ah)"/><text class="t-tick" x="510.0" y="88.0" text-anchor="start">weights 0.401, 0.198</text><rect class="box-1" x="510.0" y="100.0" width="190.0" height="26.0" rx="6"/><text class="t-tick t-strong" x="605.0" y="117.5" text-anchor="middle">adds (0.401, 0.198)</text><text class="t-tick t-strong" x="20.0" y="198.0" text-anchor="start">block 2</text><rect class="box-1" x="80.0" y="180.0" width="56.0" height="28.0" rx="6"/><text class="t-tick" x="108.0" y="198.5" text-anchor="middle">token 3</text><text class="t-tick" x="146.0" y="198.0" text-anchor="start">score 0.707</text><text class="t-tick" x="232.0" y="198.0" text-anchor="start">exp 2.028</text><rect class="box-2" x="80.0" y="218.0" width="220.0" height="26.0" rx="6"/><text class="t-tick t-strong" x="190.0" y="235.5" text-anchor="middle">block sum 2.028</text><line class="edge" x1="304.0" y1="231.0" x2="340.0" y2="160.0" marker-end="url(#ah)"/><text class="t-tick" x="510.0" y="198.0" text-anchor="start">weights 0.401</text><rect class="box-1" x="510.0" y="210.0" width="190.0" height="26.0" rx="6"/><text class="t-tick t-strong" x="605.0" y="227.5" text-anchor="middle">adds (0.401, 0.401)</text><rect class="box-on" x="344.0" y="140.0" width="120.0" height="30.0" rx="6"/><text class="t-tick t-strong" x="404.0" y="159.5" text-anchor="middle">3.028 + 2.028</text><text class="t-mono" x="404.0" y="190.0" text-anchor="middle">= 5.056</text><text class="t-tick" x="404.0" y="208.0" text-anchor="middle">the shared</text><text class="t-tick" x="404.0" y="224.0" text-anchor="middle">denominator</text><line class="edge" x1="468.0" y1="150.0" x2="504.0" y2="88.0" marker-end="url(#ah)"/><line class="edge" x1="468.0" y1="160.0" x2="504.0" y2="196.0" marker-end="url(#ah)"/><rect class="box-on" x="470.0" y="280.0" width="230.0" height="32.0" rx="6"/><text class="t-tick t-strong" x="585.0" y="300.5" text-anchor="middle">output (0.802, 0.599)</text><text class="t-tick" x="20.0" y="300.0" text-anchor="start">Weight = exp / shared denominator. The two block</text><text class="t-tick" x="20.0" y="318.0" text-anchor="start">outputs add up to the answer of ordinary attention.</text></svg><figcaption>Eq. 4 in three moves, on our small example. First, each block scores its own tokens and adds up its own exponentials. Second, one addition joins the block sums into the shared denominator. Third, each block divides by it and adds its share of the output.</figcaption></figure>

Read the picture from left to right. The scores are $$q \cdot k / \sqrt{2}$$: 0.707, 0 and 0.707. Each block adds its own exponentials: 3.028 for block 1 and 2.028 for block 2. One addition gives the shared denominator, 5.056. Each block then divides its exponentials by 5.056 to get its weights, and mixes its own values.

Block 1 contributes $$0.401 \cdot (1, 0) + 0.198 \cdot (0, 1) = (0.401, 0.198)$$. Block 2 contributes $$0.401 \cdot (1, 1) = (0.401, 0.401)$$. The sum is $$(0.802, 0.599)$$, the same output as PyTorch's softmax over all three tokens at once.

The only step that needs all blocks is the one addition in the middle. Everything else is local to a block. That is the catch of Eq. 4, and it is a small one: each block passes one number to the others, not its keys.

### The paper's picture of it

> [!PAPER] · Figure 5 · page 5
> [![Figure 5: a query vector forth with arrows to block 1 holding years ago our fathers, block 2 holding brought forth, and block 0 holding Four score and seven, with non-contiguous blocks in the memory highlighted](/img/papers/vllm/p3-figure5.png)](/img/papers/vllm/p3-figure5.png)
>
> **What it says:** Figure 5 illustrates PagedAttention: the key and value vectors "are stored as non-contiguous blocks in the memory".
>
> **What it means:**
>
> The word "forth" is already written, and the model looks for the next one. The query of "forth" must meet the keys of all ten tokens so far, its own included. They sit in three blocks: "Four score and seven" in block 0, "years ago our fathers" in block 1, "brought forth" in block 2. In memory the blocks are out of order: block 1 is drawn on top and block 0 at the bottom, with empty rows between them.
>
> Block 2 has two empty slots. They are booked for the next two tokens of this request. That is the only memory this request holds and does not use.

> [!PAPER] · §4.1 · page 5
> [![The paragraph on the PagedAttention kernel, with fetches different KV blocks separately, not contiguous on the physical memory, multiplies the query vector and derive the final attention output highlighted](/img/papers/vllm/p3-kernel.png)](/img/papers/vllm/p3-kernel.png)
>
> **What it says:** the PagedAttention kernel "fetches different KV blocks separately". The three blocks of Figure 5 are "not contiguous on the physical memory". The kernel "multiplies the query vector" with the keys of one block at a time to get $$A_{ij}$$, then multiplies $$A_{ij}$$ with the values of that block to "derive the final attention output" $$o_i$$.
>
> **What it means:**
>
> This is Eq. 4 as a procedure. For each block, look up where it is, load its keys, and score them against the query. Then turn all scores into weights with one softmax. Last, load each block's values and add them up with their weights.
>
> The kernel never needs the blocks to be neighbours. It needs only a list of where they are. That list is the request's **block table**.

We wrote that procedure in Python. This is Method 1, our own PagedAttention, verbatim from the script. Look for the two loops over the block table. The block table is a list of pairs: the physical block number and how many slots of it are filled.

```python
def paged_attention(q, cache, layer, table):
    """Eq. 4 for one query token. q: (H, d). table: [[physical block, # filled], ...] in logical order.
    Pass 1: the scores of each KV block. Pass 2: each block's values, weighted by its share of the softmax."""
    scale = 1 / math.sqrt(DH)
    scores = []
    for phys, filled in table:                                  # logical block j lives in physical block `phys`
        K_j = cache.K[layer, phys, :filled]                     # (filled, H, d): fetched from wherever it sits
        scores.append(torch.einsum('hd,thd->ht', q, K_j) * scale)          # q_i^T K_j / sqrt(d), (H, filled)
    m = torch.stack([s.max(-1).values for s in scores]).max(0).values      # subtract the max: same result, no overflow
    exps = [torch.exp(s - m[:, None]) for s in scores]
    denom = sum(e.sum(-1) for e in exps)                        # the sum over all ceil(i / B) blocks, (H,)
    o = torch.zeros(H, DH)
    for (phys, filled), e in zip(table, exps):
        A_ij = e / denom[:, None]                               # attention on block j, (H, filled)
        o += torch.einsum('ht,thd->hd', A_ij, cache.V[layer, phys, :filled])   # V_j A_ij^T
    return o
```

The first loop computes $$q_i^\top K_j / \sqrt{d}$$ for every block. The line with `denom` is the one addition of the picture. The line with `m` subtracts the largest score before the exponential. That changes no weight, because the same factor cancels above and below the fraction. It only keeps the exponentials from overflowing.

The second loop computes $$V_j A_{ij}^\top$$ and adds it up. The `H` dimension runs over the 12 heads of OPT-125M, each with its own query.

> [!DEFINITION] einsum
> A compact way to write sums of products in PyTorch. `'hd,thd->ht'` says: for each head `h` and token `t`, multiply along the shared size `d` and add up. Here it is the dot product of each head's query with each key of the block.

We ran OPT-125M on the paper's own sentence, with blocks of 4, and looked at the query of "forth" in layer 6. The model has 12 heads; we print the weight of each token averaged over them. Check that the three block totals add up to 1:

```text
== 2. Eq. 4: the query of "forth" against KV blocks 0, 1 and 2 (layer 6, mean over the 12 heads)
block 0 (physical 7): Four 0.731, score 0.013, and 0.009, seven 0.012   block total 0.765
block 1 (physical 1): years 0.020, ago 0.024, our 0.032, fathers 0.041   block total 0.118
block 2 (physical 3): brought 0.074, forth 0.044   block total 0.118
all ten weights add up to 1.000000
a softmax inside block 0 alone would give 0.948, 0.022, 0.013, 0.017: the denominator must run over every block
```

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="The query forth points to three KV blocks stored in physical blocks 7, 1 and 3. Each slot is shaded by its attention weight. Four gets 0.731; the block totals are 0.765, 0.118, 0.118."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Eq. 4 on OPT-125M (layer 6, mean of 12 heads): where "forth" looks</text><rect class="box-on" x="20.0" y="128.0" width="90.0" height="34.0" rx="6"/><text class="t-tick" x="65.0" y="149.5" text-anchor="middle">forth</text><text class="t-tick" x="65.0" y="182.0" text-anchor="middle">query</text><text class="t-tick t-strong" x="176.0" y="71.0" text-anchor="start">block 0</text><text class="t-tick" x="176.0" y="87.0" text-anchor="start">physical 7</text><line class="edge" x1="114.0" y1="145.0" x2="168.0" y2="73.0" marker-end="url(#ah)"/><g class="mark"><title>Four: 0.731</title><rect class="cell" x="262" y="56" width="76" height="34" rx="4" style="fill-opacity:0.975"/></g><text class="t-cell on" x="300.0" y="70.0" text-anchor="middle">Four</text><text class="t-cell on" x="300.0" y="84.0" text-anchor="middle">0.731</text><g class="mark"><title>score: 0.013</title><rect class="cell" x="342" y="56" width="76" height="34" rx="4" style="fill-opacity:0.060"/></g><text class="t-cell" x="380.0" y="70.0" text-anchor="middle">score</text><text class="t-cell" x="380.0" y="84.0" text-anchor="middle">0.013</text><g class="mark"><title>and: 0.009</title><rect class="cell" x="422" y="56" width="76" height="34" rx="4" style="fill-opacity:0.060"/></g><text class="t-cell" x="460.0" y="70.0" text-anchor="middle">and</text><text class="t-cell" x="460.0" y="84.0" text-anchor="middle">0.009</text><g class="mark"><title>seven: 0.012</title><rect class="cell" x="502" y="56" width="76" height="34" rx="4" style="fill-opacity:0.060"/></g><text class="t-cell" x="540.0" y="70.0" text-anchor="middle">seven</text><text class="t-cell" x="540.0" y="84.0" text-anchor="middle">0.012</text><text class="t-mono" x="590.0" y="77.0" text-anchor="start">total 0.765</text><text class="t-tick t-strong" x="176.0" y="147.0" text-anchor="start">block 1</text><text class="t-tick" x="176.0" y="163.0" text-anchor="start">physical 1</text><line class="edge" x1="114.0" y1="145.0" x2="168.0" y2="149.0" marker-end="url(#ah)"/><g class="mark"><title>years: 0.020</title><rect class="cell" x="262" y="132" width="76" height="34" rx="4" style="fill-opacity:0.060"/></g><text class="t-cell" x="300.0" y="146.0" text-anchor="middle">years</text><text class="t-cell" x="300.0" y="160.0" text-anchor="middle">0.020</text><g class="mark"><title>ago: 0.024</title><rect class="cell" x="342" y="132" width="76" height="34" rx="4" style="fill-opacity:0.060"/></g><text class="t-cell" x="380.0" y="146.0" text-anchor="middle">ago</text><text class="t-cell" x="380.0" y="160.0" text-anchor="middle">0.024</text><g class="mark"><title>our: 0.032</title><rect class="cell" x="422" y="132" width="76" height="34" rx="4" style="fill-opacity:0.060"/></g><text class="t-cell" x="460.0" y="146.0" text-anchor="middle">our</text><text class="t-cell" x="460.0" y="160.0" text-anchor="middle">0.032</text><g class="mark"><title>fathers: 0.041</title><rect class="cell" x="502" y="132" width="76" height="34" rx="4" style="fill-opacity:0.060"/></g><text class="t-cell" x="540.0" y="146.0" text-anchor="middle">fathers</text><text class="t-cell" x="540.0" y="160.0" text-anchor="middle">0.041</text><text class="t-mono" x="590.0" y="153.0" text-anchor="start">total 0.118</text><text class="t-tick t-strong" x="176.0" y="223.0" text-anchor="start">block 2</text><text class="t-tick" x="176.0" y="239.0" text-anchor="start">physical 3</text><line class="edge" x1="114.0" y1="145.0" x2="168.0" y2="225.0" marker-end="url(#ah)"/><g class="mark"><title>brought: 0.074</title><rect class="cell" x="262" y="208" width="76" height="34" rx="4" style="fill-opacity:0.099"/></g><text class="t-cell" x="300.0" y="222.0" text-anchor="middle">brought</text><text class="t-cell" x="300.0" y="236.0" text-anchor="middle">0.074</text><g class="mark"><title>forth: 0.044</title><rect class="cell" x="342" y="208" width="76" height="34" rx="4" style="fill-opacity:0.060"/></g><text class="t-cell" x="380.0" y="222.0" text-anchor="middle">forth</text><text class="t-cell" x="380.0" y="236.0" text-anchor="middle">0.044</text><rect class="box-ghost" x="422.0" y="208.0" width="76.0" height="34.0" rx="4"/><rect class="box-ghost" x="502.0" y="208.0" width="76.0" height="34.0" rx="4"/><text class="t-mono" x="590.0" y="229.0" text-anchor="start">total 0.118</text><text class="t-tick" x="20.0" y="286.0" text-anchor="start">One softmax over all ten keys: the three block totals add up to 1.</text></svg><figcaption>Eq. 4 on a real model. The query of "forth" meets three blocks stored in physical blocks 7, 1 and 3. Each slot is shaded by its attention weight. One softmax covers all ten slots, so the three block totals add up to 1.</figcaption></figure>

The three block totals, 0.765, 0.118 and 0.118, add up to 1, apart from rounding. That is the shared denominator at work. The last line shows what goes wrong without it. A softmax inside block 0 alone would give "Four" 0.948 instead of 0.731, because it ignores the six tokens in the other blocks.

The large weight on "Four" is not about its meaning. Many language models park much of their attention on the first token of a text. It is a habit learned in training, and OPT-125M shows it here in layer 6. Here it is just a number that the paged and the contiguous computation must both reproduce.

## Does paged attention give the same answer? {§4.1}

The paper's claim is that PagedAttention changes where keys and values live, not what attention computes. We test that claim in three ways.

Method 2 uses the library. We run the same ten tokens through the model with its own cache, `past_key_values`, which holds each layer's keys and values in one contiguous tensor. Then we call PyTorch's built-in `scaled_dot_product_attention` (SDPA) with the query of "forth". We compare the result with our paged output in each of the 12 layers:

```python
    K, V = kv.layers[l].keys, kv.layers[l].values
    o_lib = F.scaled_dot_product_attention(q[None, :, None], K, V)[0, :, 0]   # (H, d), one query, all 10 keys
    diffs.append((o_lib - o_paged).abs().max().item())
```

```text
== 3. The same attention with the library: past_key_values + torch scaled_dot_product_attention
attention output of "forth", paged (Method 1) against SDPA on the contiguous cache (Method 2), 12 layers:
  max difference 7.7e-07 (layer 10), smallest 9.5e-08
logits after "forth": our paged engine against the library, max difference 1.8e-05; same top token: True
```

The largest difference in any layer is $$7.7 \times 10^{-7}$$. That is rounding: 32-bit numbers keep about 7 significant digits, and the two methods add the same terms in a different order. The final scores of the model for the next token, its **logits**, differ by at most $$1.8 \times 10^{-5}$$, and both pick the same next token.

> [!DEFINITION] Logits
> The raw scores that a language model gives every token of its vocabulary as the next token. A softmax turns them into probabilities. The token with the largest logit is the most likely one.

The second test is harder. We let our paged engine write 48 tokens on its own, picking the most likely token each time. We compare with the library's `model.generate`. To make sure that order in memory does not matter, the free blocks are handed out in a random order:

```text
== 4. Greedy generation of 48 tokens, our paged engine against model.generate (random free-block order)
prompt 10 tokens; library text: " to learn a new language.\nI'm not sure if you're being sarcastic or no"...
B =  1: 57 blocks, first physical blocks [25, 61, 35, 9, 2, 5]; same 48 tokens: True; max logit difference 1.6e-05
B =  4: 15 blocks, first physical blocks [16, 5, 14, 13, 11, 10]; same 48 tokens: True; max logit difference 1.6e-05
B = 16:  4 blocks, first physical blocks [4, 1, 0, 7]; same 48 tokens: True; max logit difference 1.6e-05
```

With blocks of 1, 4 and 16 tokens, scattered over memory in a random order, the engine writes the same 48 tokens as the library. The logits never differ by more than $$1.6 \times 10^{-5}$$. This is what the paper means by "without affecting the model accuracy at all". The block layout is invisible to the model.

The third test pushes the softmax argument to its limit. Our `paged_attention` still looks at all scores before it divides. Can each block be finished completely alone, and the results joined later? Yes, if each block keeps three things: its largest score, its own sum of exponentials, and its own unweighted mix of values. Joining them needs only a rescale to a common largest score:

```python
def merged_attention(q, cache, layer, table):
    """Each block alone keeps three things: its largest score m_j, its sum s_j of exp(score - m_j) and its
    unnormalised output u_j. Merging rescales every block to the largest m and divides once at the end."""
    scale = 1 / math.sqrt(DH)
    parts = []
    for phys, filled in table:
        s = torch.einsum('hd,thd->ht', q, cache.K[layer, phys, :filled]) * scale       # (H, filled)
        m = s.max(-1).values                                                           # (H,)
        e = torch.exp(s - m[:, None])
        parts.append((m, e.sum(-1), torch.einsum('ht,thd->hd', e, cache.V[layer, phys, :filled])))
    M = torch.stack([m for m, _, _ in parts]).max(0).values
    S = sum(s_ * torch.exp(m - M) for m, s_, _ in parts)                               # the shared denominator
    U = sum(u * torch.exp(m - M)[:, None] for m, _, u in parts)
    return U / S[:, None]
```

```text
blocks finished one at a time and merged at the end, query of "forth", 12 layers of OPT-125M:
  merged against SDPA on the contiguous cache: max difference 7.2e-07
```

The merged result matches SDPA to $$7.2 \times 10^{-7}$$, the same rounding as before. So the order of work is free. A GPU can give each block to a different group of threads, and join the pieces at the end. The paper does not describe this merge; we add it to show why the blockwise sum is safe.

> [!TIP] Try it yourself
> Blocks hold 2 tokens. The scores are 0.693 and 0 in block 1, and 0 in block 2 (one token). The values are 8, 4 and 12. Compute the weights and the output. Use $$e^{0.693} = 2$$.

<details><summary>The answer</summary>

The exponentials are 2 and 1, then 1. The block sums are 3 and 1, so the shared denominator is 4. The weights are 0.5, 0.25 and 0.25. Block 1 adds 8 × 0.5 + 4 × 0.25 = 5, and block 2 adds 12 × 0.25 = 3. The output is 8.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Eq. 4 is ordinary attention with the sums grouped by block.** Nothing about the result changes.
> - **Only one number per head joins the blocks:** each block adds up its own exponentials, and these sums make one shared denominator.
> - **A softmax inside one block is wrong.** In our run it would give "Four" 0.948 instead of 0.731.
> - **Same answer as the library:** the paged result matched PyTorch to $$7.7 \times 10^{-7}$$ in all 12 layers. With blocks of 1, 4 and 16, our engine wrote the same 48 tokens.

## Check yourself

<details><summary>Why must the denominator run over all blocks?</summary>

The weights of all earlier tokens together must add up to 1. Each weight depends on every score.

</details>

<details><summary>Why are the paged and the contiguous results not equal to the last digit?</summary>

The same terms are added in another order, and 32-bit numbers round a little at each step.

</details>

<details><summary>What does the kernel need in place of one long tensor?</summary>

A list of where the blocks are and how full the last one is: the block table.

</details>

The kernel trusts the block table. [The Block Table](vllm-the-block-table.md) shows who writes it, and follows one request through it.

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

