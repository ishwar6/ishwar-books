---
title: "Two Matrices Are the Whole Head"
description: "Change every value vector of a head to something else, and its output stays the same to thirteen decimals. So what in a head is real? Two products, and each has rank 64."
part: 2.3
covers: "Attention Heads as Information Movement, Observations about Attention Heads"
date: 2026-10-12
tags: [interpretability, transformers, attention, qk-circuit, ov-circuit, circuits]
---

Here is a strange experiment. Take a real attention head and scramble its value vectors with a random matrix. The values move by eight times their own size. Then look at what the head writes: it has not changed, down to the thirteenth decimal.

So the values cannot be the thing that matters. What is?

Recall the parts. A head has four matrices: $$W_{\mathrm{Q}}$$ and $$W_{\mathrm{K}}$$ make a query and a key and decide **where to read**. $$W_{\mathrm{V}}$$ and $$W_{\mathrm{O}}$$ decide **what to move**. [One formula holds the head](circuits-a-head-moves-information.md): $$h(x)=(A\otimes W_{\mathrm{O}} W_{\mathrm{V}})\,x$$, where $$A$$ is the attention pattern. In it, $$W_{\mathrm{O}}$$ and $$W_{\mathrm{V}}$$ appear only as one product, called $$W_{\mathrm{OV}}$$. This page does the same for the pattern.

## The pattern in one step: the QK matrix {§Attention Heads as Information Movement}

> [!PAPER] · Attention Heads as Information Movement
> [![The paragraph computing the attention pattern in one step as softmax of x^T W_Q^T W_K x, and the note that this would be horribly inefficient](/img/papers/circuits/p2-qk-one-step.png)](/img/papers/circuits/p2-qk-one-step.png)
>
> **What it says:** normally one computes keys and queries and then their dot products. "But we can do it all in one step without referring to keys and queries": $$A=\text{softmax}(x^\top {W_{\mathrm{Q}}}^{\top} W_{\mathrm{K}}\,x)$$. The paper adds that actually computing a head this way would be "horribly inefficient".
>
> **What it means:**
>
> Think of a matchmaker who scores every pair of people. One way is to give each person a wish list (the query) and a profile (the key), then compare the two. Another way is one big chart that gives the score of every pair directly. Both ways give the same scores.
>
> So the pattern depends on $$W_{\mathrm{Q}}$$ and $$W_{\mathrm{K}}$$ only through one product. Queries and keys are a way to compute it, not something the head needs.
>
> The big chart is slow to use, which is why the paper calls it "horribly inefficient". But for reading a head, the chart is the natural object. We come back to the cost at the end.

### The derivation

Write the score of one pair as a product of matrices. A dot product $$a\cdot b$$ is the same as $$a^\top b$$, so:

$$
\begin{aligned}
s_{ij}&=q_i\cdot k_j\\
&=(W_{\mathrm{Q}} x_i)^\top(W_{\mathrm{K}} x_j)\\
&=x_i^\top {W_{\mathrm{Q}}}^{\top} W_{\mathrm{K}}\,x_j
\end{aligned}
$$

The last step uses the transpose rule: $$(W_{\mathrm{Q}} x_i)^\top=x_i^\top {W_{\mathrm{Q}}}^{\top}$$. The paper names the middle product:

$$
W_{\mathrm{QK}}={W_{\mathrm{Q}}}^{\top} W_{\mathrm{K}}
$$

Its shape is $$(512\times64)(64\times512)=512\times512$$. With it, every score is $$s_{ij}=x_i^\top W_{\mathrm{QK}}\,x_j$$. The paper writes the whole table of scores at once as $$x^\top W_{\mathrm{QK}}\,x$$. Careful: in this one formula, each token is a column of $$x$$. With each token as a row, as in our code, the same table is $$x\,W_{\mathrm{QK}}\,x^\top$$. Then it applies the masked softmax.

> [!DEFINITION] Bilinear form
> A function of two vectors of the form $$a^\top M\,b$$. It is linear in $$a$$ when $$b$$ is fixed, and linear in $$b$$ when $$a$$ is fixed. An attention score is a bilinear form of the destination's stream and the source's stream, with the matrix $$W_{\mathrm{QK}}$$.

**A toy example.** Let the stream have 2 numbers and the head 1 number. The query reads dimension 1, $$W_{\mathrm{Q}}=(1,0)$$, and the key reads dimension 2, $$W_{\mathrm{K}}=(0,1)$$. The destination token is $$(2,0)$$ and the source token is $$(0,3)$$.

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="Top: the query of the destination token (2, 0) is W_Q x = 2, the key of the source token (0, 3) is W_K x = 3, and the score is their product, 6. Bottom: the single matrix W_QK = W_Q transposed times W_K is [[0, 1], [0, 0]], and x_dst transposed times W_QK times x_src is also 6."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Two ways to get the same attention score</text><text class="t-note" x="24.0" y="60.0" text-anchor="start">1. With a query and a key</text><rect class="box-1" x="24.0" y="76.0" width="150.0" height="30.0" rx="6"/><text class="t-tick" x="99.0" y="95.5" text-anchor="middle">x<tspan baseline-shift="sub" style="font-size:72%">dst</tspan> = (2, 0)</text><line class="edge" x1="180.0" y1="91.0" x2="214.0" y2="91.0" marker-end="url(#ah)"/><rect class="box" x="220.0" y="76.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="290.0" y="95.5" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">Q</tspan> = (1, 0)</text><line class="edge" x1="366.0" y1="91.0" x2="400.0" y2="91.0" marker-end="url(#ah)"/><rect class="box-1" x="406.0" y="76.0" width="80.0" height="30.0" rx="6"/><text class="t-tick" x="446.0" y="95.5" text-anchor="middle">q = 2</text><rect class="box-2" x="24.0" y="122.0" width="150.0" height="30.0" rx="6"/><text class="t-tick" x="99.0" y="141.5" text-anchor="middle">x<tspan baseline-shift="sub" style="font-size:72%">src</tspan> = (0, 3)</text><line class="edge" x1="180.0" y1="137.0" x2="214.0" y2="137.0" marker-end="url(#ah)"/><rect class="box" x="220.0" y="122.0" width="140.0" height="30.0" rx="6"/><text class="t-tick" x="290.0" y="141.5" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">K</tspan> = (0, 1)</text><line class="edge" x1="366.0" y1="137.0" x2="400.0" y2="137.0" marker-end="url(#ah)"/><rect class="box-2" x="406.0" y="122.0" width="80.0" height="30.0" rx="6"/><text class="t-tick" x="446.0" y="141.5" text-anchor="middle">k = 3</text><line class="edge" x1="490.0" y1="91.0" x2="530.0" y2="112.0"/><line class="edge" x1="490.0" y1="137.0" x2="530.0" y2="116.0"/><rect class="box-3" x="536.0" y="99.0" width="190.0" height="30.0" rx="6"/><text class="t-tick" x="631.0" y="118.5" text-anchor="middle">q · k = 2 × 3 = 6</text><text class="t-note" x="24.0" y="200.0" text-anchor="start">2. With one matrix, W<tspan baseline-shift="sub" style="font-size:72%">QK</tspan> = W<tspan baseline-shift="sub" style="font-size:72%">Q</tspan>ᵀ W<tspan baseline-shift="sub" style="font-size:72%">K</tspan></text><rect class="s1" x="60.0" y="216.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="78.0" y="232.0" text-anchor="middle">0</text><rect class="s1" x="100.0" y="216.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="118.0" y="232.0" text-anchor="middle">1</text><rect class="s1" x="60.0" y="244.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="78.0" y="260.0" text-anchor="middle">0</text><rect class="s1" x="100.0" y="244.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="118.0" y="260.0" text-anchor="middle">0</text><text class="t-tick" x="98.0" y="286.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">QK</tspan> (2 × 2)</text><text class="t-note" x="170.0" y="245.0" text-anchor="start">x<tspan baseline-shift="sub" style="font-size:72%">dst</tspan>ᵀ W<tspan baseline-shift="sub" style="font-size:72%">QK</tspan> x<tspan baseline-shift="sub" style="font-size:72%">src</tspan> = 2 × 1 × 3</text><text class="t-muted" x="170.0" y="268.0" text-anchor="start">no query or key vector is ever made</text><rect class="box-3" x="536.0" y="228.0" width="190.0" height="30.0" rx="6"/><text class="t-tick" x="631.0" y="247.5" text-anchor="middle">score = 6</text></svg><figcaption>The same attention score computed two ways. With a query and a key: the destination's query is 2, the source's key is 3, and the score is 6. With one matrix: W_QK = W_Q transposed times W_K is the 2 by 2 matrix [[0, 1], [0, 0]], and x_dst transposed times W_QK times x_src is also 6.</figcaption></figure>

The single entry 1 in $$W_{\mathrm{QK}}$$ sits in row 1, column 2. It means "dimension 1 of the destination meets dimension 2 of the source". Every entry of a real $$W_{\mathrm{QK}}$$ has this meaning: how much one direction at the destination wants to meet another direction at the source.

**On the real model.** The real head also has biases on its queries and keys. A bias is just [one more column](part-1-the-residual-stream.md) for an always-1 input. So we add a 513th dimension that is always 1, put the biases there, and compute the whole pattern from a single 513 × 513 matrix:

```python
Xt  = torch.cat([X, ones], 1)                                  # [10, 513]: an always-1 column for the biases
WQt = torch.cat([W_Q, b_Q[None]], 0); WKt = torch.cat([W_K, b_K[None]], 0)
scores = Xt @ (WQt @ WKt.T) @ Xt.T / 8                         # every query-key score in one product
```

```text
== 4. THE PATTERN IN ONE STEP: A = softmax(x^T W_QK x), WITHOUT KEYS OR QUERIES
  W_QK with the biases folded in: (513, 513); |A from W_QK - model A| max = 6.0e-07
  raw scores of the last row (before softmax): [2.92, -1.89, -2.8, -0.45, 2.93, 1.48, -3.64, -2.5, 2.01, -0.58]
```

The pattern from one matrix matches the model's pattern to within 0.0000006. Look at the raw scores of the last row. " tea" (position 4) scores 2.93 and BOS scores 2.92. Nearly equal scores give nearly equal weights, which is why both got 0.37.

**Why "horribly inefficient"?** $$W_{\mathrm{QK}}$$ has $$512\times512=262{,}144$$ numbers, while $$W_{\mathrm{Q}}$$ and $$W_{\mathrm{K}}$$ together have $$65{,}536$$. Multiplying a token by the big matrix costs about four times as much as going through the two thin ones. So code keeps the factors. But for **reading** a head, the product is the natural object.

## What the new form shows {§Observations about Attention Heads}

The paper then lists what this way of writing a head reveals. We take its observations one at a time.

### Heads move information, so the stream holds copied information

The first observation repeats the main idea: heads move information from one token's stream to another's. The paper draws a consequence. The residual stream is often called a "contextual word embedding", as if it only described the current token. But after a head has run, the stream at a token **also contains information copied from other tokens**, in its own subspace. Our head 0.3 does exactly this. On *"I like green tea, so I drink green"*, it reads " tea" and writes a direction that means "tea" at the last " green".

### Two linear operations, and only one is non-linear

> [!PAPER] · Observations about Attention Heads
> [![The observations: an attention head applies two linear operations A and W_O W_V, A governs which tokens, W_O W_V governs which information; A is the only non-linear part](/img/papers/circuits/p2-two-operations.png)](/img/papers/circuits/p2-two-operations.png)
>
> **What it says:** a head applies two linear operations, $$A$$ and $$W_{\mathrm{O}} W_{\mathrm{V}}$$, which act on different dimensions. $$A$$ "governs which token's information is moved from and to". $$W_{\mathrm{O}} W_{\mathrm{V}}$$ "governs which information is read from the source token and how it is written to the destination token". $$A$$ is "the only non-linear part", because it comes from a softmax. So if the pattern is held fixed, the head is linear, and the paper calls heads "half-linear".
>
> **What it means:**
>
> Think of a sound mixer. The sliders decide how loud each channel is, and the channels are added. If someone sets the sliders and walks away, the output is a sum of the inputs, each scaled. The sliders are $$A$$.
>
> Why is the head non-linear at all? Because the pattern is computed from the input. If you double $$x$$, the scores grow four times, because both $$x_i$$ and $$x_j$$ double. The softmax of the new scores is a different pattern. But once $$A$$ is fixed, $$h(x)=A\,x\,{W_{\mathrm{OV}}}^{\top}$$ is linear in $$x$$: doubling $$x$$ doubles the output.
>
> This gives the two circuits their jobs, and it gives a tool. Record a head's pattern and hold it fixed, and everything else is matrix multiplication. We use this [freezing trick](circuits-freeze-the-attention.md) on whole models.

### W_OV and W_QK are low-rank

The paper's footnote on this observation explains how $$W_{\mathrm{OV}}$$ chooses what to read and where to write. It uses the singular value decomposition $$W_{\mathrm{OV}}=USV$$. "Since $$d_\text{head}<d_\text{model}$$, $$W_{\mathrm{OV}}$$ is low-rank and only a subset of the diagonal entries in $$S$$ are non-zero." The right singular vectors "describe which subspace of the residual stream being attended to is read in", and the left singular vectors "describe what subspace of the destination residual stream they are written to".

> [!DEFINITION] Singular value decomposition (SVD)
> A way to write any matrix as $$M=U S V^\top$$. The columns of $$V$$ are **input directions**. The columns of $$U$$ are **output directions**. $$S$$ is a diagonal list of **singular values**, one per pair.
>
> The matrix takes the size of the input along input direction $$k$$. It multiplies this by singular value $$k$$ and writes the result along output direction $$k$$. The number of singular values that are not zero is the rank of $$M$$. (The paper writes $$USV$$ and leaves the transpose implicit.)

First, why can the rank of $$W_{\mathrm{OV}}$$ be at most 64? Apply it to any vector $$x$$:

$$
W_{\mathrm{OV}}\,x=W_{\mathrm{O}}\,(W_{\mathrm{V}}\,x)
$$

The bracket $$W_{\mathrm{V}} x$$ has only 64 numbers. So the output is $$W_{\mathrm{O}}$$ times some 64-number vector. That is always a mix of the 64 columns of $$W_{\mathrm{O}}$$. Every possible output lies in a space of at most 64 dimensions, out of 512. The same argument works for $$W_{\mathrm{QK}}={W_{\mathrm{Q}}}^{\top} W_{\mathrm{K}}$$.

**A toy example.** Take a head with $$W_{\mathrm{V}}=(1,1,0)$$ and $$W_{\mathrm{O}}=(0,0,1)^\top$$. Then $$W_{\mathrm{OV}}=W_{\mathrm{O}} W_{\mathrm{V}}$$ is a 3 × 3 matrix whose last row is $$(1,1,0)$$ and whose other rows are zero. Its rank is 1.

The SVD from the toy script finds one singular value, 1.414. Its input direction is $$(0.707,0.707,0)$$, which is "dimensions 1 and 2 together". Its output direction is $$(0,0,1)$$, which is "dimension 3". In words: this head reads dimensions 1 and 2, and writes into dimension 3. Those are two different subspaces.

**On the real model.** Our script computes the SVD of both matrices of head 0.3:

```text
== 5. W_OV = W_O W_V AND W_QK = W_Q^T W_K (paper shapes)
  W_OV: shape (512, 512) = 262,144 numbers, rank 64; stored as two factors: 65,536 numbers
    singular values: 1st 2.866, 2nd 2.761, 64th 1.0605, 65th 8.8e-07, 512th 4.2e-11
  W_QK: shape (512, 512) = 262,144 numbers, rank 64; stored as two factors: 65,536 numbers
    singular values: 1st 1.312, 2nd 1.196, 64th 0.1876, 65th 2.7e-07, 512th 2.3e-11
```

<figure class="fig"><svg viewBox="0 0 760 270" role="img" aria-label="Bar charts of the first 80 singular values of head 0.3's W_OV and W_QK. In both, the first 64 bars are clearly above zero (W_OV from 2.87 down to 1.06, W_QK from 1.31 down to 0.19) and bars 65 to 80 are zero, so both 512 by 512 matrices have rank 64."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Head 0.3: the first 80 of 512 singular values. Only 64 are not zero.</text><text class="t-note" x="40.0" y="52.0" text-anchor="start">W<tspan baseline-shift="sub" style="font-size:72%">OV</tspan>: 512 × 512, rank 64</text><line class="axis" x1="40" y1="210" x2="360" y2="210"/><g class="mark"><title>W_OV singular value 1: 2.87</title><rect class="s2" x="40.0" y="60.0" width="3" height="150.0"/></g><g class="mark"><title>W_OV singular value 2: 2.76</title><rect class="s2" x="44.0" y="65.5" width="3" height="144.5"/></g><g class="mark"><title>W_OV singular value 3: 2.75</title><rect class="s2" x="48.0" y="65.9" width="3" height="144.1"/></g><g class="mark"><title>W_OV singular value 4: 2.63</title><rect class="s2" x="52.0" y="72.6" width="3" height="137.4"/></g><g class="mark"><title>W_OV singular value 5: 2.5</title><rect class="s2" x="56.0" y="79.0" width="3" height="131.0"/></g><g class="mark"><title>W_OV singular value 6: 2.4</title><rect class="s2" x="60.0" y="84.5" width="3" height="125.5"/></g><g class="mark"><title>W_OV singular value 7: 2.38</title><rect class="s2" x="64.0" y="85.3" width="3" height="124.7"/></g><g class="mark"><title>W_OV singular value 8: 2.38</title><rect class="s2" x="68.0" y="85.5" width="3" height="124.5"/></g><g class="mark"><title>W_OV singular value 9: 2.32</title><rect class="s2" x="72.0" y="88.6" width="3" height="121.4"/></g><g class="mark"><title>W_OV singular value 10: 2.28</title><rect class="s2" x="76.0" y="90.7" width="3" height="119.3"/></g><g class="mark"><title>W_OV singular value 11: 2.26</title><rect class="s2" x="80.0" y="91.7" width="3" height="118.3"/></g><g class="mark"><title>W_OV singular value 12: 2.21</title><rect class="s2" x="84.0" y="94.5" width="3" height="115.5"/></g><g class="mark"><title>W_OV singular value 13: 2.2</title><rect class="s2" x="88.0" y="95.0" width="3" height="115.0"/></g><g class="mark"><title>W_OV singular value 14: 2.19</title><rect class="s2" x="92.0" y="95.4" width="3" height="114.6"/></g><g class="mark"><title>W_OV singular value 15: 2.16</title><rect class="s2" x="96.0" y="96.9" width="3" height="113.1"/></g><g class="mark"><title>W_OV singular value 16: 2.13</title><rect class="s2" x="100.0" y="98.3" width="3" height="111.7"/></g><g class="mark"><title>W_OV singular value 17: 2.12</title><rect class="s2" x="104.0" y="98.8" width="3" height="111.2"/></g><g class="mark"><title>W_OV singular value 18: 2.1</title><rect class="s2" x="108.0" y="100.4" width="3" height="109.6"/></g><g class="mark"><title>W_OV singular value 19: 2.08</title><rect class="s2" x="112.0" y="101.1" width="3" height="108.9"/></g><g class="mark"><title>W_OV singular value 20: 2.07</title><rect class="s2" x="116.0" y="101.7" width="3" height="108.3"/></g><g class="mark"><title>W_OV singular value 21: 2.04</title><rect class="s2" x="120.0" y="103.2" width="3" height="106.8"/></g><g class="mark"><title>W_OV singular value 22: 2.03</title><rect class="s2" x="124.0" y="103.5" width="3" height="106.5"/></g><g class="mark"><title>W_OV singular value 23: 2.01</title><rect class="s2" x="128.0" y="104.6" width="3" height="105.4"/></g><g class="mark"><title>W_OV singular value 24: 1.98</title><rect class="s2" x="132.0" y="106.5" width="3" height="103.5"/></g><g class="mark"><title>W_OV singular value 25: 1.97</title><rect class="s2" x="136.0" y="106.9" width="3" height="103.1"/></g><g class="mark"><title>W_OV singular value 26: 1.96</title><rect class="s2" x="140.0" y="107.5" width="3" height="102.5"/></g><g class="mark"><title>W_OV singular value 27: 1.95</title><rect class="s2" x="144.0" y="108.2" width="3" height="101.8"/></g><g class="mark"><title>W_OV singular value 28: 1.94</title><rect class="s2" x="148.0" y="108.7" width="3" height="101.3"/></g><g class="mark"><title>W_OV singular value 29: 1.92</title><rect class="s2" x="152.0" y="109.6" width="3" height="100.4"/></g><g class="mark"><title>W_OV singular value 30: 1.92</title><rect class="s2" x="156.0" y="109.8" width="3" height="100.2"/></g><g class="mark"><title>W_OV singular value 31: 1.91</title><rect class="s2" x="160.0" y="110.1" width="3" height="99.9"/></g><g class="mark"><title>W_OV singular value 32: 1.88</title><rect class="s2" x="164.0" y="111.8" width="3" height="98.2"/></g><g class="mark"><title>W_OV singular value 33: 1.85</title><rect class="s2" x="168.0" y="113.3" width="3" height="96.7"/></g><g class="mark"><title>W_OV singular value 34: 1.84</title><rect class="s2" x="172.0" y="113.8" width="3" height="96.2"/></g><g class="mark"><title>W_OV singular value 35: 1.82</title><rect class="s2" x="176.0" y="114.7" width="3" height="95.3"/></g><g class="mark"><title>W_OV singular value 36: 1.81</title><rect class="s2" x="180.0" y="115.3" width="3" height="94.7"/></g><g class="mark"><title>W_OV singular value 37: 1.8</title><rect class="s2" x="184.0" y="116.0" width="3" height="94.0"/></g><g class="mark"><title>W_OV singular value 38: 1.79</title><rect class="s2" x="188.0" y="116.3" width="3" height="93.7"/></g><g class="mark"><title>W_OV singular value 39: 1.77</title><rect class="s2" x="192.0" y="117.5" width="3" height="92.5"/></g><g class="mark"><title>W_OV singular value 40: 1.76</title><rect class="s2" x="196.0" y="117.9" width="3" height="92.1"/></g><g class="mark"><title>W_OV singular value 41: 1.75</title><rect class="s2" x="200.0" y="118.6" width="3" height="91.4"/></g><g class="mark"><title>W_OV singular value 42: 1.73</title><rect class="s2" x="204.0" y="119.2" width="3" height="90.8"/></g><g class="mark"><title>W_OV singular value 43: 1.73</title><rect class="s2" x="208.0" y="119.5" width="3" height="90.5"/></g><g class="mark"><title>W_OV singular value 44: 1.71</title><rect class="s2" x="212.0" y="120.3" width="3" height="89.7"/></g><g class="mark"><title>W_OV singular value 45: 1.7</title><rect class="s2" x="216.0" y="121.0" width="3" height="89.0"/></g><g class="mark"><title>W_OV singular value 46: 1.67</title><rect class="s2" x="220.0" y="122.6" width="3" height="87.4"/></g><g class="mark"><title>W_OV singular value 47: 1.66</title><rect class="s2" x="224.0" y="123.1" width="3" height="86.9"/></g><g class="mark"><title>W_OV singular value 48: 1.65</title><rect class="s2" x="228.0" y="123.9" width="3" height="86.1"/></g><g class="mark"><title>W_OV singular value 49: 1.64</title><rect class="s2" x="232.0" y="124.0" width="3" height="86.0"/></g><g class="mark"><title>W_OV singular value 50: 1.63</title><rect class="s2" x="236.0" y="124.7" width="3" height="85.3"/></g><g class="mark"><title>W_OV singular value 51: 1.61</title><rect class="s2" x="240.0" y="125.7" width="3" height="84.3"/></g><g class="mark"><title>W_OV singular value 52: 1.58</title><rect class="s2" x="244.0" y="127.4" width="3" height="82.6"/></g><g class="mark"><title>W_OV singular value 53: 1.55</title><rect class="s2" x="248.0" y="128.7" width="3" height="81.3"/></g><g class="mark"><title>W_OV singular value 54: 1.55</title><rect class="s2" x="252.0" y="128.8" width="3" height="81.2"/></g><g class="mark"><title>W_OV singular value 55: 1.52</title><rect class="s2" x="256.0" y="130.2" width="3" height="79.8"/></g><g class="mark"><title>W_OV singular value 56: 1.51</title><rect class="s2" x="260.0" y="130.9" width="3" height="79.1"/></g><g class="mark"><title>W_OV singular value 57: 1.5</title><rect class="s2" x="264.0" y="131.5" width="3" height="78.5"/></g><g class="mark"><title>W_OV singular value 58: 1.47</title><rect class="s2" x="268.0" y="132.9" width="3" height="77.1"/></g><g class="mark"><title>W_OV singular value 59: 1.46</title><rect class="s2" x="272.0" y="133.8" width="3" height="76.2"/></g><g class="mark"><title>W_OV singular value 60: 1.41</title><rect class="s2" x="276.0" y="136.3" width="3" height="73.7"/></g><g class="mark"><title>W_OV singular value 61: 1.38</title><rect class="s2" x="280.0" y="137.9" width="3" height="72.1"/></g><g class="mark"><title>W_OV singular value 62: 1.36</title><rect class="s2" x="284.0" y="138.9" width="3" height="71.1"/></g><g class="mark"><title>W_OV singular value 63: 1.21</title><rect class="s2" x="288.0" y="146.5" width="3" height="63.5"/></g><g class="mark"><title>W_OV singular value 64: 1.06</title><rect class="s2" x="292.0" y="154.5" width="3" height="55.5"/></g><g class="mark"><title>W_OV singular value 65: 8.78e-07</title><rect class="s2" x="296.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 66: 8.2e-07</title><rect class="s2" x="300.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 67: 7.41e-07</title><rect class="s2" x="304.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 68: 7.19e-07</title><rect class="s2" x="308.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 69: 7.04e-07</title><rect class="s2" x="312.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 70: 6.79e-07</title><rect class="s2" x="316.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 71: 6.69e-07</title><rect class="s2" x="320.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 72: 6.5e-07</title><rect class="s2" x="324.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 73: 6.33e-07</title><rect class="s2" x="328.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 74: 6.21e-07</title><rect class="s2" x="332.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 75: 6.04e-07</title><rect class="s2" x="336.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 76: 5.89e-07</title><rect class="s2" x="340.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 77: 5.78e-07</title><rect class="s2" x="344.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 78: 5.74e-07</title><rect class="s2" x="348.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 79: 5.68e-07</title><rect class="s2" x="352.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_OV singular value 80: 5.49e-07</title><rect class="s2" x="356.0" y="209.5" width="3" height="0.5"/></g><line class="base-line" x1="296" y1="58" x2="296" y2="216"/><text class="t-tick" x="296.0" y="232.0" text-anchor="middle">64</text><text class="t-tick" x="40.0" y="232.0" text-anchor="middle">1</text><text class="t-tick" x="360.0" y="232.0" text-anchor="middle">80</text><text class="t-muted" x="40.0" y="254.0" text-anchor="start">1st 2.87, 64th 1.06, 65th 8.8e-07</text><text class="t-note" x="400.0" y="52.0" text-anchor="start">W<tspan baseline-shift="sub" style="font-size:72%">QK</tspan>: 512 × 512, rank 64</text><line class="axis" x1="400" y1="210" x2="720" y2="210"/><g class="mark"><title>W_QK singular value 1: 1.31</title><rect class="s1" x="400.0" y="60.0" width="3" height="150.0"/></g><g class="mark"><title>W_QK singular value 2: 1.2</title><rect class="s1" x="404.0" y="73.3" width="3" height="136.7"/></g><g class="mark"><title>W_QK singular value 3: 1.05</title><rect class="s1" x="408.0" y="89.6" width="3" height="120.4"/></g><g class="mark"><title>W_QK singular value 4: 1.01</title><rect class="s1" x="412.0" y="94.2" width="3" height="115.8"/></g><g class="mark"><title>W_QK singular value 5: 0.914</title><rect class="s1" x="416.0" y="105.5" width="3" height="104.5"/></g><g class="mark"><title>W_QK singular value 6: 0.895</title><rect class="s1" x="420.0" y="107.7" width="3" height="102.3"/></g><g class="mark"><title>W_QK singular value 7: 0.833</title><rect class="s1" x="424.0" y="114.8" width="3" height="95.2"/></g><g class="mark"><title>W_QK singular value 8: 0.822</title><rect class="s1" x="428.0" y="116.0" width="3" height="94.0"/></g><g class="mark"><title>W_QK singular value 9: 0.795</title><rect class="s1" x="432.0" y="119.2" width="3" height="90.8"/></g><g class="mark"><title>W_QK singular value 10: 0.78</title><rect class="s1" x="436.0" y="120.9" width="3" height="89.1"/></g><g class="mark"><title>W_QK singular value 11: 0.769</title><rect class="s1" x="440.0" y="122.1" width="3" height="87.9"/></g><g class="mark"><title>W_QK singular value 12: 0.756</title><rect class="s1" x="444.0" y="123.6" width="3" height="86.4"/></g><g class="mark"><title>W_QK singular value 13: 0.744</title><rect class="s1" x="448.0" y="124.9" width="3" height="85.1"/></g><g class="mark"><title>W_QK singular value 14: 0.732</title><rect class="s1" x="452.0" y="126.3" width="3" height="83.7"/></g><g class="mark"><title>W_QK singular value 15: 0.726</title><rect class="s1" x="456.0" y="127.0" width="3" height="83.0"/></g><g class="mark"><title>W_QK singular value 16: 0.714</title><rect class="s1" x="460.0" y="128.4" width="3" height="81.6"/></g><g class="mark"><title>W_QK singular value 17: 0.705</title><rect class="s1" x="464.0" y="129.4" width="3" height="80.6"/></g><g class="mark"><title>W_QK singular value 18: 0.694</title><rect class="s1" x="468.0" y="130.7" width="3" height="79.3"/></g><g class="mark"><title>W_QK singular value 19: 0.691</title><rect class="s1" x="472.0" y="131.0" width="3" height="79.0"/></g><g class="mark"><title>W_QK singular value 20: 0.68</title><rect class="s1" x="476.0" y="132.3" width="3" height="77.7"/></g><g class="mark"><title>W_QK singular value 21: 0.672</title><rect class="s1" x="480.0" y="133.2" width="3" height="76.8"/></g><g class="mark"><title>W_QK singular value 22: 0.664</title><rect class="s1" x="484.0" y="134.0" width="3" height="76.0"/></g><g class="mark"><title>W_QK singular value 23: 0.648</title><rect class="s1" x="488.0" y="136.0" width="3" height="74.0"/></g><g class="mark"><title>W_QK singular value 24: 0.642</title><rect class="s1" x="492.0" y="136.6" width="3" height="73.4"/></g><g class="mark"><title>W_QK singular value 25: 0.633</title><rect class="s1" x="496.0" y="137.6" width="3" height="72.4"/></g><g class="mark"><title>W_QK singular value 26: 0.621</title><rect class="s1" x="500.0" y="139.0" width="3" height="71.0"/></g><g class="mark"><title>W_QK singular value 27: 0.615</title><rect class="s1" x="504.0" y="139.7" width="3" height="70.3"/></g><g class="mark"><title>W_QK singular value 28: 0.611</title><rect class="s1" x="508.0" y="140.2" width="3" height="69.8"/></g><g class="mark"><title>W_QK singular value 29: 0.604</title><rect class="s1" x="512.0" y="140.9" width="3" height="69.1"/></g><g class="mark"><title>W_QK singular value 30: 0.593</title><rect class="s1" x="516.0" y="142.3" width="3" height="67.7"/></g><g class="mark"><title>W_QK singular value 31: 0.592</title><rect class="s1" x="520.0" y="142.4" width="3" height="67.6"/></g><g class="mark"><title>W_QK singular value 32: 0.581</title><rect class="s1" x="524.0" y="143.6" width="3" height="66.4"/></g><g class="mark"><title>W_QK singular value 33: 0.575</title><rect class="s1" x="528.0" y="144.3" width="3" height="65.7"/></g><g class="mark"><title>W_QK singular value 34: 0.57</title><rect class="s1" x="532.0" y="144.9" width="3" height="65.1"/></g><g class="mark"><title>W_QK singular value 35: 0.562</title><rect class="s1" x="536.0" y="145.7" width="3" height="64.3"/></g><g class="mark"><title>W_QK singular value 36: 0.557</title><rect class="s1" x="540.0" y="146.4" width="3" height="63.6"/></g><g class="mark"><title>W_QK singular value 37: 0.549</title><rect class="s1" x="544.0" y="147.2" width="3" height="62.8"/></g><g class="mark"><title>W_QK singular value 38: 0.547</title><rect class="s1" x="548.0" y="147.5" width="3" height="62.5"/></g><g class="mark"><title>W_QK singular value 39: 0.531</title><rect class="s1" x="552.0" y="149.3" width="3" height="60.7"/></g><g class="mark"><title>W_QK singular value 40: 0.529</title><rect class="s1" x="556.0" y="149.5" width="3" height="60.5"/></g><g class="mark"><title>W_QK singular value 41: 0.514</title><rect class="s1" x="560.0" y="151.2" width="3" height="58.8"/></g><g class="mark"><title>W_QK singular value 42: 0.506</title><rect class="s1" x="564.0" y="152.1" width="3" height="57.9"/></g><g class="mark"><title>W_QK singular value 43: 0.505</title><rect class="s1" x="568.0" y="152.3" width="3" height="57.7"/></g><g class="mark"><title>W_QK singular value 44: 0.493</title><rect class="s1" x="572.0" y="153.6" width="3" height="56.4"/></g><g class="mark"><title>W_QK singular value 45: 0.488</title><rect class="s1" x="576.0" y="154.2" width="3" height="55.8"/></g><g class="mark"><title>W_QK singular value 46: 0.48</title><rect class="s1" x="580.0" y="155.1" width="3" height="54.9"/></g><g class="mark"><title>W_QK singular value 47: 0.466</title><rect class="s1" x="584.0" y="156.7" width="3" height="53.3"/></g><g class="mark"><title>W_QK singular value 48: 0.465</title><rect class="s1" x="588.0" y="156.8" width="3" height="53.2"/></g><g class="mark"><title>W_QK singular value 49: 0.453</title><rect class="s1" x="592.0" y="158.2" width="3" height="51.8"/></g><g class="mark"><title>W_QK singular value 50: 0.437</title><rect class="s1" x="596.0" y="160.1" width="3" height="49.9"/></g><g class="mark"><title>W_QK singular value 51: 0.428</title><rect class="s1" x="600.0" y="161.0" width="3" height="49.0"/></g><g class="mark"><title>W_QK singular value 52: 0.413</title><rect class="s1" x="604.0" y="162.8" width="3" height="47.2"/></g><g class="mark"><title>W_QK singular value 53: 0.403</title><rect class="s1" x="608.0" y="163.9" width="3" height="46.1"/></g><g class="mark"><title>W_QK singular value 54: 0.39</title><rect class="s1" x="612.0" y="165.4" width="3" height="44.6"/></g><g class="mark"><title>W_QK singular value 55: 0.385</title><rect class="s1" x="616.0" y="166.0" width="3" height="44.0"/></g><g class="mark"><title>W_QK singular value 56: 0.372</title><rect class="s1" x="620.0" y="167.4" width="3" height="42.6"/></g><g class="mark"><title>W_QK singular value 57: 0.342</title><rect class="s1" x="624.0" y="170.9" width="3" height="39.1"/></g><g class="mark"><title>W_QK singular value 58: 0.307</title><rect class="s1" x="628.0" y="174.9" width="3" height="35.1"/></g><g class="mark"><title>W_QK singular value 59: 0.275</title><rect class="s1" x="632.0" y="178.6" width="3" height="31.4"/></g><g class="mark"><title>W_QK singular value 60: 0.264</title><rect class="s1" x="636.0" y="179.8" width="3" height="30.2"/></g><g class="mark"><title>W_QK singular value 61: 0.258</title><rect class="s1" x="640.0" y="180.5" width="3" height="29.5"/></g><g class="mark"><title>W_QK singular value 62: 0.227</title><rect class="s1" x="644.0" y="184.0" width="3" height="26.0"/></g><g class="mark"><title>W_QK singular value 63: 0.201</title><rect class="s1" x="648.0" y="187.0" width="3" height="23.0"/></g><g class="mark"><title>W_QK singular value 64: 0.188</title><rect class="s1" x="652.0" y="188.6" width="3" height="21.4"/></g><g class="mark"><title>W_QK singular value 65: 2.7e-07</title><rect class="s1" x="656.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 66: 2.51e-07</title><rect class="s1" x="660.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 67: 2.39e-07</title><rect class="s1" x="664.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 68: 2.19e-07</title><rect class="s1" x="668.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 69: 2.18e-07</title><rect class="s1" x="672.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 70: 2.1e-07</title><rect class="s1" x="676.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 71: 2.07e-07</title><rect class="s1" x="680.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 72: 2.02e-07</title><rect class="s1" x="684.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 73: 1.96e-07</title><rect class="s1" x="688.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 74: 1.91e-07</title><rect class="s1" x="692.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 75: 1.89e-07</title><rect class="s1" x="696.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 76: 1.84e-07</title><rect class="s1" x="700.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 77: 1.82e-07</title><rect class="s1" x="704.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 78: 1.79e-07</title><rect class="s1" x="708.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 79: 1.78e-07</title><rect class="s1" x="712.0" y="209.5" width="3" height="0.5"/></g><g class="mark"><title>W_QK singular value 80: 1.76e-07</title><rect class="s1" x="716.0" y="209.5" width="3" height="0.5"/></g><line class="base-line" x1="656" y1="58" x2="656" y2="216"/><text class="t-tick" x="656.0" y="232.0" text-anchor="middle">64</text><text class="t-tick" x="400.0" y="232.0" text-anchor="middle">1</text><text class="t-tick" x="720.0" y="232.0" text-anchor="middle">80</text><text class="t-muted" x="400.0" y="254.0" text-anchor="start">1st 1.31, 64th 0.19, 65th 2.7e-07</text></svg><figcaption>The first 80 of the 512 singular values of head 0.3's two matrices. In W_OV the first 64 run from 2.87 down to 1.06; in W_QK from 1.31 down to 0.19. From number 65 on, both are zero up to rounding (below 0.000001). Both 512 by 512 matrices have rank exactly 64.</figcaption></figure>

There is a sharp cliff after value 64. The 65th singular value is about a million times smaller than the 64th, which means it is zero up to rounding. So each 512 × 512 matrix really lives in 64 dimensions.

The paper says that heads typically write to a different subspace than they read from. Is that so here? We measured the overlap between the 64-dimensional read subspace and the 64-dimensional write subspace of each head's $$W_{\mathrm{OV}}$$. The score is 1 if they are the same subspace and 0 if they are at right angles. Two random 64-dimensional subspaces of a 512-dimensional space score about $$64/512=0.125$$.

```text
  overlap of the 64-dim read and write subspaces of W_OV (1 = the same subspace, 0 = at right angles, random 64-dim subspaces of 512 dims: 0.125)
    head 0.0: 0.153, head 0.1: 0.176, head 0.2: 0.134, head 0.3: 0.155, head 0.4: 0.130, head 0.5: 0.120, head 0.6: 0.130, head 0.7: 0.155
```

Every head scores between 0.120 and 0.176, close to the random 0.125. So the heads read from one part of the stream and write to a mostly different part. For head 0.3 this makes sense. It reads "which token is this" (an embedding direction) and writes "which token should come next" (an unembedding direction). These two are different, because $$W_{\mathrm{U}}$$ is [not the inverse](circuits-zero-layers-a-table-of-word-pairs.md#the-unembedding-is-not-the-inverse-of-the-embedding) of $$W_{\mathrm{E}}$$.

### Queries, keys and values are superficial

> [!PAPER] · Observations about Attention Heads
> [![The observations that W_Q and W_K always operate together, that keys, queries and values are superficial, and the definitions of W_OV and W_QK](/img/papers/circuits/p2-always-together.png)](/img/papers/circuits/p2-always-together.png)
>
> **What it says:** $$W_{\mathrm{Q}}$$ and $$W_{\mathrm{K}}$$ "always operate together", and so do $$W_{\mathrm{O}}$$ and $$W_{\mathrm{V}}$$. So "keys, queries and value vectors are, in some sense, superficial", and "one could easily reparametrize" them. The paper names the products $$W_{\mathrm{OV}}=W_{\mathrm{O}} W_{\mathrm{V}}$$ and $$W_{\mathrm{QK}}={W_{\mathrm{Q}}}^{\top} W_{\mathrm{K}}$$.
>
> **What it means:**
>
> Think of the number 12. You can write it as 3 × 4, as 2 × 6 or as 24 × 0.5. The factors are a choice; only the product is fixed. $$W_{\mathrm{O}} W_{\mathrm{V}}$$ works the same way: many pairs of factors give the same product.
>
> Queries, keys and values are by-products of one such choice. The familiar story about them describes one of infinitely many equal ways to split the same two low-rank matrices. Swap the factors for another pair with the same product, and you get different vectors that work identically.
>
> Only the products are fixed by what the head does, so only the products deserve to be interpreted. Now we make "reparametrize" exact, and then test it on the real head.

What does "reparametrize" mean? Take any invertible 64 × 64 matrix $$M$$. Replace $$W_{\mathrm{V}}$$ by $$M\,W_{\mathrm{V}}$$ and $$W_{\mathrm{O}}$$ by $$W_{\mathrm{O}} M^{-1}$$. The value vectors are now completely different. But their product is unchanged:

$$
\begin{aligned}
W_{\mathrm{O}}'W_{\mathrm{V}}'&=(W_{\mathrm{O}} M^{-1})(M\,W_{\mathrm{V}})\\
&=W_{\mathrm{O}}\,(M^{-1}M)\,W_{\mathrm{V}}\\
&=W_{\mathrm{O}} W_{\mathrm{V}}
\end{aligned}
$$

> [!DEFINITION] Invertible matrix
> A square matrix $$M$$ that can be undone: there is a matrix $$M^{-1}$$ with $$M^{-1}M=I$$, the identity. Multiplying by $$M$$ and then by $$M^{-1}$$ gets you back where you started.

The same trick works for queries and keys, with $$M$$ on one side and the transpose of $$M^{-1}$$ on the other. In the toy head, three tokens have the values $$(2,1,0)$$. Scale the values by $$M=2$$ and $$W_{\mathrm{O}}$$ by one half. The values become $$(4,2,0)$$, and the outputs stay exactly the same.

On the real head we used a random 64 × 64 matrix. The value vectors and queries change completely, and the head does not change at all:

```text
== 6. CHANGE THE VALUES WITH ANY INVERTIBLE 64 x 64 MATRIX M: THE HEAD DOES NOT CHANGE
  value vectors: mean |change| 4.62 (their mean size is 0.58); head output: max |change| 3.9e-14
  queries: mean |change| 5.28 (mean size 0.72); every query-key score: max |change| 2.0e-12 (mean size 22.83)
```

The values moved by 4.62 on average, eight times their usual size. The head's output moved by less than $$10^{-13}$$. So "dimension 17 of the value vector" means nothing on its own, just as [no dimension of the stream](circuits-the-stream-is-a-sum.md) does. The meaningful objects are $$W_{\mathrm{OV}}$$ and $$W_{\mathrm{QK}}$$.

### Products of heads behave like heads

The last observation looks ahead. The mixed-product property says $$(A\otimes B)(C\otimes D)=(AC)\otimes(BD)$$. So two heads applied one after the other combine like this:

$$
\begin{aligned}
&(A^{2}\otimes W_{\mathrm{OV}}^{2})(A^{1}\otimes W_{\mathrm{OV}}^{1})\\
&=(A^{2}A^{1})\otimes(W_{\mathrm{OV}}^{2}W_{\mathrm{OV}}^{1})
\end{aligned}
$$

The result has the same shape as one head: a pattern $$A^2A^1$$ and an OV matrix $$W_{\mathrm{OV}}^2W_{\mathrm{OV}}^1$$. The paper calls it a **virtual attention head**. It only appears when there are two layers, and it has [its own page](circuits-which-terms-matter.md). Our toy script checked the property itself on 2 × 2 matrices, with a difference of exactly 0.

> [!TAKEAWAYS]
> - The score of a pair needs one matrix: $$s_{ij}=x_i^\top W_{\mathrm{QK}}\,x_j$$ with $$W_{\mathrm{QK}}={W_{\mathrm{Q}}}^{\top} W_{\mathrm{K}}$$.
> - $$W_{\mathrm{QK}}$$ and $$W_{\mathrm{OV}}$$ are 512 × 512, but both have rank exactly 64.
> - Heads read and write in mostly different subspaces: overlap 0.120 to 0.176, where random gives 0.125.
> - Queries, keys and values are one choice among many. Only the two products are fixed by what the head does.
> - Hold the pattern $$A$$ fixed, and a head is a linear map.

## Check yourself

<details>
<summary>Why can the OV matrix of a head have rank 64 at most?</summary>

Everything passes through the 64 numbers of $$W_{\mathrm{V}}x$$. The output is always a mix of the 64 columns of $$W_{\mathrm{O}}$$.

</details>

<details>
<summary>If one matrix is enough for the scores, why does code use two?</summary>

Cost. $$W_{\mathrm{QK}}$$ has 262,144 numbers. $$W_{\mathrm{Q}}$$ and $$W_{\mathrm{K}}$$ together have 65,536.

</details>

<details>
<summary>You double the input of a head. Does its output double?</summary>

Not in general. The scores grow four times, so the pattern changes. If you hold the pattern fixed, the output doubles.

</details>

**Try it yourself.** Let $$W_{\mathrm{V}}=(3,1)$$ and $$W_{\mathrm{O}}=(2,0)^\top$$. Compute $$W_{\mathrm{O}}W_{\mathrm{V}}$$. Now multiply $$W_{\mathrm{V}}$$ by 10 and divide $$W_{\mathrm{O}}$$ by 10, and compute it again. (Both times you get $$\begin{bmatrix}6&2\\0&0\end{bmatrix}$$.)

Next: a 512 × 512 matrix is hard to read. Attach words to both ends, and [it becomes a table of words](circuits-qk-and-ov-read-as-words.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Observations about Attention Heads" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

