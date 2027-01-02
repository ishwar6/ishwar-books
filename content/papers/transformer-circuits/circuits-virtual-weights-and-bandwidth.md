---
title: "Virtual Weights: Wires That Nobody Built"
description: "Two layers never touch, yet one hears the other. Multiply two weight matrices and you see the hidden wire between them, without running the model."
part: 1.4
covers: "Virtual Weights, Subspaces and Residual Stream Bandwidth"
date: 2026-10-12
tags: [interpretability, transformers, residual-stream, circuits]
---

Layer 1 writes a note. Layer 3 acts on it. No wire in the code joins them, and layer 2 sits in between. So how can you know, from the weights alone, whether layer 3 listens to layer 1?

The answer is one matrix product. It also shows the limits of this way of talking. All layers share one channel, and that channel is narrow.

The channel is the **residual stream**: one vector for each token, which every layer reads and adds to. [It is a plain sum](circuits-the-stream-is-a-sum.md) of everything written so far, and this page needs only that fact.

## Virtual weights {§Virtual Weights}

> [!PAPER] · Virtual Weights
> [![The paper's figure of layers reading and writing the residual stream, and virtual weights such as W_I^3 W_O^1](/img/papers/circuits/p1-virtual-weights-fig.png)](/img/papers/circuits/p1-virtual-weights-fig.png)
>
> **What it says:** each layer reads with $$W_{\mathrm{I}}$$ and writes with $$W_{\mathrm{O}}$$. Because both are linear, one can think of direct connections between any two layers, "by multiplying out their interactions through the residual stream". Products such as $$W_{\mathrm{I}}^2W_{\mathrm{O}}^1$$ are **"virtual weights"** that connect two layers directly.
>
> **What it means:**
>
> Think of two people who never meet but share a mailbox. One drops letters in through one slot, and the other reads them through another slot. What the reader gets from the writer depends on the two slots together. The virtual weight is those two slots, multiplied into one matrix.
>
> The product acts like a wire from the earlier layer to the later one, though no such wire exists in the code. It also skips layers: $$W_{\mathrm{I}}^3W_{\mathrm{O}}^1$$ connects layer 1 to layer 3, even with layer 2 in between.
>
> So we can find which layers talk to which by multiplying two weight matrices, without running the model. The derivation below shows where the product comes from.

### Reading and writing, as equations

Give every layer two matrices:

- An **input matrix** $$W_{\mathrm{I}}$$ reads from the stream: the layer's input is $$W_{\mathrm{I}} x$$. Its shape is $$d_\text{in}\times d_\text{model}$$.
- An **output matrix** $$W_{\mathrm{O}}$$ writes to the stream: the layer adds $$W_{\mathrm{O}} a$$, where $$a$$ is what the layer computed. Its shape is $$d_\text{model}\times d_\text{out}$$.

(A head has three input matrices, $$W_{\mathrm{Q}}$$, $$W_{\mathrm{K}}$$ and $$W_{\mathrm{V}}$$. Here they are all "input weights". [Inside one head](part-2-one-attention-head.md) they have different jobs.)

> [!DEFINITION] Projection (reading with a matrix)
> Multiplying the stream by a short, wide matrix, such as $$W_{\mathrm{V}}$$ (64 × 512), keeps only some parts of the stream. It drops all that the matrix does not "look at". The paper calls this reading "by performing a linear projection".

### Derivation: where virtual weights come from

A small number at the top right is the number of the layer, not a power: $$W_{\mathrm{I}}^2$$ is the input matrix of layer 2.

Let layer 1 write $$W_{\mathrm{O}}^1a^1$$ into the stream. Later, layer 2 reads the stream. The stream is a sum, so the stream it reads contains layer 1's output as one term:

$$
\begin{aligned}
x={}&x_0+W_{\mathrm{O}}^1a^1\\
&+\text{(everything else written}\\
&\quad\text{before layer 2)}
\end{aligned}
$$

Layer 2 multiplies this by its input matrix. Matrix multiplication spreads over a sum, so:

$$
\begin{aligned}
W_{\mathrm{I}}^2x={}&W_{\mathrm{I}}^2x_0\\
&+\big(W_{\mathrm{I}}^2W_{\mathrm{O}}^1\big)\,a^1\\
&+W_{\mathrm{I}}^2(\text{everything else})
\end{aligned}
$$

Look at the middle term: what layer 2 receives **from layer 1** is $$a^1$$ times one matrix, $$W_{\mathrm{I}}^2W_{\mathrm{O}}^1$$. It acts like a direct wire from layer 1 to layer 2, though no such wire exists in the code. The paper calls it a **virtual weight**.

$$
W_\text{virtual}^{1\to2}=W_{\mathrm{I}}^2\,W_{\mathrm{O}}^1
$$

Its shape is (input size of layer 2 × 512) times (512 × output size of layer 1). That gives (input size of layer 2 × output size of layer 1). The 512-wide stream drops out of the shape. What is left connects layer 1's outputs straight to layer 2's inputs.

> [!DEFINITION] Virtual weight
> A virtual weight is the product $$W_{\mathrm{I}}^\text{later}W_{\mathrm{O}}^\text{earlier}$$ of a later layer's read matrix and an earlier layer's write matrix. It describes how strongly, and in which way, the later layer reads what the earlier one wrote. It is "virtual" because it is not stored anywhere in the model; it is computed from two real matrices.

**Toy example.** One writer and two readers on our 3-dimensional stream. The writer has $$W_{\mathrm{O}}=(0,0,1)^\top$$: it writes its single number into dimension 3. It sends $$a=0.7$$.

Reader A has $$W_{\mathrm{I}}=(0,0,2)$$: it reads dimension 3. Reader B has $$W_{\mathrm{I}}=(1,0,0)$$: it reads dimension 1. The virtual weight of reader A is

$$
\begin{aligned}
W_{\mathrm{I}}^A W_{\mathrm{O}}&=(0,0,2)\cdot(0,0,1)^\top\\
&=2
\end{aligned}
$$

The virtual weight of reader B is

$$
\begin{aligned}
W_{\mathrm{I}}^B W_{\mathrm{O}}&=(1,0,0)\cdot(0,0,1)^\top\\
&=0
\end{aligned}
$$

Reader A receives $$2\times0.7=1.4$$. Reader B receives 0: the virtual weight says these two layers never talk, without running anything.

<figure class="fig"><svg viewBox="0 0 760 400" role="img" aria-label="A residual stream with three dimensions drawn as three lanes. A writer with W_O = (0, 0, 1) adds 0.7 into dimension 3. Reader A with W_I = (0, 0, 2) reads dimension 3 and gets 1.4: their virtual weight is 2. Reader B with W_I = (1, 0, 0) reads dimension 1 and gets 0: their virtual weight is 0."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="24.0" text-anchor="start">A writer and two readers, connected only through the stream</text><rect class="box" x="150" y="117" width="460" height="26" rx="13"/><text class="t-tick" x="140.0" y="134.0" text-anchor="end">dimension 1</text><rect class="box" x="150" y="157" width="460" height="26" rx="13"/><text class="t-tick" x="140.0" y="174.0" text-anchor="end">dimension 2</text><rect class="box-3" x="150" y="197" width="460" height="26" rx="13"/><text class="t-tick" x="140.0" y="214.0" text-anchor="end">dimension 3</text><text class="t-muted" x="150.0" y="100.0" text-anchor="start">residual stream (3 numbers) →</text><rect class="box" x="450.0" y="50.0" width="220.0" height="30.0" rx="6"/><text class="t-tick" x="560.0" y="69.5" text-anchor="middle">reader B: W<tspan baseline-shift="sub" style="font-size:72%">I</tspan> = [1, 0, 0]</text><line class="edge" x1="560.0" y1="117.0" x2="560.0" y2="82.0" marker-end="url(#ah)"/><text class="t-tick" x="548.0" y="106.0" text-anchor="end">reads dim 1: gets 0</text><rect class="box-2" x="200.0" y="270.0" width="200.0" height="30.0" rx="6"/><text class="t-tick" x="300.0" y="289.5" text-anchor="middle">writer: W<tspan baseline-shift="sub" style="font-size:72%">O</tspan> = [0, 0, 1]ᵀ</text><line class="edge" x1="300.0" y1="268.0" x2="300.0" y2="225.0" marker-end="url(#ah)"/><text class="t-tick" x="310.0" y="252.0" text-anchor="start">adds 0.7 to dim 3</text><text class="t-tick" x="300.0" y="320.0" text-anchor="middle">sends a = 0.7</text><rect class="box-1" x="450.0" y="270.0" width="220.0" height="30.0" rx="6"/><text class="t-tick" x="560.0" y="289.5" text-anchor="middle">reader A: W<tspan baseline-shift="sub" style="font-size:72%">I</tspan> = [0, 0, 2]</text><line class="edge" x1="560.0" y1="225.0" x2="560.0" y2="268.0" marker-end="url(#ah)"/><text class="t-note" x="570.0" y="252.0" text-anchor="start">reads 2 × 0.7 = 1.4</text><text class="t-tick" x="24.0" y="362.0" text-anchor="start">virtual weight, writer → A:  W<tspan baseline-shift="sub" style="font-size:72%">I</tspan> W<tspan baseline-shift="sub" style="font-size:72%">O</tspan> = [0, 0, 2] · [0, 0, 1]ᵀ = 2</text><text class="t-tick" x="24.0" y="386.0" text-anchor="start">virtual weight, writer → B:  W<tspan baseline-shift="sub" style="font-size:72%">I</tspan> W<tspan baseline-shift="sub" style="font-size:72%">O</tspan> = [1, 0, 0] · [0, 0, 1]ᵀ = 0   (they never talk)</text></svg><figcaption>This figure works out virtual weights by hand. The writer puts 0.7 into dimension 3. Reader A reads dimension 3 with weight 2 and gets 1.4, so its virtual weight with the writer is 2. Reader B reads only dimension 1 and gets nothing, so its virtual weight is 0.</figcaption></figure>

**Real model.** The code counts from 0, so the two layers are now called 0 and 1. In `attn-only-2l`, take head 0.0 (layer 0, head 0). In the paper's shapes it reads with $$W_{\mathrm{V}}$$ (64 × 512) and writes with $$W_{\mathrm{O}}$$ (512 × 64). A head in layer 1 reads with its own $$W_{\mathrm{V}}$$ (64 × 512). The virtual weight from a layer-0 head to a layer-1 head is therefore 64 × 64, much smaller than either matrix:

```python
V = model.W_V[1, h2].T @ model.W_O[0, h1].T    # paper's W_V (64 x 512) times paper's W_O (512 x 64)
```

```text
== 5. READING, WRITING AND VIRTUAL WEIGHTS (attn-only-2l, paper notation: W_V is d_head x d_model)
  head 0.0 reads with W_V (64, 512) and writes with W_O (512, 64)
  W_O W_V is (512, 512) = 262,144 numbers, but its rank is only 64
  virtual weight W_V(1.h2) W_O(0.h1): shape (64, 64), one for each of the 64 head pairs
  largest size (Frobenius norm): head 0.2 -> head 1.6: 5.41; smallest: head 0.0 -> head 1.5: 1.16
  (raw sizes are not yet a fair score of how much two heads talk; Part 5 normalises them)
  the embedding as a "layer 0 writer": W_E is (512, 48262); head 0.0 reading it: W_V W_E is (64, 48262)
```

The Frobenius norm in this log is the size of a matrix: square all its numbers, add them, and take the square root.

There are three things to see. First, each of the 64 pairs of heads has a 64 × 64 virtual weight. We show the one that the later head reads with $$W_{\mathrm{V}}$$. There are two more, through $$W_{\mathrm{Q}}$$ and $$W_{\mathrm{K}}$$.

Another page turns their sizes into [a fair score](circuits-which-heads-talk.md). Second, the embedding is a writer too: $$W_{\mathrm{V}} W_{\mathrm{E}}$$ says what head 0.0 reads about each of the 48,262 tokens. Third, a head's own write-after-read matrix $$W_{\mathrm{O}} W_{\mathrm{V}}$$ is 512 × 512 but has **rank** only 64. Everything passes through the head's 64 numbers.

> [!DEFINITION] Rank
> The rank of a matrix is the number of independent directions it can output. Take a 512 × 512 matrix built as (512 × 64) times (64 × 512). It can only output vectors from a 64-dimensional space, so its rank is at most 64. A matrix with a rank much smaller than its size is called **low-rank**.

## Subspaces and bandwidth {§Subspaces and Residual Stream Bandwidth}

> [!PAPER] · Subspaces and Residual Stream Bandwidth
> [![The paper's figure of subspaces of the residual stream: shared, disjoint, and deleting information](/img/papers/circuits/p1-subspaces-fig.png)](/img/papers/circuits/p1-subspaces-fig.png)
>
> **What it says:** the stream has hundreds of dimensions in small models and tens of thousands in big ones. So "layers can send different information to different layers by storing it in different subspaces". Layers interact only through shared subspaces. A layer can also **delete** information by reading a subspace and writing back the negative.
>
> **What it means:**
>
> Think of the stream as a road with 512 lanes. One layer writes in lanes 1 to 10, and a later layer reads lanes 1 to 10. Another pair of layers uses lanes 300 to 310. Both conversations share the road, but neither hears the other. In a real model the lanes are directions, not single dimensions, but the idea is the same.
>
> This is the toy again, in general form. Reader B did not hear the writer because they used different subspaces: the writer wrote dimension 3, and reader B read dimension 1. Their virtual weight was 0.
>
> Deleting uses the same lanes. A layer reads a subspace and writes back the negative, so the sum there becomes zero and the lane is free again.

> [!DEFINITION] Subspace
> Choose a few directions. All the vectors you can make by adding and scaling them form a subspace. It is a "flat" part of the whole space that passes through zero. In our toy, "dimension 3 only" is a 1-dimensional subspace. A head that writes through a 512 × 64 matrix can only write into a subspace of at most 64 dimensions.

Once a layer writes something, it stays "unless another layer actively deletes it". So the stream's dimensions act like **memory**, or **bandwidth**: a limited number of lanes every message must share.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tc_road"></div><figcaption>The residual stream as a road through three layers. A note stays in its lanes until a later layer reads it. Send one note, then two at the same time, then let layer 2 wipe the lanes by writing the negative.</figcaption></figure>

> [!DEFINITION] Bandwidth
> Bandwidth is how much information a channel can carry at once. For the residual stream, the bandwidth is its number of dimensions: 512 numbers per token in our small models.

> [!PAPER] · Subspaces and Residual Stream Bandwidth
> [![The paragraphs on residual stream bandwidth being in high demand, and memory management](/img/papers/circuits/p1-bandwidth.png)](/img/papers/circuits/p1-bandwidth.png)
>
> **What it says:** "we should expect residual stream bandwidth to be in very high demand". In the middle of a 50-layer model, about 100 times more neurons write before that point than the stream has dimensions. So some neurons and heads may do **"memory management"**, clearing dimensions by writing the negative of what they read.
>
> **What it means:**
>
> Imagine an office where 100 people share one small whiteboard. Space runs out fast. People write small, write over each other and wipe old notes. The paper expects the same in the middle of a big model.
>
> "Memory management" is the wiping. Some heads or neurons may exist only to read a subspace and write its negative, so that a later layer can reuse the space.
>
> A crowded board is hard to read by looking at it directly. That is why the paper studies virtual weights, the channels between layers, and not the stream itself. Below we count how crowded our own models are.

We counted the same numbers for our models. "Head outputs" is the number of heads times 64 (each head computes 64 numbers before writing); "MLP neurons" is 3,072 per layer in GPT-2 small.

<figure class="fig"><svg viewBox="0 0 760 270" role="img" aria-label="Bar chart. attn-only-2l: a residual stream of 512 dimensions and 1,024 head output dimensions. gpt2 small: a residual stream of 768 dimensions, 9,216 head output dimensions and 36,864 MLP neurons, 60 times more than the stream."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Many writers, one narrow stream (dimensions)</text><text class="t-note" x="24.0" y="71.0" text-anchor="start">attn-only-2l</text><text class="t-tick" x="240.0" y="73.0" text-anchor="end">residual stream</text><g class="mark"><title>attn-only-2l, residual stream: 512</title><rect class="s1" x="250" y="60" width="5.8" height="22" rx="3"/></g><text class="t-val" x="263.8" y="75.0" text-anchor="start">512</text><text class="t-tick" x="240.0" y="107.0" text-anchor="end">all head outputs</text><g class="mark"><title>attn-only-2l, all head outputs: 1,024</title><rect class="s2" x="250" y="94" width="11.6" height="22" rx="3"/></g><text class="t-val" x="269.6" y="109.0" text-anchor="start">1,024</text><text class="t-note" x="24.0" y="155.0" text-anchor="start">gpt2 (small)</text><text class="t-tick" x="240.0" y="157.0" text-anchor="end">residual stream</text><g class="mark"><title>gpt2 (small), residual stream: 768</title><rect class="s1" x="250" y="144" width="8.7" height="22" rx="3"/></g><text class="t-val" x="266.7" y="159.0" text-anchor="start">768</text><text class="t-tick" x="240.0" y="191.0" text-anchor="end">all head outputs</text><g class="mark"><title>gpt2 (small), all head outputs: 9,216</title><rect class="s2" x="250" y="178" width="104.6" height="22" rx="3"/></g><text class="t-val" x="362.6" y="193.0" text-anchor="start">9,216</text><text class="t-tick" x="240.0" y="225.0" text-anchor="end">all MLP neurons</text><g class="mark"><title>gpt2 (small), all MLP neurons: 36,864</title><rect class="s3" x="250" y="212" width="418.5" height="22" rx="3"/></g><text class="t-val" x="676.5" y="227.0" text-anchor="start">36,864</text><text class="t-tick" x="24.0" y="256.0" text-anchor="start">gpt2: 46,080 computed dimensions share 768 stream dimensions, 60 times more.</text></svg><figcaption>How many numbers are computed inside each model, against how wide its residual stream is. In attn-only-2l the 16 heads compute 1,024 numbers and share a 512-wide stream. In GPT-2 small, heads and MLP neurons compute 46,080 numbers and share a 768-wide stream: 60 times more.</figcaption></figure>

```text
== 6. BANDWIDTH
  attn-only-2l: residual stream 512 dims; heads write 1024 dims in total; MLP neurons 0; ratio 2.0x
  gpt2: residual stream 768 dims; heads write 9216 dims in total; MLP neurons 36864; ratio 60.0x
```

The toy model is mildly crowded (2 times). GPT-2 small, a real 12-layer model, is at 60 times. The paper's "100 times" counts in another way: only the MLP neurons before the middle of a 50-layer model, 25 × 4. Counted like that, GPT-2 small has 6 × 4 = 24 times.

The paper adds, in a footnote, that in models with a large $$d_\text{model}$$ the embedding sits mostly in "a relatively small fraction" of the dimensions. Our small model does not show this. We looked for the directions along which the token vectors differ most (this is called PCA). To keep 90% of their differences, our model needs 360 of 512 directions, and GPT-2 small needs 558 of 768.

The bandwidth paragraph also says the model is "somehow communicating in superposition". The paper only names the idea. It later got [its own paper](circuits-superposition.md).

> [!DEFINITION] Superposition
> Superposition means storing more separate pieces of information than a vector has dimensions. Each piece gets a direction that is almost, but not exactly, at right angles to the others. It saves space, at the cost of a little interference between pieces.

> [!TAKEAWAYS]
> - A layer reads with a matrix $$W_{\mathrm{I}}$$ and writes with a matrix $$W_{\mathrm{O}}$$.
> - The product $$W_{\mathrm{I}}^\text{later}W_{\mathrm{O}}^\text{earlier}$$ is a **virtual weight**: a direct wire between two layers, found without running the model.
> - If a later layer reads only directions at right angles to what an earlier layer writes, their virtual weight is 0. They never talk.
> - Between two heads of our model, each such wire is only 64 × 64.
> - The channel is crowded. GPT-2 small computes 60 times more numbers than its stream has dimensions.

## Check yourself

<details>
<summary>A virtual weight is computed from weights only. What does it not tell you?</summary>

How much is sent. It says how the later layer would read a message. The message itself, $$a^1$$, depends on the text.

</details>

<details>
<summary>How can a layer free some space in the stream?</summary>

It reads a subspace and writes back the negative. The sum there becomes zero, and a later layer can use the space.

</details>

<details>
<summary>Why is the virtual weight between two heads 64 × 64 and not 512 × 512?</summary>

The first matrix turns 64 numbers into 512, and the second turns 512 into 64. In the product, the 512 in the middle drops out.

</details>

**Try it yourself.** A writer has $$W_{\mathrm{O}}=(1,0,1)^\top$$ and a reader has $$W_{\mathrm{I}}=(3,5,-3)$$. Both use dimensions 1 and 3. Do they talk? (The virtual weight is $$3+0-3=0$$. They do not: sharing dimensions is not enough, the directions must match.)

Next: take all layers away, and [one table of word pairs is left](circuits-zero-layers-a-table-of-word-pairs.md). It is the first rule that the paper reads from real weights.

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Subspaces and Residual Stream Bandwidth" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

