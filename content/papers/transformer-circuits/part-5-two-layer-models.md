---
title: "What a Second Layer Adds"
description: "One clerk writes a note, the next clerk reads it and acts. With a second layer, attention heads can do the same in three ways. We multiply out the whole model and count its 81 paths."
part: 5.1
covers: "Two-Layer Attention-Only Transformers, Three Kinds of Composition, Path Expansion of Logits"
date: 2026-10-17
tags: [interpretability, transformers, attention, composition, virtual-heads, circuits]
---

Two clerks share a desk. The first one writes notes on a board: "parcel 4 came after parcel 3". The second reads the board before doing their own job. Now the second clerk can answer a question that no single parcel answers: "what came after parcel 3?"

A transformer with one layer is a room full of first clerks. Nobody reads anybody's notes. Add a second layer, and the heads can work together. The paper's most interesting results begin here.

How can one head use the work of another? There are three ways. This page shows them, and then writes the whole two-layer model as a sum of paths.

The real model here is `attn-only-2l`: two layers of attention, eight heads per layer, and nothing else. We run it on 3,072 tokens of ordinary English text from WikiText.

A warning about numbers: the paper's formulas call the two layers 1 and 2. Our code, and head names such as 1.6, call the same layers 0 and 1. So head 1.6 sits in the second layer.

## Why depth matters {§Two-Layer Attention-Only Transformers}

> [!PAPER] · Two-Layer Attention-Only Transformers
> [![The opening of the two-layer section: depth allows composition, composition of attention heads is the key difference between one-layer and two-layer attention-only transformers, and two-layer models become more like a computer program running an algorithm](/img/papers/circuits/p5-intro.png)](/img/papers/circuits/p5-intro.png)
>
> **What it says:** one intuition for the power of deep models is that "depth allows composition". "Composition of attention heads is the key difference between one-layer and two-layer attention-only transformers". Without it, a second layer would only add more heads for skip-trigrams. With it, two-layer models become "much more like a computer program running an algorithm" than look-up tables.
>
> **What it means:**
>
> Think of two clerks at one desk. The first clerk writes notes on a shared board. The second clerk reads the board before doing their own job. The second clerk can now do things that neither clerk could do alone, because the first one prepared the ground.
>
> In a one-layer model, every head reads only the token embeddings. [That gives](part-4-one-layer-models.md) a bigram table and a set of skip-trigrams, such as "keep … in mind". A skip-trigram is a rule of the form "if token A appears earlier and the current token is B, raise C". All of it is a fixed table that you can read from the weights.
>
> In a two-layer model, a head in the second layer reads a stream that the first layer has already changed. So what it sees is no longer a plain token. It can be "the token that came after the word I saw before". Rules about such derived facts are what turn a table into a small algorithm.

> [!DEFINITION] Composition
> Two heads **compose** when a head in a later layer reads something that a head in an earlier layer wrote into the residual stream. The later head then works on information that no single token holds.

## Three kinds of composition {§Three Kinds of Composition}

Every head reads the stream through three matrices and writes back through one. So there are three places where a later head can pick up an earlier head's work.

> [!PAPER] · Three Kinds of Composition
> [![The paragraph recalling that heads read in subspaces chosen by W_Q, W_K and W_V and write to a subspace chosen by W_O, and that heads operate on small subspaces and can easily avoid significant interaction](/img/papers/circuits/p5-small-subspaces.png)](/img/papers/circuits/p5-small-subspaces.png)
>
> **What it says:** every head reads subspaces of the residual stream chosen by $$W_{\mathrm{Q}}$$, $$W_{\mathrm{K}}$$ and $$W_{\mathrm{V}}$$, and writes to a subspace chosen by $$W_{\mathrm{O}}$$. Head vectors are much smaller than the stream: $$d_\text{head}/d_\text{model}$$ is around 1/10 to 1/100. So "attention heads operate on small subspaces and can easily avoid significant interaction".
>
> **What it means:**
>
> Picture the stream as a wide whiteboard and each head as a person who only reads a narrow strip of it. A strip is narrow, and the board is wide. Two people can work all day on different strips and never see each other's writing.
>
> So composition is not automatic. A later head only composes with an earlier head if its strip overlaps the strip that the earlier head writes. Training decides whether that happens. In our model $$d_\text{head}/d_\text{model}=64/512=0.125$$, which is a little above the paper's range.

> [!PAPER] · Three Kinds of Composition
> [![The list of the three kinds of composition, Q-, K- and V-Composition, each where W_Q, W_K or W_V reads in a subspace affected by a previous head, and the paragraph saying that Q- and K-Composition affect the attention pattern while V-Composition affects what is moved](/img/papers/circuits/p5-three-kinds.png)](/img/papers/circuits/p5-three-kinds.png)
>
> **What it says:** there are three options. In **Q-composition**, $$W_{\mathrm{Q}}$$ reads a subspace affected by a previous head. In **K-composition**, $$W_{\mathrm{K}}$$ does, and in **V-composition**, $$W_{\mathrm{V}}$$ does. Q- and K-composition "both affect the attention pattern". V-composition affects what a head moves, and creates "virtual attention heads". "Composing movement of information with movement of information gives movement of information."
>
> **What it means:**
>
> A head does two jobs. Its QK circuit decides **where** to look, and its OV circuit decides **what** to carry. Q- and K-composition change the "where" job. V-composition changes the "what" job.
>
> Think of a post office. In Q-composition, a note on the parcel changes which address the clerk looks for. In K-composition, a note on each house changes which house matches. In V-composition, the clerk carries a parcel that another clerk already carried once.
>
> The last kind is the simplest. A parcel moved twice is still a moved parcel. Two V-composed heads act like one new head that moves information in one step. Q- and K-composition are richer, because a changed "where" can make attention patterns that no single head could make.

<figure class="fig"><svg viewBox="0 0 760 410" role="img" aria-label="A diagram of the residual stream as a vertical band. A layer-0 head reads the stream and writes its output back into it. A layer-1 head reads the stream three times: through W_Q for its queries, W_K for its keys and W_V for its values. If W_Q reads what the layer-0 head wrote, that is Q-composition; if W_K does, K-composition; if W_V does, V-composition."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">A layer-0 head writes into the stream. A layer-1 head can read that write in three places.</text><rect class="box" x="70.0" y="50.0" width="34.0" height="300.0" rx="8"/><text class="t-tick" x="87.0" y="370.0" text-anchor="middle">stream</text><rect class="box-1" x="150.0" y="270.0" width="170.0" height="44.0" rx="8"/><text class="t-note" x="235.0" y="297.0" text-anchor="middle">layer-0 head h₁</text><line class="edge" x1="104.0" y1="300.0" x2="148.0" y2="300.0" marker-end="url(#ah)"/><line class="path" x1="320.0" y1="292.0" x2="340.0" y2="292.0"/><line class="path" x1="340.0" y1="292.0" x2="340.0" y2="236.0"/><line class="path" x1="340.0" y1="236.0" x2="110.0" y2="236.0" marker-end="url(#ah-on)"/><text class="t-tick" x="350.0" y="268.0" text-anchor="start">writes W<tspan baseline-shift="sub" style="font-size:72%">OV</tspan> of h₁</text><rect class="box" x="470.0" y="60.0" width="260.0" height="160.0" rx="10"/><text class="t-note" x="600.0" y="82.0" text-anchor="middle">layer-1 head h₂</text><rect class="s1" x="484" y="104" width="96" height="28" rx="5" style="fill-opacity:0.35"/><text class="t-tick" x="532.0" y="123.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">Q</tspan>: query</text><line class="edge" x1="104.0" y1="118.0" x2="482.0" y2="118.0" marker-end="url(#ah)"/><text class="t-tick" x="588.0" y="123.0" text-anchor="start">Q-composition</text><rect class="s2" x="484" y="142" width="96" height="28" rx="5" style="fill-opacity:0.35"/><text class="t-tick" x="532.0" y="161.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">K</tspan>: key</text><line class="edge" x1="104.0" y1="156.0" x2="482.0" y2="156.0" marker-end="url(#ah)"/><text class="t-tick" x="588.0" y="161.0" text-anchor="start">K-composition</text><rect class="s3" x="484" y="180" width="96" height="28" rx="5" style="fill-opacity:0.35"/><text class="t-tick" x="532.0" y="199.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">V</tspan>: value</text><line class="edge" x1="104.0" y1="194.0" x2="482.0" y2="194.0" marker-end="url(#ah)"/><text class="t-tick" x="588.0" y="199.0" text-anchor="start">V-composition</text><text class="t-muted" x="140.0" y="392.0" text-anchor="start">Q and K change the attention pattern of h₂. V changes what h₂ moves: h₂ then acts like a new head.</text></svg><figcaption>Three kinds of composition. A layer-0 head writes into the stream. A layer-1 head reads the stream through W_Q, W_K and W_V. If its W_Q reads the layer-0 head's output, that is Q-composition; if its W_K does, K-composition; if its W_V does, V-composition.</figcaption></figure>

## The logits as a sum of paths {§Path Expansion of Logits}

> [!PAPER] · Path Expansion of Logits
> [![The paragraph asking how the logits are computed and saying that we write a product where every term is a layer and expand it into a sum where every term is an end-to-end path through the model](/img/papers/circuits/p5-logits-intro.png)](/img/papers/circuits/p5-logits-intro.png)
>
> **What it says:** the most basic question is "how are the logits computed?". As for the one-layer model, the paper writes the model as a product with one factor per layer. Then it expands the product into a sum "where every term is an end-to-end path through the model".
>
> **What it means:**
>
> Think of a river with two weirs. Water can flow straight past both weirs, or it can be diverted at the first, at the second, or at both. Every drop at the sea took one of these four routes. Count the drops on each route, and you know where the water came from.
>
> The model works the same way. Each layer either lets the stream pass or adds a head's output. The path expansion lists every route from the input tokens to the logits, so each route can be studied alone. We did this [for one layer](part-3-paths-through-the-model.md). Now there are two.

Here is the paper's whole equation, with its picture of each term:

> [!PAPER] · Path Expansion of Logits
> [![The paper's equation: T equals Id tensor W_U times (Id plus the sum of layer-2 heads) times (Id plus the sum of layer-1 heads) times Id tensor W_E, which expands into the direct path, the individual head terms and the virtual attention head terms, each with a small diagram](/img/papers/circuits/p5-fig-logits.png)](/img/papers/circuits/p5-fig-logits.png)
>
> **What it says:** the whole model $$T$$ is a product of four factors: the unembedding, layer 2, layer 1 and the embedding. Each layer is $$\text{Id}$$ plus the sum of its heads. The product expands into three groups. The "direct path" term contributes to bigram statistics. Then come the "individual attention head" terms, and the "virtual attention head" terms, which "correspond to V-composition".
>
> **What it means:**
>
> Read the top line from right to left, the way the data flows. First the embedding $$W_{\mathrm{E}}$$. Then layer 1, where the stream either passes ($$\text{Id}$$) or goes through one of its heads. Then layer 2, with the same choice. Finally the unembedding $$W_{\mathrm{U}}$$.
>
> The bottom line is the same thing multiplied out. Each term is one route. The small diagrams show which boxes each route passes through: no head, one head, or one head in each layer.

### The derivation

The expansion is the same algebra as $$(1+a)(1+b)=1+a+b+ab$$, with matrices. Write $$H_1$$ for the heads of the first layer and $$H_2$$ for the second. One head is $$A^h\otimes W_{\mathrm{OV}}^h$$. [Its attention pattern](circuits-a-head-moves-information.md) $$A^h$$ mixes tokens, and $$W_{\mathrm{OV}}^h=W_{\mathrm{O}}^hW_{\mathrm{V}}^h$$ acts inside each token. A layer adds its heads to the stream, so a layer is $$\text{Id}+\sum_h A^h\otimes W_{\mathrm{OV}}^h$$.

So the whole model is:

$$
\begin{aligned}
T={}&(\text{Id}\otimes W_{\mathrm{U}})\\
&\cdot\Big(\text{Id}+\sum_{h\in H_2}A^h\otimes W_{\mathrm{OV}}^h\Big)\\
&\cdot\Big(\text{Id}+\sum_{h\in H_1}A^h\otimes W_{\mathrm{OV}}^h\Big)\\
&\cdot(\text{Id}\otimes W_{\mathrm{E}})
\end{aligned}
$$

Multiply the two middle brackets out. You get four groups: $$\text{Id}\cdot\text{Id}$$, layer-2 heads times $$\text{Id}$$, $$\text{Id}$$ times layer-1 heads, and layer-2 heads times layer-1 heads. The mixed-product rule, $$(A\otimes B)(C\otimes D)=(AC)\otimes(BD)$$, turns each product of two heads into one term:

$$
\begin{aligned}
&(A^{h_2}\otimes W_{\mathrm{OV}}^{h_2})(A^{h_1}\otimes W_{\mathrm{OV}}^{h_1})\\
&=(A^{h_2}A^{h_1})\otimes(W_{\mathrm{OV}}^{h_2}W_{\mathrm{OV}}^{h_1})
\end{aligned}
$$

Now attach $$\text{Id}\otimes W_{\mathrm{U}}$$ on the left and $$\text{Id}\otimes W_{\mathrm{E}}$$ on the right, and use the same rule once more. The result is the paper's bottom line:

$$
\begin{aligned}
T={}&\text{Id}\otimes W_{\mathrm{U}}W_{\mathrm{E}}\\
&+\sum_{h\in H_1\cup H_2}A^h\otimes\big(W_{\mathrm{U}}W_{\mathrm{OV}}^hW_{\mathrm{E}}\big)\\
&+\sum_{h_2\in H_2}\sum_{h_1\in H_1}(A^{h_2}A^{h_1})\\
&\qquad\otimes\big(W_{\mathrm{U}}W_{\mathrm{OV}}^{h_2}W_{\mathrm{OV}}^{h_1}W_{\mathrm{E}}\big)
\end{aligned}
$$

Read it group by group. The first line is the **direct path**: embed a token and unembed it at once, which is [the table of word pairs](circuits-zero-layers-a-table-of-word-pairs.md). The second line has one term per head, in either layer, that reads the embeddings directly. These are the same skip-trigram terms as in the one-layer model. The last two lines hold one term for every pair of a layer-2 head and a layer-1 head. In each, the layer-1 head moves information, and then the layer-2 head moves the result again.

> [!DEFINITION] Order of a term
> The number of heads a path goes through. The direct path has order 0. A single-head term has order 1. A virtual-head term, through one head in each layer, has order 2.

**A toy example.** Take a stream of one number per token and three tokens, $$x_0=(1,2,3)$$. Each layer has one head. In layer 1, each token reads the token before it (token 1 reads itself), and the OV "matrix" is the number $$w_1=0.5$$. In layer 2, token 2 reads tokens 1 and 2 half each, the others read themselves, and $$w_2=2$$.

<figure class="fig"><svg viewBox="0 0 760 330" role="img" aria-label="A table with three columns, one per token. Direct path x0 = (1, 2, 3). Head 1 alone: (0.5, 0.5, 1). Head 2 alone, reading x0: (2, 3, 6). Virtual head, head 2 reading what head 1 wrote: (1, 1, 2). Their sum is (4.5, 6.5, 12), exactly the two-layer output x2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Two layers, one head each, a 1-number stream: the output is a sum of four paths</text><text class="t-tick" x="330.0" y="60.0" text-anchor="middle">token 1</text><text class="t-tick" x="400.0" y="60.0" text-anchor="middle">token 2</text><text class="t-tick" x="470.0" y="60.0" text-anchor="middle">token 3</text><text class="t-tick" x="280.0" y="93.0" text-anchor="end">direct path: x₀</text><rect class="s1" x="300.0" y="74.0" width="66" height="30" rx="4" style="fill-opacity:0.28"/><text class="t-val" x="333.0" y="93.0" text-anchor="middle">1</text><rect class="s1" x="370.0" y="74.0" width="66" height="30" rx="4" style="fill-opacity:0.47"/><text class="t-val" x="403.0" y="93.0" text-anchor="middle">2</text><rect class="s1" x="440.0" y="74.0" width="66" height="30" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="473.0" y="93.0" text-anchor="middle">3</text><text class="t-tick" x="280.0" y="131.0" text-anchor="end">head 1: w₁ A₁ x₀</text><rect class="s2" x="300.0" y="112.0" width="66" height="30" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="333.0" y="131.0" text-anchor="middle">0.5</text><rect class="s2" x="370.0" y="112.0" width="66" height="30" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="403.0" y="131.0" text-anchor="middle">0.5</text><rect class="s2" x="440.0" y="112.0" width="66" height="30" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="473.0" y="131.0" text-anchor="middle">1</text><text class="t-tick" x="280.0" y="169.0" text-anchor="end">head 2: w₂ A₂ x₀</text><rect class="s3" x="300.0" y="150.0" width="66" height="30" rx="4" style="fill-opacity:0.28"/><text class="t-val" x="333.0" y="169.0" text-anchor="middle">2</text><rect class="s3" x="370.0" y="150.0" width="66" height="30" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="403.0" y="169.0" text-anchor="middle">3</text><rect class="s3" x="440.0" y="150.0" width="66" height="30" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="473.0" y="169.0" text-anchor="middle">6</text><text class="t-tick" x="280.0" y="207.0" text-anchor="end">virtual head: w₂ w₁ A₂A₁ x₀</text><rect class="s2" x="300.0" y="188.0" width="66" height="30" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="333.0" y="207.0" text-anchor="middle">1</text><rect class="s2" x="370.0" y="188.0" width="66" height="30" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="403.0" y="207.0" text-anchor="middle">1</text><rect class="s2" x="440.0" y="188.0" width="66" height="30" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="473.0" y="207.0" text-anchor="middle">2</text><text class="t-tick t-strong" x="280.0" y="257.0" text-anchor="end">sum of the four</text><rect class="s1" x="300.0" y="238.0" width="66" height="30" rx="4" style="fill-opacity:0.31"/><text class="t-val" x="333.0" y="257.0" text-anchor="middle">4.5</text><rect class="s1" x="370.0" y="238.0" width="66" height="30" rx="4" style="fill-opacity:0.40"/><text class="t-val" x="403.0" y="257.0" text-anchor="middle">6.5</text><rect class="s1" x="440.0" y="238.0" width="66" height="30" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="473.0" y="257.0" text-anchor="middle">12</text><text class="t-tick t-strong" x="280.0" y="295.0" text-anchor="end">the model: x₂</text><rect class="s1" x="300.0" y="276.0" width="66" height="30" rx="4" style="fill-opacity:0.31"/><text class="t-val" x="333.0" y="295.0" text-anchor="middle">4.5</text><rect class="s1" x="370.0" y="276.0" width="66" height="30" rx="4" style="fill-opacity:0.40"/><text class="t-val" x="403.0" y="295.0" text-anchor="middle">6.5</text><rect class="s1" x="440.0" y="276.0" width="66" height="30" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="473.0" y="295.0" text-anchor="middle">12</text><line class="axis" x1="110.0" y1="230.0" x2="520.0" y2="230.0"/><text class="t-muted" x="540.0" y="92.0" text-anchor="start">x₀ = (1, 2, 3), w₁ = 0.5, w₂ = 2</text><text class="t-muted" x="540.0" y="112.0" text-anchor="start">A₁: each token reads the one before</text><text class="t-muted" x="540.0" y="132.0" text-anchor="start">(token 1 reads itself)</text><text class="t-muted" x="540.0" y="152.0" text-anchor="start">A₂: token 2 reads tokens 1 and 2</text><text class="t-muted" x="540.0" y="172.0" text-anchor="start">half each; others read themselves</text></svg><figcaption>The toy path expansion. The direct path is (1, 2, 3). Head 1 alone adds (0.5, 0.5, 1). Head 2 alone, reading the embeddings, adds (2, 3, 6). The virtual head, head 2 reading what head 1 wrote, adds (1, 1, 2). The four rows add up to (4.5, 6.5, 12), exactly the two-layer output.</figcaption></figure>

Run the model the normal way first. After layer 1, $$x_1=x_0+w_1A_1x_0=(1.5,2.5,4)$$. After layer 2, $$x_2=x_1+w_2A_2x_1=(4.5,6.5,12)$$. Now add the four paths. Token 3 gets $$3+1+6+2=12$$. The sum matches at every token, so no route was missed and none was counted twice.

**On the real model.** Our script does the same on `attn-only-2l`, with 3,072 tokens. It keeps the attention patterns and the layer-norm scales from a normal run, and holds them fixed. Then every step is a matrix product, so the expansion is exact. It builds the direct path, the 16 single-head terms and the 64 virtual-head terms, adds them, and compares with the model:

```python
o0 = [A0[:, h] @ (x0n @ W_V[0, h]) @ W_O[0, h] for h in range(8)]       # what each layer-0 head writes
virt[h2][h1] = A1[:, h2] @ (cen(o0[h1]) / s1 @ W_V[1, h2]) @ W_O[1, h2]  # layer-1 head h2 moving what h1 wrote
full = direct + sum(o0) + sum(o1_single) + sum(all virt)                # then centre, scale and unembed
```

```text
== 2. PATH EXPANSION OF THE LOGITS ON REAL TEXT (patterns and layer-norm scales frozen)
  stream before layer 1 rebuilt from the terms: max |diff| = 5.7e-06
  logits rebuilt as direct + 16 head terms + 64 virtual heads: max |diff| from the model = 4.2e-05 (logits range -18.2 .. 25.8)
```

The 81 terms rebuild every logit to within 0.00005, on logits that run from -18.2 to 25.8. So the expansion is not an approximation. It is the model, written another way.

Here each path starts from the token plus its position vector, and the biases go with the direct path. Another page [lists these parts separately](circuits-freeze-the-attention.md).

> [!PAPER] · Path Expansion of Logits
> [![The paragraph saying that the direct path term and individual head terms are identical to the one-layer model, the virtual attention head term corresponds to V-Composition, and virtual heads tend to not play a significant role in small two-layer models](/img/papers/circuits/p5-logit-terms.png)](/img/papers/circuits/p5-logit-terms.png)
>
> **What it says:** the direct path term and the individual head terms are "identical to the one-layer model". The "virtual attention head" term corresponds to V-composition. In practice, virtual heads "tend to not play a significant role in small two-layer models".
>
> **What it means:**
>
> This is a strong and useful claim. If it holds, the logits of a two-layer model look almost like those of a one-layer model. They are a bigram table plus a list of skip-trigram heads. Everything that we can read in one-layer models would still apply. We [test the claim](circuits-which-terms-matter.md) on our model.
>
> But notice what the logit equation hides. Each $$A^h$$ of a layer-2 head is treated as given. Where does that pattern come from? It comes from the second layer's QK circuit, and that is where Q- and K-composition live.

> [!TAKEAWAYS]
> - With a second layer, a head can read what an earlier head wrote. This is **composition**.
> - Q- and K-composition change **where** a head looks. V-composition changes **what** it carries.
> - The logits are a sum of paths: the direct path, one path for each head, and one for each pair of heads.
> - In our model that is $$1+16+64=81$$ paths. They rebuild every logit to within 0.00005.
> - The logit equation takes the patterns of the second layer as given. Q- and K-composition hide inside them.

## Check yourself

<details>
<summary>A later head's key matrix reads what an earlier head wrote. Which kind of composition is this?</summary>

K-composition. It changes where the later head looks.

</details>

<details>
<summary>Two heads sit in different layers. Do they always compose?</summary>

No. Each head reads and writes only a small part of the stream. If the parts do not overlap, the later head does not see the earlier one's note.

</details>

<details>
<summary>In the toy, what would be missing if we forgot the virtual head?</summary>

The path through both heads, $$(1,1,2)$$. The sum would be $$(3.5,5.5,10)$$ and not $$(4.5,6.5,12)$$.

</details>

**Try it yourself.** In the toy, set $$w_1=1$$ and keep $$w_2=2$$. Compute the four paths for token 3, and check them against the normal run. (Direct 3, head 1 gives 2, head 2 gives 6, both give 4. The sum is 15. The normal run gives $$x_1=5$$ and $$x_2=5+2\times5=15$$.)

Next: where do the second layer's patterns come from? We [multiply out the attention scores](circuits-attention-scores-as-paths.md) too.

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Path Expansion of Logits" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

