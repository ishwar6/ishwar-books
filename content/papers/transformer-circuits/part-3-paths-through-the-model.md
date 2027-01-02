---
title: "A Model Is a Sum of Paths"
description: "Multiply out the brackets, as in school algebra, and a layered model turns into separate routes from words to predictions. We do it by hand on a toy with three words."
part: 3.1
covers: "One-Layer Attention-Only Transformers, The Path Expansion Trick"
date: 2026-10-17
tags: [interpretability, transformers, path-expansion, circuits, attention]
---

$$(1+2)\times(1+3)$$ is 12. You can add first and get $$3\times4$$. Or you can multiply out: $$1+2+3+6$$. Same answer, but the second way shows you **where each part came from**.

The paper's most useful idea is this trick, used on a transformer. A model is built in layers, and a layer is hard to read. Multiply out the brackets, and the same model becomes a sum of routes. Each route starts at words and ends at words, so a person can read it alone.

This page does the trick for a model with one layer, first in symbols and then with a pencil.

## The promise: a sum of simple functions {§Summary of Results}

> [!PAPER] · Summary of Results
> [![Two take-aways: attention-only models can be written as a sum of interpretable end-to-end functions, linear if one freezes the attention patterns; transformers have an enormous amount of linear structure](/img/papers/circuits/p3-takeaways.png)](/img/papers/circuits/p3-takeaways.png)
>
> **What it says:** "Attention-only models can be written as a sum of interpretable end-to-end functions mapping tokens to changes in logits." These functions "correspond to 'paths' through the model, and are linear if one freezes the attention patterns." Also: "Transformers have an enormous amount of linear structure", and one can learn a lot "by breaking apart sums and multiplying together chains of matrices".
>
> **What it means:**
>
> Think of a big river delta. Water from the mountain reaches the sea along many channels. You cannot see much by looking at the whole delta at once. But you can follow one channel from the source to the sea, measure its flow, and then add up the channels.
>
> The paper says that a small transformer is like that delta. The tokens are the source, and the logits are the sea. Each "path" is one channel through the layers. Each path is an "end-to-end function": it starts at the tokens and ends at the logits, so a person can read it in tokens.
>
> The second sentence names the tool. Most of a transformer is matrix multiplication and addition. Only the attention pattern is not. So if we hold the attention pattern fixed, everything left is linear algebra, and linear algebra can be taken apart.

"Freezes" and "linear" have [a page of their own](circuits-freeze-the-attention.md). First we need the paths.

## One layer: a bigram model plus skip-trigrams {§One-Layer Attention-Only Transformers}

The section on one-layer models opens with a claim, and then says what it will do with it.

> [!PAPER] · One-Layer Attention-Only Transformers
> [![The opening of the one-layer section: one-layer attention-only transformers are an ensemble of a bigram model and several skip-trigram models; the goal is to convert raw weights into interpretable tables](/img/papers/circuits/p3-claim.png)](/img/papers/circuits/p3-claim.png)
>
> **What it says:** a one-layer attention-only transformer is "an ensemble of a bigram model and several 'skip-trigram' models". They change the probabilities of sequences "A… BC". Each head can "selectively attend from the present token ('B') to a previous token ('A')". It copies information that changes the probability of the next token ("C"). The goal is to "convert the raw weights of a transformer into interpretable tables".
>
> **What it means:**
>
> Think of a panel of judges who each give a score, and the scores are added. One judge only looks at the current word. That is [the bigram model](circuits-zero-layers-a-table-of-word-pairs.md): "after Barack, say Obama". Each other judge is a head. A head looks back at one earlier word and then votes for some next words.
>
> The phrase "A… BC" is the pattern a head can learn. "A" is an earlier token, "B" is the current token, and "C" is the next token. The dots mean that any number of tokens can sit between A and B. Take *"I like green tea, so I drink green"*. Here A is " tea", B is the last " green", and C is " tea" again.
>
> The last sentence is the real promise. The paper does not only want to describe the model. It wants tables that you can read straight from the weights, without running any text. Here we build the sum that holds those tables. Then we can [read them](part-4-one-layer-models.md).

> [!DEFINITION] Skip-trigram
> A pattern of three tokens, written "A… BC". If token A appeared somewhere earlier and the current token is B, change the chance that the next token is C. A **trigram** is three tokens in a row; "skip" means that A does not have to be next to B. The paper borrows the name from "skip-gram", a classic word-embedding method.

> [!DEFINITION] Ensemble
> A group of models whose outputs are combined into one answer, here by adding their logits. Each member of the ensemble can be studied alone, and the final answer is their sum.

"Ensemble" is a strong word. It says that the one-layer model is nothing more than its members, added together. To check this, we need to write the model in a form where the sum is visible. That form is the **path expansion**.

## The model as a product {§The Path Expansion Trick}

Before the trick, the paper writes the one-layer model again, in three lines. Two matrices stand at the ends. The **embedding** $$W_{\mathrm{E}}$$ turns a token into a vector. The **unembedding** $$W_{\mathrm{U}}$$ turns a vector into one score (a **logit**) for each possible next token.

> [!PAPER] · The Path Expansion Trick
> [![The one-layer model as three equations: the token embedding x0 = W_E t, each attention head is run and added to the residual stream, x1 = x0 + sum of h(x0), and the logits T(t) = W_U x1; then the remark that the transformer can be written as a product of three terms](/img/papers/circuits/p3-recall.png)](/img/papers/circuits/p3-recall.png)
>
> **What it says:** a one-layer attention-only transformer is "a token embedding, followed by an attention layer" and "finally an unembedding". In equations: $$x_0=W_{\mathrm{E}}\,t$$, then $$x_1=x_0+\sum_{h\in H}h(x_0)$$, then $$T(t)=W_{\mathrm{U}}\,x_1$$. With [tensor notation](circuits-a-head-moves-information.md), the model is "a product of three terms".
>
> **What it means:**
>
> Read the figure from the bottom up, like the model runs. The tokens become vectors. Every head reads those vectors and adds its output. The unembedding turns the result into logits. These are [the equations of every transformer](circuits-the-model-in-four-equations.md), with only one layer.
>
> The plus sign in the middle is important. The heads do not replace the stream; they add to it. The original $$x_0$$ is still there in $$x_1$$. This is the residual stream at work, and it is the reason why we get more than one path.
>
> "A product of three terms" means one factor for each stage: embed, attend, unembed. The next figure of the paper writes the three factors out.

Here $$t$$ is the whole prompt as one table. It has one one-hot vector for each position: all zeros, with a single 1 at the place of the token. So $$x_0$$ and $$x_1$$ are tables too, with one stream vector for each position. Each head works on the whole table, because it reads across positions.

> [!PAPER] · The Path Expansion Trick
> [![The product of three terms: T = (Id ⊗ W_U) · (Id + sum over heads of A^h ⊗ W_OV^h) · (Id ⊗ W_E), where A^h is the masked softmax of t^T W_E^T W_QK^h W_E t](/img/papers/circuits/p3-product.png)](/img/papers/circuits/p3-product.png)
>
> **What it says:** $$T=(\text{Id}\otimes W_{\mathrm{U}})\cdot\big(\text{Id}+\sum_{h\in H_1}A^h\otimes W_{\mathrm{OV}}^h\big)\cdot(\text{Id}\otimes W_{\mathrm{E}})$$. The unembedding "maps residual stream vectors to logits". The attention layer adds the result of each head. The embedding "maps tokens to residual stream vectors". The pattern is $$A^h=\text{softmax}^*(t^\top W_{\mathrm{E}}^\top W_{\mathrm{QK}}^h W_{\mathrm{E}}\,t)$$.
>
> **What it means:**
>
> Each factor is one stage of the model, written as a map from tables to tables. The right factor embeds every token. The middle factor runs the attention layer. The left factor unembeds every position. A product of maps means "do the right one first, then the next".
>
> A word on the notation. $$\text{Id}\otimes W$$ means "apply $$W$$ to each position, and do not mix positions". $$A^h\otimes W_{\mathrm{OV}}^h$$ is one whole head: the pattern mixes positions, and $$W_{\mathrm{OV}}^h$$ changes each vector. The lone $$\text{Id}$$ in the middle is the plus sign of the residual stream: "keep what was there".
>
> The second line says where the pattern comes from. It is the masked softmax of scores, and each score multiplies two tokens through $$W_{\mathrm{E}}^\top W_{\mathrm{QK}}^h W_{\mathrm{E}}$$. That is the head's [QK circuit](circuits-qk-and-ov-read-as-words.md). So the pattern depends on the tokens too, which is the only non-linear part of the model.

> [!DEFINITION] Identity map (Id)
> The map that changes nothing: $$\text{Id}\,x=x$$. On the left side of $$\otimes$$ it means "do not mix positions"; on the right side it means "do not change the vectors". In a sum like $$\text{Id}+\sum_h(\dots)$$, it stands for the original stream that passes through the layer unchanged.

### Check the product on the real model

Is this product really the model? We computed it by hand, stage by stage, on `attn-only-1l`. The prompt is *"I like green tea, so I drink green"*, and we look at all ten positions:

```python
x0  = E + P                                                     # (Id ⊗ W_E) t, plus the position embedding
mid = x0 + sum(A[h] @ (x0 / s1[:, None]) @ OV[h] for h in range(8)) + bias_O   # (Id + Σ_h A^h ⊗ W_OV^h) x0
prod = (mid / sf[:, None]) @ W_U + b_U                          # (Id ⊗ W_U) x1
```

```text
== 1. THE ONE-LAYER MODEL AS A PRODUCT OF THREE TERMS (attn-only-1l)
  prompt: ['<|BOS|>', 'I', ' like', ' green', ' tea', ',', ' so', ' I', ' drink', ' green']  (10 tokens); the model predicts ' tea' next
  embed -> (Id + sum of 8 heads) -> unembed, by hand at all 10 positions: |by hand - model logits| max = 2.6e-05
  layer-norm scales at the last position: before attention 0.238, before the unembedding 0.493
```

The largest difference over all 48,262 logits at all ten positions is 0.000026, which is rounding noise. Three things in the code are not in the paper's formula. The real model adds a **position embedding** `P` to each token's vector. It has **biases** (`bias_O`, `b_U`). And it has a leftover of **layer norm**, which divides each vector by a scale (`s1`, `sf`).

We read the layer-norm scales from the real run and then hold them fixed. With fixed scales, a division is just a multiplication by a number, so it fits inside the product. The scales at the last position are 0.238 and 0.493. The paper's equations leave layer norm out, so they do not show this step.

## Expand the product {§The Path Expansion Trick}

Now comes the trick. It is the oldest move in algebra: multiply out the brackets.

Take a product of two sums of numbers, $$(1+2)\times(1+3)$$. You can add first and then multiply: $$3\times4=12$$. Or you can multiply every part of the first bracket by every part of the second and add the results: $$1+2+3+2\times3=12$$. The answer is the same. The second way keeps a record of **where each part of the answer came from**.

> [!DEFINITION] Distributive law (expanding a product)
> For numbers and for matrices, $$a\,(b+c)=ab+ac$$ and $$(b+c)\,a=ba+ca$$. Applied again and again, a product of sums becomes a sum of products: one product for each way to pick one part from every bracket.

> [!PAPER] · The Path Expansion Trick
> [![The key trick: expand the product into a sum where every term is an end-to-end path, T = Id ⊗ W_U W_E plus the sum over heads of A^h ⊗ (W_U W_OV^h W_E), with the direct path term and the attention head terms labelled](/img/papers/circuits/p3-expand.png)](/img/papers/circuits/p3-expand.png)
>
> **What it says:** "Our key trick is to simply expand the product." This turns a product, "where every term corresponds to a layer", into "a sum where every term corresponds to an end-to-end path": $$T=\text{Id}\otimes W_{\mathrm{U}} W_{\mathrm{E}}+\sum_{h\in H}A^h\otimes(W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}})$$. Each term is "tractable to understand, can be reasoned about independently, and additively combine[s] to create model behavior".
>
> **What it means:**
>
> Before the trick, the model is a pipeline: every token passes through every stage. After the trick, it is a set of separate routes. The direct path goes from the token straight to the logits. Each head term goes from the tokens, through one head, to the logits.
>
> The key change is in what each piece means. A layer is hard to read, because its input and output are 512-number vectors. A path starts at tokens and ends at logits, so it is a table from tokens to tokens. A person can read that.
>
> The last claim has three parts. "Tractable": each term is a product of known matrices. "Independently": we can compute one term without the others. "Additively": the terms add up to the model. We [check this](circuits-the-paths-of-a-real-model.md) on a real one.

### The derivation

The middle factor is a sum of nine parts: $$\text{Id}$$ and one term per head. The outer factors have one part each. So the expansion has $$1\times9\times1=9$$ products. Take the first one, with $$\text{Id}$$ from the middle:

$$
\begin{aligned}
&(\text{Id}\otimes W_{\mathrm{U}})\cdot\text{Id}\cdot(\text{Id}\otimes W_{\mathrm{E}})\\
&=(\text{Id}\cdot\text{Id})\otimes(W_{\mathrm{U}} W_{\mathrm{E}})\\
&=\text{Id}\otimes W_{\mathrm{U}} W_{\mathrm{E}}
\end{aligned}
$$

The middle $$\text{Id}$$ changes nothing, so it disappears. The second line is the **mixed-product property**: $$(A\otimes B)(C\otimes D)=(AC)\otimes(BD)$$. The left sides of the two factors multiply, and the right sides multiply. Now take one head $$h$$ from the middle:

$$
\begin{aligned}
&(\text{Id}\otimes W_{\mathrm{U}})(A^h\otimes W_{\mathrm{OV}}^h)(\text{Id}\otimes W_{\mathrm{E}})\\
&=(\text{Id}\,A^h\,\text{Id})\otimes(W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}})\\
&=A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}
\end{aligned}
$$

The same rule puts everything that acts on positions on the left of $$\otimes$$ and everything that acts on vectors on the right. On the left, only the pattern $$A^h$$ is left. On the right, the chain of matrices runs from the token to the logits. Add the nine products, and you get the paper's sum.

Read each symbol once more. $$\text{Id}\otimes W_{\mathrm{U}} W_{\mathrm{E}}$$ is the **direct path**: no mixing of positions, and the table of word pairs $$W_{\mathrm{U}} W_{\mathrm{E}}$$. $$A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$ is the **head term** of head $$h$$. The pattern $$A^h$$ says which positions are read. The table $$W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$ says what reading each token does to the logits. That table is the head's OV circuit.

> [!DEFINITION] Path term
> One term of the expanded model. It follows one route from the input tokens to the logits: the direct route, or a route through one head (later, through two heads). Each path term is a function from tokens to logit changes, and the logits are the sum of all path terms.

### A toy you can check by hand

Our toy model has three tokens, a, b and c, a stream of 2 numbers and one head. The embedding puts a at $$(1,0)$$, b at $$(0,1)$$ and c at $$(1,1)$$. The unembedding reads the logit of a from number 1 and the logit of b from number 2, and c always gets 0. The head swaps the two numbers. On the text "a b", position 2 reads both tokens, half each.

<figure class="fig"><svg viewBox="0 0 760 336" role="img" aria-label="A toy one-layer model with tokens a, b, c on the text "a b", at position 2. Left, the product: the embedding gives (0, 1), the head adds (0.5, 0.5) so the stream is (0.5, 1.5), and the unembedding gives logits (0.5, 1.5, 0). Right, the sum of paths: the direct path gives (0, 1, 0), the head term gives (0.5, 0.5, 0), and their sum is (0.5, 1.5, 0), the same."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">A toy model on the text "a b": the product and the sum of paths give the same logits</text><text class="t-note" x="24.0" y="62.0" text-anchor="start">The product: layer after layer (position 2)</text><rect class="box" x="24.0" y="80.0" width="150.0" height="30.0" rx="6"/><text class="t-tick" x="99.0" y="99.5" text-anchor="middle">x0 = W<tspan baseline-shift="sub" style="font-size:72%">E</tspan> t</text><rect class="s1" x="190.0" y="81.0" width="42" height="28" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="211.0" y="100.0" text-anchor="middle">0</text><rect class="s1" x="236.0" y="81.0" width="42" height="28" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="257.0" y="100.0" text-anchor="middle">1</text><line class="edge" x1="99.0" y1="114.0" x2="99.0" y2="142.0" marker-end="url(#ah)"/><rect class="box" x="24.0" y="146.0" width="150.0" height="30.0" rx="6"/><text class="t-tick" x="99.0" y="165.5" text-anchor="middle">x1 = x0 + head</text><rect class="s1" x="190.0" y="147.0" width="42" height="28" rx="4" style="fill-opacity:0.28"/><text class="t-val" x="211.0" y="166.0" text-anchor="middle">0.5</text><rect class="s1" x="236.0" y="147.0" width="42" height="28" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="257.0" y="166.0" text-anchor="middle">1.5</text><line class="edge" x1="99.0" y1="180.0" x2="99.0" y2="208.0" marker-end="url(#ah)"/><rect class="box-3" x="24.0" y="212.0" width="150.0" height="30.0" rx="6"/><text class="t-tick" x="99.0" y="231.5" text-anchor="middle">logits = W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> x1</text><rect class="s3" x="190.0" y="213.0" width="42" height="28" rx="4" style="fill-opacity:0.28"/><text class="t-val" x="211.0" y="232.0" text-anchor="middle">0.5</text><rect class="s3" x="236.0" y="213.0" width="42" height="28" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="257.0" y="232.0" text-anchor="middle">1.5</text><rect class="s3" x="282.0" y="213.0" width="42" height="28" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="303.0" y="232.0" text-anchor="middle">0</text><text class="t-muted" x="24.0" y="300.0" text-anchor="start">the head at position 2 reads a and b, half each,</text><text class="t-muted" x="24.0" y="318.0" text-anchor="start">and swaps their numbers: (0.5, 0.5)</text><text class="t-note" x="400.0" y="62.0" text-anchor="start">The sum: one term per end-to-end path</text><rect class="box-1" x="400.0" y="80.0" width="170.0" height="30.0" rx="6"/><text class="t-tick" x="485.0" y="99.5" text-anchor="middle">direct: W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> W<tspan baseline-shift="sub" style="font-size:72%">E</tspan> t</text><rect class="s1" x="586.0" y="81.0" width="42" height="28" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="607.0" y="100.0" text-anchor="middle">0</text><rect class="s1" x="632.0" y="81.0" width="42" height="28" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="653.0" y="100.0" text-anchor="middle">1</text><rect class="s1" x="678.0" y="81.0" width="42" height="28" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="699.0" y="100.0" text-anchor="middle">0</text><text class="t-muted" x="400.0" y="132.0" text-anchor="start">the current token b, straight to the logits</text><rect class="box-2" x="400.0" y="150.0" width="170.0" height="30.0" rx="6"/><text class="t-tick" x="485.0" y="169.5" text-anchor="middle">head: A ⊗ W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> W<tspan baseline-shift="sub" style="font-size:72%">OV</tspan> W<tspan baseline-shift="sub" style="font-size:72%">E</tspan></text><rect class="s2" x="586.0" y="151.0" width="42" height="28" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="607.0" y="170.0" text-anchor="middle">0.5</text><rect class="s2" x="632.0" y="151.0" width="42" height="28" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="653.0" y="170.0" text-anchor="middle">0.5</text><rect class="s2" x="678.0" y="151.0" width="42" height="28" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="699.0" y="170.0" text-anchor="middle">0</text><text class="t-muted" x="400.0" y="202.0" text-anchor="start">0.5 × column a + 0.5 × column b of the OV table</text><line class="axis" x1="400.0" y1="222.0" x2="730.0" y2="222.0"/><rect class="box-3" x="400.0" y="236.0" width="170.0" height="30.0" rx="6"/><text class="t-tick" x="485.0" y="255.5" text-anchor="middle">sum</text><rect class="s3" x="586.0" y="237.0" width="42" height="28" rx="4" style="fill-opacity:0.28"/><text class="t-val" x="607.0" y="256.0" text-anchor="middle">0.5</text><rect class="s3" x="632.0" y="237.0" width="42" height="28" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="653.0" y="256.0" text-anchor="middle">1.5</text><rect class="s3" x="678.0" y="237.0" width="42" height="28" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="699.0" y="256.0" text-anchor="middle">0</text><text class="t-muted" x="400.0" y="290.0" text-anchor="start">the same logits as the product</text><text class="t-tick" x="400.0" y="318.0" text-anchor="start">columns of each vector: logit of a, of b, of c</text></svg><figcaption>The toy model on the text "a b", at position 2. Left, the product, layer after layer: the embedding gives (0, 1), the head adds (0.5, 0.5), so the stream is (0.5, 1.5), and the unembedding gives the logits (0.5, 1.5, 0). Right, the sum of paths: the direct path gives (0, 1, 0) and the head term gives (0.5, 0.5, 0). Their sum is the same (0.5, 1.5, 0).</figcaption></figure>

Work the head term out by hand. The OV table $$W_{\mathrm{U}} W_{\mathrm{OV}} W_{\mathrm{E}}$$ has one column per source token. Reading a gives $$(0,1,0)$$, because the head swaps $$(1,0)$$ to $$(0,1)$$, which is the logit of b. Reading b gives $$(1,0,0)$$. Position 2 takes half of each column: $$0.5\times(0,1,0)+0.5\times(1,0,0)=(0.5,0.5,0)$$. The script prints the same numbers:

```text
  W_U W_OV W_E (OV circuit, column = source token)     = [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
  direct path term = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];  head term = [[0.0, 1.0, 0.0], [0.5, 0.5, 0.0]];  sum = [[1.0, 1.0, 0.0], [0.5, 1.5, 0.0]]
  as one 6 x 6 matrix (Id (x) W_U W_E + A (x) W_U W_OV W_E) times the flattened tokens [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]: [1.0, 1.0, 0.0, 0.5, 1.5, 0.0]
```

The last line writes the whole toy model, with $$A$$ fixed, as one 6 × 6 matrix. It acts on the two one-hot tokens laid end to end. With $$A$$ fixed, the model really is one matrix times the tokens.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tc_routes"></div><figcaption>The toy model as separate routes from the tokens to the logits. Send the votes along the direct path, then through the head, then along both. The stacked bars are the logits of the whole model, (0.5, 1.5, 0).</figcaption></figure>

> [!TAKEAWAYS]
> - A one-layer model is a product of three maps: embed, attend, unembed.
> - The attention layer is a bracket with nine parts: "keep what was there", and one part for each of eight heads.
> - Multiply out, and you get nine paths: $$\text{Id}\otimes W_{\mathrm{U}} W_{\mathrm{E}}+\sum_h A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$.
> - The first is the **direct path**, a table of word pairs. Each other path goes through one head.
> - The product, computed by hand on a real model, gave its logits with an error of 0.000026.

## Check yourself

<details>
<summary>Why is there an “Id” in the middle bracket?</summary>

It is the plus sign of the residual stream. The heads add to the stream, and the old stream is still there. Without $$\text{Id}$$, there would be no direct path.

</details>

<details>
<summary>Why is a path easier to read than a layer?</summary>

A layer goes from vectors to vectors. A path goes from tokens to logits, so it is a table with a word on each side.

</details>

<details>
<summary>Is the expansion an approximation?</summary>

No. It is the same model, multiplied out. Nothing is dropped.

</details>

**Try it yourself.** In the toy, use the text "b b". Both tokens are $$(0,1)$$, and position 2 reads each of them with weight 0.5. Compute the direct path, the head term and their sum for position 2.

(Direct: $$(0,1,0)$$. Head: $$(1,0,0)$$. Sum: $$(1,1,0)$$.)

Next: we multiply out a real model and ask [which path said "tea"](circuits-the-paths-of-a-real-model.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "The Path Expansion Trick" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

