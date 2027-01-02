---
title: "A Model Is a Sum of Paths"
description: "Multiply out the brackets, as in school algebra, and a layered model turns into separate routes from words to predictions. We do it by hand on a toy with three words."
part: 3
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

{{FIG:p3_toy|The toy model on the text "a b", at position 2. Left, the product, layer after layer: the embedding gives (0, 1), the head adds (0.5, 0.5), so the stream is (0.5, 1.5), and the unembedding gives the logits (0.5, 1.5, 0). Right, the sum of paths: the direct path gives (0, 1, 0) and the head term gives (0.5, 0.5, 0). Their sum is the same (0.5, 1.5, 0).}}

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

<!--PAGE
slug: circuits-the-paths-of-a-real-model
title: "Which Path Said Tea?"
description: "A real model predicts " tea". We split that one score into twelve paths and find two strong reasons: a common phrase, and a head that looked back."
covers: "The Path Expansion Trick, Splitting Attention Head terms into Query-Key and Output-Value Circuits"
-->

*"I like green tea, so I drink green"*. Our one-layer model, `attn-only-1l`, says " tea" with probability 0.897. Why?

There could be two reasons. "Green tea" is a common phrase. And " tea" stood in the text a moment ago. A person can only guess which reason weighs more. Here we can measure it.

The tool is the [path expansion](part-3-paths-through-the-model.md). It writes the model as a sum. One **direct path** $$W_{\mathrm{U}} W_{\mathrm{E}}$$ goes from the present word straight to the output. One path $$A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$ goes through each head $$h$$. In a head's path, the pattern $$A^h$$ says which words are read. The table $$W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$, the head's OV circuit, says what reading each word does to the scores.

## The paths of the real model

At the last position, the one that predicts " tea", we computed every path term over all 48,262 logits. Each head term is computed in tokens, as the formula says: the pattern of the head times the token columns of its OV table.

```python
terms['direct path (token)'] = (E[i] / sf[i]) @ W_U                                     # Id ⊗ W_U W_E
for h in range(8):
    terms[f'head 0.{h} (tokens)'] = (A[h, i] @ (E / s1[:, None]) @ OV[h] / sf[i]) @ W_U   # A^h ⊗ W_U W_OV^h W_E
```

```text
== 2. EXPAND THE PRODUCT: A SUM OF END-TO-END PATHS (logits at the last position, " green")
  12 terms: the direct path, 8 head terms (the paper's 9 terms), and 3 parts the paper leaves out
  |sum of the terms - model logits| max over all 48,262 logits = 2.1e-05
  term                        adds to logit of tea   tokens it pushes up most
  direct path (token)                       +5.501   ['ery', 'houses', 'belt', 'wich']
  head 0.0 (tokens)                         +1.321   [' moderation', 'avour', 'mented', ' replen']
  head 0.1 (tokens)                         -1.466   ['ated', 'ided', 'rices', 'istant']
  head 0.2 (tokens)                         +1.545   [' moderation', ' wouldn', ' gotta', '))))']
  head 0.3 (tokens)                         +5.465   [' tea', ' Tea', ' teac', ' brew']
  head 0.4 (tokens)                         +0.012   ['\n\n\n       ', '\n\n\n\n', '\n    ', '\n\n        ']
  head 0.5 (tokens)                         +1.146   ['MENT', 'MENTS', 'vent', ' WARRANTIES']
  head 0.6 (tokens)                         +0.317   [')],', '”).', ']),', '”)']
  head 0.7 (tokens)                         +3.353   [' vinegar', ' snacks', ' cigarettes', ' candles']
  direct path (position)                    +0.653   [' yang', '”),', '?”', '”).']
  heads (positions)                         -1.215   ['aliana', 'gmail', 'visors', 'vironments']
  biases b_O and b_U                        +3.495   [',', '.', ' and', ' in']
  sum                                      +20.128   (model logit of " tea": 20.128)
```

{{FIG:p3_terms|How much each path of attn-only-1l adds to the logit of "tea" at the last "green". The direct path adds +5.501 and head 0.3 adds +5.465; head 0.7 adds +3.353 and the biases +3.495; head 0.1 takes away 1.466. The first nine rows are the paper's terms, and all twelve add up to 20.128, the model's real logit.}}

The twelve terms add up to the model's logits. The largest error over all 48,262 logits is 0.000021. So the expansion is not an approximation. It is the model, written another way.

Now the table can be read. Two paths carry most of the vote for " tea". The **direct path** adds +5.501, and **head 0.3** adds +5.465. Head 0.7 adds +3.353, and head 0.1 votes against with −1.466. The other heads add a little.

The last three rows are parts that the paper leaves out of its equations: the position embedding and the biases. They bring in no information of the kind "this word was in the text". One of them is not fully blind to the words, though. The row "heads (positions)" uses the attention patterns, and these do depend on the words.

### The direct path {§The Path Expansion Trick}

> [!PAPER] · The Path Expansion Trick
> [![The direct path term Id ⊗ W_U W_E also occurred in the zero-layer transformer; it doesn't move information between positions, so it can only contribute to bigram statistics and fills gaps other terms don't handle](/img/papers/circuits/p3-direct.png)](/img/papers/circuits/p3-direct.png)
>
> **What it says:** the direct path term, $$\text{Id}\otimes W_{\mathrm{U}} W_{\mathrm{E}}$$, "also occurred when we looked at the zero-layer transformer". "Because it doesn't move information between positions", "the only thing it can contribute to is the bigram statistics". It will "fill in missing gaps that other terms don't handle".
>
> **What it means:**
>
> The $$\text{Id}$$ on the left of $$\otimes$$ says it all. The direct path at position $$i$$ only sees the token at position $$i$$. It is [the zero-layer model](circuits-zero-layers-a-table-of-word-pairs.md), still sitting inside the one-layer model.
>
> A path that sees one token can only store "after this token, that token is likely". So it can only hold bigrams. And because the heads also predict some bigrams, the direct path does not hold the full bigram table. It holds what is left: the bigrams that the heads do not already cover.
>
> This is how the terms share work. No term is told what to do. Training shapes all of them together, and each one ends up with the part of the job that suits its shape.

Look at the top tokens of the direct path at the last " green": "ery", "houses", "belt" and "wich". These pieces complete "greenery", "greenhouses", "greenbelt" and "Greenwich". That is bigram knowledge in its purest form: it only needs the current token.

But the direct path also adds +5.501 to " tea". "Green tea" is a common phrase, so " tea" after " green" is a good bigram too. Head 0.3 adds a second, separate reason of the same size: "tea" appeared earlier in this text. Other heads and the biases add smaller votes.

### The head terms {§Splitting Attention Head terms into Query-Key and Output-Value Circuits}

The paper then starts from one head term and asks what it means.

> [!PAPER] · Splitting Attention Head terms into Query-Key and Output-Value Circuits
> [![For each attention head h we have a term A^h ⊗ (W_U W_OV^h W_E) where A^h = softmax(t^T W_E^T W_QK^h W_E t); how can we map these terms to model behavior, and why these particular products of matrices](/img/papers/circuits/p3-head-term.png)](/img/papers/circuits/p3-head-term.png)
>
> **What it says:** "For each attention head $$h$$ we have a term $$A^h\otimes(W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}})$$ where $$A^h=\text{softmax}(t^\top\cdot W_{\mathrm{E}}^\top W_{\mathrm{QK}}^h W_{\mathrm{E}}\cdot t)$$." Then two questions: "How can we map these terms to model behavior?" and "why do we get these particular products of matrices on our equations?"
>
> **What it means:**
>
> The head term has two halves, and each half comes from a chain of matrices. Both chains begin with $$W_{\mathrm{E}}$$, because both begin at tokens. The OV chain ends with $$W_{\mathrm{U}}$$, because it ends at logits. The QK chain ends with a token on each side, because a score compares two tokens.
>
> That is the answer to "why these products". Each product is a path traced through the model, from where the information enters to where it is used. The two tables have names: [the QK circuit and the OV circuit](circuits-qk-and-ov-read-as-words.md).
>
> The first question, about behaviour, gets its answer with [skip-trigrams](part-4-one-layer-models.md). Here we do one smaller step: we take one real head term apart into its tokens.

What does $$A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$ do at one position $$i$$? Apply it to the prompt $$t$$, and read row $$i$$. The result is a sum over the source positions $$j$$:

$$
\big[(A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}})\,t\big]_i=\sum_{j\le i}A^h_{ij}\,\big(W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}\big)\,t_j
$$

Read it left to right. The head term at position $$i$$ is a weighted sum. Each source position $$j$$ gives one column of the OV table: the column of its own token $$t_j$$. The weight of that column is $$A^h_{ij}$$, how much position $$i$$ reads position $$j$$.

A tiny case: a position reads two tokens, a and b, with weights 0.5 and 0.5. Then its head term is half of column a plus half of column b. Here is the real head 0.3 at the last " green", for the logit of " tea":

```text
== 3. ONE HEAD TERM IN TOKENS: A^h (x) W_U W_OV^h W_E (head 0.3, destination = last " green")
  each source token j adds  A[last, j] x (column t_j of the OV circuit)  to the logits; its effect on " tea":
    j=0 '<|BOS|>'  weight 0.366 x column value  -0.456 = -0.167
    j=1 'I'        weight 0.003 x column value  +3.673 = +0.011
    j=2 ' like'    weight 0.001 x column value  -6.281 = -0.008
    j=3 ' green'   weight 0.013 x column value  +6.110 = +0.077
    j=4 ' tea'     weight 0.370 x column value +12.150 = +4.497
    j=5 ','        weight 0.087 x column value  +0.040 = +0.003
    j=6 ' so'      weight 0.001 x column value  +2.496 = +0.001
    j=7 ' I'       weight 0.002 x column value  +1.022 = +0.002
    j=8 ' drink'   weight 0.147 x column value  +6.649 = +0.979
    j=9 ' green'   weight 0.011 x column value  +6.281 = +0.070
  sum = +5.465  (term "head 0.3 (tokens)" above: +5.465)
```

{{FIG:p3_head3|Head 0.3 at the last "green", taken apart by source token. For each token: the attention weight, the value of that token's OV column in the row for "tea", and their product. "Tea" has weight 0.370 and column value +12.15, so it adds +4.497. "Drink" adds +0.979 and BOS takes away 0.167. The total, +5.465, is the head 0.3 term.}}

Most of the head's vote, 82%, comes from one source: " tea" at position 4. " drink" gives most of the rest. Its column has the value +12.15 in the row for " tea", the largest of all ten sources. This is copying: reading " tea" pushes up " tea". The weight 0.370 decides how much of that column arrives.

The two rows for " green" have different column values, +6.110 and +6.281. The token is the same, but the layer-norm scales of the two positions differ a little, because their position embeddings differ. Our columns include the scales. In the paper's equations, which leave out layer norm, the two columns are equal.

### Where and what, once more

The paper then explains why the two halves of the head term can be thought about apart.

> [!PAPER] · Splitting Attention Head terms into Query-Key and Output-Value Circuits
> [![The attention pattern is a function of both the source and destination token, but once a destination token has decided how much to attend to a source token, the effect on the output is solely a function of that source token](/img/papers/circuits/p3-separable.png)](/img/papers/circuits/p3-separable.png)
>
> **What it says:** the attention pattern depends on both the source and the destination token. But once the weight is set, the effect on the output "is solely a function of that source token". If several destinations read the same source by the same amount, "the source token will have the same effect on the logits". A footnote adds that, technically, the pattern depends on "all possible source tokens from the start to the destination token", because the softmax normalises.
>
> **What it means:**
>
> Think of a radio. The volume knob depends on who is listening and what they want. But the song on the station does not depend on the listener. Two people with the knob at the same level hear exactly the same song.
>
> In the head, the knob is the weight $$A^h_{ij}$$, and the song is the OV column of the source token. Look at the formula: the column $$(W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}})\,t_j$$ contains only $$t_j$$. Nothing about position $$i$$ enters it. Only the weight knows about the destination.
>
> The footnote is a fair warning. The weight on one source is not decided by that source alone. The softmax divides by a sum over all sources, so a change anywhere in the row moves every weight. We test this next.

We changed one token of the prompt, " drink", to " want", and looked at the last row of head 0.3 again:

```text
== 5. ONE ROW OF THE PATTERN DEPENDS ON EVERY SOURCE TOKEN (softmax), head 0.3, last row
  before: "I like green tea, so I drink green"   weight on " tea" 0.370, on BOS 0.366, on token 8 ' drink' 0.147
  after : "I like green tea, so I want green"   weight on " tea" 0.434, on BOS 0.429, on token 8 ' want' 0.000
  the raw score of " tea" is the same in both runs: 2.929 and 2.929
```

{{FIG:p3_row|The last row of head 0.3's pattern, before and after one token changes. Before, BOS and "tea" each get about 0.37 and "drink" gets 0.15. After "drink" becomes "want", the head gives "want" no weight, and BOS and "tea" rise to 0.43 each. The score of "tea" did not change, but the softmax shares out the weight that "want" left free.}}

The score between the last " green" and " tea" did not change: 2.929 in both runs. Only the token at position 8 changed. Yet the weight on " tea" rose from 0.370 to 0.434. The new token " want" took no weight, and the softmax gave its share to the others. This is what the footnote means: the QK circuit gives each pair a score, but the weight of a pair depends on the whole row.

> [!TAKEAWAYS]
> - The twelve terms add up to the real score of " tea", 20.128.
> - Two paths carry most of it. The direct path adds 5.501, and head 0.3 adds 5.465.
> - The direct path sees one word only. After " green" it also pushes up "ery", "houses" and "wich".
> - A head's vote is **weight times column**. Reading " tea" gave $$0.370\times12.15$$, about 4.5.
> - One weight depends on the whole row. Changing " drink" to " want" raised the weight of " tea" from 0.370 to 0.434.

## Check yourself

<details>
<summary>Head 0.1 gives −1.466 to " tea". Is the head broken?</summary>

Not for that reason. Each head pushes many words up and down for all kinds of texts. Only the sum has to be right.

</details>

<details>
<summary>Why did the weight of " tea" rise when another word changed?</summary>

The softmax shares out a total of 1. The new word took almost nothing, so its share went to the others. The score of " tea" itself stayed at 2.929.

</details>

<details>
<summary>What would be left of the model if all heads gave nothing?</summary>

The direct path, the position part and the biases. Word by word, it would be a table of word pairs.

</details>

**Try it yourself.** From the table of head 0.3, suppose the weight on " tea" were 0.5 in place of 0.370, and all else stayed the same. How much would this one source add? ($$0.5\times12.15=6.075$$.)

Next: the paths are simple, except for one piece, the pattern. So [let us freeze it](circuits-freeze-the-attention.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Splitting Attention Head terms into Query-Key and Output-Value Circuits" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

<!--PAGE
slug: circuits-freeze-the-attention
title: "Freeze the Attention, and the Rest Is Linear"
description: "Run the model twice. Keep the attention from the first run, change the words in the second. Now every change in the output is one weight times one difference, and a two-layer model opens up too."
covers: "OV and QK Independence (The Freezing Attention Patterns Trick), Path Expansion of Logits"
-->

Swap one word in a prompt, " tea" for " coffee". Two things change at once. The heads move other information, and they also look at other places. How can you study one without the other?

The paper's answer is a trick: record where the heads look, and play the recording back. This page tests the trick on a real model. Then it uses it to open a model with two layers.

[The path expansion](part-3-paths-through-the-model.md) writes a model as a sum of paths. The path through head $$h$$ is $$A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$. The **attention pattern** $$A^h$$ says how much each word reads each other word. The matrices say what is moved. The pattern comes from a softmax of the words. It is the only part that is not linear.

## Freezing the attention patterns {§OV and QK Independence (The Freezing Attention Patterns Trick)}

> [!PAPER] · OV and QK Independence (The Freezing Attention Patterns Trick)
> [![The freezing trick: imagine running the model twice; the first time collect the attention patterns, which only depend on the QK circuit; the second time replace them with the frozen patterns, which gives logits that are a linear function of the tokens](/img/papers/circuits/p3-freeze.png)](/img/papers/circuits/p3-freeze.png)
>
> **What it says:** the OV and QK circuits are each "functions we can understand (linear or bilinear functions operating on matrices we understand)". But "is it really principled to think about them independently?" The paper suggests to "imagine running the model twice". The first run collects the attention patterns, and "this only depends on the QK circuit". The second run replaces the patterns with the "frozen" ones. "This gives you a function where the logits are a linear function of the tokens!"
>
> **What it means:**
>
> Think of a factory with a sorting machine and a painting machine. The sorter decides which parts go to which station, and it is hard to predict. The painter is simple: twice the paint in, twice the colour out. To study the painter, you film the sorter once. Then you replay the film and feed in new parts.
>
> The sorter is the QK circuit, and its film is the attention pattern. Once the pattern is recorded, it is a fixed table of numbers. Every path term becomes "a fixed table times the tokens". A sum of such terms is linear in the tokens.
>
> The trick answers the question in the box. Thinking about OV and QK apart is principled, because it is exact once the pattern is fixed. The QK circuit decides the pattern, and the OV circuit does everything else.

> [!DEFINITION] Frozen attention pattern
> An attention pattern recorded in one run of the model and then reused, unchanged, in a second run. In the second run the heads do not compute their patterns from the input; they use the recorded ones. The second run is not the real model, but it equals the real model on the input that made the patterns.

What does "linear in the tokens" promise? A **linear map** keeps sums and scales. The output for $$a+b$$ is the output for $$a$$ plus the output for $$b$$. The output for $$2a$$ is twice the output for $$a$$.

A toy shows it. It has three tokens (a, b, c) and one head, and position 2 reads both positions with weight 0.5. We keep $$A$$ fixed and swap the first token from a to c:

```text
== C. FREEZING THE PATTERN
  "c b" with A frozen: logits [[2.0, 2.0, 0.0], [1.0, 1.5, 0.0]]; change at position 2 = [0.5, 0.0, 0.0]
  A[2,1] x (OV column c - OV column a) = 0.5 x ([1.0, 1.0, 0.0] - [0.0, 1.0, 0.0]) = [0.5, 0.0, 0.0]
  linear: T("a b" + "c b") = [3.0, 3.0, 0.0, 1.5, 3.0, 0.0];  T("a b") + T("c b") = [3.0, 3.0, 0.0, 1.5, 3.0, 0.0]
```

The change at position 2 is exactly the weight, 0.5, times the difference between two OV columns. You can check it with a pencil: column c is $$(1,1,0)$$, column a is $$(0,1,0)$$, so the change is $$(0.5,0,0)$$.

### The test on the real model

On `attn-only-1l` we froze the patterns of all eight heads, recorded on *"I like green tea, so I drink green"*. We also froze the layer-norm scales, because they too depend on the text. Then we fed in token embeddings that are not real text: the sum of two prompts, and twice one prompt.

We call $$g(t)$$ the part of the logits that depends on the tokens. It is the logits for $$t$$ minus the logits with every token embedding set to zero. The zero run keeps the positions and biases, so subtracting it leaves only the token paths. Prompt $$a$$ is ours, and prompt $$b$$ is *"The cat sat on the mat and the dog"*, also ten tokens.

```python
frozen = {'blocks.0.attn.hook_pattern': ..., 'blocks.0.ln1.hook_scale': ..., 'ln_final.hook_scale': ...}  # from run 1
g = lambda e: run(e, freeze) - run(zero, freeze)        # run 2: replace the token embeddings, reuse the patterns
```

```text
== 4. FREEZE THE ATTENTION PATTERNS: THE LOGITS BECOME LINEAR IN THE TOKENS
  frozen    : g(a + b) vs g(a) + g(b): max diff 4.4e-05;  g(2a) vs 2 g(a): max diff 5.4e-05  (typical |g(a)| = 1.73)
  not frozen: g(a + b) vs g(a) + g(b): max diff 1.7e+01;  g(2a) vs 2 g(a): max diff 2.7e+01  (typical |g(a)| = 2.14)
```

{{FIG:p3_freeze|The freezing trick as two runs. Run 1 on real text records the pattern of every head; that run uses only the QK circuits. Run 2 feeds in any tokens and reuses the recorded patterns, so the logits become linear in the tokens. The test on attn-only-1l: with frozen patterns, g(a + b) and g(a) + g(b) differ by at most 0.000044; with patterns and scales computed again, by up to 17.}}

With frozen patterns, the largest error is 0.000044, while a typical logit part is 1.73. That is rounding noise: the frozen model is exactly linear. Without freezing, the error reaches 17 for sums and 27 for doubling, about as large as the biggest logits.

Two things changed in that row: the softmax of the patterns and the layer-norm scales were both computed again. We also tested them one at a time. With only the scales frozen, the errors are 20 and 35. With only the patterns frozen, they are 9 and 16. So both must be held fixed.

Now a more useful use of the trick. We swap one source token, " tea" at position 4, for " coffee", with the patterns frozen. The formula predicts the change at the last position: for each head, the weight on position 4 times the difference of two OV columns.

```text
  swap source token 4 " tea" -> " coffee", patterns and scales frozen, watch the last position:
    change of all logits = sum over heads of A[last, 4] x (OV column coffee - OV column tea): max diff 2.9e-05
    frozen run: logit of " tea" changes by -2.361, logit of " coffee" by +2.739
    the real model on "I like green coffee, so I drink green" predicts: [(' coffee', 0.562), (' tea', 0.241), (' and', 0.015)]
```

The prediction from the OV columns matches the frozen run over all 48,262 logits, to 0.000029. The swap lowers " tea" by 2.361 and raises " coffee" by 2.739. So, with the reading fixed, what the heads move depends only on which token they read.

The real model, with its patterns free, agrees in direction: it now predicts " coffee" with probability 0.562, and " tea" falls to 0.241. The direct path still sees only " green", so its vote for " tea" is unchanged. That is one reason tea keeps some probability.

**What the frozen test cannot show.** A frozen run equals the real model only on the text that made the patterns. On new text the real patterns change, and the frozen answer can be wrong. We also froze the layer-norm scales; the real model computes them again. The trick is a tool for reading the OV side, not a replacement for the model.

## Two layers, in outline {§Path Expansion of Logits}

The trick does not stop at one layer. The paper applies it again to two layers.

> [!PAPER] · Path Expansion of Logits
> [![The two-layer model as a product of four factors, expanded into the direct path, the individual attention head terms of both layers, and the virtual attention head terms (A^h2 A^h1) ⊗ (W_U W_OV^h2 W_OV^h1 W_E)](/img/papers/circuits/p3-two-layer-fig.png)](/img/papers/circuits/p3-two-layer-fig.png)
>
> **What it says:** with two layers, $$T=(\text{Id}\otimes W_{\mathrm{U}})\big(\text{Id}+\sum_{h\in H_2}A^h\otimes W_{\mathrm{OV}}^h\big)\big(\text{Id}+\sum_{h\in H_1}A^h\otimes W_{\mathrm{OV}}^h\big)(\text{Id}\otimes W_{\mathrm{E}})$$. Expanded, it is the direct path, plus "individual attention head" terms for the heads of both layers, plus "virtual attention head" terms $$(A^{h_2}A^{h_1})\otimes(W_{\mathrm{U}} W_{\mathrm{OV}}^{h_2} W_{\mathrm{OV}}^{h_1} W_{\mathrm{E}})$$.
>
> **What it means:**
>
> Now there are two middle brackets, and each has a choice: pass through with $$\text{Id}$$, or go through one of its heads. Pass through both, and you get the direct path. Go through one head in either layer, and you get a single-head term, just like the one-layer model.
>
> The new kind of path goes through a head in layer 1 and then a head in layer 2. The mixed-product property multiplies the two patterns and the two OV matrices. The result looks like one head with pattern $$A^{h_2}A^{h_1}$$ and OV matrix $$W_{\mathrm{OV}}^{h_2}W_{\mathrm{OV}}^{h_1}$$. That is a **virtual head**.

Count the paths like the brackets in $$(1+2)(1+3)$$. Each middle bracket has $$1+8$$ parts, so there are $$9\times9=81$$ products. The toy script counts them for a few head numbers:

```text
== D. COUNTING PATHS
   8 heads per layer: one layer 9 terms; two layers 81 terms (1 + 16 + 64)
  12 heads per layer: one layer 13 terms; two layers 169 terms (1 + 24 + 144)
```

So the two-layer model has 1 direct path, 16 single-head terms and 64 virtual-head terms. The paper's numbering of layers starts at 1; TransformerLens names the same layers 0 and 1.

> [!PAPER] · Path Expansion of Logits
> [![Two of these terms, the direct path and the individual head terms, are identical to the one-layer model; the virtual attention head term corresponds to V-Composition, and virtual heads tend to not play a significant role in small two-layer models](/img/papers/circuits/p3-two-layer.png)](/img/papers/circuits/p3-two-layer.png)
>
> **What it says:** the direct path and the individual head terms "are identical to the one-layer model". The virtual attention head term "corresponds to V-Composition". Virtual heads are "conceptually very interesting", but in practice "they tend to not play a significant role in small two-layer models".
>
> **What it means:**
>
> The first sentence is the payoff of the method. Everything we learned to read on one layer can be read again on two layers, unchanged. Only the new terms need new tools.
>
> "V-composition" means that a head in layer 2 reads, as its value, something a head in layer 1 wrote. The information hops twice: from token A to token B, then from token B to token C. [Two other kinds](part-5-two-layer-models.md) of composition exist.
>
> The last sentence is a measured result of the paper, not a rule. We show [how the paper measures it](circuits-which-terms-matter.md).

> [!DEFINITION] Virtual attention head
> A path through one head of an early layer and then one head of a later layer. It acts like a single head with pattern $$A^{h_2}A^{h_1}$$ and OV matrix $$W_{\mathrm{OV}}^{h_2}W_{\mathrm{OV}}^{h_1}$$, although no such head exists in the weights.

There is one catch, and a footnote of the freezing section flags it. In models with more than one layer, the QK circuit "can be more complicated". A layer-2 head computes its pattern from the stream, and the stream already holds what layer-1 heads wrote. So the layer-2 patterns depend on layer 1. This is Q- and K-composition, and [induction heads](part-6-induction-heads.md) are built from it.

With frozen patterns the expansion is still exact. The patterns themselves are what need explaining.

### A first look at the real two-layer model

We expanded `attn-only-2l`, a two-layer model with eight heads per layer, on the same prompt. With frozen patterns and scales, we computed all 81 path terms, plus the position and bias parts, and grouped them:

```text
== 6. TWO LAYERS IN OUTLINE (attn-only-2l): 1 + 16 + 64 PATH TERMS
  same prompt; attn-only-2l predicts ' tea' after the last " green"
  terms: direct path 1, layer-0 heads 8, layer-1 heads 8, virtual heads 64, positions and biases 92  (paper's terms: 1 + 16 + 64 = 81)
  |sum of all terms - model logits| max = 2.7e-05
  group                    adds to logit of ' tea'   spread of the 48,262 logits (std)
  direct path                               +3.068                               0.907
  layer-0 heads                             +0.376                               0.881
  layer-1 heads                            +15.291                               2.002
  virtual heads                             +1.061                               1.082
  positions and biases                      +2.962                               2.933
  sum                                      +22.758   (model logit 22.758, probability 0.986)
```

{{FIG:p3_two|The logit of "tea" in attn-only-2l at the last "green", split into groups of paths. The eight layer-1 heads add +15.291, the direct path +3.068, the 64 virtual heads together +1.061, the layer-0 heads +0.376, and the positions and biases +2.962. The groups add up to the model's logit, 22.758.}}

The sum again matches the model, to 0.000027. On this prompt, the second-layer heads carry most of the vote for " tea": +15.291 of 22.758. The 64 virtual heads together add +1.061, less than a tenth of what the layer-1 heads add. That fits the paper's remark, but one prompt cannot test it. The [real measurement](circuits-which-terms-matter.md) uses many texts.

> [!TAKEAWAYS]
> - Record the patterns in one run and reuse them in a second run. The logits are then linear in the words.
> - On a real model, the sum test failed by at most 0.000044 with the patterns and scales frozen. With nothing frozen, it failed by up to 17.
> - With frozen patterns, swapping a word changes the logits by weight times the difference of two OV columns.
> - Two layers with eight heads each give 81 paths: 1 direct, 16 through one head, 64 through two heads.
> - On our prompt, the heads of the second layer carry most of the vote for " tea": 15.291 of 22.758.

## Check yourself

<details>
<summary>The frozen run on new words is not the real model. So why is it useful?</summary>

It answers a clean question: with the reading fixed, what do the heads move? It is exact for the text that made the patterns.

</details>

<details>
<summary>Where do the 64 paths come from?</summary>

Each of the 8 heads of the first layer can be followed by each of the 8 heads of the second: $$8\times8=64$$.

</details>

<details>
<summary>With two layers, what does freezing hide?</summary>

How the patterns of the second layer came about. They depend on what the first layer wrote.

</details>

**Try it yourself.** How many paths does a two-layer model with 3 heads per layer have? Write them as direct, one-head and two-head paths. ($$(1+3)(1+3)=16$$: 1, 6 and 9.)

Next: with the tools ready, we [read a one-layer model](part-4-one-layer-models.md) and see what it has learned.

<details>
<summary>Run it yourself</summary>

The two scripts behind these three pages are [`circuits_part3.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part3.py) for every real-model number and [`circuits_part3_toy.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part3_toy.py) (the hand-sized examples). They use `attn-only-1l` and `attn-only-2l` and run on the CPU.

```bash
pip install torch "transformer_lens<4"
python circuits_part3.py        # writes results/part3.json and results/part3_stdout.txt
python circuits_part3_toy.py    # writes results/part3_toy.json
```

<figure><img src="/img/papers/circuits/part3-run.png" alt="Terminal output of circuits_part3.py: the product of three terms checked against the model, the twelve expanded terms and their effect on the logit of tea, head 0.3 taken apart by source token, the freezing tests, the softmax row test, and the two-layer outline" loading="lazy" /><figcaption>The real output of circuits_part3.py.</figcaption></figure>

<figure><img src="/img/papers/circuits/part3_toy-run.png" alt="Terminal output of circuits_part3_toy.py: a product of sums expanded, the toy model as a product and as a sum of paths, the freezing test, and the number of path terms for one and two layers" loading="lazy" /><figcaption>The real output of circuits_part3_toy.py.</figcaption></figure>

</details>

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "OV and QK Independence" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
