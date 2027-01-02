---
title: "Inside One Attention Head"
description: "Queries, keys, values and an output matrix: what one head computes, step by step. Then a surprise: eight heads stacked together are exactly eight heads that never meet."
part: 2.1
covers: "Attention Heads are Independent and Additive"
date: 2026-10-12
tags: [interpretability, transformers, attention, qk-circuit, ov-circuit, circuits]
---

*"I like green tea, so I drink green"*. A tiny model with one layer reads this and guesses the next word: " tea". Something in the model looked back, found a word that fits after "green", and brought it here.

That something is an **attention head**. This page opens the box and shows its four matrices at work. Then it asks how eight such heads share one layer. Do they talk to each other?

One term first. The **residual stream** is the running vector, one for each token, that carries information through the model. In our models it has $$d_\text{model}=512$$ numbers. Every head reads it, and adds its own result to it.

## What is inside one head

A head looks at the residual stream at every position. Let $$x_i$$ be the stream vector at position $$i$$. The head first makes three short vectors from each position, each with $$d_\text{head}=64$$ numbers:

$$
\begin{aligned}
q_i&=W_{\mathrm{Q}}\,x_i\\
k_j&=W_{\mathrm{K}}\,x_j\\
v_j&=W_{\mathrm{V}}\,x_j
\end{aligned}
$$

Here $$W_{\mathrm{Q}}$$, $$W_{\mathrm{K}}$$ and $$W_{\mathrm{V}}$$ are each 64 × 512. So each of them reads the 512-number stream and makes a 64-number vector. The vector $$q_i$$ is the **query** of position $$i$$, $$k_j$$ is the **key** of position $$j$$, and $$v_j$$ is the **value** of position $$j$$.

> [!DEFINITION] Query, key and value
> These are three vectors a head makes from each token. The **query** says what the current token is looking for. The **key** says what each token offers. The **value** is the information a token hands over if someone reads it. All three are made by multiplying the stream by a 64 × 512 matrix.

Next the head scores every pair of positions. The score of position $$j$$, seen from position $$i$$, is the dot product of a query and a key:

$$
s_{ij}=q_i\cdot k_j
$$

A large score means "token $$i$$ wants to read token $$j$$". The softmax then turns each row of scores into weights that add up to 1:

$$
A_{ij}=\frac{e^{s_{ij}}}{\sum_{j'\le i}e^{s_{ij'}}}
$$

The sum only runs over $$j'\le i$$, and $$A_{ij}=0$$ when $$j>i$$. A token may only read itself and earlier tokens, never later ones, because the model must not see the word it is trying to predict. The table $$A$$ is the **attention pattern**. It has one row and one column per position.

> [!DEFINITION] Attention pattern and causal mask
> The attention pattern $$A$$ is a square table. It has one row per **destination** token (the token that reads) and one column per **source** token (the token being read). Entry $$A_{ij}$$ says how much token $$i$$ reads from token $$j$$. Each row adds up to 1. The **causal mask** sets every entry above the diagonal to 0, so no token reads a later token. The paper writes this masked softmax as $$\text{softmax}^*$$.

Finally the head mixes the values with these weights, and writes the mix back into the stream:

$$
r_i=\sum_{j\le i}A_{ij}\,v_j
$$

$$
h(x)_i=W_{\mathrm{O}}\,r_i
$$

The vector $$r_i$$ is the **result vector** of position $$i$$. It has 64 numbers. The matrix $$W_{\mathrm{O}}$$ is 512 × 64, so $$h(x)_i$$ has 512 numbers, the width of the stream. This is the vector the head adds to the stream at position $$i$$.

> [!DEFINITION] Result vector
> The weighted average of the value vectors that one token reads, $$r_i=\sum_j A_{ij}v_j$$. It is still a short 64-number vector. The output matrix $$W_{\mathrm{O}}$$ turns it into a 512-number vector that can be added to the stream.

One detail differs between the paper and the code. Real implementations, including TransformerLens, divide every score by $$\sqrt{d_\text{head}}=8$$ before the softmax. The paper leaves this out, because the division can be folded into $$W_{\mathrm{Q}}$$. Here are the four matrices of head 0.3 in the paper's shapes, as printed by our script:

```text
== 1. ONE HEAD, FOUR MATRICES (attn-only-1l, head 0.3, paper shapes = TransformerLens shapes transposed)
  W_Q: paper shape (64, 512)  (32,768 numbers)
  W_K: paper shape (64, 512)  (32,768 numbers)
  W_V: paper shape (64, 512)  (32,768 numbers)
  W_O: paper shape (512, 64)  (32,768 numbers)
  d_model=512 d_head=64 heads per layer=8  (8 x 64 = 512)
  scores are divided by sqrt(d_head) = 8 before the softmax (the paper folds this into W_Q)
```

## Heads are independent and additive {§Attention Heads are Independent and Additive}

We say that every head adds its output to the stream. But that is not how [the original transformer paper](https://arxiv.org/abs/1706.03762) describes a layer. The paper first shows that the two descriptions are the same.

> [!PAPER] · Attention Heads are Independent and Additive
> [![The paragraph showing that stacking result vectors and multiplying by W_O^H equals the sum of each head's W_O times its result](/img/papers/circuits/p2-independent.png)](/img/papers/circuits/p2-independent.png)
>
> **What it says:** the original transformer paper stacks the result vectors of all heads and multiplies them by one big output matrix $$W_{\mathrm{O}}^H$$. Split $$W_{\mathrm{O}}^H$$ into one block per head, and the big product turns into a sum. Each head multiplies its own result by its own block, and the results are added.
>
> **What it means:**
>
> Think of eight cooks who each add one ingredient to the same pot. They can hand all eight ingredients to one helper, who tips them in together. Or each cook can tip in their own. The soup is the same.
>
> The two ways give exactly the same numbers. The stacked way is faster on a GPU, because one big multiplication is cheaper than eight small ones. The sum way is easier to think about, because each head becomes a separate term that we can study alone.
>
> Code uses the first way, and the paper reasons with the second. The derivation shows why they agree.

### The derivation

Take a layer with eight heads. Each head $$h$$ has a result vector $$r^h$$ of 64 numbers. The usual description stacks the eight result vectors into one long vector of $$8\times64=512$$ numbers. It then multiplies this long vector by one output matrix $$W_{\mathrm{O}}^H$$, which is 512 × 512.

To see why this equals a sum, we need one fact about any matrix-vector product. To multiply a matrix $$W$$ by a vector $$v$$, scale each column of $$W$$ by the matching number in $$v$$, and add them up:

$$
W v=\sum_k v_k\,W_{:,k}
$$

Here $$W_{:,k}$$ means column $$k$$ of $$W$$. You can check this on any small example. Row $$i$$ of the answer is $$\sum_k W_{ik}v_k$$. That is exactly row $$i$$ of the sum of scaled columns.

Now apply this to $$W_{\mathrm{O}}^H$$ and the stacked vector. The first 64 numbers of the stacked vector belong to head 1, and they only ever multiply the first 64 columns of $$W_{\mathrm{O}}^H$$. The next 64 numbers belong to head 2, and they only multiply the next 64 columns, and so on. So we can group the sum of columns by head.

The first 64 columns of $$W_{\mathrm{O}}^H$$ form a 512 × 64 block, which we call $$W_{\mathrm{O}}^{1}$$. The next 64 columns form $$W_{\mathrm{O}}^{2}$$, and so on. With two heads, the product reads:

$$
\begin{aligned}
W_{\mathrm{O}}^H r&=\big[W_{\mathrm{O}}^{1}\;\;W_{\mathrm{O}}^{2}\big]\begin{bmatrix}r^{1}\\r^{2}\end{bmatrix}\\
&=W_{\mathrm{O}}^{1}r^{1}+W_{\mathrm{O}}^{2}r^{2}
\end{aligned}
$$

With eight heads the sum simply has eight terms. In words, the big output matrix is just the eight small output matrices placed side by side. Multiplying by it is the same as letting every head write on its own and adding the results.

**A toy example.** Our toy script uses a 3-number stream and two heads with 2-number results. Head 1 has $$r^1=(1,2)$$ and head 2 has $$r^2=(3,-1)$$. The figure works it out both ways.

<figure class="fig"><svg viewBox="0 0 760 340" role="img" aria-label="Two heads writing into a 3-number stream. Top: the stacked result vector (1, 2, 3, -1) times the 3 by 4 matrix W_O^H gives (7, 2, 2). Bottom: head 1 alone gives W_O^1 r^1 = (1, 2, 3), head 2 alone gives W_O^2 r^2 = (6, 0, -1), and their sum is (7, 2, 2), the same."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">1. The usual way: stack the result vectors, then one big multiply</text><rect class="s1" x="40.0" y="50.0" width="36" height="24" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="58.0" y="66.0" text-anchor="middle">1</text><rect class="s1" x="80.0" y="50.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="98.0" y="66.0" text-anchor="middle">0</text><rect class="s2" x="120.0" y="50.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="138.0" y="66.0" text-anchor="middle">2</text><rect class="s2" x="160.0" y="50.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="178.0" y="66.0" text-anchor="middle">0</text><rect class="s1" x="40.0" y="78.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="58.0" y="94.0" text-anchor="middle">0</text><rect class="s1" x="80.0" y="78.0" width="36" height="24" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="98.0" y="94.0" text-anchor="middle">1</text><rect class="s2" x="120.0" y="78.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="138.0" y="94.0" text-anchor="middle">0</text><rect class="s2" x="160.0" y="78.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="178.0" y="94.0" text-anchor="middle">0</text><rect class="s1" x="40.0" y="106.0" width="36" height="24" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="58.0" y="122.0" text-anchor="middle">1</text><rect class="s1" x="80.0" y="106.0" width="36" height="24" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="98.0" y="122.0" text-anchor="middle">1</text><rect class="s2" x="120.0" y="106.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="138.0" y="122.0" text-anchor="middle">0</text><rect class="s2" x="160.0" y="106.0" width="36" height="24" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="178.0" y="122.0" text-anchor="middle">1</text><text class="t-tick" x="118.0" y="150.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">O</tspan>ᴴ (3 × 4)</text><text class="t-title" x="214.0" y="95.0" text-anchor="middle">×</text><rect class="s1" x="232.0" y="36.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="250.0" y="52.0" text-anchor="middle">1</text><rect class="s1" x="232.0" y="64.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="250.0" y="80.0" text-anchor="middle">2</text><rect class="s2" x="232.0" y="92.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="250.0" y="108.0" text-anchor="middle">3</text><rect class="s2" x="232.0" y="120.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="250.0" y="136.0" text-anchor="middle">-1</text><text class="t-tick" x="250.0" y="164.0" text-anchor="middle">[r¹; r²]</text><text class="t-title" x="300.0" y="95.0" text-anchor="middle">=</text><rect class="s3" x="324.0" y="50.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="342.0" y="66.0" text-anchor="middle">7</text><rect class="s3" x="324.0" y="78.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="342.0" y="94.0" text-anchor="middle">2</text><rect class="s3" x="324.0" y="106.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="342.0" y="122.0" text-anchor="middle">2</text><text class="t-tick" x="342.0" y="150.0" text-anchor="middle">result</text><text class="t-muted" x="420.0" y="70.0" text-anchor="start">columns 1-2 of W<tspan baseline-shift="sub" style="font-size:72%">O</tspan>ᴴ belong to head 1,</text><text class="t-muted" x="420.0" y="88.0" text-anchor="start">columns 3-4 to head 2</text><text class="t-muted" x="420.0" y="114.0" text-anchor="start">1×1 + 0×2 + 2×3 + 0×(-1) = 7</text><text class="t-title" x="24.0" y="190.0" text-anchor="start">2. The paper's way: each head uses its own slice of W<tspan baseline-shift="sub" style="font-size:72%">O</tspan> and the results are added</text><rect class="s1" x="40.0" y="214.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="58.0" y="230.0" text-anchor="middle">1</text><rect class="s1" x="80.0" y="214.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="98.0" y="230.0" text-anchor="middle">0</text><rect class="s1" x="40.0" y="242.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="58.0" y="258.0" text-anchor="middle">0</text><rect class="s1" x="80.0" y="242.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="98.0" y="258.0" text-anchor="middle">1</text><rect class="s1" x="40.0" y="270.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="58.0" y="286.0" text-anchor="middle">1</text><rect class="s1" x="80.0" y="270.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="98.0" y="286.0" text-anchor="middle">1</text><text class="t-tick" x="78.0" y="314.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">O</tspan>¹</text><text class="t-title" x="130.0" y="259.0" text-anchor="middle">×</text><rect class="s1" x="144.0" y="228.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="162.0" y="244.0" text-anchor="middle">1</text><rect class="s1" x="144.0" y="256.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="162.0" y="272.0" text-anchor="middle">2</text><text class="t-tick" x="162.0" y="314.0" text-anchor="middle">r¹</text><text class="t-title" x="198.0" y="259.0" text-anchor="middle">=</text><rect class="s1" x="214.0" y="214.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="232.0" y="230.0" text-anchor="middle">1</text><rect class="s1" x="214.0" y="242.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="232.0" y="258.0" text-anchor="middle">2</text><rect class="s1" x="214.0" y="270.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="232.0" y="286.0" text-anchor="middle">3</text><text class="t-title" x="276.0" y="259.0" text-anchor="middle">+</text><rect class="s2" x="340.0" y="214.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="358.0" y="230.0" text-anchor="middle">2</text><rect class="s2" x="380.0" y="214.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="398.0" y="230.0" text-anchor="middle">0</text><rect class="s2" x="340.0" y="242.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="358.0" y="258.0" text-anchor="middle">0</text><rect class="s2" x="380.0" y="242.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="398.0" y="258.0" text-anchor="middle">0</text><rect class="s2" x="340.0" y="270.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="358.0" y="286.0" text-anchor="middle">0</text><rect class="s2" x="380.0" y="270.0" width="36" height="24" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="398.0" y="286.0" text-anchor="middle">1</text><text class="t-tick" x="378.0" y="314.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">O</tspan>²</text><text class="t-title" x="430.0" y="259.0" text-anchor="middle">×</text><rect class="s2" x="444.0" y="228.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="462.0" y="244.0" text-anchor="middle">3</text><rect class="s2" x="444.0" y="256.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="462.0" y="272.0" text-anchor="middle">-1</text><text class="t-tick" x="462.0" y="314.0" text-anchor="middle">r²</text><text class="t-title" x="498.0" y="259.0" text-anchor="middle">=</text><rect class="s2" x="514.0" y="214.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="532.0" y="230.0" text-anchor="middle">6</text><rect class="s2" x="514.0" y="242.0" width="36" height="24" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="532.0" y="258.0" text-anchor="middle">0</text><rect class="s2" x="514.0" y="270.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="532.0" y="286.0" text-anchor="middle">-1</text><text class="t-title" x="590.0" y="251.0" text-anchor="middle">=</text><rect class="s3" x="610.0" y="214.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="628.0" y="230.0" text-anchor="middle">7</text><rect class="s3" x="610.0" y="242.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="628.0" y="258.0" text-anchor="middle">2</text><rect class="s3" x="610.0" y="270.0" width="36" height="24" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="628.0" y="286.0" text-anchor="middle">2</text><text class="t-tick" x="628.0" y="318.0" text-anchor="middle">same result</text></svg><figcaption>Two ways to compute the same layer output. At the top, the two result vectors are stacked into (1, 2, 3, -1) and multiplied by the 3 by 4 matrix W_O^H, whose first two columns belong to head 1 and last two to head 2. At the bottom, each head multiplies its own result by its own 3 by 2 block, giving (1, 2, 3) and (6, 0, -1), and the two are added. Both ways give (7, 2, 2).</figcaption></figure>

**On the real model.** Our script takes the eight result vectors that TransformerLens stores (`hook_z`), stacks them, and multiplies by the big matrix. It also multiplies each head by its own slice of $$W_{\mathrm{O}}$$ and adds the eight answers. Finally it compares both with what the model really added to the stream:

```python
z = cache['blocks.0.attn.hook_z'][0]                 # [10 positions, 8 heads, 64]: every r^h
big = z.reshape(10, 512) @ model.W_O[0].reshape(512, 512)          # stack, then one multiply
summed = sum(z[:, h] @ model.W_O[0, h] for h in range(8))          # each head alone, then add
```

```text
== 2. CONCATENATE-THEN-MULTIPLY EQUALS THE SUM OF EACH HEAD THROUGH ITS OWN SLICE OF W_O
  attn-only-1l layer 0: W_O^H is (512, 512) (paper shape); |concat - sum| max = 1.2e-06; |sum - model| max = 3.5e-06
  attn-only-2l layer 0: W_O^H is (512, 512) (paper shape); |concat - sum| max = 3.3e-06; |sum - model| max = 3.8e-06
  attn-only-2l layer 1: W_O^H is (512, 512) (paper shape); |concat - sum| max = 5.7e-06; |sum - model| max = 4.8e-06
```

In all three layers the largest difference is a few millionths, which is rounding noise. So the paper's picture is exact: a layer is eight heads that each write on their own.

**Why this is useful.** A head in a layer never sees what the other heads in the same layer write. They all read the same stream, and their outputs are only added afterwards. So we can study one head at a time. This is also why the final stream [splits cleanly](circuits-the-stream-is-a-sum.md) into one piece per head.

> [!TAKEAWAYS]
> - A head makes a query, a key and a value from each token. Each one has 64 numbers.
> - Query times key gives a score. The softmax turns the scores of one token into weights that add up to 1.
> - The head mixes the values with these weights, and $$W_{\mathrm{O}}$$ writes the mix back into the stream.
> - The big output matrix of a layer is just the small output matrices of its heads, side by side.
> - So the heads of one layer never interact. On two real models, the two ways to compute a layer differed by at most 0.000006.

## Check yourself

<details>
<summary>Head 2 writes something new into the stream. Can head 5 of the same layer read it?</summary>

No. All heads of a layer read the same stream, as it was before the layer. Only the next layer can read what head 2 wrote.

</details>

<details>
<summary>Why does code use the stacked form if the sum is easier to understand?</summary>

One big multiplication runs faster on a GPU than eight small ones. The numbers are the same.

</details>

<details>
<summary>What does the causal mask stop?</summary>

A token cannot read a later token. Otherwise the model could see the word that it must predict.

</details>

**Try it yourself.** In the toy, change head 2's result to $$r^2=(1,0)$$. Compute the output both ways. Head 2's block is $$\begin{bmatrix}2&0\\0&0\\0&1\end{bmatrix}$$, and head 1 still writes $$(1,2,3)$$. (Both ways give $$(3,2,3)$$.)

Next: heads work alone. So what does one head do? It [carries information from one token to another](circuits-a-head-moves-information.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Attention Heads are Independent and Additive" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

