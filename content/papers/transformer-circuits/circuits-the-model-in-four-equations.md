---
title: "A Whole Transformer in Four Equations"
description: "Embed, add, add again, unembed. We take a language model apart into four lines, give every symbol a shape, and run them by hand on a vocabulary of four words."
part: 1.2
covers: "High-Level Architecture"
date: 2026-10-12
tags: [interpretability, transformers, residual-stream, circuits]
---

Give a model the word "the". A moment later it says: "cat", probability 0.61. What happened in between?

In code, a transformer fills several files. On paper it is four short equations. This page goes through them one at a time, with a toy model so small that you can do every step with a pencil. Our toy knows four words: the, cat, dog, sat.

The models here are **attention-only**: they have no MLP layers, the blocks that work on each token alone. The page on [reading rules from the weights](part-1-the-residual-stream.md) explains why the paper removes them.

## The model in four equations {§High-Level Architecture}

Now the model itself. The paper studies **autoregressive, decoder-only** transformers like GPT-3: models that read text left to right and predict the next token. Here is the paper's own drawing.

> [!PAPER] · High-Level Architecture
> [![The paper's diagram of a transformer with its four equations, from x0 = W_E t to T(t) = W_U x_{-1}](/img/papers/circuits/p1-architecture.png)](/img/papers/circuits/p1-architecture.png)
>
> **What it says:** a transformer "starts with a token embedding, followed by a series of residual blocks, and finally a token unembedding". The drawing writes this as four equations, bottom to top: embed, add every head's output, add the MLP's output, unembed.
>
> **What it means:**
>
> Read the drawing from the bottom up. The token enters at the bottom and becomes a vector. One vertical line then carries that vector to the top, where it becomes a score for every possible next token.
>
> Every block on the way takes its input from that line and puts its output back with a "+". No block replaces the vector; each one only adds to it. That line is the **residual stream**, and the whole paper is built on it.
>
> The drawing has a row for MLPs. Attention-only models do not have that row, so for us only the attention row stays.

We now go through the equations one at a time. The real model we use is `attn-only-2l` from TransformerLens. It has two layers with eight heads each. It was trained on web text and code, in the style of the paper. Here are its sizes:

```python
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained('attn-only-2l', device='cpu')
for name in ['W_E', 'W_pos', 'W_U', 'W_Q', 'W_K', 'W_V', 'W_O']:
    print(name, tuple(getattr(model, name).shape))
```

```text
attn-only-2l: layers=2 heads/layer=8 d_model=512 d_head=64 n_vocab=48262 n_ctx=1024 attn_only=True params=52,094,086
  attn-only-2l W_E: (48262, 512)
  attn-only-2l W_pos: (1024, 512)
  attn-only-2l W_U: (512, 48262)
  attn-only-2l W_Q: (2, 8, 512, 64)
  attn-only-2l W_K: (2, 8, 512, 64)
  attn-only-2l W_V: (2, 8, 512, 64)
  attn-only-2l W_O: (2, 8, 64, 512)
  W_E + W_U hold 49,420,288 of 52,094,086 parameters
```

One warning. The paper writes vectors as **columns** ($$W x$$); TransformerLens writes them as **rows** ($$x W$$). So every TransformerLens matrix is the **transpose** of the paper's: the paper's $$W_{\mathrm{E}}$$ is 512 × 48,262, TransformerLens stores 48,262 × 512. In the text we always use the paper's shapes. Notice also that 95% of the weights sit in the embedding and unembedding; the sixteen heads are small.

> [!DEFINITION] Dimension and $$d_\text{model}$$
> A vector's **dimension** is how many numbers it has; each position is also called a dimension ("dimension 3"). $$d_\text{model}$$ is the width of the stream: 512 in our small models, 768 in GPT-2 small.

### Equation 1: the embedding

The model cannot do maths on words, so the first step turns each token into a vector of 512 numbers.

$$
x_0=W_{\mathrm{E}}\,t
$$

Here is what each symbol means:

- $$t$$ is the token, written as a **one-hot vector**. It has 48,262 numbers, all 0 except a single 1 at the token's index. Its shape is $$n_\text{vocab}=48{,}262$$.
- $$W_{\mathrm{E}}$$ is the **embedding matrix**, with one column per token. Its shape is $$d_\text{model}\times n_\text{vocab}=512\times48{,}262$$.
- $$x_0$$ is the result, the token's starting vector in the residual stream. Its shape is $$d_\text{model}=512$$.

> [!DEFINITION] One-hot vector
> A one-hot vector is a vector of zeros with a single 1. It is a way to write "token number $$k$$" so that a matrix can use it: the 1 sits at position $$k$$.

> [!DEFINITION] Embedding
> An embedding is the vector a model uses to stand for a token. The **embedding matrix** $$W_{\mathrm{E}}$$ stores one such vector per token in the vocabulary, learned in training.

**Derivation.** Why does multiplying by a one-hot vector give "the token's vector"? Write out the matrix-vector product for output number $$i$$:

$$
(W_{\mathrm{E}} t)_i=\sum_{j=1}^{n_\text{vocab}}(W_{\mathrm{E}})_{i j}\,t_j
$$

Every $$t_j$$ is 0 except $$t_k=1$$, where $$k$$ is our token. So every term of the sum is 0 except one:

$$
(W_{\mathrm{E}} t)_i=(W_{\mathrm{E}})_{i k}\cdot1=(W_{\mathrm{E}})_{i k}
$$

That is true for every row $$i$$. So $$W_{\mathrm{E}} t$$ is simply **column $$k$$ of $$W_{\mathrm{E}}$$**. The multiplication is a lookup.

**Toy example.** Take a vocabulary of four tokens (the, cat, dog, sat) and a stream of only 3 dimensions. Our toy script uses this $$W_{\mathrm{E}}$$ (3 × 4), with one column per token:

$$
W_{\mathrm{E}}=\begin{bmatrix}1&0&0&0\\0&1&1&0\\0&0&1&1\end{bmatrix}
$$

The token "the" is the one-hot vector

$$
t_\text{the}=\begin{bmatrix}1\\0\\0\\0\end{bmatrix}
$$

So its starting vector is

$$
x_0=W_{\mathrm{E}}\,t_\text{the}=\begin{bmatrix}1\\0\\0\end{bmatrix}
$$

<figure class="fig"><svg viewBox="0 0 760 270" role="img" aria-label="A 3 by 4 embedding matrix with one column per token (the, cat, dog, sat), multiplied by the one-hot vector 1, 0, 0, 0 for "the", gives the first column, 1, 0, 0: the vector of "the"."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="380.0" y="22.0" text-anchor="middle">Multiplying by a one-hot vector picks one column</text><text class="t-note" x="103.0" y="60.0" text-anchor="middle">the</text><text class="t-tick" x="149.0" y="60.0" text-anchor="middle">cat</text><text class="t-tick" x="195.0" y="60.0" text-anchor="middle">dog</text><text class="t-tick" x="241.0" y="60.0" text-anchor="middle">sat</text><rect class="box-1" x="77" y="67" width="48" height="140" rx="6"/><text class="t-muted" x="68.0" y="97.0" text-anchor="end">dim 1</text><rect class="box" x="82.0" y="72.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="102.0" y="97.0" text-anchor="middle">1</text><rect class="box" x="128.0" y="72.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="148.0" y="97.0" text-anchor="middle">0</text><rect class="box" x="174.0" y="72.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="194.0" y="97.0" text-anchor="middle">0</text><rect class="box" x="220.0" y="72.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="240.0" y="97.0" text-anchor="middle">0</text><text class="t-muted" x="68.0" y="143.0" text-anchor="end">dim 2</text><rect class="box" x="82.0" y="118.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="102.0" y="143.0" text-anchor="middle">0</text><rect class="box" x="128.0" y="118.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="148.0" y="143.0" text-anchor="middle">1</text><rect class="box" x="174.0" y="118.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="194.0" y="143.0" text-anchor="middle">1</text><rect class="box" x="220.0" y="118.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="240.0" y="143.0" text-anchor="middle">0</text><text class="t-muted" x="68.0" y="189.0" text-anchor="end">dim 3</text><rect class="box" x="82.0" y="164.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="102.0" y="189.0" text-anchor="middle">0</text><rect class="box" x="128.0" y="164.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="148.0" y="189.0" text-anchor="middle">0</text><rect class="box" x="174.0" y="164.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="194.0" y="189.0" text-anchor="middle">1</text><rect class="box" x="220.0" y="164.0" width="40.0" height="40.0" rx="6"/><text class="t-val" x="240.0" y="189.0" text-anchor="middle">1</text><text class="t-math" x="172.0" y="232.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">E</tspan>   (3 × 4)</text><text class="t-muted" x="172.0" y="252.0" text-anchor="middle">one column per token</text><text class="t-title" x="308.0" y="142.0" text-anchor="middle">×</text><rect class="box-1" x="330.0" y="48.0" width="40.0" height="34.0" rx="6"/><text class="t-val" x="350.0" y="70.0" text-anchor="middle">1</text><text class="t-tick" x="380.0" y="70.0" text-anchor="start">the</text><rect class="box" x="330.0" y="88.0" width="40.0" height="34.0" rx="6"/><text class="t-val" x="350.0" y="110.0" text-anchor="middle">0</text><text class="t-tick" x="380.0" y="110.0" text-anchor="start">cat</text><rect class="box" x="330.0" y="128.0" width="40.0" height="34.0" rx="6"/><text class="t-val" x="350.0" y="150.0" text-anchor="middle">0</text><text class="t-tick" x="380.0" y="150.0" text-anchor="start">dog</text><rect class="box" x="330.0" y="168.0" width="40.0" height="34.0" rx="6"/><text class="t-val" x="350.0" y="190.0" text-anchor="middle">0</text><text class="t-tick" x="380.0" y="190.0" text-anchor="start">sat</text><text class="t-math" x="350.0" y="232.0" text-anchor="middle">t  (4)</text><text class="t-muted" x="350.0" y="252.0" text-anchor="middle">"the" is token 1</text><text class="t-title" x="492.0" y="142.0" text-anchor="middle">=</text><rect class="box-1" x="520.0" y="72.0" width="44.0" height="40.0" rx="6"/><text class="t-val" x="542.0" y="97.0" text-anchor="middle">1</text><rect class="box-1" x="520.0" y="118.0" width="44.0" height="40.0" rx="6"/><text class="t-val" x="542.0" y="143.0" text-anchor="middle">0</text><rect class="box-1" x="520.0" y="164.0" width="44.0" height="40.0" rx="6"/><text class="t-val" x="542.0" y="189.0" text-anchor="middle">0</text><text class="t-math" x="542.0" y="232.0" text-anchor="middle">x₀  (3)</text><text class="t-muted" x="542.0" y="252.0" text-anchor="middle">the vector of "the"</text><text class="t-tick" x="600.0" y="100.0" text-anchor="start">each output number is</text><text class="t-tick" x="600.0" y="118.0" text-anchor="start">row · t = 1 × (column 1)</text><text class="t-tick" x="600.0" y="136.0" text-anchor="start">+ 0 × (everything else)</text></svg><figcaption>This is Equation 1 worked by hand. The one-hot vector for "the" has a 1 in position 1, so the product keeps column 1 of W_E and throws away the other columns. The result (1, 0, 0) is the vector that stands for "the".</figcaption></figure>

**Why write it this way, and what is it useful for?** Code does a lookup, not a multiplication. The paper writes the multiplication on purpose. It makes the embedding a **linear map** like every other step, so it can be multiplied with later matrices. The product $$W_{\mathrm{U}} W_{\mathrm{E}}$$ turns out to be [a table of word pairs](circuits-zero-layers-a-table-of-word-pairs.md).

> [!DEFINITION] Linear map
> A linear map is a function $$f$$ that respects addition and scaling: $$f(a+b)=f(a)+f(b)$$ and $$f(c\,a)=c\,f(a)$$. Multiplying by a matrix is always a linear map, and every linear map between vectors can be written as a matrix. Linear maps are the easiest functions to take apart, because you can handle each piece of the input separately and add up the results.

The real model also adds a **position embedding** from a 1024 × 512 table `W_pos` ("this is position 31"). The paper's own models do not put the position into the stream. They give it only to the queries and keys. So in our checks, we treat it as one more piece.

### Equation 2: each layer adds to the stream

$$
x_{i+1}=x_i+\sum_{h\in H_i}h(x_i)
$$

Here is what each symbol means:

- $$x_i$$ is the residual stream vector before layer $$i$$. Its shape is 512 numbers, and there is one such vector per token position.
- $$H_i$$ is the set of attention heads in layer $$i$$: eight heads in our model.
- $$h(x_i)$$ is what head $$h$$ computes from the stream. Its shape is 512, the same as the stream, so it can be added.
- $$x_{i+1}$$ is the stream after the layer.

> [!DEFINITION] Residual stream
> The residual stream is the running vector, one per token position, that flows from the embedding to the unembedding. Every layer reads it and adds its own output to it. The paper's definition: the residual stream "is simply the sum of the output of all the previous layers and the original embedding".

In words: **every head reads the stream, computes something, and adds its result back**. Nothing is overwritten or multiplied. The plus sign is the **residual connection** from [ResNets](https://arxiv.org/abs/1512.03385). (A head also looks at the stream at [earlier positions](circuits-a-head-moves-information.md). Here we only need that its output is added.)

The paper's third equation, $$x_{i+2}=x_{i+1}+m(x_{i+1})$$, is the same "read, compute, add" for an MLP $$m$$. Attention-only models simply do not have it.

### Equation 4: the unembedding

$$
T(t)=W_{\mathrm{U}}\,x_{-1}
$$

Here is what each symbol means:

- $$x_{-1}$$ is the stream after the last layer (index $$-1$$ means "the last one", as in Python). Its shape is 512.
- $$W_{\mathrm{U}}$$ is the **unembedding matrix**, with one row per token. Its shape is $$n_\text{vocab}\times d_\text{model}=48{,}262\times512$$.
- $$T(t)$$ is a vector of **logits**, one score per token in the vocabulary. Its shape is 48,262. ($$T$$ stands for "transformer", because the whole model is the function $$T$$.)

> [!DEFINITION] Logit
> A logit is a raw score for one possible next token, any real number. Higher means "more likely". Logits are turned into probabilities by the **softmax**.

> [!DEFINITION] Softmax
> Softmax is the function that turns a list of scores $$z_1,\dots,z_n$$ into probabilities: $$\operatorname{softmax}(z)_b=e^{z_b}/\sum_c e^{z_c}$$. Each result is between 0 and 1, and they add up to 1. Bigger scores get bigger probabilities.

> [!DEFINITION] Unembedding
> The unembedding is the last matrix of the model, $$W_{\mathrm{U}}$$. Row $$b$$ of $$W_{\mathrm{U}}$$ is a direction in the stream. The logit for token $$b$$ is the dot product of that row with the final stream vector. So "how much the stream points in direction $$b$$" becomes "how likely token $$b$$ is next".

**Toy example.** In our 3-dimensional toy, take this $$W_{\mathrm{U}}$$ (4 × 3), one row per possible next token:

$$
W_{\mathrm{U}}=\begin{bmatrix}0&0&1\\2&0&0\\1&0&0\\0&2&0\end{bmatrix}
\begin{matrix}\leftarrow\text{the}\\\leftarrow\text{cat}\\\leftarrow\text{dog}\\\leftarrow\text{sat}\end{matrix}
$$

With no layers at all, $$x_{-1}=x_0=(1,0,0)$$, the vector of "the". Each logit is one row of $$W_{\mathrm{U}}$$ times that vector:

$$
\begin{aligned}
W_{\mathrm{U}} x_0&=(0\cdot1,\;2\cdot1,\;1\cdot1,\;0\cdot1)\\
&=(0,2,1,0)
\end{aligned}
$$

The softmax turns these scores into probabilities. The four exponentials are $$e^0=1$$, $$e^2=7.389$$, $$e^1=2.718$$ and $$e^0=1$$, which add up to 12.107. Dividing each by 12.107:

```text
  logits = W_U x0 = [0.0, 2.0, 1.0, 0.0]
  softmax(logits) = [0.083, 0.61, 0.225, 0.083]  -> after "the": the 0.083, cat 0.610, dog 0.225, sat 0.083
```

So this toy model says: after "the", the next word is "cat" with probability 0.61.

**What it is useful for.** The unembedding is linear too. So if the stream is a sum of pieces, the logits are the same sum of pieces.

Here is the whole real model in one picture, with the paper's shapes.

<figure class="fig"><svg viewBox="0 0 760 436" role="img" aria-label="The two-layer attention-only model as a vertical residual stream. The embedding writes x0 = W_E t (W_E is 512 by 48,262). Layer 0's eight heads read x0 and add their outputs to make x1. Layer 1's eight heads read x1 and add to make x2. The unembedding W_U (48,262 by 512) turns x2 into 48,262 logits, and softmax picks the next token."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="380.0" y="22.0" text-anchor="middle">attn-only-2l, with the paper's shapes</text><line class="path" x1="300.0" y1="392.0" x2="300.0" y2="144.0"/><line class="edge" x1="300.0" y1="160.0" x2="300.0" y2="142.0" marker-end="url(#ah)"/><rect class="box-1" x="180.0" y="392.0" width="240.0" height="30.0" rx="6"/><text class="t-tick" x="300.0" y="411.5" text-anchor="middle">embed: x₀ = W<tspan baseline-shift="sub" style="font-size:72%">E</tspan> t</text><rect class="box-3" x="180.0" y="110.0" width="240.0" height="30.0" rx="6"/><text class="t-tick" x="300.0" y="129.5" text-anchor="middle">unembed: logits = W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> x₂</text><rect class="box" x="180.0" y="40.0" width="240.0" height="30.0" rx="6"/><text class="t-tick" x="300.0" y="59.5" text-anchor="middle">softmax → next token</text><line class="edge" x1="300.0" y1="110.0" x2="300.0" y2="72.0" marker-end="url(#ah)"/><rect class="box-2" x="40.0" y="296.0" width="190.0" height="30.0" rx="6"/><text class="t-tick" x="135.0" y="315.5" text-anchor="middle">layer 0: 8 heads</text><line class="edge" x1="300.0" y1="366.0" x2="135.0" y2="366.0"/><line class="edge" x1="135.0" y1="366.0" x2="135.0" y2="328.0" marker-end="url(#ah)"/><path class="edge" d="M230,311 L287,276" marker-end="url(#ah)"/><circle class="node on" cx="300" cy="270" r="11"/><text class="t-tick" x="300.0" y="274.5" text-anchor="middle">+</text><text class="t-math" x="316.0" y="262.0" text-anchor="start">x₁</text><text class="t-muted" x="150.0" y="360.0" text-anchor="start">reads x₀</text><rect class="box-2" x="40.0" y="200.0" width="190.0" height="30.0" rx="6"/><text class="t-tick" x="135.0" y="219.5" text-anchor="middle">layer 1: 8 heads</text><line class="edge" x1="300.0" y1="254.0" x2="135.0" y2="254.0"/><line class="edge" x1="135.0" y1="254.0" x2="135.0" y2="232.0" marker-end="url(#ah)"/><path class="edge" d="M230,215 L287,180" marker-end="url(#ah)"/><circle class="node on" cx="300" cy="174" r="11"/><text class="t-tick" x="300.0" y="178.5" text-anchor="middle">+</text><text class="t-math" x="316.0" y="166.0" text-anchor="start">x₂</text><text class="t-muted" x="150.0" y="248.0" text-anchor="start">reads x₁</text><text class="t-math" x="316.0" y="384.0" text-anchor="start">x₀</text><text class="t-tick" x="440.0" y="411.0" text-anchor="start">W<tspan baseline-shift="sub" style="font-size:72%">E</tspan>: 512 × 48,262.  t: one-hot, 48,262 long.</text><text class="t-tick" x="440.0" y="322.0" text-anchor="start">each head adds a 512-vector to x₀</text><text class="t-tick" x="440.0" y="226.0" text-anchor="start">these heads read x₁, which already holds layer 0</text><text class="t-tick" x="440.0" y="129.0" text-anchor="start">W<tspan baseline-shift="sub" style="font-size:72%">U</tspan>: 48,262 × 512.  48,262 logits out.</text><text class="t-tick" x="440.0" y="59.0" text-anchor="start">on our prompt: "ley" with probability 0.988</text><text class="t-muted" x="440.0" y="270.0" text-anchor="start">the stream: 512 numbers per token,</text><text class="t-muted" x="440.0" y="288.0" text-anchor="start">never transformed, only added to</text></svg><figcaption>This is the two-layer model as the paper sees it. One vertical line, the residual stream, carries 512 numbers per token from the embedding to the unembedding. Each layer's eight heads read the stream and add their outputs at a + node. Nothing on the line itself is ever transformed.</figcaption></figure>

> [!TAKEAWAYS]
> - **Equation 1**, $$x_0=W_{\mathrm{E}} t$$, looks up one column of the embedding matrix.
> - **Equation 2**, $$x_{i+1}=x_i+\sum_h h(x_i)$$, says that every head adds its result to the stream. Nothing is overwritten.
> - **Equation 3** is the same for an MLP layer. Attention-only models do not have it.
> - **Equation 4**, $$T(t)=W_{\mathrm{U}} x_{-1}$$, turns the last stream vector into one score for each possible next token.
> - In our two-layer model, the embedding and the unembedding hold 95% of the weights.

## Check yourself

<details>
<summary>Why does the paper write the embedding as a multiplication, when code does a lookup?</summary>

The result is the same column. But as a multiplication it is a linear map, and we can multiply it with the matrices that come later.

</details>

<details>
<summary>The token is "dog" in our toy, with no layers. What are the logits?</summary>

Column 3 of $$W_{\mathrm{E}}$$ is $$(0,1,1)$$. Each row of $$W_{\mathrm{U}}$$ times this vector gives the: 1, cat: 0, dog: 0, sat: 2. So "sat" wins.

</details>

<details>
<summary>What does Equation 2 forbid?</summary>

Changing what is already in the stream. A layer can only add a vector to it.

</details>

**Try it yourself.** Do the same for the token "cat" in the toy. Find its column in $$W_{\mathrm{E}}$$, multiply by $$W_{\mathrm{U}}$$, and take the softmax. (The logits are $$(0,0,0,2)$$, so "sat" gets $$7.389/10.389=0.711$$.)

Next: Equation 2 only ever adds. That small fact lets us [ask each head for its share of the answer](circuits-the-stream-is-a-sum.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "High-Level Architecture" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

