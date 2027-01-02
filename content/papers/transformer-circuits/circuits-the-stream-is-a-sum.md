---
title: "Who Wrote the Answer? The Stream Is a Sum"
description: "A model finishes a name with 99% confidence. Because its layers only ever add, we can split that answer into 21 shares and see which head gave almost half of it."
part: 1.3
covers: "Virtual Weights and the Residual Stream as a Communication Channel"
date: 2026-10-12
tags: [interpretability, transformers, residual-stream, circuits]
---

Give our small two-layer model a sentence that ends with *"Mr and Mrs D‑urs"*. It answers "ley", with probability 0.988. Sixteen attention heads took part. Which of them knew the answer?

In most networks this question has no clean reply, because every layer changes what the last one made. In a transformer it has an exact reply, in numbers. This page shows why, and then asks the sixteen heads.

Two terms first. The **residual stream** is the running vector, one for each token, that flows from the first step of the model to the last. An **attention head** reads that vector and adds a vector of its own.

## The residual stream as a communication channel {§Virtual Weights and the Residual Stream}

> [!PAPER] · Virtual Weights and the Residual Stream as a Communication Channel
> [![The paragraph defining the residual stream as the sum of all previous outputs and a communication channel](/img/papers/circuits/p1-residual-stream.png)](/img/papers/circuits/p1-residual-stream.png)
>
> **What it says:** the residual stream "is simply the sum of the output of all the previous layers and the original embedding". It is a "communication channel" that does no processing itself.
>
> **What it means:**
>
> The usual picture of a deep network is a pipeline. Each layer takes the data, changes it and hands it on, like workers on an assembly line.
>
> The paper's picture is a shared whiteboard in a meeting room. Every layer reads the same board and writes on it. What one layer writes stays there for every later layer, unless another layer wipes it.
>
> So the stream itself does no work. It only carries messages between layers. The derivation shows that this picture is exact, not only a comparison.

### Derivation: the stream is a sum

The claim follows from one rule: each layer adds its heads' outputs to the stream. (We write $$h(x)$$ for short. A head can also read the vectors of earlier tokens, but here we need only what it adds at one place.)

Here $$x_0$$ is the embedding, $$h(x)$$ is what head $$h$$ writes, and $$H_0$$, $$H_1$$ are the heads of the two layers. Layer 0 gives

$$
x_1=x_0+\sum_{h\in H_0}h(x_0)
$$

Layer 1 gives

$$
x_2=x_1+\sum_{h\in H_1}h(x_1)
$$

Now replace $$x_1$$ in the second line by the right side of the first line:

$$
\begin{aligned}
x_2&=\underbrace{x_0}_{\text{embedding}}\\
&\quad+\underbrace{\sum_{h\in H_0}h(x_0)}_{\text{8 heads of layer 0}}\\
&\quad+\underbrace{\sum_{h\in H_1}h(x_1)}_{\text{8 heads of layer 1}}
\end{aligned}
$$

That is the whole proof. The final stream is the embedding plus the output of every head, each added once. The real model also has the position embedding and one output bias per layer. So the final vector at one position has $$1+1+8+1+8+1=20$$ pieces.

**Why this is special.** In most networks the output of one layer goes through a non-linear function before the next layer sees it. Then the pieces cannot be pulled apart. In the transformer, nothing is ever applied to the stream itself; layers only add to it. Even ResNets apply non-linear functions on their residual path.

**Toy example.** In our 3-dimensional toy, say head 1 writes $$(0,0.5,0)$$ and head 2 writes $$(0.2,0,-0.3)$$:

$$
\begin{aligned}
x_\text{final}&=\begin{bmatrix}1\\0\\0\end{bmatrix}+\begin{bmatrix}0\\0.5\\0\end{bmatrix}+\begin{bmatrix}0.2\\0\\-0.3\end{bmatrix}\\
&=\begin{bmatrix}1.2\\0.5\\-0.3\end{bmatrix}
\end{aligned}
$$

Now turn this vector into scores. The **unembedding** $$W_{\mathrm{U}}$$ has one row per word, and each row gives one score, a **logit**. Our toy has four words (the, cat, dog, sat):

$$
W_{\mathrm{U}}=\begin{bmatrix}0&0&1\\2&0&0\\1&0&0\\0&2&0\end{bmatrix}
\begin{matrix}\leftarrow\text{the}\\\leftarrow\text{cat}\\\leftarrow\text{dog}\\\leftarrow\text{sat}\end{matrix}
$$

Now apply the unembedding. Because $$W_{\mathrm{U}}$$ is linear, $$W_{\mathrm{U}}(a+b+c)=W_{\mathrm{U}} a+W_{\mathrm{U}} b+W_{\mathrm{U}} c$$, so the logits split into one piece per writer:

$$
\begin{aligned}
W_{\mathrm{U}} x_\text{final}&=\underbrace{(0,2,1,0)}_{W_{\mathrm{U}} x_0}\\
&\quad+\underbrace{(0,0,0,1)}_{W_{\mathrm{U}} h_1}\\
&\quad+\underbrace{(-0.3,0.4,0.2,0)}_{W_{\mathrm{U}} h_2}\\
&=(-0.3,2.4,1.2,1.0)
\end{aligned}
$$

<figure class="fig"><svg viewBox="0 0 760 380" role="img" aria-label="Top: the embedding of "the" (1, 0, 0) plus what head 1 wrote (0, 0.5, 0) plus what head 2 wrote (0.2, 0, -0.3) equals the final vector (1.2, 0.5, -0.3). Bottom: multiplying each piece by the unembedding gives logits (0, 2, 1, 0), (0, 0, 0, 1) and (-0.3, 0.4, 0.2, 0), which add up to the final logits (-0.3, 2.4, 1.2, 1.0) for the, cat, dog and sat."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">1. The stream at the end is the sum of what everyone wrote</text><rect class="s1" x="60.0" y="60.0" width="46" height="26" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="83.0" y="77.0" text-anchor="middle">1</text><rect class="s1" x="60.0" y="90.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="83.0" y="107.0" text-anchor="middle">0</text><rect class="s1" x="60.0" y="120.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="83.0" y="137.0" text-anchor="middle">0</text><text class="t-tick" x="83.0" y="160.0" text-anchor="middle">x₀ (embedding)</text><text class="t-title" x="170.0" y="110.0" text-anchor="middle">+</text><rect class="s2" x="230.0" y="60.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="253.0" y="77.0" text-anchor="middle">0</text><rect class="s2" x="230.0" y="90.0" width="46" height="26" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="253.0" y="107.0" text-anchor="middle">0.5</text><rect class="s2" x="230.0" y="120.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="253.0" y="137.0" text-anchor="middle">0</text><text class="t-tick" x="253.0" y="160.0" text-anchor="middle">head 1 wrote</text><text class="t-title" x="340.0" y="110.0" text-anchor="middle">+</text><rect class="s3" x="400.0" y="60.0" width="46" height="26" rx="4" style="fill-opacity:0.47"/><text class="t-val" x="423.0" y="77.0" text-anchor="middle">0.2</text><rect class="s3" x="400.0" y="90.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="423.0" y="107.0" text-anchor="middle">0</text><rect class="s3" x="400.0" y="120.0" width="46" height="26" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="423.0" y="137.0" text-anchor="middle">-0.3</text><text class="t-tick" x="423.0" y="160.0" text-anchor="middle">head 2 wrote</text><text class="t-title" x="517.5" y="110.0" text-anchor="middle">=</text><rect class="s4" x="600.0" y="60.0" width="46" height="26" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="623.0" y="77.0" text-anchor="middle">1.2</text><rect class="s4" x="600.0" y="90.0" width="46" height="26" rx="4" style="fill-opacity:0.33"/><text class="t-val" x="623.0" y="107.0" text-anchor="middle">0.5</text><rect class="s4" x="600.0" y="120.0" width="46" height="26" rx="4" style="fill-opacity:0.24"/><text class="t-val" x="623.0" y="137.0" text-anchor="middle">-0.3</text><text class="t-tick" x="623.0" y="160.0" text-anchor="middle">x (final)</text><text class="t-title" x="24.0" y="206.0" text-anchor="start">2. Multiply by W<tspan baseline-shift="sub" style="font-size:72%">U</tspan>: the logits split into the same three pieces</text><text class="t-tick" x="50.0" y="248.0" text-anchor="end">the</text><text class="t-tick" x="50.0" y="278.0" text-anchor="end">cat</text><text class="t-tick" x="50.0" y="308.0" text-anchor="end">dog</text><text class="t-tick" x="50.0" y="338.0" text-anchor="end">sat</text><rect class="s1" x="60.0" y="232.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="83.0" y="249.0" text-anchor="middle">0</text><rect class="s1" x="60.0" y="262.0" width="46" height="26" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="83.0" y="279.0" text-anchor="middle">2</text><rect class="s1" x="60.0" y="292.0" width="46" height="26" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="83.0" y="309.0" text-anchor="middle">1</text><rect class="s1" x="60.0" y="322.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="83.0" y="339.0" text-anchor="middle">0</text><text class="t-math" x="83.0" y="364.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> x₀</text><text class="t-title" x="170.0" y="296.0" text-anchor="middle">+</text><rect class="s2" x="230.0" y="232.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="253.0" y="249.0" text-anchor="middle">0</text><rect class="s2" x="230.0" y="262.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="253.0" y="279.0" text-anchor="middle">0</text><rect class="s2" x="230.0" y="292.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="253.0" y="309.0" text-anchor="middle">0</text><rect class="s2" x="230.0" y="322.0" width="46" height="26" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="253.0" y="339.0" text-anchor="middle">1</text><text class="t-math" x="253.0" y="364.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> h₁</text><text class="t-title" x="340.0" y="296.0" text-anchor="middle">+</text><rect class="s3" x="400.0" y="232.0" width="46" height="26" rx="4" style="fill-opacity:0.51"/><text class="t-val" x="423.0" y="249.0" text-anchor="middle">-0.3</text><rect class="s3" x="400.0" y="262.0" width="46" height="26" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="423.0" y="279.0" text-anchor="middle">0.4</text><rect class="s3" x="400.0" y="292.0" width="46" height="26" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="423.0" y="309.0" text-anchor="middle">0.2</text><rect class="s3" x="400.0" y="322.0" width="46" height="26" rx="4" style="fill-opacity:0.10"/><text class="t-val" x="423.0" y="339.0" text-anchor="middle">0</text><text class="t-math" x="423.0" y="364.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> h₂</text><text class="t-title" x="517.5" y="296.0" text-anchor="middle">=</text><rect class="s4" x="600.0" y="232.0" width="46" height="26" rx="4" style="fill-opacity:0.17"/><text class="t-val" x="623.0" y="249.0" text-anchor="middle">-0.3</text><rect class="s4" x="600.0" y="262.0" width="46" height="26" rx="4" style="fill-opacity:0.65"/><text class="t-val" x="623.0" y="279.0" text-anchor="middle">2.4</text><rect class="s4" x="600.0" y="292.0" width="46" height="26" rx="4" style="fill-opacity:0.38"/><text class="t-val" x="623.0" y="309.0" text-anchor="middle">1.2</text><rect class="s4" x="600.0" y="322.0" width="46" height="26" rx="4" style="fill-opacity:0.33"/><text class="t-val" x="623.0" y="339.0" text-anchor="middle">1</text><text class="t-tick" x="623.0" y="364.0" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> x  (logits)</text></svg><figcaption>At the top, the final stream is the sum of what the embedding and the two heads wrote. At the bottom, multiplying each piece by W_U gives each piece's own logits, and they add up to the real logits. "cat" wins with 2.4, and we can see that 2.0 of it came from the embedding and 0.4 from head 2.</figcaption></figure>

**What it is useful for.** If the logits are a sum, you can ask **which piece pushed which token up**. In the toy, "cat" gets 2.4: 2.0 from the token itself, 0.4 from head 2. This is called **direct logit attribution**.

### Check it on the real model

Now test both claims on `attn-only-2l`. The prompt is the opening sentence of a well-known novel, cut off halfway through a name it has already used: *"Mr and Mrs Dursley, of number four, Privet Drive, were proud to say that they were perfectly normal. Mr and Mrs Durs"*. We split the stream at the last position into its 20 pieces and add them up (a shortened version of `circuits_part1.py`):

```python
logits, cache = model.run_with_cache(tokens)       # run once, keep every inner signal
pos = tokens.shape[1] - 1                          # the last position ("urs")
parts = [cache['hook_embed'][0, pos], cache['hook_pos_embed'][0, pos]]
for L in range(2):
    z = cache[f'blocks.{L}.attn.hook_z'][0, pos]   # [8, 64]: each head's result vector
    for h in range(8):
        parts.append(z[h] @ model.W_O[L, h])       # what head L.h writes: 512 numbers
    parts.append(model.b_O[L])                     # the layer's output bias
real = cache['blocks.1.hook_resid_post'][0, pos]   # the real final stream vector
print((sum(parts) - real).abs().max())
```

In words: `run_with_cache` runs the model once and keeps every inner signal. The first two pieces are the token and position embeddings. For each head, `hook_z` holds its 64-number result, and multiplying by its output matrix `W_O` gives the 512 numbers it writes. Each layer also adds a bias `b_O`. Finally we compare the sum with the real vector.

```text
== 3. THE RESIDUAL STREAM AT THE LAST POSITION, TAKEN APART (attn-only-2l)
  last tokens: ['.', ' Mr', ' and', ' Mrs', ' D', 'urs']  -> model predicts 'ley'
  top 5: 'ley' 0.988, 'leys' 0.005, 'ki' 0.000, 'y' 0.000, 'a' 0.000
  20 parts; |sum of parts - real residual vector| max = 2.38e-06; ||x_final|| = 21.37
  first 4 coordinates of the real vector: [-0.256, -0.06, -0.569, -0.621]
  first 4 coordinates of the sum:         [-0.256, -0.06, -0.569, -0.621]
```

The model finishes "Dursley" ("ley", probability 0.988). The 20 pieces add up to the real vector. The largest difference is 0.0000024, which is rounding noise. The stream really is a sum.

Now split the logit of "ley". One detail: before the unembedding, what is left of the last layer norm is "subtract the mean, divide by the size". Subtracting the mean is linear, so we apply it to each piece. The size is one number for the whole vector (0.945 here), so we divide every piece by it. Each piece's share is

$$
\begin{aligned}
\text{share of }p&=\frac{1}{0.945}\big(p-\text{mean}(p)\big)\\
&\qquad\cdot W_{\mathrm{U}}[\,:,\text{ley}\,]
\end{aligned}
$$

where $$W_{\mathrm{U}}[\,:,\text{ley}\,]$$ is the unembedding direction of "ley". The shares plus the unembedding bias add up to the real logit:

```text
  sum of all lines = 20.645; the model's real logit = 20.645
```

<figure class="fig"><svg viewBox="0 0 760 527" role="img" aria-label="Horizontal bars for the 21 parts of the residual stream at the last position, showing how much each adds to the logit of "ley". Head 1.6 adds 9.63, the layer 1 output bias 2.78, the unembedding bias 2.73, the token embedding 2.22; most other heads add less than 1.3 either way."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="24.0" text-anchor="start">Who pushed the logit of "ley"? Each part of the stream, one bar</text><text class="t-tick" x="24.0" y="44.0" text-anchor="start">attn-only-2l, last position of the prompt ("… Mrs D|urs"); the bars add up to the real logit 20.65</text><line class="grid" x1="270.0" y1="58.0" x2="270.0" y2="463.0"/><text class="t-muted" x="270.0" y="479.0" text-anchor="middle">-2</text><line class="grid" x1="330.0" y1="58.0" x2="330.0" y2="463.0"/><text class="t-muted" x="330.0" y="479.0" text-anchor="middle">0</text><line class="grid" x1="390.0" y1="58.0" x2="390.0" y2="463.0"/><text class="t-muted" x="390.0" y="479.0" text-anchor="middle">+2</text><line class="grid" x1="450.0" y1="58.0" x2="450.0" y2="463.0"/><text class="t-muted" x="450.0" y="479.0" text-anchor="middle">+4</text><line class="grid" x1="510.0" y1="58.0" x2="510.0" y2="463.0"/><text class="t-muted" x="510.0" y="479.0" text-anchor="middle">+6</text><line class="grid" x1="570.0" y1="58.0" x2="570.0" y2="463.0"/><text class="t-muted" x="570.0" y="479.0" text-anchor="middle">+8</text><line class="grid" x1="630.0" y1="58.0" x2="630.0" y2="463.0"/><text class="t-muted" x="630.0" y="479.0" text-anchor="middle">+10</text><line class="axis" x1="330.0" y1="58.0" x2="330.0" y2="463.0"/><text class="t-tick t-strong" x="256.0" y="77.5" text-anchor="end">token embedding</text><g class="mark"><title>embedding W_E t: +2.218</title><rect class="s1" x="330.0" y="67.0" width="66.5" height="13" rx="2"/></g><text class="t-val" x="402.5" y="77.5" text-anchor="start">+2.22</text><text class="t-tick" x="256.0" y="96.5" text-anchor="end">position embedding</text><g class="mark"><title>position W_pos: -0.102</title><rect class="s2" x="326.9" y="86.0" width="3.1" height="13" rx="2"/></g><text class="t-tick" x="336.0" y="96.5" text-anchor="start">-0.10</text><text class="t-tick" x="256.0" y="115.5" text-anchor="end">head 0.0</text><g class="mark"><title>head 0.0: +0.126</title><rect class="s1" x="330.0" y="105.0" width="3.8" height="13" rx="2"/></g><text class="t-tick" x="339.8" y="115.5" text-anchor="start">+0.13</text><text class="t-tick" x="256.0" y="134.5" text-anchor="end">head 0.1</text><g class="mark"><title>head 0.1: +0.805</title><rect class="s1" x="330.0" y="124.0" width="24.1" height="13" rx="2"/></g><text class="t-tick" x="360.1" y="134.5" text-anchor="start">+0.80</text><text class="t-tick" x="256.0" y="153.5" text-anchor="end">head 0.2</text><g class="mark"><title>head 0.2: +0.264</title><rect class="s1" x="330.0" y="143.0" width="7.9" height="13" rx="2"/></g><text class="t-tick" x="343.9" y="153.5" text-anchor="start">+0.26</text><text class="t-tick" x="256.0" y="172.5" text-anchor="end">head 0.3</text><g class="mark"><title>head 0.3: +0.828</title><rect class="s1" x="330.0" y="162.0" width="24.8" height="13" rx="2"/></g><text class="t-tick" x="360.8" y="172.5" text-anchor="start">+0.83</text><text class="t-tick" x="256.0" y="191.5" text-anchor="end">head 0.4</text><g class="mark"><title>head 0.4: -0.978</title><rect class="s2" x="300.7" y="181.0" width="29.3" height="13" rx="2"/></g><text class="t-tick" x="336.0" y="191.5" text-anchor="start">-0.98</text><text class="t-tick" x="256.0" y="210.5" text-anchor="end">head 0.5</text><g class="mark"><title>head 0.5: +0.795</title><rect class="s1" x="330.0" y="200.0" width="23.9" height="13" rx="2"/></g><text class="t-tick" x="359.9" y="210.5" text-anchor="start">+0.80</text><text class="t-tick" x="256.0" y="229.5" text-anchor="end">head 0.6</text><g class="mark"><title>head 0.6: +0.061</title><rect class="s1" x="330.0" y="219.0" width="1.8" height="13" rx="2"/></g><text class="t-tick" x="337.8" y="229.5" text-anchor="start">+0.06</text><text class="t-tick" x="256.0" y="248.5" text-anchor="end">head 0.7</text><g class="mark"><title>head 0.7: +0.227</title><rect class="s1" x="330.0" y="238.0" width="6.8" height="13" rx="2"/></g><text class="t-tick" x="342.8" y="248.5" text-anchor="start">+0.23</text><text class="t-tick" x="256.0" y="267.5" text-anchor="end">bias b<tspan baseline-shift="sub" style="font-size:72%">O</tspan> layer 0</text><g class="mark"><title>bias b_O layer 0: -0.281</title><rect class="s2" x="321.6" y="257.0" width="8.4" height="13" rx="2"/></g><text class="t-tick" x="336.0" y="267.5" text-anchor="start">-0.28</text><text class="t-tick" x="256.0" y="286.5" text-anchor="end">head 1.0</text><g class="mark"><title>head 1.0: +0.760</title><rect class="s1" x="330.0" y="276.0" width="22.8" height="13" rx="2"/></g><text class="t-tick" x="358.8" y="286.5" text-anchor="start">+0.76</text><text class="t-tick" x="256.0" y="305.5" text-anchor="end">head 1.1</text><g class="mark"><title>head 1.1: -0.356</title><rect class="s2" x="319.3" y="295.0" width="10.7" height="13" rx="2"/></g><text class="t-tick" x="336.0" y="305.5" text-anchor="start">-0.36</text><text class="t-tick" x="256.0" y="324.5" text-anchor="end">head 1.2</text><g class="mark"><title>head 1.2: -0.070</title><rect class="s2" x="327.9" y="314.0" width="2.1" height="13" rx="2"/></g><text class="t-tick" x="336.0" y="324.5" text-anchor="start">-0.07</text><text class="t-tick" x="256.0" y="343.5" text-anchor="end">head 1.3</text><g class="mark"><title>head 1.3: -0.387</title><rect class="s2" x="318.4" y="333.0" width="11.6" height="13" rx="2"/></g><text class="t-tick" x="336.0" y="343.5" text-anchor="start">-0.39</text><text class="t-tick" x="256.0" y="362.5" text-anchor="end">head 1.4</text><g class="mark"><title>head 1.4: +1.245</title><rect class="s1" x="330.0" y="352.0" width="37.3" height="13" rx="2"/></g><text class="t-tick" x="373.3" y="362.5" text-anchor="start">+1.24</text><text class="t-tick" x="256.0" y="381.5" text-anchor="end">head 1.5</text><g class="mark"><title>head 1.5: +0.095</title><rect class="s1" x="330.0" y="371.0" width="2.9" height="13" rx="2"/></g><text class="t-tick" x="338.9" y="381.5" text-anchor="start">+0.10</text><text class="t-tick t-strong" x="256.0" y="400.5" text-anchor="end">head 1.6</text><g class="mark"><title>head 1.6: +9.630</title><rect class="s1" x="330.0" y="390.0" width="288.9" height="13" rx="2"/></g><text class="t-val" x="624.9" y="400.5" text-anchor="start">+9.63</text><text class="t-tick" x="256.0" y="419.5" text-anchor="end">head 1.7</text><g class="mark"><title>head 1.7: +0.255</title><rect class="s1" x="330.0" y="409.0" width="7.7" height="13" rx="2"/></g><text class="t-tick" x="343.7" y="419.5" text-anchor="start">+0.26</text><text class="t-tick t-strong" x="256.0" y="438.5" text-anchor="end">bias b<tspan baseline-shift="sub" style="font-size:72%">O</tspan> layer 1</text><g class="mark"><title>bias b_O layer 1: +2.776</title><rect class="s1" x="330.0" y="428.0" width="83.3" height="13" rx="2"/></g><text class="t-val" x="419.3" y="438.5" text-anchor="start">+2.78</text><text class="t-tick t-strong" x="256.0" y="457.5" text-anchor="end">unembedding bias b<tspan baseline-shift="sub" style="font-size:72%">U</tspan></text><g class="mark"><title>unembedding bias b_U: +2.732</title><rect class="s1" x="330.0" y="447.0" width="82.0" height="13" rx="2"/></g><text class="t-val" x="418.0" y="457.5" text-anchor="start">+2.73</text><text class="t-tick" x="24.0" y="497.0" text-anchor="start">Blue pushes "ley" up, orange pushes it down. One head of the second layer (1.6) does almost half the work;</text><text class="t-tick" x="24.0" y="515.0" text-anchor="start">It looks back at "ley", the token that followed "urs" earlier in the prompt (attention 0.65), and copies it.</text></svg><figcaption>The logit of "ley" (20.65) split into 21 shares. One head of the second layer, head 1.6 (layer 1, head 6, both counted from 0), adds 9.63, almost half. The token embedding adds 2.22. The output bias of layer 1 and the unembedding bias add about 2.7 each, which is the paper's remark that biases mostly act like a fixed bias on the logits.</figcaption></figure>

Head 1.6 does almost half of the work. Where is it looking?

```text
  head 1.6 at the last position attends to: position 6 'ley' 0.65, position 0 '<|BOS|>' 0.33, position 7 ',' 0.00
```

It looks back at the "ley" that followed "urs" the first time, and pushes "ley" up. So this head continues a pattern from earlier in the text. That is [an induction head](part-6-induction-heads.md), found here with nothing more than addition.

### Big is not the same as useful

The run also prints how long each written vector is. It is tempting to think that the longest vector matters most. Look at four of the 20 pieces:

| who wrote it | length of the vector | added to the logit of "ley" |
|---|---|---|
| head 1.6 | 12.25 | +9.630 |
| bias of layer 1 | 12.09 | +2.776 |
| head 1.7 | 9.75 | +0.255 |
| token embedding | 4.55 | +2.218 |

Head 1.7 writes a vector more than twice as long as the embedding. But it adds about a ninth as much to "ley". The length says how loudly a head speaks. The dot product with the "ley" direction says whether it speaks about "ley". Only the second one counts here.

### Linear and additive: the key property

> [!PAPER] · Virtual Weights and the Residual Stream as a Communication Channel
> [![The paragraph on the deeply linear, additive structure of the residual stream and its lack of a privileged basis](/img/papers/circuits/p1-linear.png)](/img/papers/circuits/p1-linear.png)
>
> **What it says:** every layer reads with one linear map and writes, by adding, with another. One consequence is that the stream "doesn't have a privileged basis".
>
> **What it means:**
>
> "Linear" and "additive" are two different gifts. Linear means each layer reads with a matrix, so we can multiply matrices across layers ([virtual weights](circuits-virtual-weights-and-bandwidth.md)). Additive means each layer writes by adding, so we can split the stream into pieces, as we just did.
>
> "No privileged basis" follows from the same two facts. The model never looks at one dimension of the stream on its own. It only reads through matrices and writes by adding. So we can rotate the whole stream, rotate every matrix that touches it to match, and the output stays the same.

> [!DEFINITION] Basis and privileged basis
> A **basis** is a set of directions used to write a vector as a list of numbers; the usual one is "dimension 1, dimension 2, ...". A basis is **privileged** when the model treats those exact directions specially. An MLP does this: its GeLU acts on each number on its own. The residual stream has no such function, so no direction is special: dimension 7 means nothing by itself.

**Derivation.** Let $$R$$ be a rotation: a square matrix with $$R^\top R=I$$ (turning back undoes turning). Rotate the stream: $$x'=R x$$. A reader with matrix $$W$$ is replaced by $$W'=W R^\top$$. Then the reader sees

$$
\begin{aligned}
W'x'&=(W R^\top)(R x)\\
&=W(R^\top R)x\\
&=W I x=W x
\end{aligned}
$$

This is exactly what it saw before. A writer $$W_{\mathrm{O}}$$ becomes $$R\,W_{\mathrm{O}}$$. Every number in the stream changes; every output stays the same.

**Toy example.** Turn the last two dimensions of our toy by 90 degrees. The word "cat" has the vector $$(0,1,0)$$:

$$
\begin{aligned}
R&=\begin{bmatrix}1&0&0\\0&0&-1\\0&1&0\end{bmatrix}\\
R\begin{bmatrix}0\\1\\0\end{bmatrix}&=\begin{bmatrix}0\\0\\1\end{bmatrix}
\end{aligned}
$$

The stream vector of "cat" is now a different list of numbers. We must turn the reader too:

$$
\begin{aligned}
W_{\mathrm{U}}R^\top&=\begin{bmatrix}0&-1&0\\2&0&0\\1&0&0\\0&0&2\end{bmatrix}\\
W_{\mathrm{U}}R^\top\begin{bmatrix}0\\0\\1\end{bmatrix}&=\begin{bmatrix}0\\0\\0\\2\end{bmatrix}
\end{aligned}
$$

The old model gives $$W_{\mathrm{U}}(0,1,0)^\top=(0,0,0,2)$$, the same four logits. "sat" still wins.

**Real model.** We rotated all 512 dimensions of `attn-only-1l` at random, together with every matrix that reads or writes the stream. Only the all-ones direction stays fixed, because layer norm uses it:

```text
== 7. ROTATE THE RESIDUAL STREAM (attn-only-1l)
  rotation is orthogonal: max |R R^T - I| = 1.3e-06; keeps ones: 8.6e-08
  every weight that touches the stream changed (mean |change| in W_E: 0.218)
  largest change in any output logit: 9.6e-05
```

**What it is useful for.** It is a warning: "dimension 7 of the stream" has no meaning of its own, since a rotated model with a different dimension 7 behaves identically. Study the **matrices** that read and write the stream, and their products.

> [!TAKEAWAYS]
> - The final stream is the embedding plus everything the layers wrote, each added once.
> - In our model that is 20 pieces. They add up to the real vector, with an error of 0.0000024.
> - The logits split the same way. Of the 20.645 points for "ley", head 1.6 gave 9.63.
> - A long vector is not always a useful one. Head 1.7 wrote a long vector and gave 0.255.
> - No dimension of the stream is special. Turning the whole stream of a one-layer model moved no logit by more than 0.0001.

## Check yourself

<details>
<summary>Why can we not do the same split across an MLP layer?</summary>

An MLP applies a non-linear function to its input. The output for a sum is not the sum of the outputs, so the share of each piece is not defined.

</details>

<details>
<summary>In the toy, which writer gave "sat" its logit of 1.0?</summary>

Head 1. It wrote $$(0,0.5,0)$$, and the "sat" row of $$W_{\mathrm{U}}$$ is $$(0,2,0)$$. The product is 1.0.

</details>

<details>
<summary>Someone says "dimension 7 of the stream stores the topic". What is wrong?</summary>

Nothing in the model singles out dimension 7. A turned copy of the model gives the same answers with other numbers in dimension 7. A direction can have a meaning; a position in the list does not, by itself.

</details>

**Try it yourself.** Change head 2 in the toy to write $$(-0.4,0,0)$$. What is the new logit of "cat", and does "cat" still win? (Head 2 now gives $$2\times(-0.4)=-0.8$$, so "cat" has $$2-0.8=1.2$$. It still wins against "sat" with 1.0.)

Next: if every layer reads with a matrix and writes with a matrix, we can multiply the two. The product shows [which layers talk to each other](circuits-virtual-weights-and-bandwidth.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Virtual Weights and the Residual Stream as a Communication Channel" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [ResNet](https://arxiv.org/abs/1512.03385)

