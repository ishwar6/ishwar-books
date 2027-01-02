---
title: "Multi-Head Attention: Eight Ways to Read at Once"
description: "One attention step gives one blurred average. Eight small ones give eight sharp views for about the same price. The equation, the split and merge in code, and a real model rebuilt."
part: 3.3
covers: "§3.2.2"
date: 2026-10-18
tags: [transformer, attention, multi-head-attention, nlp, deep-learning]
---

Ask one person to summarise a meeting, and you get one view of it. Ask eight people, each with a different question in mind, and you get eight short notes. Together they say more than one long average.

One step of [attention](part-3-attention.md) compares a word with all the others and mixes them with one set of weights. But "it" may need the noun that it stands for and the verb that follows, both at once. This page shows how the paper splits one attention step into eight **heads**, and why that costs almost nothing extra.

## Multi-head attention {§3.2.2}

> [!PAPER] · §3.2.2
> [![The first paragraph of Section 3.2.2, with linearly project the queries, keys and values h times and perform the attention function in parallel highlighted](/img/papers/transformer/p3-multihead-1.png)](/img/papers/transformer/p3-multihead-1.png)
>
> **What it says:** instead of one attention function with $$d_{\text{model}}$$-dimensional vectors, the authors "linearly project the queries, keys and values $$h$$ times" with different, learned projections to $$d_k$$, $$d_k$$ and $$d_v$$ dimensions. On each version they "perform the attention function in parallel".
>
> **What it means:**
>
> One attention step gives each token one set of weights: one way to read the sentence. But a word often needs several things at once. "it" needs to know what it refers to. It also needs to know which verb comes next, and whether it is a subject. One weighted average must mix all of these into one blend.
>
> So the model runs several small attention steps side by side, the **heads**. Each head has its own three matrices, so it asks its own question with its own queries and keys. Think of a team of eight readers. One looks for the subject, one for the verb, one for the punctuation. Each writes a short note, and the notes are put together.

> [!DEFINITION] Linear projection
> Multiplying a vector by a learned matrix to get a new vector, often shorter. A 512-number vector times a 512 × 64 matrix gives a 64-number vector. Each head has its own matrices, so each head sees a different short summary of the same token.

> [!PAPER] · §3.2.2
> [![The rest of Section 3.2.2: the outputs are concatenated and projected; the MultiHead equation with Concat of head 1 to head h times W O, where head i is Attention of Q W i Q, K W i K, V W i V; the shapes of the projection matrices; and h = 8 heads with d k = d v = d model / h = 64](/img/papers/transformer/p3-multihead-2.png)](/img/papers/transformer/p3-multihead-2.png)
>
> **What it says:** the head outputs are "concatenated and once again projected". This lets the model attend to "different representation subspaces at different positions"; with a single head, "averaging inhibits this". The paper uses "$$h = 8$$ parallel attention layers", with $$d_k = d_v = d_{\text{model}}/h = 64$$, so the cost is "similar to that of single-head attention with full dimensionality".
>
> **What it means:**
>
> "Averaging inhibits this" is the key phrase. One head that must attend to the subject and to the verb ends up with a blurred average of both. Eight heads can each keep one sharp focus.
>
> The cost does not grow. Each head reads all 512 numbers of a token, but makes only 64 new numbers from them. For one pair of tokens, eight dot products of length 64 need $$8 \times 64 = 512$$ multiplications, the same as one of length 512. The model gets eight views for the price of one.
>
> After the heads, "Concat" puts the eight outputs of 64 numbers back next to each other: 512 numbers again. The matrix $$W^O$$ then mixes the notes of the eight heads into one vector for each token.

### The multi-head equation

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W^O, \qquad \text{head}_i = \text{Attention}(Q W_i^Q,\; K W_i^K,\; V W_i^V)
$$

Read it from the right. $$W_i^Q$$, $$W_i^K$$ and $$W_i^V$$ are the three matrices of head $$i$$, each of size $$512 \times 64$$. They turn the inputs into the queries, keys and values of that head. $$\text{Attention}$$ is Equation 1. $$\text{Concat}$$ puts the $$h$$ outputs side by side. $$W^O$$, of size $$512 \times 512$$, mixes them.

The parameter count with the base shapes: each head has three matrices of $$512 \times 64$$, and eight heads give $$3 \times 8 \times 512 \times 64 = 786{,}432$$ numbers. That is exactly three matrices of $$512 \times 512$$. With $$W^O$$ there are four, or 1,048,576 numbers. The equation of the paper has no bias. Our released model adds one bias vector of 512 to each of the four:

$$
4 \times 512 \times 512 + 4 \times 512 = 1{,}050{,}624
$$

### Multi-head attention from scratch, line by line

The multi-head equation hides one trick of the code. The paper writes $$h$$ separate matrices $$W_i^Q$$. Code keeps them side by side as one wide matrix $$W^Q$$ of size $$d_{\text{model}} \times d_{\text{model}}$$. It makes the queries of all heads with one product, and then cuts the result into $$h$$ pieces. The cut is two calls: `view` and `transpose`.

We follow a small example with real tensors: 2 sentences of 5 tokens, $$d_{\text{model}} = 16$$ and $$h = 4$$ heads, so $$d_k = 4$$. The comment at the end of a line says what it does.

```python
batch, n, d_model, h = 2, 5, 16, 4
d_k = d_model // h                                  # 4 numbers per head
x = torch.randn(batch, n, d_model)                  # the input: 2 sentences of 5 tokens, 16 numbers each
p = {f'W_{m}': torch.randn(d_model, d_model) / math.sqrt(d_model) for m in 'QKVO'}   # paper layout: x @ W
p.update({f'b_{m}': torch.randn(d_model) * 0.1 for m in 'QKVO'})

Qm = x @ p['W_Q'] + p['b_Q']                         # all 4 heads' queries in one product
Qs = Qm.view(batch, n, h, d_k)                       # cut the last axis into h pieces of d_k
Qh = Qs.transpose(1, 2)                              # move heads before tokens: each head is its own problem
Kh = (x @ p['W_K'] + p['b_K']).view(batch, n, h, d_k).transpose(1, 2)   # keys: the same three steps
Vh = (x @ p['W_V'] + p['b_V']).view(batch, n, h, d_k).transpose(1, 2)   # values: the same three steps
S = Qh @ Kh.transpose(-2, -1) / math.sqrt(d_k)       # one n x n score table per head
Wt = torch.softmax(S, dim=-1)                        # each row of each table adds up to 1
heads = Wt @ Vh                                      # each head mixes its own values
merged = heads.transpose(1, 2)                       # tokens first again
concat = merged.reshape(batch, n, h * d_k)           # the h pieces side by side: the paper's Concat
y_steps = concat @ p['W_O'] + p['b_O']               # W^O mixes what the heads found
```

The script prints the shape after every line:

```text
x                                    (2, 5, 16)   (batch, n, d_model)
Q = x W_Q + b_Q                      (2, 5, 16)   (batch, n, d_model)
Q.view(batch, n, h, d_k)             (2, 5, 4, 4)   (batch, n, h, d_k)
.transpose(1, 2)                     (2, 4, 5, 4)   (batch, h, n, d_k)
K, V the same way                    (2, 4, 5, 4)   (batch, h, n, d_k)
Q K^T / sqrt(d_k)                    (2, 4, 5, 5)   (batch, h, n, n)
softmax over the last axis           (2, 4, 5, 5)   (batch, h, n, n)
weights V                            (2, 4, 5, 4)   (batch, h, n, d_k)
.transpose(1, 2)                     (2, 5, 4, 4)   (batch, n, h, d_k)
.reshape(batch, n, h * d_k)          (2, 5, 16)   (batch, n, d_model)
concat W_O + b_O                     (2, 5, 16)   (batch, n, d_model)
```

<figure class="fig"><svg viewBox="0 0 916 240" role="img" aria-label="The split of multi-head attention. On the left, 5 tokens with 16 numbers each, coloured in 4 groups of 4. View cuts each row into 4 pieces. Transpose then makes 4 separate tables, one per head, each with 5 tokens of 4 numbers."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Split heads: (batch, n, d_model) -&gt; (batch, n, h, d_k) -&gt; (batch, h, n, d_k)</text><text class="t-note" x="30.0" y="48.0" text-anchor="start">Q: 5 tokens x 16 numbers</text><text class="t-tick" x="24.0" y="75.0" text-anchor="end">t1</text><rect class="box-1" x="30.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="52.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="74.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="96.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="118.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="140.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="162.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="184.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="206.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="228.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="250.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="272.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="294.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="316.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="338.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="360.0" y="60.0" width="20.0" height="20.0" rx="3"/><text class="t-tick" x="24.0" y="97.0" text-anchor="end">t2</text><rect class="box-1" x="30.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="52.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="74.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="96.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="118.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="140.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="162.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="184.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="206.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="228.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="250.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="272.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="294.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="316.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="338.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="360.0" y="82.0" width="20.0" height="20.0" rx="3"/><text class="t-tick" x="24.0" y="119.0" text-anchor="end">t3</text><rect class="box-1" x="30.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="52.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="74.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="96.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="118.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="140.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="162.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="184.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="206.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="228.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="250.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="272.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="294.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="316.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="338.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="360.0" y="104.0" width="20.0" height="20.0" rx="3"/><text class="t-tick" x="24.0" y="141.0" text-anchor="end">t4</text><rect class="box-1" x="30.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="52.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="74.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="96.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="118.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="140.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="162.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="184.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="206.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="228.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="250.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="272.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="294.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="316.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="338.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="360.0" y="126.0" width="20.0" height="20.0" rx="3"/><text class="t-tick" x="24.0" y="163.0" text-anchor="end">t5</text><rect class="box-1" x="30.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="52.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="74.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="96.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="118.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="140.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="162.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="184.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="206.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="228.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="250.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="272.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="294.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="316.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="338.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="360.0" y="148.0" width="20.0" height="20.0" rx="3"/><text class="t-tick" x="73.0" y="186.0" text-anchor="middle">head 1</text><text class="t-tick" x="161.0" y="186.0" text-anchor="middle">head 2</text><text class="t-tick" x="249.0" y="186.0" text-anchor="middle">head 3</text><text class="t-tick" x="337.0" y="186.0" text-anchor="middle">head 4</text><text class="t-muted" x="30.0" y="210.0" text-anchor="start">.view(batch, n, h, d_k) cuts each row</text><text class="t-muted" x="30.0" y="226.0" text-anchor="start">into 4 pieces; no number moves.</text><line class="edge-on" x1="402.0" y1="115.0" x2="462.0" y2="115.0" marker-end="url(#ah-on)"/><text class="t-tick" x="432.0" y="105.0" text-anchor="middle">transpose(1, 2)</text><text class="t-note" x="526.0" y="48.0" text-anchor="middle">head 1</text><rect class="box-1" x="482.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="504.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="526.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="548.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="482.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="504.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="526.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="548.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="482.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="504.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="526.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="548.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="482.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="504.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="526.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="548.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="482.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="504.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="526.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-1" x="548.0" y="148.0" width="20.0" height="20.0" rx="3"/><text class="t-note" x="632.0" y="48.0" text-anchor="middle">head 2</text><rect class="box-2" x="588.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="610.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="632.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="654.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="588.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="610.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="632.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="654.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="588.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="610.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="632.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="654.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="588.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="610.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="632.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="654.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="588.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="610.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="632.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-2" x="654.0" y="148.0" width="20.0" height="20.0" rx="3"/><text class="t-note" x="738.0" y="48.0" text-anchor="middle">head 3</text><rect class="box-3" x="694.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="716.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="738.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="760.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="694.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="716.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="738.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="760.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="694.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="716.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="738.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="760.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="694.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="716.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="738.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="760.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="694.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="716.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="738.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-3" x="760.0" y="148.0" width="20.0" height="20.0" rx="3"/><text class="t-note" x="844.0" y="48.0" text-anchor="middle">head 4</text><rect class="box-4" x="800.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="822.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="844.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="866.0" y="60.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="800.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="822.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="844.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="866.0" y="82.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="800.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="822.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="844.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="866.0" y="104.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="800.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="822.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="844.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="866.0" y="126.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="800.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="822.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="844.0" y="148.0" width="20.0" height="20.0" rx="3"/><rect class="box-4" x="866.0" y="148.0" width="20.0" height="20.0" rx="3"/><text class="t-muted" x="482.0" y="210.0" text-anchor="start">Each head is now its own 5 x 4 table: its own</text><text class="t-muted" x="482.0" y="226.0" text-anchor="start">queries for the same 5 tokens. Attention runs on each.</text></svg><figcaption>The split of multi-head attention, for 5 tokens of 16 numbers and 4 heads. View cuts each row of 16 numbers into 4 groups of 4, one colour per head. Transpose then makes 4 separate tables, one per head, each with the same 5 tokens and 4 numbers per token.</figcaption></figure>

Three lines do the real work. `view(batch, n, h, d_k)` reads the 16 numbers of each token as 4 groups of 4. No number moves; only the way we count them changes. `transpose(1, 2)` swaps the token axis and the head axis. Now the tensor is a stack of $$2 \times 4 = 8$$ small problems, one for each sentence and head.

Equation 1 then runs on all 8 problems at once, because `@` repeats over the leading axes. The scores have the shape (2, 4, 5, 5): one 5 × 5 table for each sentence and head. The way back is the mirror image. `transpose(1, 2)` puts the tokens first again, and `reshape` glues the 4 pieces of each token into 16 numbers. That is the paper's Concat, and $$W^O$$ then mixes the pieces.

> [!DEFINITION] Batch
> A group of inputs that the model processes together, as one tensor. Here the batch has 2 sentences. The batch axis comes first, and every step works on each sentence on its own.

### The block as three functions

The same steps fit in three short functions. `split_heads` and `merge_heads` are the two reshapes. `multi_head_attention` is the multi-head equation. It takes two inputs: `x_q` makes the queries, and `x_kv` makes the keys and values. For self-attention we pass the same tensor twice; for cross-attention we pass two different ones.

```python
def split_heads(t, h):
    """(batch, n, d_model) -> (batch, h, n, d_k): cut each token vector into h pieces, one per head."""
    batch, n, d_model = t.shape
    return t.view(batch, n, h, d_model // h).transpose(1, 2)

def merge_heads(t):
    """(batch, h, n, d_k) -> (batch, n, h * d_k): put the h pieces of each token side by side (Concat)."""
    batch, h, n, d_k = t.shape
    return t.transpose(1, 2).reshape(batch, n, h * d_k)

def multi_head_attention(x_q, x_kv, p, h, mask=None):
    """MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O, with head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V).
    x_q (batch, n_q, d_model) makes the queries. x_kv (batch, n_k, d_model) makes the keys and values:
    the same tensor for self-attention, the encoder output for cross-attention.
    p: W_Q, W_K, W_V, W_O of shape (d_model, d_model) and b_Q, b_K, b_V, b_O of shape (d_model,).
    The h matrices W_i^Q of the paper are the h column blocks of W_Q, each d_model x d_k."""
    Q = split_heads(x_q @ p['W_Q'] + p['b_Q'], h)     # (batch, h, n_q, d_k)
    K = split_heads(x_kv @ p['W_K'] + p['b_K'], h)    # (batch, h, n_k, d_k)
    V = split_heads(x_kv @ p['W_V'] + p['b_V'], h)    # (batch, h, n_k, d_v)
    heads, weights = attention(Q, K, V, mask)         # (batch, h, n_q, d_v), (batch, h, n_q, n_k)
    return merge_heads(heads) @ p['W_O'] + p['b_O'], weights   # (batch, n_q, d_model)
```

```text
step by step vs multi_head_attention(): max abs difference 0.0e+00
```

The function call is `y_ours, w_ours = multi_head_attention(x, x, p, h)`. It and the line-by-line code give the same output, with a difference of exactly 0. They do the same products in the same order.

### Method 2: torch.nn.MultiheadAttention

PyTorch has a ready-made block, `torch.nn.MultiheadAttention`. To compare it with our code, we copy our matrices into it. There is one trap. The library stores each matrix as (output size, input size) and computes $$x W^\top$$, while the paper writes $$x W$$. So we copy the transpose. The library also keeps $$W^Q$$, $$W^K$$ and $$W^V$$ in one tall matrix, `in_proj_weight`.

```python
mha = torch.nn.MultiheadAttention(d_model, h, batch_first=True)
with torch.no_grad():
    # The library stores each matrix as (out, in) and computes x @ W.T, so we copy the transpose.
    mha.in_proj_weight.copy_(torch.cat([p['W_Q'].T, p['W_K'].T, p['W_V'].T]))   # (3 d_model, d_model)
    mha.in_proj_bias.copy_(torch.cat([p['b_Q'], p['b_K'], p['b_V']]))
    mha.out_proj.weight.copy_(p['W_O'].T)
    mha.out_proj.bias.copy_(p['b_O'])
    y_lib, w_lib = mha(x, x, x, need_weights=True, average_attn_weights=False)
d_out = (y_ours - y_lib).abs().max().item()                  # Method 1 against Method 2: outputs
d_w = (w_ours - w_lib).abs().max().item()                      # and the attention weights of every head
causal = torch.tril(torch.ones(n, n, dtype=torch.bool))       # True = may look
with torch.no_grad():
    y_ours_c, _ = multi_head_attention(x, x, p, h, mask=causal)
    y_lib_c, _ = mha(x, x, x, attn_mask=~causal)                # nn.MultiheadAttention: True = may NOT look
d_causal = (y_ours_c - y_lib_c).abs().max().item()
n_par = sum(t.numel() for t in mha.parameters())
```

```text
library output (2, 5, 16), weights (2, 4, 5, 5)
output : max abs difference 4.8e-07
weights: max abs difference 1.2e-07
with the causal mask (library gets ~mask): max abs difference 3.6e-07
parameters: 1088 = 4 x 16 x 16 + 4 x 16
```

The outputs agree to $$4.8 \times 10^{-7}$$, and so do the attention weights of all 4 heads. The parameter count follows the same formula: 4 matrices of 16 × 16 and 4 bias vectors of 16 make 1,088.

Look at the mask line. For `nn.MultiheadAttention`, True in `attn_mask` means "may NOT look". That is the opposite of `scaled_dot_product_attention`, where True means "may look". So we pass `~causal`, the same table with True and False swapped. Libraries do not agree on this point, so check the meaning of each mask you use.

### Multi-head attention by hand, on a real model

The paper's own weights are not easy to run today. So we used a released model with the same shapes: Helsinki-NLP/opus-mt-en-de, an English-to-German translation Transformer. It has 6 encoder and 6 decoder layers, $$d_{\text{model}} = 512$$ and 8 heads. It is not the paper's model: it was trained on other data, with another tokenizer and other settings.

```text
== 3. Helsinki-NLP/opus-mt-en-de (MarianMT)
d_model 512, heads 8, d_k = d_v = 64, encoder layers 6, decoder layers 6
  q_proj   weight (512, 512)
  k_proj   weight (512, 512)
  v_proj   weight (512, 512)
  out_proj weight (512, 512)
parameters in one multi-head attention block: 1,050,624 (4 x 512 x 512 + 4 x 512 = 1,050,624)
source tokens: ['▁The', '▁cat', '▁sat', '▁on', '▁the', '▁mat', '▁because', '▁it', '▁was', '▁tired', '.', '</s>']
translation (greedy): Die Katze saß auf der Matte, weil sie müde war.
```

The library stores the eight $$W_i^Q$$ matrices as one $$512 \times 512$$ matrix, `q_proj`. PyTorch stores it transposed, so rows 1 to 64 belong to head 1, rows 65 to 128 to head 2, and so on. In the paper's layout they are columns. The count of 1,050,624 matches our hand count.

Then we caught the input of the first encoder attention block, and computed Equation 1 and the multi-head equation ourselves, with the model's weights:

```text
== 4. encoder layer 1 self-attention rebuilt by hand
x (12, 512) -> Q,K,V per head (8, 12, 64) -> weights (8, 12, 12) -> heads (8, 12, 64) -> concat (12, 512) -> W^O -> (12, 512)
largest difference from the library output: 0.0e+00
```

Follow the shapes. Twelve tokens of 512 numbers become, for each of 8 heads, twelve queries, keys and values of 64 numbers. Each head makes a $$12 \times 12$$ table of weights. Each head outputs twelve vectors of 64, and the concat brings back 512. Our result equals the library output exactly. The two lines of the paper, plus the biases, are the whole computation.

That rebuild used the library's own `q_proj` modules, so it did the same products as the library, in the same order. Next, we ran our own `multi_head_attention` function on the model's weights. A small helper reads the four matrices of a block and turns them into the layout of the paper:

```python
def marian_params(att):
    """Read one Marian attention block as the paper's matrices. nn.Linear stores (out, in): transpose to x @ W."""
    return dict(W_Q=att.q_proj.weight.T, b_Q=att.q_proj.bias, W_K=att.k_proj.weight.T, b_K=att.k_proj.bias,
                W_V=att.v_proj.weight.T, b_V=att.v_proj.bias, W_O=att.out_proj.weight.T, b_O=att.out_proj.bias)
```

> [!DEFINITION] Hook
> A small function that PyTorch calls each time a given module runs. We use hooks to save the input and the output of an attention block during a normal run of the model. Then we feed the same input to our own code.

With hooks on three blocks, we ran the model once on the English sentence and its German translation. Then we called our function on the input of the first encoder block:

```python
s = seen['encoder self-attention']
y, w = multi_head_attention(s['x_q'], s['x_q'], marian_params(blocks['encoder self-attention']), H)
diff = (y - s['y']).abs().max().item()                # against the output of the library's own block
```

```text
source 12 tokens, decoder input 14 tokens
encoder self-attention : x (1, 12, 512) -> weights (1, 8, 12, 12), max abs difference 1.5e-06
```

Our function matches the library to $$1.5 \times 10^{-6}$$, on outputs that reach 4.3. The products are the same, but our code orders the steps a little differently, so the last digits round differently. The same code also handles [the decoder and cross-attention blocks](tr-three-uses-of-attention.md); only the inputs and the mask change.

[![Terminal output of tx_part3.py with the results of these pages](/img/papers/transformer/part3-run.png)](/img/papers/transformer/part3-run.png)

What do the eight heads look at? Here is the top key of each head for the query "it", in the first encoder layer:

```text
layer 1, query "it" (position 7): top key per head
  head 1: [('▁tired', 0.75), ('</s>', 0.08)]
  head 2: [('▁it', 0.2), ('▁tired', 0.19)]
  head 3: [('</s>', 0.6), ('▁the', 0.1)]
  head 4: [('▁was', 0.33), ('▁mat', 0.17)]
  head 5: [('</s>', 0.41), ('▁the', 0.18)]
  head 6: [('</s>', 0.19), ('▁tired', 0.18)]
  head 7: [('</s>', 0.26), ('.', 0.2)]
  head 8: [('▁was', 0.68), ('</s>', 0.09)]
```

The heads do not agree, which is the point. Head 1 puts 0.75 of its weight on "tired". Head 8 puts 0.68 on "was", the next word. Head 2 spreads its weight. Several heads park weight on the end marker `</s>`, a common habit of trained models. Perhaps such a head has found nothing specific. 

This is one sentence and the first layer only, so do not read a fixed job into each head.

> [!TIP] Try it yourself
> A model has vectors of 768 numbers and 12 heads. How long is the query of one head? How many weights does one block have, with biases?
>
> <details><summary>Show the answer</summary>
>
> $$768 / 12 = 64$$ numbers. The block has $$4 \times 768 \times 768 + 4 \times 768 = 2{,}362{,}368$$ weights.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Several small attention steps run side by side.** Each head has its own matrices, so each can look for something else.
> - **The price stays about the same.** Eight heads of 64 numbers do the work of one head of 512.
> - **In code it is one wide product,** then `view` and `transpose` to split, and `transpose` and `reshape` to merge.
> - **One block with the base shapes has 1,050,624 weights,** biases included. Our own function gives the numbers of a released model to about $$1.5 \times 10^{-6}$$.

## Check yourself

<details><summary>Would 16 heads in place of 8 change the number of weights?</summary>

No, if each head gets 32 numbers in place of 64. The four wide matrices stay 512 × 512.

</details>

<details><summary>What does <i>W</i><sup>O</sup> do?</summary>

It mixes the results of the heads. Without it, each head would fill its own 64 places of the output.

</details>

<details><summary>Head 1 puts 0.75 of the weight of "it" on "tired". Is its job to find adjectives?</summary>

We cannot know that from one sentence. Look at many sentences before you give a head a job.

</details>

**Next:** the same block [serves three different purposes](tr-three-uses-of-attention.md) in the model.

## The paper and the code

`tx_part3.py` rebuilds a real block. `tx_part3b.py` holds the three functions.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.2.2 · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

