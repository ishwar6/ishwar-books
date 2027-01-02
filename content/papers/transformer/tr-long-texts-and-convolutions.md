---
title: "Long Texts, Small Windows and Convolutions"
description: "Attention gets expensive for long texts. A small window makes it cheap again and the way longer. Convolutions make the same trade. Then we score all the layers."
part: 4.3
covers: "§4, Table 1 (rows 3 and 4)"
date: 2026-10-18
tags: [transformer, attention, complexity, rnn, deep-learning]
---

At a dinner for eight, everyone can talk with everyone. At a wedding for two hundred, you talk with the people near you, and news from the far table reaches you through others.

[Attention](part-3-attention.md) lets every word talk with every word, and its work grows with the square of the length. For a sentence this is fine. For a book it is not. 

This page looks at two ways to talk only with neighbours. One is attention with a small window. The other is the **convolution**, which slides a small window of learned weights along the text. What do they save, and what do they cost?

## When sentences get long {§4}

> [!PAPER] · §4
> [![The lines of Section 4 about restricting self-attention to a neighborhood of size r, which would increase the maximum path length to O(n/r)](/img/papers/transformer/p4-restricted.png)](/img/papers/transformer/p4-restricted.png)
>
> **What it says:** "To improve computational performance for tasks involving very long sequences, self-attention could be restricted to considering only a neighborhood of size r ... This would increase the maximum path length to $$O(n/r)$$. We plan to investigate this approach further in future work."
>
> **What it means:**
>
> The authors saw the weak point in their own table. The $$n^2$$ term is harmless for sentences but grows fast for whole documents. Their fix is a window. Each word looks only at the $$r$$ words around it, so the cost falls from $$n^2 \cdot d$$ to $$r \cdot n \cdot d$$.
>
> The price is the path. Word 1 can no longer see word 1,000 in one step. The signal must hop from window to window, about $$n / r$$ hops. With $$n = 8{,}192$$ and $$r = 16$$, the core cost falls from about 34 billion to about 67 million multiplications, 512 times less. But the longest path grows from 1 to hundreds of hops.
>
> How many? The formula $$n/r$$ gives 512. With a window centred on the word, each hop moves only about $$r/2 = 8$$ places, so it is about 1,024. Big-O notation hides this factor of 2.
>
> Many later models for long text compute only chosen pairs of words, which is called sparse attention. Some, such as Longformer, add a few global tokens that see every word. One layer carries news into a global token, and the next carries it to any other word, so paths stay short. The trade-off in this one sentence is the same trade-off they all balance.

### Restricted attention in code

The window is one more mask, like [the decoder mask](tr-three-uses-of-attention.md#the-mask-no-looking-ahead). Query $$i$$ may look at key $$j$$ only if the two are at most $$\lfloor r/2 \rfloor$$ positions apart. Here is the mask for 10 tokens and a window of $$r = 5$$, built with two loops:

```python
n2, r = 10, 5
half = r // 2
local = torch.zeros(n2, n2, dtype=torch.bool)
for i in range(n2):
    for j in range(n2):
        local[i, j] = abs(i - j) <= half        # key j is inside the window of query i
```

```text
window mask (1 = may look):
   1 1 1 0 0 0 0 0 0 0
   1 1 1 1 0 0 0 0 0 0
   1 1 1 1 1 0 0 0 0 0
   0 1 1 1 1 1 0 0 0 0
   0 0 1 1 1 1 1 0 0 0
   0 0 0 1 1 1 1 1 0 0
   0 0 0 0 1 1 1 1 1 0
   0 0 0 0 0 1 1 1 1 1
   0 0 0 0 0 0 1 1 1 1
   0 0 0 0 0 0 0 1 1 1
allowed pairs: 44 of 100 (at most r = 5 per row)
```

The mask is a band along the diagonal. Each row has at most 5 ones. The rows at the two ends have fewer, because their window runs past the end of the sentence. Our attention function with this mask gives the same output as the library with the same mask. Our code needs an odd width, so that the window has a centre.

```python
def masked_attention(q, k, v, mask):
    """Equation 1 with a mask: computes all n x n scores, then hides the ones outside the window."""
    scores = q @ k.T / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(~mask, float('-inf'))
    return torch.softmax(scores, dim=-1) @ v
```

There is a catch. The masked version still computes all $$n \times n$$ scores, and then throws most of them away. It saves no work at all. To get the $$r \cdot n \cdot d$$ of Table 1, the code must compute only the scores inside the window. `banded_attention` does that. For each query, it cuts out the $$r$$ keys and values of its window with `unfold`, and computes $$r$$ dot products.

```python
def banded_attention(q, k, v, r):
    """The same result, but each query computes only its r scores: n * r work in place of n * n."""
    n, d = q.shape
    half = r // 2
    kp = F.pad(k, (0, 0, half, half))                # (n + 2 half, d): zero rows before the start and after the end
    vp = F.pad(v, (0, 0, half, half))
    k_win = kp.unfold(0, r, 1)                       # (n, d, r): for query i, the keys i - half ... i + half
    v_win = vp.unfold(0, r, 1)                       # (n, d, r)
    scores = (q.unsqueeze(1) @ k_win).squeeze(1) / math.sqrt(d)    # (n, r): r dot products per query
    pos = torch.arange(n).unsqueeze(1) + torch.arange(r) - half      # (n, r): the real position of each window slot
    scores = scores.masked_fill((pos < 0) | (pos >= n), float('-inf'))   # slots outside the sentence are padding
    w = torch.softmax(scores, dim=-1)                # (n, r)
    return (v_win @ w.unsqueeze(2)).squeeze(2)       # (n, d): mix the r values of each window

q, kk, v = torch.randn(n2, 16), torch.randn(n2, 16), torch.randn(n2, 16)
o_mask = masked_attention(q, kk, v, local)
o_lib = F.scaled_dot_product_attention(q, kk, v, attn_mask=local)
o_band = banded_attention(q, kk, v, r)
d_lib = (o_mask - o_lib).abs().max().item()       # Method 1 (our mask) against Method 2 (the library)
d_band = (o_band - o_mask).abs().max().item()     # the banded version against the masked one
```

```text
masked (ours) vs F.scaled_dot_product_attention(attn_mask): max abs difference 0.0e+00
banded (n * r scores) vs masked (n * n scores):              max abs difference 1.2e-07
```

<figure class="fig"><svg viewBox="0 0 864 372" role="img" aria-label="Restricted self-attention for 10 tokens and a window of 5. On the left, the 10 by 10 mask, with a diagonal band of 44 allowed pairs. On the right, the same band stored as 10 rows of 5 slots, so only the scores inside the window are computed."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Restricted self-attention, n = 10, window r = 5</text><text class="t-note" x="50.0" y="48.0" text-anchor="start">mask: all n x n = 100 pairs</text><text class="t-tick" x="42.0" y="76.0" text-anchor="end">q1</text><rect class="box-1" x="51.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="75.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="99.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="123.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="147.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="171.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="195.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="219.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="243.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="267.0" y="61.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="42.0" y="100.0" text-anchor="end">q2</text><rect class="box-1" x="51.0" y="85.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="75.0" y="85.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="99.0" y="85.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="123.0" y="85.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="147.0" y="85.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="171.0" y="85.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="195.0" y="85.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="219.0" y="85.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="243.0" y="85.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="267.0" y="85.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="42.0" y="124.0" text-anchor="end">q3</text><rect class="box-1" x="51.0" y="109.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="75.0" y="109.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="99.0" y="109.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="123.0" y="109.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="147.0" y="109.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="171.0" y="109.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="195.0" y="109.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="219.0" y="109.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="243.0" y="109.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="267.0" y="109.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="42.0" y="148.0" text-anchor="end">q4</text><rect class="box-ghost" x="51.0" y="133.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="75.0" y="133.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="99.0" y="133.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="123.0" y="133.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="147.0" y="133.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="171.0" y="133.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="195.0" y="133.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="219.0" y="133.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="243.0" y="133.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="267.0" y="133.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="42.0" y="172.0" text-anchor="end">q5</text><rect class="box-ghost" x="51.0" y="157.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="75.0" y="157.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="99.0" y="157.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="123.0" y="157.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="147.0" y="157.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="171.0" y="157.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="195.0" y="157.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="219.0" y="157.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="243.0" y="157.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="267.0" y="157.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="42.0" y="196.0" text-anchor="end">q6</text><rect class="box-ghost" x="51.0" y="181.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="75.0" y="181.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="99.0" y="181.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="123.0" y="181.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="147.0" y="181.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="171.0" y="181.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="195.0" y="181.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="219.0" y="181.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="243.0" y="181.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="267.0" y="181.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="42.0" y="220.0" text-anchor="end">q7</text><rect class="box-ghost" x="51.0" y="205.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="75.0" y="205.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="99.0" y="205.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="123.0" y="205.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="147.0" y="205.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="171.0" y="205.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="195.0" y="205.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="219.0" y="205.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="243.0" y="205.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="267.0" y="205.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="42.0" y="244.0" text-anchor="end">q8</text><rect class="box-ghost" x="51.0" y="229.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="75.0" y="229.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="99.0" y="229.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="123.0" y="229.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="147.0" y="229.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="171.0" y="229.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="195.0" y="229.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="219.0" y="229.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="243.0" y="229.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="267.0" y="229.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="42.0" y="268.0" text-anchor="end">q9</text><rect class="box-ghost" x="51.0" y="253.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="75.0" y="253.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="99.0" y="253.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="123.0" y="253.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="147.0" y="253.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="171.0" y="253.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="195.0" y="253.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="219.0" y="253.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="243.0" y="253.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="267.0" y="253.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="42.0" y="292.0" text-anchor="end">q10</text><rect class="box-ghost" x="51.0" y="277.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="75.0" y="277.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="99.0" y="277.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="123.0" y="277.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="147.0" y="277.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="171.0" y="277.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="195.0" y="277.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="219.0" y="277.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="243.0" y="277.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="267.0" y="277.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="62.0" y="316.0" text-anchor="middle">k1</text><text class="t-tick" x="86.0" y="316.0" text-anchor="middle">k2</text><text class="t-tick" x="110.0" y="316.0" text-anchor="middle">k3</text><text class="t-tick" x="134.0" y="316.0" text-anchor="middle">k4</text><text class="t-tick" x="158.0" y="316.0" text-anchor="middle">k5</text><text class="t-tick" x="182.0" y="316.0" text-anchor="middle">k6</text><text class="t-tick" x="206.0" y="316.0" text-anchor="middle">k7</text><text class="t-tick" x="230.0" y="316.0" text-anchor="middle">k8</text><text class="t-tick" x="254.0" y="316.0" text-anchor="middle">k9</text><text class="t-tick" x="278.0" y="316.0" text-anchor="middle">k10</text><line class="edge-on" x1="314.0" y1="180.0" x2="374.0" y2="180.0" marker-end="url(#ah-on)"/><text class="t-tick" x="344.0" y="170.0" text-anchor="middle">keep the band</text><text class="t-note" x="414.0" y="48.0" text-anchor="start">band: n x r = 50 slots</text><text class="t-tick" x="406.0" y="76.0" text-anchor="end">q1</text><rect class="box-ghost" x="415.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="439.0" y="61.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="463.0" y="61.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="474.0" y="76.0" text-anchor="middle">1</text><rect class="box-1" x="487.0" y="61.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="498.0" y="76.0" text-anchor="middle">2</text><rect class="box-1" x="511.0" y="61.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="522.0" y="76.0" text-anchor="middle">3</text><text class="t-tick" x="406.0" y="100.0" text-anchor="end">q2</text><rect class="box-ghost" x="415.0" y="85.0" width="22.0" height="22.0" rx="3"/><rect class="box-1" x="439.0" y="85.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="450.0" y="100.0" text-anchor="middle">1</text><rect class="box-1" x="463.0" y="85.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="474.0" y="100.0" text-anchor="middle">2</text><rect class="box-1" x="487.0" y="85.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="498.0" y="100.0" text-anchor="middle">3</text><rect class="box-1" x="511.0" y="85.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="522.0" y="100.0" text-anchor="middle">4</text><text class="t-tick" x="406.0" y="124.0" text-anchor="end">q3</text><rect class="box-1" x="415.0" y="109.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="426.0" y="124.0" text-anchor="middle">1</text><rect class="box-1" x="439.0" y="109.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="450.0" y="124.0" text-anchor="middle">2</text><rect class="box-1" x="463.0" y="109.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="474.0" y="124.0" text-anchor="middle">3</text><rect class="box-1" x="487.0" y="109.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="498.0" y="124.0" text-anchor="middle">4</text><rect class="box-1" x="511.0" y="109.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="522.0" y="124.0" text-anchor="middle">5</text><text class="t-tick" x="406.0" y="148.0" text-anchor="end">q4</text><rect class="box-1" x="415.0" y="133.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="426.0" y="148.0" text-anchor="middle">2</text><rect class="box-1" x="439.0" y="133.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="450.0" y="148.0" text-anchor="middle">3</text><rect class="box-1" x="463.0" y="133.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="474.0" y="148.0" text-anchor="middle">4</text><rect class="box-1" x="487.0" y="133.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="498.0" y="148.0" text-anchor="middle">5</text><rect class="box-1" x="511.0" y="133.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="522.0" y="148.0" text-anchor="middle">6</text><text class="t-tick" x="406.0" y="172.0" text-anchor="end">q5</text><rect class="box-1" x="415.0" y="157.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="426.0" y="172.0" text-anchor="middle">3</text><rect class="box-1" x="439.0" y="157.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="450.0" y="172.0" text-anchor="middle">4</text><rect class="box-1" x="463.0" y="157.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="474.0" y="172.0" text-anchor="middle">5</text><rect class="box-1" x="487.0" y="157.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="498.0" y="172.0" text-anchor="middle">6</text><rect class="box-1" x="511.0" y="157.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="522.0" y="172.0" text-anchor="middle">7</text><text class="t-tick" x="406.0" y="196.0" text-anchor="end">q6</text><rect class="box-1" x="415.0" y="181.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="426.0" y="196.0" text-anchor="middle">4</text><rect class="box-1" x="439.0" y="181.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="450.0" y="196.0" text-anchor="middle">5</text><rect class="box-1" x="463.0" y="181.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="474.0" y="196.0" text-anchor="middle">6</text><rect class="box-1" x="487.0" y="181.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="498.0" y="196.0" text-anchor="middle">7</text><rect class="box-1" x="511.0" y="181.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="522.0" y="196.0" text-anchor="middle">8</text><text class="t-tick" x="406.0" y="220.0" text-anchor="end">q7</text><rect class="box-1" x="415.0" y="205.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="426.0" y="220.0" text-anchor="middle">5</text><rect class="box-1" x="439.0" y="205.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="450.0" y="220.0" text-anchor="middle">6</text><rect class="box-1" x="463.0" y="205.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="474.0" y="220.0" text-anchor="middle">7</text><rect class="box-1" x="487.0" y="205.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="498.0" y="220.0" text-anchor="middle">8</text><rect class="box-1" x="511.0" y="205.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="522.0" y="220.0" text-anchor="middle">9</text><text class="t-tick" x="406.0" y="244.0" text-anchor="end">q8</text><rect class="box-1" x="415.0" y="229.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="426.0" y="244.0" text-anchor="middle">6</text><rect class="box-1" x="439.0" y="229.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="450.0" y="244.0" text-anchor="middle">7</text><rect class="box-1" x="463.0" y="229.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="474.0" y="244.0" text-anchor="middle">8</text><rect class="box-1" x="487.0" y="229.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="498.0" y="244.0" text-anchor="middle">9</text><rect class="box-1" x="511.0" y="229.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="522.0" y="244.0" text-anchor="middle">10</text><text class="t-tick" x="406.0" y="268.0" text-anchor="end">q9</text><rect class="box-1" x="415.0" y="253.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="426.0" y="268.0" text-anchor="middle">7</text><rect class="box-1" x="439.0" y="253.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="450.0" y="268.0" text-anchor="middle">8</text><rect class="box-1" x="463.0" y="253.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="474.0" y="268.0" text-anchor="middle">9</text><rect class="box-1" x="487.0" y="253.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="498.0" y="268.0" text-anchor="middle">10</text><rect class="box-ghost" x="511.0" y="253.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="406.0" y="292.0" text-anchor="end">q10</text><rect class="box-1" x="415.0" y="277.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="426.0" y="292.0" text-anchor="middle">8</text><rect class="box-1" x="439.0" y="277.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="450.0" y="292.0" text-anchor="middle">9</text><rect class="box-1" x="463.0" y="277.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="474.0" y="292.0" text-anchor="middle">10</text><rect class="box-ghost" x="487.0" y="277.0" width="22.0" height="22.0" rx="3"/><rect class="box-ghost" x="511.0" y="277.0" width="22.0" height="22.0" rx="3"/><text class="t-tick" x="426.0" y="316.0" text-anchor="middle">-2</text><text class="t-tick" x="450.0" y="316.0" text-anchor="middle">-1</text><text class="t-tick" x="474.0" y="316.0" text-anchor="middle">0</text><text class="t-tick" x="498.0" y="316.0" text-anchor="middle">+1</text><text class="t-tick" x="522.0" y="316.0" text-anchor="middle">+2</text><text class="t-muted" x="20.0" y="344.0" text-anchor="start">Left: a mask still computes all 100 scores and hides 56. Right: the band computes only the 44 real ones (number = key position);</text><text class="t-muted" x="20.0" y="360.0" text-anchor="start">the 6 empty slots at the ends are padding. The work falls from n x n to n x r.</text></svg><figcaption>Restricted self-attention for 10 tokens and a window of 5. Left: the mask, a band of 44 allowed pairs in a table of 100. Right: the same band stored as 10 rows of 5 slots, so that only the scores inside the window are computed. The number in each slot is the position of its key; empty slots at the two ends are padding. So 50 slots hold 44 real pairs.</figcaption></figure>

The banded version matches the masked one to $$1.2 \times 10^{-7}$$, and the masked one matches the library exactly. Now count the work. We ran both versions under the FLOP counter, with $$d = 64$$ and a window of 17:

```python
d3, r3 = 64, 17
for n3 in [256, 1024, 4096]:
    q, kk, v = torch.randn(n3, d3), torch.randn(n3, d3), torch.randn(n3, d3)
    mask = (torch.arange(n3).unsqueeze(1) - torch.arange(n3)).abs() <= r3 // 2
    fm = flops(masked_attention, q, kk, v, mask)
    fb = flops(banded_attention, q, kk, v, r3)               # window of 17: 8 on each side and the centre
```

```text
FLOPs of the two versions, d = 64, r = 17 (FlopCounterMode, matrix products only)
     n   masked n x n  banded n x r  ratio
   256     16,777,216     1,114,112     15
  1024    268,435,456     4,456,448     60
  4096  4,294,967,296    17,825,792    241
```

At 256 tokens, the band does 15 times less work than the full table. At 4,096 tokens, it does 241 times less, and the gap keeps growing with $$n$$. That is the gain the authors had in mind. The price is the path: [our table of paths](tr-waiting-steps-and-paths.md#the-path-length-in-code) shows that a window of 17 needs 13 layers to connect 100 tokens.

## Why not convolutions? {§4}

> [!PAPER] · §4
> [![The paragraph of Section 4 on convolutional layers: a kernel of width k does not connect all pairs, a stack of O(n/k) layers or O(log_k(n)) dilated layers is needed, convolutions cost k times more than recurrent layers, and separable convolutions cost the same as self-attention plus a feed-forward layer](/img/papers/transformer/p4-conv.png)](/img/papers/transformer/p4-conv.png)
>
> **What it says:** "A single convolutional layer with kernel width k < n does not connect all pairs of input and output positions. Doing so requires a stack of $$O(n/k)$$ convolutional layers in the case of contiguous kernels, or $$O(\log_k(n))$$ in the case of dilated convolutions." They are "more expensive than recurrent layers, by a factor of k". Even a separable convolution with $$k = n$$ costs the same as "the combination of a self-attention layer and a point-wise feed-forward layer, the approach we take in our model."
>
> **What it means:**
>
> A convolution is a small window that slides along the sentence. With kernel width $$k = 3$$, each output sees three words. They can be the word and one on each side (centred), or the word and the two before it (one-sided). To see further, you stack layers: two layers see 5 words, three layers see 7. Each layer adds $$k - 1 = 2$$ words of reach.
>
> A dilated convolution spreads its window out: layer 1 looks at neighbours, layer 2 at positions 3 apart, layer 3 at positions 9 apart. Then the reach grows as $$k^L$$, much faster.
>
> The cost is $$k$$ times the recurrent cost, because each output mixes $$k$$ input vectors with a $$d \times d$$ matrix each. ConvS2S and ByteNet, [two earlier translation models](tr-the-models-that-came-closest.md), paid this cost to get rid of the waiting steps of recurrence. Self-attention removes the waiting steps too, and also makes the path short.
>
> The last two sentences, about separable convolutions, get their own box further down.

> [!DEFINITION] Dilated convolution
> A convolution whose window has gaps. With kernel 3 and dilation 3, a centred window looks at positions $$t - 3$$, $$t$$ and $$t + 3$$. A one-sided window looks at $$t$$, $$t - 3$$ and $$t - 6$$. Stacking layers with dilations 1, 3, 9, ... lets $$L$$ layers see $$3^L$$ positions.

Our script counts the layers that a one-sided kernel of width 3 needs to connect the first and the last word:

```text
5. Layers needed to connect position 1 and position n (kernel k = 3)
  n =   10: contiguous    5 layers, dilated  3 layers, self-attention 1 layer, RNN 9 steps
  n =   27: contiguous   13 layers, dilated  3 layers, self-attention 1 layer, RNN 26 steps
  n =  100: contiguous   50 layers, dilated  5 layers, self-attention 1 layer, RNN 99 steps
  n =  512: contiguous  256 layers, dilated  6 layers, self-attention 1 layer, RNN 511 steps
```

The formulas behind the counts: $$L$$ contiguous layers reach $$1 + L(k-1)$$ positions, and $$L$$ dilated layers reach $$k^L$$. For $$n = 27$$, contiguous layers need $$\lceil 26 / 2 \rceil = 13$$, and dilated layers need $$\log_3 27 = 3$$, because $$3^3 = 27$$. Self-attention needs 1 layer for every $$n$$.

> [!PAPER] · §4
> [![The lines of Section 4 on stacking convolutions, with O(n/k) convolutional layers in the case of contiguous kernels, O(logk(n)) in the case of dilated convolutions and increasing the length of the longest paths highlighted](/img/papers/transformer/p4-dilated.png)](/img/papers/transformer/p4-dilated.png)
>
> **What it says:** connecting all positions "requires a stack of $$O(n/k)$$ convolutional layers in the case of contiguous kernels, or $$O(\log_k(n))$$ in the case of dilated convolutions [18], increasing the length of the longest paths between any two positions in the network."
>
> **What it means:**
>
> The key words are at the end: "increasing the length of the longest paths". A stack of convolutions does connect word 1 and word 27 in the end. But the connection runs through every layer of the stack, so the path is as long as the stack. Dilation makes the stack short, but its height still grows with $$n$$.
>
> Reference [18] is ByteNet, a translation model built from dilated convolutions. The gaps in its windows double from layer to layer: 1, 2, 4, 8, 16. Then the cycle starts again. The logarithm is for gaps that keep growing without a limit, as in our example with 1, 3, 9.

Multiplying [tables of links](tr-waiting-steps-and-paths.md#the-path-length-in-code) is one method to count these layers. A second method uses real layers. We build a stack of random one-sided convolutions and ask autograd whether the last output depends on the first input. A gradient that is not 0 proves a path. A gradient of 0 alone does not prove that there is none, so we read it together with the tables of links.

```python
def conv_stack_grad(n, L, dilated=False):
    """Method 2: a real stack of L random one-sided Conv1d layers (kernel 3). Is d out_n / d x_1 zero?"""
    g = torch.Generator().manual_seed(L)
    x = torch.randn(1, 8, n, generator=g, requires_grad=True)         # 8 channels, n positions
    h = x
    for l in range(L):
        dil = 3 ** l if dilated else 1
        w = torch.randn(8, 8, 3, generator=g)
        h = F.pad(h, (2 * dil, 0))                                     # pad on the left only: output t reads t, t - dil, t - 2 dil
        h = torch.tanh(F.conv1d(h, w, dilation=dil))
    h[0, :, n - 1].sum().backward()                                    # the last output ...
    return x.grad[0, :, 0].abs().sum().item()                          # ... and its gradient at the first input

for L, dil in [(12, False), (13, False), (2, True), (3, True)]:
    gsum = conv_stack_grad(27, L, dil)
```

```text
Method 2: real stacks of random Conv1d layers, n = 27, |d out_27 / d x_1|
  contiguous 12 layers: 0.000e+00  (not connected)
  contiguous 13 layers: 7.305e-05  (connected)
  dilated     2 layers: 0.000e+00  (not connected)
  dilated     3 layers: 3.317e-02  (connected)
```

With 12 contiguous layers, the gradient is exactly 0. The formula agrees: 12 layers reach only 25 positions, so word 1 is out of reach. With 13 layers, a path appears. The dilated stack connects in 3 layers and not in 2. Both methods give the counts of the formulas.

> [!PAPER] · §4
> [![The lines of Section 4 on separable convolutions, with decrease the complexity considerably, Even with k = n, and equal to the combination of a self-attention layer and a point-wise feed-forward layer highlighted](/img/papers/transformer/p4-separable.png)](/img/papers/transformer/p4-separable.png)
>
> **What it says:** "Separable convolutions [6], however, decrease the complexity considerably, to $$O(k \cdot n \cdot d + n \cdot d^2)$$. Even with $$k = n$$, however, the complexity of a separable convolution is equal to the combination of a self-attention layer and a point-wise feed-forward layer, the approach we take in our model."
>
> **What it means:**
>
> This is a neat argument. A separable convolution splits the work into a cheap per-channel window and a $$d \times d$$ mix. With a window as wide as the whole sentence, its cost equals one attention layer plus one feed-forward layer. That pair is the content of one Transformer block. So the Transformer reaches the full sentence, and its cost grows no faster than that of this cheaper kind of convolution.
>
> "Equal" is a statement about growth, in Big-O notation. The real numbers differ: the feed-forward network of the paper widens each vector from 512 to 2048 numbers and brings it back. That is $$2 \times 512 \times 2048 = 8 \cdot 512^2$$ for each word. So it costs $$8 \cdot n \cdot d^2$$ multiply-adds, not $$n \cdot d^2$$.
>
> [Our count in code](part-4-why-self-attention.md#counting-the-work-in-code) has a row for it. With $$k = 3$$ and 27 tokens, the separable convolution needs 7,119,360 multiply-adds, against 21,233,664 for the ordinary one. The FLOP counter agrees on both.

With $$k = n$$, the term $$k \cdot n \cdot d$$ becomes $$n^2 \cdot d$$, the cost of self-attention, and $$n \cdot d^2$$ is the cost of a point-wise feed-forward layer. So both grow in the same way, and both have a path of length 1.

## A side benefit: we can look inside {§4}

> [!PAPER] · §4
> [![The paragraph of Section 4 that says self-attention could yield more interpretable models, and that individual attention heads learn different tasks related to the syntactic and semantic structure of sentences](/img/papers/transformer/p4-interpret.png)](/img/papers/transformer/p4-interpret.png)
>
> **What it says:** "As side benefit, self-attention could yield more interpretable models." The authors inspect attention distributions and find that "individual attention heads clearly learn to perform different tasks, many appear to exhibit behavior related to the syntactic and semantic structure of the sentences."
>
> **What it means:**
>
> In a recurrent network, the memory is one vector of 512 numbers that mixes everything read so far. It is hard to say which earlier word caused what. In attention, each head writes down an explicit table: for this word, how much weight on each other word. We can print that table and read it.
>
> The paper shows such tables in its appendix, with heads that link a pronoun to its noun, and [we look at them](tr-inside-the-heads.md). Be careful with the word "could". An attention weight shows where a head looked, not always why the model gave its answer. Later research found that attention maps are a useful clue, but not a full explanation.

## The three wishes, scored

Put the three measures side by side for a typical sentence of 27 tokens and $$d = 512$$:

| layer | work (Table 1 term) | waiting steps | longest path |
|---|---:|---:|---:|
| self-attention | 373,248 | 1 | 1 |
| recurrent | 7,077,888 | 27 | 26 |
| convolution, $$k = 3$$, contiguous | 21,233,664 | 1 | 13 layers |
| convolution, $$k = 3$$, dilated | 21,233,664 | 1 | 3 layers |
| attention with a window of $$r = 17$$ | 235,008 | 1 | 4 layers |

<figure class="fig sketch"><svg viewBox="0 0 600 370" role="img" aria-label="Scores for a sentence of 27 tokens. Attention: 0.37 million multiplications, 1 step, 1 hop. Recurrent: 7.1 million, 27 steps, 26 hops. Convolution: 21 million, 1 step, 3 to 13 layers."><text class="sk-t sk-b" x="300" y="28" font-size="22" text-anchor="middle">one sentence of 27 tokens</text><text class="sk-t sk-cq" x="238" y="68" font-size="20" text-anchor="middle">work</text><text class="sk-t sk-cq" x="382" y="68" font-size="20" text-anchor="middle">waiting</text><text class="sk-t sk-cq" x="526" y="68" font-size="20" text-anchor="middle">distance</text><path class="sk-f3" d="M26 84L574 84Q586 84 586 96L586 152Q586 164 574 164L26 164Q14 164 14 152L14 96Q14 84 26 84Z"/><path class="sk-l3 sk-hatch" d="M16.7 87.4 C16.7 87.4, 16.7 87.4, 16.7 87.4 M16.7 87.4 C16.7 87.4, 16.7 87.4, 16.7 87.4 M15.4 102.4 C21.8 97.3, 24.6 94.5, 30 87.3 M16.2 101 C20.3 97.7, 23.6 94.5, 27.8 87.6 M17.9 115.9 C27.3 105.8, 36.2 93.4, 41.5 87.8 M16.4 114.9 C22.6 106.4, 30.2 98.7, 40.8 87 M14.8 127.8 C27.9 116.9, 41 103.1, 51.4 85.3 M15.8 129.1 C27.2 115.8, 38.4 105.1, 52.8 86.6 M17.3 140.7 C27.7 128.2, 36.2 116, 64.1 88.6 M17.9 141 C35 123.2, 52.8 102.5, 64.6 87.7 M17.9 153.9 C32.3 137.7, 49.1 120.3, 74.8 86.1 M17.6 155.3 C37 131.5, 57.1 109.2, 77.1 87.4 M24.3 160.9 C41.8 137, 61.3 113, 87.6 85.9 M24 162 C39.5 143.6, 53.7 126.3, 87.5 86.6 M36.5 161.5 C47.2 145.2, 64.6 129.4, 99 89.3 M35.3 160.2 C52.2 142, 66.8 123.5, 100.7 88.1 M49.3 160.4 C61.5 143.3, 76.9 126.4, 112.5 86.1 M47.7 160.3 C71.2 134.6, 92.8 108.2, 113.3 86.7 M57.6 161.6 C80.8 141.6, 96.5 117.2, 122.7 85.3 M60.2 160.7 C74.9 144.2, 88.7 127.7, 125.2 87.1 M69.5 161 C92 137, 114.8 111.7, 137.1 85.1 M72.1 161.5 C93.1 137.1, 113.8 113, 135.8 87.8 M82.1 159.3 C108.5 132.9, 133.6 104.6, 148.5 88.5 M82.9 160.9 C107.4 131.8, 134.6 103.8, 148.3 86.8 M95.1 162.2 C110.5 144.8, 127.5 129.3, 161.7 86.6 M94.8 162 C118.2 134.3, 142.9 108.3, 159.6 87.3 M107.4 163.2 C129.4 136.3, 153.4 110.6, 172.9 88.9 M108.6 161.2 C120.6 145.2, 136.1 129.8, 171.4 87.5 M119.7 159.2 C146 132.2, 170.1 101.9, 183.9 88.2 M119.8 160.7 C138.7 140.4, 155.5 120, 183.4 87.8 M130.6 160.6 C147.8 144.1, 164.7 123.1, 195.2 86.8 M132.1 160.7 C152.2 137.7, 173.9 113.8, 196 87 M142.3 159.6 C162.5 139.4, 185 114.4, 210.1 88.4 M142.7 160.4 C160.4 142.1, 177.7 120.9, 208.4 87.7 M152.9 161.6 C179.1 133.3, 200.1 109.2, 219.7 87.8 M154.7 160.6 C171.3 144, 185.7 126.3, 220.4 88.2 M166.9 162.3 C186.8 135.7, 209 110.9, 233.1 86.4 M166.9 162.2 C185.6 138.9, 203.9 118.3, 232 88.3 M177.5 161.9 C195.4 144, 215 121.3, 245.4 85.1 M178.6 160.8 C196.7 140.8, 213.6 121.6, 243.7 86.5 M192 159 C216.4 134, 238.2 106.7, 254.4 86.6 M192 161.8 C212.7 135.3, 235.9 111, 256 86.5 M200.8 160 C217.9 146.2, 231.1 127.3, 267.9 85 M201.6 161.3 C218.5 144.1, 233.7 126.7, 266.6 86.1 M214.6 161.1 C229 144, 246.4 122.5, 277.4 87.8 M214.7 162.4 C237 132.6, 261.5 107.7, 278.6 86.7 M225.4 161.8 C240.8 149.4, 251.5 133.8, 292.3 89 M226.6 160.5 C246.2 139.2, 266.7 115.6, 290.4 86.4 M239.2 159.8 C254.4 146.7, 267.7 129.4, 303.1 87.2 M238.6 161.6 C258.6 137.8, 278 113.9, 302.5 86.8 M249.4 160.8 C266.6 145.4, 280.1 126.8, 316 85 M250 161.4 C273.8 134.8, 296.9 107.6, 315.3 87.2 M261.6 159.8 C279.5 139.8, 300.9 117.6, 325.5 85 M261.7 160.9 C282.2 138.6, 302.9 113.9, 326.6 87.5 M275.1 160.1 C290.3 145.2, 304 126.9, 339.1 85 M273.5 161.3 C292.5 140.1, 312.2 118.3, 339.9 87.5 M285.9 162.8 C301.1 140.6, 319.5 122.3, 351.7 86.5 M287 162.1 C306.3 137.7, 327.1 115.9, 352.2 87.6 M299.9 159.3 C312.8 144.7, 329.6 125.3, 360.9 85.1 M298.4 161.8 C313.1 144.5, 329.3 126.8, 362.3 86.9 M308.2 161.2 C335.2 134.9, 362.1 105, 375.4 89.3 M310.8 161.2 C336.3 130.8, 360.9 102.9, 374.8 86.7 M323.6 160.8 C345.9 136.6, 365.5 113.3, 387.5 87.9 M322.8 160.9 C343.2 133.4, 367.6 107.4, 387.1 86.3 M334.3 160.4 C353.4 140.7, 371.8 116.2, 398.7 87 M334 162.1 C353.7 139.9, 372.9 116, 398.3 86.3 M347.5 161.3 C360.8 139, 380.9 122.7, 408.8 86.7 M346.9 161.2 C364.7 142.3, 381.1 121.9, 409.9 87.2 M357.4 161.1 C382.3 133.2, 403.8 104.4, 420.7 86.1 M358.6 160.5 C376.5 141.5, 393.5 118.9, 422.9 87.7 M370.8 160.5 C393.1 135.2, 420.5 108.4, 432.9 87.7 M369.2 161.5 C383 146.7, 396.1 129.2, 433.1 88.2 M382.9 161.4 C403.2 140.2, 422.2 114, 445.2 88.5 M381 160.2 C399.3 141.1, 417.1 122.3, 446.7 86.8 M392.1 158.8 C415.5 137, 438.4 108.4, 460 88.1 M393.1 160.8 C413.3 139.3, 432.2 118, 458.2 86.2 M406.1 161.3 C425.9 137.1, 451.2 113.1, 469.4 85.9 M405.4 160.9 C423.1 139.3, 442.1 119.3, 471.2 87 M419.1 162 C436.6 140.9, 453.3 118.1, 480.2 87 M418 161.2 C432 144.1, 446.3 127.8, 483 86.1 M429.2 162.8 C442.1 146.8, 458 130.6, 492.3 86.3 M429.6 161.6 C443.8 143.8, 458.5 126.7, 493.5 87.4 M441.2 163.2 C457.4 139.1, 477.2 123.1, 504.3 85.2 M441.2 160.1 C467.3 132.6, 490.9 103.8, 506.6 86.7 M451.6 163 C471.9 141.1, 488.9 122.6, 519.2 87.5 M453.3 162.1 C474.2 137, 494.1 113.6, 517.9 87.9 M466.7 163.8 C487 137.1, 508.4 113.7, 528.3 85.7 M464.6 161.3 C489.6 132.9, 513.3 105.2, 530.8 86.1 M477.4 163.3 C498.3 138.6, 518.4 110.2, 542.1 88 M476.5 161 C490.8 144.9, 506.8 127.5, 542 86.2 M486.9 160.8 C511.4 134.5, 535.8 110.5, 553.8 86.4 M488.4 160.9 C504 141.2, 520.8 122.7, 554.4 87.2 M503 160.3 C526.1 129.8, 553 104.8, 565.9 87.2 M500.4 162.2 C522.7 136, 545.8 110.3, 564.7 87.5 M512.6 163.1 C537.5 134, 559.6 106.3, 578.7 85.2 M513.7 160.5 C531.4 141, 548.6 120.5, 576.9 88 M523.5 161.3 C544.3 138.2, 565.5 113.2, 585 91.9 M524.6 159.9 C543.5 139.4, 561.9 119.4, 582.7 94.9 M534.6 160.5 C554.8 140.8, 571.2 123.1, 584 108.7 M537.4 161.5 C547.2 151.5, 554.9 139.6, 583.1 107 M550.2 162.2 C557 148.1, 571.3 139.6, 585.4 118.9 M548.1 161.9 C558.9 148.5, 570.9 134.2, 583.8 121.4 M558.9 163.4 C571.1 150.9, 579.7 143, 582.7 134.8 M561.2 162.1 C570.1 152.5, 577.9 141.8, 583.4 135.7 M571.1 160.9 C577.1 158, 579.6 151.1, 584.5 149.2 M572.4 162 C577.5 156.1, 581.1 151.7, 583 148.2"/><path class="sk-l3" d="M26.4 84.8 C135.4 81.9, 245.9 82.3, 573.8 84.5 M25.9 83.6 C229.4 82.5, 432.3 83.1, 574.2 83.6 M574 84 C583.8 82.1, 586 86.7, 586.9 94.5 M573.8 84.4 C580.8 85.2, 584.8 88.7, 587.1 97.4 M586.3 94.1 C584.7 109.9, 586 123.2, 584 154 M586.3 96.3 C586.2 108.8, 585.4 119.7, 585 151.9 M586 152 C586.7 158, 580.6 166.1, 572.8 163.7 M587.1 150.5 C587.3 160.3, 581.7 164.1, 573.9 166 M573.4 164.2 C361.1 163.1, 147.7 163.8, 26.9 164.7 M574.2 164.4 C422.6 163.7, 270.2 163.5, 26 164 M26 164 C20.1 163.9, 16 157.9, 15.5 150.1 M24.3 162.4 C18.9 165.3, 13.9 160.9, 12.6 150.8 M12.6 150.5 C13.9 136.4, 14.7 118.5, 14.8 97.8 M14.2 151.5 C13.9 135.9, 13.2 120.8, 13.9 95.2 M14 96 C15.1 85.8, 19.6 83.1, 24.6 83.9 M15.2 96.9 C15.4 86.1, 17.1 82.4, 26 83.5 M26 84 C26 84, 26 84, 26 84 M26 84 C26 84, 26 84, 26 84"/><text class="sk-t sk-b" x="30" y="131" font-size="21" text-anchor="start">attention</text><text class="sk-t sk-b" x="238" y="131" font-size="21" text-anchor="middle">0.37 M</text><text class="sk-t sk-b" x="382" y="131" font-size="21" text-anchor="middle">1 step</text><text class="sk-t sk-b" x="526" y="131" font-size="21" text-anchor="middle">1 hop</text><path class="sk-fbad" d="M26 178L574 178Q586 178 586 190L586 246Q586 258 574 258L26 258Q14 258 14 246L14 190Q14 178 26 178Z"/><path class="sk-lbad" d="M25.9 178.3 C136.1 177.8, 244.8 178.7, 574.4 177.8 M26.1 178.2 C240.9 178, 456.2 178.4, 574.3 178.3 M574 178 C582.1 180, 586.3 184.1, 587.3 189.7 M573 178.1 C582.2 175.9, 588.1 183.7, 587.6 190.7 M586.6 188.7 C587.1 209.9, 584.8 232.1, 586.8 248 M585 190.5 C586 211.2, 585.5 232.8, 585.9 244.9 M586 246 C584.3 254.8, 580.2 257.8, 572.9 259.6 M587 246.8 C584.6 255.9, 583.9 257.2, 576.1 259.3 M574.6 258.5 C457.5 259.9, 341.4 260.3, 26.9 257.1 M574 258.4 C403.7 257.4, 233 257.8, 25.6 258 M26 258 C16.3 256, 16 254.6, 14.4 248 M25.4 256.4 C19.4 258.5, 14.8 254.7, 14.1 247.5 M15.9 245.7 C11.6 230.7, 13.6 218.6, 15.2 187.9 M14.9 246.2 C14.5 224.1, 14.8 202.4, 13.5 190.1 M14 190 C15.5 180.4, 16.2 177.8, 26.4 179.8 M15.7 190.2 C15.2 184, 20.5 179.1, 24.4 180.2 M26 178 C26 178, 26 178, 26 178 M26 178 C26 178, 26 178, 26 178"/><text class="sk-t sk-b" x="30" y="225" font-size="21" text-anchor="start">recurrent</text><text class="sk-t" x="238" y="225" font-size="21" text-anchor="middle">7.1 M</text><text class="sk-t" x="382" y="225" font-size="21" text-anchor="middle">27 steps</text><text class="sk-t" x="526" y="225" font-size="21" text-anchor="middle">26 hops</text><path class="sk-f2" d="M26 272L574 272Q586 272 586 284L586 340Q586 352 574 352L26 352Q14 352 14 340L14 284Q14 272 26 272Z"/><path class="sk-l2" d="M25.4 271.8 C135.1 275.5, 245.4 275.1, 573.1 272.8 M26.2 271.8 C142.7 273.6, 260 273.7, 573.6 272.2 M574 272 C580.4 273.5, 586.6 277.1, 587.7 284.8 M572.1 271.9 C583.7 271.6, 586.4 273.7, 588 283.9 M586.9 283.2 C583.7 298.6, 586.4 318.6, 585.1 342 M586 284.6 C585.2 302.5, 587 321.2, 586.7 340.2 M586 340 C586.3 347.2, 584.1 354, 573 351 M586.9 338.7 C586.9 346.5, 581 350.2, 573.2 352.7 M574 352.9 C444.2 351, 315.8 351, 26.9 351.3 M573.7 352.4 C384.8 352, 194.8 352, 26.1 352.1 M26 352 C16.8 352.4, 15.9 347, 13.2 341.5 M26.6 350.5 C19.8 351.7, 15.8 348.5, 15.5 339.2 M14.9 340.8 C15.3 329.4, 14.1 314.3, 15.6 282.4 M13.4 340.8 C15.2 323.5, 14.3 306.3, 13 285 M14 284 C16 275, 17.2 272.5, 28.2 271.3 M16.1 283.5 C15.1 276.8, 18.8 270.7, 27.9 271.9 M26 272 C26 272, 26 272, 26 272 M26 272 C26 272, 26 272, 26 272"/><text class="sk-t sk-b" x="30" y="319" font-size="21" text-anchor="start">convolution</text><text class="sk-t" x="238" y="319" font-size="21" text-anchor="middle">21 M</text><text class="sk-t" x="382" y="319" font-size="21" text-anchor="middle">1 step</text><text class="sk-t" x="526" y="319" font-size="21" text-anchor="middle">3 to 13</text></svg><figcaption>In short: the first four rows of the table with rounded numbers. M means million multiplications, and the last column for convolution counts layers.</figcaption></figure>

For this sentence, the recurrent layer and the convolutions do not beat self-attention in any column. The convolutions tie with it on the waiting steps. Attention with a window needs less work, but its path is longer. That is the whole argument of Section 4.

It has two limits. These are the terms of Table 1, and [with its projections a whole attention layer does more work](part-4-why-self-attention.md#counting-the-work-in-code) than a simple recurrent one. And for very long inputs, the $$n^2$$ cost returns, as the authors say.

> [!TIP] Try it yourself
> A dilated stack with $$k = 3$$ must connect 200 tokens. How many layers does it need? How many does a contiguous stack need?
>
> <details><summary>Show the answer</summary>
>
> $$3^4 = 81$$ is too short and $$3^5 = 243$$ is enough, so 5 layers. The contiguous stack needs $$\lceil 199/2 \rceil = 100$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **A window of $$r$$ words cuts the work** from $$n^2 \cdot d$$ to $$r \cdot n \cdot d$$, but the path grows like $$n/r$$.
> - **A mask alone saves nothing.** Code must compute only the scores inside the window. Ours then did 241 times less work at 4,096 tokens.
> - **One-sided convolutions of width 3** need 13 layers to connect 27 tokens, or 3 layers with growing gaps.
> - **For a normal sentence, recurrent layers and convolutions do not beat self-attention** on any of the three measures of Table 1. For very long texts, its work becomes the problem.

## Check yourself

<details><summary>Why does masking not make attention cheaper?</summary>

The code still computes all the scores and then hides most of them.

</details>

<details><summary>What does a separable convolution separate?</summary>

The sliding window and the mix of the channels. Each channel has its own small window, and then one matrix mixes them.

</details>

<details><summary>Can you read from an attention table why the model gave an answer?</summary>

Not for certain. The table shows where a head looked. That is a clue, not a full explanation.

</details>

**Next:** the machine is complete, and now [it must learn](part-5-training.md).

## The paper and the code

`tx_part4b.py` holds both versions of the window and the stacks of convolutions.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §4 · [ByteNet](https://arxiv.org/abs/1610.10099) · [ConvS2S](https://arxiv.org/abs/1705.03122) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
