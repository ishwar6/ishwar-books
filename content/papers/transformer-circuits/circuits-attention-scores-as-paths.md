---
title: "A Score Is a Sum of Four Meetings"
description: "Two places in a text hold the same word, yet a head wants to read only one of them. With one layer that is impossible. With two, the score has four parts, and one of them makes the difference."
part: 5.2
covers: "Path Expansion of Attention Scores QK Circuit"
date: 2026-10-17
tags: [interpretability, transformers, attention, composition, virtual-heads, circuits]
---

"The cat saw a cat." Two places hold the same word. A head of the first layer must like both of them equally, because it sees only the word (we leave position out here). A head of the second layer can prefer the cat that came after "a".

How? The second head does not read plain words. It reads a stream in which the first layer has already left notes. This page multiplies out one attention score and finds the part that makes this possible.

A reminder of the terms. An **attention score** says how much one place (the destination) wants to read another (the source). The destination brings a **query**, the source brings a **key**. The matrix $$W_{\mathrm{QK}}$$ [joins the two](circuits-two-matrices-are-the-whole-head.md): $$s_{ij}=x_i^{\top}W_{\mathrm{QK}}\,x_j$$.

## The attention scores as a sum of paths {§Path Expansion of Attention Scores QK Circuit}

> [!PAPER] · Path Expansion of Attention Scores QK Circuit
> [![The paragraph saying the logit expansion misses the most radically different property, that Q- and K-composition give much more expressive second layer attention patterns, and recalling that the first-layer QK-circuit is the same matrix as in the one-layer model](/img/papers/circuits/p5-qk-intro.png)](/img/papers/circuits/p5-qk-intro.png)
>
> **What it says:** the logit expansion "misses what is probably the most radically different property" of a two-layer model. Q- and K-composition give "much more expressive second layer attention patterns". For a first-layer head, the QK circuit is "the same matrix we saw in the one-layer model": $$C_{QK}^{h\in H_1}={W_{\mathrm{E}}}^{\top}W_{\mathrm{QK}}^hW_{\mathrm{E}}$$.
>
> **What it means:**
>
> A first-layer head scores pairs of plain tokens. Its question is fixed: "standing on token B, how much do I like token A?" That is the QK circuit of a one-layer model.
>
> A second-layer head scores pairs of streams that layer 1 has already changed. So its question can be about more than the token itself. For example, it can look for an earlier position whose stream says "the token before me was B". That is a kind of question no one-layer head can ask. [Induction heads](part-6-induction-heads.md) work exactly like this.

> [!PAPER] · Path Expansion of Attention Scores QK Circuit
> [![The paragraph saying that by the second layer the QK circuit acts on x_1, the residual stream after first layer attention heads, written as a product with the first layer on both the key side and the query side, then expanded with the path expansion trick](/img/papers/circuits/p5-qk-second.png)](/img/papers/circuits/p5-qk-second.png)
>
> **What it says:** in the first layer, $$W_{\mathrm{QK}}$$ acts on the token embeddings. "But by the second layer", it acts on $$x_1$$, "the residual stream after first layer attention heads". The first layer sits on both the "key side" and the "query side". "Then we apply our path expansion trick to the product."
>
> **What it means:**
>
> A score is a meeting of two vectors: the destination's stream (through the query) and the source's stream (through the key). In layer 2, each of those two streams is itself a sum: the embedding plus what every layer-1 head wrote.
>
> So the score is a product of two sums. Multiply it out, and each term pairs one route on the query side with one route on the key side. That is the same trick as for the logits, applied twice.

### The derivation

A warning about numbers: the paper's formulas call the two layers 1 and 2. Our code, and head names such as 1.6, call the same layers 0 and 1. So head 1.6 sits in the second layer.

Write the stream at position $$i$$ before layer 2 as a sum of paths. It is the embedding, plus what each layer-1 head $$h$$ moved into position $$i$$:

$$
x_{1,i}=W_{\mathrm{E}}t_i+\sum_{h\in H_1}\sum_{i'}A^h_{ii'}\,W_{\mathrm{OV}}^hW_{\mathrm{E}}t_{i'}
$$

Here $$t_i$$ is the one-hot vector of token $$i$$, and $$W_{\mathrm{E}}t_i$$ is its embedding. The matrix $$A^h$$ is the pattern of head $$h$$. The score of a layer-2 head $$h$$ for destination $$i$$ and source $$j$$ is $$s_{ij}=x_{1,i}^{\top}W_{\mathrm{QK}}^hx_{1,j}$$. Put the sum in on both sides. Each side has a "direct" part and a "moved by a head" part, so the product has four groups. Write $$d_i=W_{\mathrm{E}}t_i$$ for the direct part and $$m_i$$ for the part that layer-1 heads moved in:

$$
\begin{aligned}
s_{ij}={}&d_i^{\top}W_{\mathrm{QK}}^h\,d_j+m_i^{\top}W_{\mathrm{QK}}^h\,d_j\\
&+d_i^{\top}W_{\mathrm{QK}}^h\,m_j+m_i^{\top}W_{\mathrm{QK}}^h\,m_j
\end{aligned}
$$

The first term is the **no composition** group: both sides are plain embeddings, as in a one-layer model. The second is the **Q-composition** group: a layer-1 head prepared the **query**: it changes what the destination is looking for. The third is the **K-composition** group: a layer-1 head prepared the **key**, which changes what each source offers. In the last group, layer 1 prepared both.

**A toy example.** Let the query be $$q=q_d+q_h$$ with a direct part $$q_d=(1,0)$$ and a moved part $$q_h=(0,1)$$. Let the key be $$k=k_d+k_h$$ with $$k_d=(2,1)$$ and $$k_h=(1,3)$$. The four terms are $$q_d\cdot k_d=2$$, $$q_h\cdot k_d=1$$, $$q_d\cdot k_h=1$$ and $$q_h\cdot k_h=3$$. They add up to 7, and indeed $$(1,1)\cdot(3,4)=7$$.

**The two cats.** Now the example from the top of the page. The destination looks for "a cat that came after *a*". Both sources hold the same word, so their direct keys give the same score, say 1.

A head of the first layer has left a note at each cat, which says what word came just before it. At the first cat, the note says "after *The*". At the second, it says "after *a*", and that is what the destination wants. Say that the K-composition part gives 0 for the first cat and 3 for the second:

| source | direct part | note from layer 1 | score | weight |
|---|---|---|---|---|
| cat after "The" | 1 | 0 | 1 | 0.047 |
| cat after "a" | 1 | 3 | 4 | 0.953 |

The softmax of $$(1,4)$$ gives the weights: $$e^{4}/(e^{1}+e^{4})=0.953$$. Same word, very different weights. No single table of word pairs can do this.

**How many parts are there?** Each side of the score has $$1+8$$ routes in our model: the plain word, or one of eight first-layer heads. So one score of a second-layer head has $$9\times9=81$$ parts: 1 without composition, 8 with Q, 8 with K, and 64 with both.

> [!PAPER] · Path Expansion of Attention Scores QK Circuit
> [![The paragraph explaining that the expansion must be written as a 6-dimensional tensor, a (4,2)-tensor, with terms of the form A_q tensor A_k tensor W, where A_q moves query-side information between tokens and A_k moves key-side information](/img/papers/circuits/p5-qk-tensor.png)](/img/papers/circuits/p5-qk-tensor.png)
>
> **What it says:** the expansion has to be written as a "6-dimensional tensor", because the score is a function of two streams. Each term has the form $$A_q\otimes A_k\otimes W$$. Here $$A_q$$ "describes the movement of query-side information between tokens". $$A_k$$ does the same for the key side, and $$W$$ combines them into a score.
>
> **What it means:**
>
> The notation looks heavy, but the idea is the one in our toy. Each term needs two attention patterns, not one. One says how layer 1 moved information into the destination (the query side). The other says how layer 1 moved information into the source (the key side).
>
> In the logits, one pattern was enough, because a logit has only one position. A score has two positions, a destination and a source, so it needs one mixing matrix for each. That is why the tensor grows from two factors to three. When a side has no head on it, its factor is just $$\text{Id}$$.

> [!PAPER] · Path Expansion of Attention Scores QK Circuit
> [![The paper's QK expansion: the second-layer QK circuit as a query-side sum times W_QK times a key-side sum, expanded into the no-composition term, pure Q-composition terms, pure K-composition terms and terms with both, each with a small diagram](/img/papers/circuits/p5-fig-qk.png)](/img/papers/circuits/p5-fig-qk.png)
>
> **What it says:** the second-layer QK circuit is a query-side sum, times $$W_{\mathrm{QK}}^h$$, times a key-side sum. It expands into "the no composition term", terms of "pure Q-composition", terms of "pure K-composition", and terms that are "interactions between both Q-composition and K-composition".
>
> **What it means:**
>
> These are exactly the four groups of our derivation. Look at the small diagrams: the left column is the query side, and the right column is the key side. An orange box in the first layer on a side means a head prepared that side.

**On the real model.** Our script splits the scores of all eight layer-1 heads into these four groups, with the layer-0 patterns frozen. The groups add up to the model's scores to within 0.00007. Then it asks a functional question. If we delete one group, how much does the attention pattern change? We measure the change with the total variation distance.

> [!DEFINITION] Total variation distance
> A way to compare two attention rows, each of which adds up to 1. Take half the sum of the absolute differences. It is 0 when the rows are the same and 1 when they put their weight on completely different tokens. We report the mean over all destination positions.

```text
  no-composition + Q + K + Q-and-K terms vs the model's scores: max |diff| = 6.5e-05
    head 1.6: without K terms 0.75, without Q terms 0.20, without Q-and-K 0.23; no-composition term alone 0.58
    head 1.7: without K terms 0.45, without Q terms 0.24, without Q-and-K 0.15; no-composition term alone 0.38
```

<figure class="fig"><svg viewBox="0 0 760 352" role="img" aria-label="Paired bars for the eight layer-1 heads. For each, how much its attention pattern changes when the K-composition terms are removed, and when the Q-composition terms are removed. Head 1.6 changes by 0.75 without its K terms and only 0.20 without its Q terms. Heads 1.0 to 1.5 change by 0.44 to 0.81 either way."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Layer-1 heads: how much the attention pattern changes without one kind of term</text><text class="t-tick" x="24.0" y="46.0" text-anchor="start">0 = the same pattern, 1 = completely different (total variation, mean over positions)</text><text class="t-tick" x="70.0" y="89.0" text-anchor="end">head 1.0</text><g class="mark"><title>head 1.0, without K terms: 0.58</title><rect class="s2" x="80" y="72" width="172.7" height="12" rx="2"/></g><text class="t-tick" x="258.7" y="82.0" text-anchor="start">0.58</text><g class="mark"><title>head 1.0, without Q terms: 0.59</title><rect class="s1" x="80" y="86" width="175.7" height="12" rx="2"/></g><text class="t-tick" x="261.7" y="96.0" text-anchor="start">0.59</text><text class="t-tick" x="70.0" y="123.0" text-anchor="end">head 1.1</text><g class="mark"><title>head 1.1, without K terms: 0.51</title><rect class="s2" x="80" y="106" width="152.8" height="12" rx="2"/></g><text class="t-tick" x="238.8" y="116.0" text-anchor="start">0.51</text><g class="mark"><title>head 1.1, without Q terms: 0.80</title><rect class="s1" x="80" y="120" width="241.4" height="12" rx="2"/></g><text class="t-tick" x="327.4" y="130.0" text-anchor="start">0.80</text><text class="t-tick" x="70.0" y="157.0" text-anchor="end">head 1.2</text><g class="mark"><title>head 1.2, without K terms: 0.53</title><rect class="s2" x="80" y="140" width="157.8" height="12" rx="2"/></g><text class="t-tick" x="243.8" y="150.0" text-anchor="start">0.53</text><g class="mark"><title>head 1.2, without Q terms: 0.65</title><rect class="s1" x="80" y="154" width="193.5" height="12" rx="2"/></g><text class="t-tick" x="279.5" y="164.0" text-anchor="start">0.65</text><text class="t-tick" x="70.0" y="191.0" text-anchor="end">head 1.3</text><g class="mark"><title>head 1.3, without K terms: 0.53</title><rect class="s2" x="80" y="174" width="158.5" height="12" rx="2"/></g><text class="t-tick" x="244.5" y="184.0" text-anchor="start">0.53</text><g class="mark"><title>head 1.3, without Q terms: 0.81</title><rect class="s1" x="80" y="188" width="244.3" height="12" rx="2"/></g><text class="t-tick" x="330.3" y="198.0" text-anchor="start">0.81</text><text class="t-tick" x="70.0" y="225.0" text-anchor="end">head 1.4</text><g class="mark"><title>head 1.4, without K terms: 0.44</title><rect class="s2" x="80" y="208" width="132.1" height="12" rx="2"/></g><text class="t-tick" x="218.1" y="218.0" text-anchor="start">0.44</text><g class="mark"><title>head 1.4, without Q terms: 0.76</title><rect class="s1" x="80" y="222" width="226.7" height="12" rx="2"/></g><text class="t-tick" x="312.7" y="232.0" text-anchor="start">0.76</text><text class="t-tick" x="70.0" y="259.0" text-anchor="end">head 1.5</text><g class="mark"><title>head 1.5, without K terms: 0.51</title><rect class="s2" x="80" y="242" width="152.5" height="12" rx="2"/></g><text class="t-tick" x="238.5" y="252.0" text-anchor="start">0.51</text><g class="mark"><title>head 1.5, without Q terms: 0.74</title><rect class="s1" x="80" y="256" width="222.8" height="12" rx="2"/></g><text class="t-tick" x="308.8" y="266.0" text-anchor="start">0.74</text><text class="t-tick t-strong" x="70.0" y="293.0" text-anchor="end">head 1.6</text><g class="mark"><title>head 1.6, without K terms: 0.75</title><rect class="s2" x="80" y="276" width="226.1" height="12" rx="2"/></g><text class="t-tick" x="312.1" y="286.0" text-anchor="start">0.75</text><g class="mark"><title>head 1.6, without Q terms: 0.20</title><rect class="s1" x="80" y="290" width="60.2" height="12" rx="2"/></g><text class="t-tick" x="146.2" y="300.0" text-anchor="start">0.20</text><text class="t-tick" x="70.0" y="327.0" text-anchor="end">head 1.7</text><g class="mark"><title>head 1.7, without K terms: 0.45</title><rect class="s2" x="80" y="310" width="134.2" height="12" rx="2"/></g><text class="t-tick" x="220.2" y="320.0" text-anchor="start">0.45</text><g class="mark"><title>head 1.7, without Q terms: 0.24</title><rect class="s1" x="80" y="324" width="70.7" height="12" rx="2"/></g><text class="t-tick" x="156.7" y="334.0" text-anchor="start">0.24</text><rect class="s2" x="480" y="80" width="12" height="12" rx="2"/><text class="t-tick" x="498.0" y="91.0" text-anchor="start">without the K-composition terms</text><rect class="s1" x="480" y="102" width="12" height="12" rx="2"/><text class="t-tick" x="498.0" y="113.0" text-anchor="start">without the Q-composition terms</text><text class="t-muted" x="480.0" y="150.0" text-anchor="start">Head 1.6 (the induction head of</text><text class="t-muted" x="480.0" y="168.0" text-anchor="start">Part 6) depends on its K terms</text><text class="t-muted" x="480.0" y="186.0" text-anchor="start">and hardly on its Q terms.</text></svg><figcaption>For each layer-1 head, how much its attention pattern changes when the K-composition terms are removed (orange) and when the Q-composition terms are removed (blue), on 3,072 tokens of WikiText. Head 1.6 changes by 0.75 without its K terms and only 0.20 without its Q terms.</figcaption></figure>

Head 1.6 stands out. Remove its K-composition terms, and its pattern changes by 0.75, which means it now looks almost somewhere else. Remove its Q-composition terms, and it changes by only 0.20. So this head mostly relies on keys that the first layer (layer 0) prepared. Head 1.6 is [an induction head](part-6-induction-heads.md). On repeated random tokens its induction score is 0.72, and no other head is above 0.04.

Heads 1.0 to 1.5 change a lot when we remove only the K terms (0.44 to 0.58). They also change a lot when we remove only the Q terms (0.59 to 0.81). So almost every layer-1 head uses Q- or K-composition in some way. This measure cannot say whether that use is useful for the predictions, only that the pattern depends on it.

> [!TAKEAWAYS]
> - A score is a meeting of two streams. In the second layer, each stream is a sum: the word plus the notes from the first layer.
> - Multiply out, and you get four groups: no composition, Q, K, and both.
> - Each term needs two patterns, one for each side. That is why the paper writes $$A_q\otimes A_k\otimes W$$.
> - Without its K terms, the pattern of head 1.6 changes by 0.75. Without its Q terms, by only 0.20.
> - So head 1.6 chooses its source by notes that the first layer left there.

## Check yourself

<details>
<summary>Why does a logit term need one pattern, but a score term two?</summary>

A logit belongs to one position. A score belongs to two, the destination and the source, and the first layer may have moved information into both.

</details>

<details>
<summary>What does a factor “Id” on the key side mean?</summary>

No first-layer head prepared the key. The source shows its plain word.

</details>

<details>
<summary>A test removes all K terms of a head, and its pattern changes by 0.75. Does this prove that the head is useful?</summary>

No. It proves that the pattern depends on these terms. Whether that helps the predictions is another question.

</details>

**Try it yourself.** Use $$q_d=(1,0)$$, $$q_h=(0,2)$$, $$k_d=(1,1)$$ and $$k_h=(0,1)$$. Compute the four parts and check their sum against $$(q_d+q_h)\cdot(k_d+k_h)$$. (1, 2, 0 and 2, in the order none, Q, K, both. The sum is 5.)

Next: can we see which heads work together without running any text? We can [measure it from the weights](circuits-which-heads-talk.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Path Expansion of Attention Scores QK Circuit" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

