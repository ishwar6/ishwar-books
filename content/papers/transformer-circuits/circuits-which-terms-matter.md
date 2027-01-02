---
title: "Which Paths Do the Work?"
description: "Eighty-one paths, and we switch them on in three steps to see what each group is worth. Then we find out why our virtual heads look four times as important as the paper says."
part: 5.4
covers: "Term Importance Analysis, Virtual Attention Heads"
date: 2026-10-17
tags: [interpretability, transformers, attention, composition, virtual-heads, circuits]
---

A two-layer model with 24 heads has 169 paths from the words to the predictions. Must you understand all of them? The paper hopes not: 144 of them go through two heads, and it would like to skip those. But is that allowed?

This page shows the test that the paper invented, and our run of it. Our model gives another answer at first. Then we find the reason, and it is a dull one.

The background: a model of attention layers [is a sum of paths](part-5-two-layer-models.md). The **direct path** uses only the present word. A **single-head path** goes through one head. A **virtual head** is a path through two heads, one after the other.

## Which terms matter {§Term Importance Analysis}

The paper chose to ignore the virtual heads because it saw no V-composition. It then checks that choice with an experiment.

> [!PAPER] · Term Importance Analysis
> [![The paragraphs saying that every individual virtual head might be unimportant while they matter in aggregate, and that ablating an implicit term that only exists if you expand out the equations is hard](/img/papers/circuits/p5-term-why.png)](/img/papers/circuits/p5-term-why.png)
>
> **What it says:** even if no single virtual head matters, they might "matter in aggregate". Checking this is hard, because a virtual head is "an implicit term that only exists if you expand out the equations". Running the expanded model term by term "would be horribly slow".
>
> **What it means:**
>
> Think of a choir. No single voice may be loud, but 144 quiet voices together can fill a hall. So "each virtual head is small" does not prove "all virtual heads together are small".
>
> An ordinary ablation sets a stored number to zero. A virtual head is not stored anywhere. It is a piece of a sum that exists only on paper. To remove it, you need a way to run the model without that piece.

> [!DEFINITION] Ablation
> An experiment that removes one part of a model, for example by setting its output to zero, and measures how much worse the model gets.

> [!PAPER] · Term Importance Analysis
> [![The algorithm for measuring the marginal loss reduction of nth order terms: run the model and save the attention patterns, run it again with the patterns frozen and the head outputs replaced by zeros, then repeatedly with the outputs saved from the previous run; freezing the patterns is what makes this target V-composition only](/img/papers/circuits/p5-term-algo.png)](/img/papers/circuits/p5-term-algo.png)
>
> **What it says:** the trick is to run the model several times, "replacing the present activations with activations from previous times you ran the model". Step 1 saves all attention patterns. Step 2 freezes them and replaces every head output "with a zero tensor of the same shape". Each later step uses the outputs saved in the step before. "Freezing the attention patterns to ground truth" makes the ablation target only V-composition.
>
> **What it means:**
>
> Watch what each run lets through. In step 2, every head output is zero, so only the direct path reaches the logits. That is the order-0 model. In step 3, each head gets the output it produced in step 2, which was computed from the direct path only. So paths through one head get through, and paths through two heads do not. Each new run allows one more head along a path.
>
> The difference between the losses of two runs is the **marginal** effect of one order. Frozen patterns keep Q- and K-composition untouched, because the patterns already contain them.

Our script does the same thing in a different way. It already has every term from the path expansion, so it just adds up the orders it wants, and unembeds the sum. With frozen patterns and frozen layer-norm scales, this gives the same partial models.

> [!DEFINITION] Loss in nats
> The model's average surprise at the true next token: minus the natural log of the probability it gave that token. A uniform guess over all 48,262 tokens has loss $$\ln 48262\approx10.78$$ nats. Lower is better.

The marginal effect of order $$n$$ is a simple difference:

$$
\Delta_n=\mathcal{L}_{\le n}-\mathcal{L}_{\le n-1}
$$

Here $$\mathcal{L}_{\le n}$$ is the loss when all terms up to order $$n$$ are kept. For order 0, the paper compares with the uniform guess. A negative $$\Delta_n$$ means order $$n$$ helps. The paper also divides by the number of terms, to get the help per term.

> [!PAPER] · Term Importance Analysis
> [![The paper's table: the direct path, order 0, gives minus 1.8 nats relative to uniform predictions; individual attention heads, order 1, give minus 5.2 nats, 0.2 per term over 24 terms; virtual attention heads, order 2, give minus 0.3 nats, 0.002 per term over 144 terms](/img/papers/circuits/p5-fig-term-order.png)](/img/papers/circuits/p5-fig-term-order.png)
>
> **What it says:** in the paper's model, the direct path lowers the loss by 1.8 nats relative to uniform predictions. The 24 individual head terms lower it by a further 5.2 nats, 0.2 per term. The 144 virtual heads lower it by only 0.3 nats more, 0.002 per term.
>
> **What it means:**
>
> Most of the work is done by order 1, the single heads. The virtual heads add a small amount in total, and almost nothing each. That supports the plan: read the direct path and the single heads, and leave the virtual heads aside.
>
> The table is about the logits only. It says nothing about how the patterns $$A^h$$ were formed. Those were frozen, so the Q- and K-composition inside them is kept in every row.

**On the real model.** Here is the same table for `attn-only-2l` on our 3,072 tokens:

```text
== 3. TERM IMPORTANCE: LOSS WHEN ONLY SOME TERMS ARE KEPT (nats per token, lower is better)
  uniform guess over 48,262 tokens: ln(48262) = 10.78
  order 0 (direct path only):                 10.11   marginal -0.68  (-0.68 per term, 1 term)
  order <= 1 (+ 16 single-head terms):         6.06   marginal -4.04  (-0.253 per term)
  order <= 2 (+ 64 virtual heads):            4.93   marginal -1.13  (-0.0177 per term)
  the model itself:                           4.93
```

<figure class="fig"><svg viewBox="0 0 760 346" role="img" aria-label="Two bar charts of the loss drop from each order of terms. The paper: direct path 1.8 nats, single heads 5.2, virtual heads 0.3. Our run on attn-only-2l: direct path 0.68, single heads 4.04, virtual heads 1.13. In both, the single-head terms do most of the work."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">How much each order of terms lowers the loss (nats per token)</text><text class="t-title" x="24.0" y="60.0" text-anchor="start">the paper (12 heads per layer, its own text)</text><text class="t-tick" x="206.0" y="89.0" text-anchor="end">order 0: direct path</text><g class="mark"><title>order 0: direct path: -1.8</title><rect class="s1" x="214.0" y="73.0" width="103.8" height="22.0" rx="3"/></g><text class="t-val" x="323.8" y="89.0" text-anchor="start">-1.8</text><text class="t-tick" x="206.0" y="119.0" text-anchor="end">order 1: 24 head terms</text><g class="mark"><title>order 1: 24 head terms: -5.2</title><rect class="s1" x="214.0" y="103.0" width="300.0" height="22.0" rx="3"/></g><text class="t-val" x="520.0" y="119.0" text-anchor="start">-5.2</text><text class="t-tick" x="206.0" y="149.0" text-anchor="end">order 2: 144 virtual heads</text><g class="mark"><title>order 2: 144 virtual heads: -0.3</title><rect class="s1" x="214.0" y="133.0" width="17.3" height="22.0" rx="3"/></g><text class="t-val" x="237.3" y="149.0" text-anchor="start">-0.3</text><text class="t-title" x="24.0" y="200.0" text-anchor="start">our run (attn-only-2l, 8 heads per layer, 3,072 WikiText tokens)</text><text class="t-tick" x="206.0" y="229.0" text-anchor="end">order 0: direct path</text><g class="mark"><title>order 0: direct path: -0.68</title><rect class="s2" x="214.0" y="213.0" width="39.2" height="22.0" rx="3"/></g><text class="t-val" x="259.2" y="229.0" text-anchor="start">-0.68</text><text class="t-tick" x="206.0" y="259.0" text-anchor="end">order 1: 16 head terms</text><g class="mark"><title>order 1: 16 head terms: -4.04</title><rect class="s2" x="214.0" y="243.0" width="233.2" height="22.0" rx="3"/></g><text class="t-val" x="453.2" y="259.0" text-anchor="start">-4.04</text><text class="t-tick" x="206.0" y="289.0" text-anchor="end">order 2: 64 virtual heads</text><g class="mark"><title>order 2: 64 virtual heads: -1.13</title><rect class="s2" x="214.0" y="273.0" width="65.3" height="22.0" rx="3"/></g><text class="t-val" x="285.3" y="289.0" text-anchor="start">-1.13</text><text class="t-muted" x="24.0" y="330.0" text-anchor="start">Our losses: uniform 10.78, direct path 10.11, + heads 6.06, + virtual heads 4.93 (= the model, 4.93).</text></svg><figcaption>The loss drop from each order of terms. Top, the paper's model: direct path 1.8 nats, single heads 5.2, virtual heads 0.3. Bottom, our run of attn-only-2l on 3,072 WikiText tokens: direct path 0.68, single heads 4.04, virtual heads 1.13.</figcaption></figure>

The broad shape is the same: the single-head terms do most of the work, with 4.04 of the 5.85 nats. The full sum gives 4.93 nats, exactly the model's own loss, which is one more check on the expansion.

Two numbers differ from the paper. The direct path helps less, only 0.68 nats. Is it because we froze the final layer-norm scale? No: with a scale of its own, the direct path helps even less, 0.23 nats. The two models differ in their training and in their number of heads, and we did not test which of these matters.

The second difference matters more. In our model the virtual heads give 1.13 nats, not 0.3. That is nearly four times the paper's number, from fewer virtual heads (64 instead of 144). So the claim "virtual heads do not matter" does not carry over to this model as it stands. The next measurements show where this comes from.

```text
    largest virtual heads (h2 o h1): 1.7 o 0.7 +0.723, 1.7 o 0.3 +0.334, 1.7 o 0.4 +0.298, 1.7 o 0.5 +0.288, 1.7 o 0.2 +0.200
    virtual heads: 51 of 64 above +0.01; median +0.0364
  virtual heads split by what the layer-0 head read (check 1.0e-05): from the start token -0.90, from real tokens -0.07 (each added alone to order <= 1)
```

Removing one virtual head at a time, the largest is 1.7 ∘ 0.7: without it, the loss rises by 0.72. All five largest run through head 1.7. Now split every layer-0 head's output into two parts: what it copied from the start token, and what it copied from real tokens. The virtual heads that start from the start token give 0.90 nats. The virtual heads that start from real tokens give only 0.07.

The two parts do not add up to 1.13. The loss is not a simple sum, and each part helps more when the other is there. Add the start-token part first, and the real tokens then give $$1.13-0.90=0.23$$ nats.

<figure class="fig"><svg viewBox="0 0 760 186" role="img" aria-label="Bars: adding all 64 virtual heads lowers the loss by 1.13 nats. The part that a layer-0 head copied from the start token gives 0.90; the part copied from real tokens gives only 0.07."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Loss drop from adding the virtual heads to the direct path + head terms (nats)</text><text class="t-tick" x="206.0" y="70.0" text-anchor="end">all 64 virtual heads</text><g class="mark"><title>all 64 virtual heads: -1.13</title><rect class="s2" x="214.0" y="53.0" width="380.0" height="24.0" rx="3"/></g><text class="t-val" x="600.0" y="70.0" text-anchor="start">-1.13</text><text class="t-tick" x="206.0" y="102.0" text-anchor="end">via the start token</text><g class="mark"><title>via the start token: -0.90</title><rect class="s2" x="214.0" y="85.0" width="301.7" height="24.0" rx="3"/></g><text class="t-val" x="521.7" y="102.0" text-anchor="start">-0.90</text><text class="t-tick" x="206.0" y="134.0" text-anchor="end">via real tokens</text><g class="mark"><title>via real tokens: -0.07</title><rect class="s2" x="214.0" y="117.0" width="25.0" height="24.0" rx="3"/></g><text class="t-val" x="245.0" y="134.0" text-anchor="start">-0.07</text><text class="t-muted" x="24.0" y="170.0" text-anchor="start">Largest single virtual heads (loss rise when removed): 1.7 ∘ 0.7 +0.72, 1.7 ∘ 0.3 +0.33, 1.7 ∘ 0.4 +0.30</text></svg><figcaption>Adding all 64 virtual heads to the direct path and single heads lowers the loss by 1.13 nats. The part that a layer-0 head copied from the start token gives 0.90 nats. The part copied from real tokens gives only 0.07 nats when it is added alone.</figcaption></figure>

So the large number has a plain cause. Many layer-0 heads park their attention on the start token: head 0.7 puts 60% of its weight there. The start token is the same in every sequence, so such a head writes a nearly fixed vector. Head 1.7 then moves that vector again. This acts like a learned bias delivered through two heads, not like a rule about the text.

Virtual heads that carry real token information give 0.07 nats when added alone, and 0.23 when added after the start-token part. Both are small, like the paper's 0.3.

> [!PAPER] · Term Importance Analysis
> [![The conclusion that for two-layer attention-only models we shouldn't prioritize the second order virtual attention heads but focus on the direct path and individual head terms, and the emphasis that this says nothing about Q- and K-Composition](/img/papers/circuits/p5-term-conclude.png)](/img/papers/circuits/p5-term-conclude.png)
>
> **What it says:** for two-layer attention-only models, we "shouldn't prioritize understanding the second order" virtual heads. We should instead "focus on the direct path" and the individual head terms. "This says nothing about Q- and K-Composition", which live in the QK circuits.
>
> **What it means:**
>
> The conclusion is about where to spend effort. In the paper's model, 144 virtual heads give 0.3 nats. Reading them one by one would cost a lot and explain little.
>
> The bracket is the important part. Removing virtual heads only tests V-composition. Q- and K-composition were never tested here, because the frozen patterns kept them. So the plan is: read the logits as one-layer terms, but read the second layer's patterns with composition in mind.
>
> On our model, the plan needs one more step. First move the start-token path into the bias, since it carries no text. Then the conclusion holds again.

> [!PAPER] · Term Importance Analysis
> [![The paper's table of individual head terms by layer: layer 1 heads give minus 0.05 nats relative to the direct path plus layer 2, minus 1.3 relative to the direct path only; layer 2 heads give minus 4.0 relative to the direct path plus layer 1, minus 5.2 relative to the direct path only](/img/papers/circuits/p5-fig-term-layer.png)](/img/papers/circuits/p5-fig-term-layer.png)
>
> **What it says:** the paper's first-layer heads give only 0.05 nats on top of the direct path and the second layer. On top of the direct path alone, they give 1.3 nats. The second-layer heads give 4.0 nats on top of the direct path and the first layer, and 5.2 on top of the direct path alone. "We'll focus on these."
>
> **What it means:**
>
> The two numbers per row answer two questions. How much does this layer add when the other layer is already there? And how much does it add on its own? For the first layer, the answers are very different: most of what it does, the second layer can also do.
>
> The second layer adds a lot either way. Its heads are "a lot more sophisticated", because their patterns can use the first layer through Q- and K-composition. Note that this table calls the layers 1 and 2, where the composition diagram calls them 0 and 1.

Our model shows the same split:

```text
  head terms split by layer:
    layer-0 heads: -0.26 vs direct path only, -0.26 vs direct path + layer-1 heads
    layer-1 heads: -3.78 vs direct path only, -3.78 vs direct path + layer-0 heads
```

The layer-1 heads give 3.78 nats and the layer-0 heads only 0.26. In our model, the two numbers of each row happen to be almost the same. In the paper's model they differ a lot for the first layer, so there the two layers overlap in what they do.

## Virtual attention heads {§Virtual Attention Heads}

The paper ends the section with a closer look at the term it decided to skip.

> [!PAPER] · Virtual Attention Heads
> [![The paragraph saying that V-Composition creates terms that act as an independent unit which performs one head operation and then the other, the composition h_2 ∘ h_1, with its own attention pattern A^{h_2}A^{h_1} and its own OV matrix W_OV^{h_2} W_OV^{h_1}](/img/papers/circuits/p5-virtual-def.png)](/img/papers/circuits/p5-virtual-def.png)
>
> **What it says:** V-composition creates terms that "operate as a kind of independent unit which performs one head operation and then the other". The result $$h_2\circ h_1$$ has "its own attention pattern", $$A^{h_2\circ h_1}=A^{h_2}A^{h_1}$$, and "its own OV matrix", $$W_{\mathrm{OV}}^{h_2\circ h_1}=W_{\mathrm{OV}}^{h_2}W_{\mathrm{OV}}^{h_1}$$. Deeper models can have higher-order virtual heads such as $$h_3\circ h_2\circ h_1$$.
>
> **What it means:**
>
> Think of a relay race. The first runner carries the baton from position A to position B, and the second carries it from B to C. Seen from the stands, the baton simply went from A to C. A virtual head is that A-to-C trip, seen as one move.
>
> The formula makes it exact. The two patterns multiply, so $$A^{h_2}A^{h_1}$$ says where the final information came from. The two OV matrices multiply too, so $$W_{\mathrm{OV}}^{h_2}W_{\mathrm{OV}}^{h_1}$$ says what was carried and how it was changed on the way. The pair has exactly the shape of one head, $$A\otimes W_{\mathrm{OV}}$$.

> [!DEFINITION] Virtual attention head
> The combination of a head $$h_1$$ and a later head $$h_2$$ that reads what $$h_1$$ wrote through its values. It behaves like one head with pattern $$A^{h_2}A^{h_1}$$ and OV matrix $$W_{\mathrm{OV}}^{h_2}W_{\mathrm{OV}}^{h_1}$$, but it is not stored anywhere in the model.

Is $$A^{h_2}A^{h_1}$$ really an attention pattern? Each row of $$A^{h_1}$$ adds up to 1, and so does each row of $$A^{h_2}$$. A row of the product is a weighted average of rows of $$A^{h_1}$$, with weights that add up to 1. So it also adds up to 1. And if neither head looks into the future, neither does the product. On the real model, the rows of 1.7 ∘ 0.7 add up to 1 to within 0.0000005, and its future entries are 0.

> [!PAPER] · Virtual Attention Heads
> [![The paragraph saying this kind of composition seems quite powerful: we see heads that attend to the previous token but not heads that attend two tokens back, which may be because that is gained via virtual heads, and composition enables functions such as attend to the subject of the previous clause](/img/papers/circuits/p5-virtual-powerful.png)](/img/papers/circuits/p5-virtual-powerful.png)
>
> **What it says:** this kind of composition "seems quite powerful". Heads often attend to the previous token, "but not heads who attend two tokens back". That may be because looking two back is "gained via virtual heads". Composition also allows functions such as "attend to the subject of the previous clause".
>
> **What it means:**
>
> If a model already has a previous-token head, it does not need a separate "two back" head. A second previous-token head reading the first one gives "two back" for free. The figure shows this with two tiny patterns.

<figure class="fig"><svg viewBox="0 0 760 280" role="img" aria-label="Three 4 by 4 attention patterns. The first two are previous-token patterns: each token reads the one before it (token 1 reads itself). Their product is a new pattern in which token 3 reads token 1 and token 4 reads token 2: two tokens back. Every row still adds up to 1."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="130.0" y="48.0" text-anchor="middle">A₁: previous token</text><text class="t-tick" x="42.0" y="84.0" text-anchor="end">t1</text><g class="mark"><title>t1 → t1: 1.00</title><rect class="cell" x="51.0" y="61.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="70.0" y="84.0" text-anchor="middle">1.00</text><rect class="cell-masked" x="91.0" y="61.0" width="38.0" height="38.0" rx="2"/><rect class="cell-masked" x="131.0" y="61.0" width="38.0" height="38.0" rx="2"/><rect class="cell-masked" x="171.0" y="61.0" width="38.0" height="38.0" rx="2"/><text class="t-tick" x="42.0" y="124.0" text-anchor="end">t2</text><g class="mark"><title>t2 → t1: 1.00</title><rect class="cell" x="51.0" y="101.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="70.0" y="124.0" text-anchor="middle">1.00</text><g class="mark"><title>t2 → t2: 0.00</title><rect class="cell" x="91.0" y="101.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="110.0" y="124.0" text-anchor="middle">0.00</text><rect class="cell-masked" x="131.0" y="101.0" width="38.0" height="38.0" rx="2"/><rect class="cell-masked" x="171.0" y="101.0" width="38.0" height="38.0" rx="2"/><text class="t-tick" x="42.0" y="164.0" text-anchor="end">t3</text><g class="mark"><title>t3 → t1: 0.00</title><rect class="cell" x="51.0" y="141.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="70.0" y="164.0" text-anchor="middle">0.00</text><g class="mark"><title>t3 → t2: 1.00</title><rect class="cell" x="91.0" y="141.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="110.0" y="164.0" text-anchor="middle">1.00</text><g class="mark"><title>t3 → t3: 0.00</title><rect class="cell" x="131.0" y="141.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="150.0" y="164.0" text-anchor="middle">0.00</text><rect class="cell-masked" x="171.0" y="141.0" width="38.0" height="38.0" rx="2"/><text class="t-tick" x="42.0" y="204.0" text-anchor="end">t4</text><g class="mark"><title>t4 → t1: 0.00</title><rect class="cell" x="51.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="70.0" y="204.0" text-anchor="middle">0.00</text><g class="mark"><title>t4 → t2: 0.00</title><rect class="cell" x="91.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="110.0" y="204.0" text-anchor="middle">0.00</text><g class="mark"><title>t4 → t3: 1.00</title><rect class="cell" x="131.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="150.0" y="204.0" text-anchor="middle">1.00</text><g class="mark"><title>t4 → t4: 0.00</title><rect class="cell" x="171.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="190.0" y="204.0" text-anchor="middle">0.00</text><text class="t-tick" x="70.0" y="230.0" text-anchor="end" transform="rotate(-50 70.0 230.0)">t1</text><text class="t-tick" x="110.0" y="230.0" text-anchor="end" transform="rotate(-50 110.0 230.0)">t2</text><text class="t-tick" x="150.0" y="230.0" text-anchor="end" transform="rotate(-50 150.0 230.0)">t3</text><text class="t-tick" x="190.0" y="230.0" text-anchor="end" transform="rotate(-50 190.0 230.0)">t4</text><text class="t-title" x="240.0" y="150.0" text-anchor="middle">×</text><text class="t-title" x="370.0" y="48.0" text-anchor="middle">A₂: previous token</text><text class="t-tick" x="282.0" y="84.0" text-anchor="end">t1</text><g class="mark"><title>t1 → t1: 1.00</title><rect class="cell" x="291.0" y="61.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="310.0" y="84.0" text-anchor="middle">1.00</text><rect class="cell-masked" x="331.0" y="61.0" width="38.0" height="38.0" rx="2"/><rect class="cell-masked" x="371.0" y="61.0" width="38.0" height="38.0" rx="2"/><rect class="cell-masked" x="411.0" y="61.0" width="38.0" height="38.0" rx="2"/><text class="t-tick" x="282.0" y="124.0" text-anchor="end">t2</text><g class="mark"><title>t2 → t1: 1.00</title><rect class="cell" x="291.0" y="101.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="310.0" y="124.0" text-anchor="middle">1.00</text><g class="mark"><title>t2 → t2: 0.00</title><rect class="cell" x="331.0" y="101.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="350.0" y="124.0" text-anchor="middle">0.00</text><rect class="cell-masked" x="371.0" y="101.0" width="38.0" height="38.0" rx="2"/><rect class="cell-masked" x="411.0" y="101.0" width="38.0" height="38.0" rx="2"/><text class="t-tick" x="282.0" y="164.0" text-anchor="end">t3</text><g class="mark"><title>t3 → t1: 0.00</title><rect class="cell" x="291.0" y="141.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="310.0" y="164.0" text-anchor="middle">0.00</text><g class="mark"><title>t3 → t2: 1.00</title><rect class="cell" x="331.0" y="141.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="350.0" y="164.0" text-anchor="middle">1.00</text><g class="mark"><title>t3 → t3: 0.00</title><rect class="cell" x="371.0" y="141.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="390.0" y="164.0" text-anchor="middle">0.00</text><rect class="cell-masked" x="411.0" y="141.0" width="38.0" height="38.0" rx="2"/><text class="t-tick" x="282.0" y="204.0" text-anchor="end">t4</text><g class="mark"><title>t4 → t1: 0.00</title><rect class="cell" x="291.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="310.0" y="204.0" text-anchor="middle">0.00</text><g class="mark"><title>t4 → t2: 0.00</title><rect class="cell" x="331.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="350.0" y="204.0" text-anchor="middle">0.00</text><g class="mark"><title>t4 → t3: 1.00</title><rect class="cell" x="371.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="390.0" y="204.0" text-anchor="middle">1.00</text><g class="mark"><title>t4 → t4: 0.00</title><rect class="cell" x="411.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="430.0" y="204.0" text-anchor="middle">0.00</text><text class="t-tick" x="310.0" y="230.0" text-anchor="end" transform="rotate(-50 310.0 230.0)">t1</text><text class="t-tick" x="350.0" y="230.0" text-anchor="end" transform="rotate(-50 350.0 230.0)">t2</text><text class="t-tick" x="390.0" y="230.0" text-anchor="end" transform="rotate(-50 390.0 230.0)">t3</text><text class="t-tick" x="430.0" y="230.0" text-anchor="end" transform="rotate(-50 430.0 230.0)">t4</text><text class="t-title" x="480.0" y="150.0" text-anchor="middle">=</text><text class="t-title" x="610.0" y="48.0" text-anchor="middle">A₂A₁: two tokens back</text><text class="t-tick" x="522.0" y="84.0" text-anchor="end">t1</text><g class="mark"><title>t1 → t1: 1.00</title><rect class="cell" x="531.0" y="61.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="550.0" y="84.0" text-anchor="middle">1.00</text><rect class="cell-masked" x="571.0" y="61.0" width="38.0" height="38.0" rx="2"/><rect class="cell-masked" x="611.0" y="61.0" width="38.0" height="38.0" rx="2"/><rect class="cell-masked" x="651.0" y="61.0" width="38.0" height="38.0" rx="2"/><text class="t-tick" x="522.0" y="124.0" text-anchor="end">t2</text><g class="mark"><title>t2 → t1: 1.00</title><rect class="cell" x="531.0" y="101.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="550.0" y="124.0" text-anchor="middle">1.00</text><g class="mark"><title>t2 → t2: 0.00</title><rect class="cell" x="571.0" y="101.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="590.0" y="124.0" text-anchor="middle">0.00</text><rect class="cell-masked" x="611.0" y="101.0" width="38.0" height="38.0" rx="2"/><rect class="cell-masked" x="651.0" y="101.0" width="38.0" height="38.0" rx="2"/><text class="t-tick" x="522.0" y="164.0" text-anchor="end">t3</text><g class="mark"><title>t3 → t1: 1.00</title><rect class="cell" x="531.0" y="141.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="550.0" y="164.0" text-anchor="middle">1.00</text><g class="mark"><title>t3 → t2: 0.00</title><rect class="cell" x="571.0" y="141.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="590.0" y="164.0" text-anchor="middle">0.00</text><g class="mark"><title>t3 → t3: 0.00</title><rect class="cell" x="611.0" y="141.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="630.0" y="164.0" text-anchor="middle">0.00</text><rect class="cell-masked" x="651.0" y="141.0" width="38.0" height="38.0" rx="2"/><text class="t-tick" x="522.0" y="204.0" text-anchor="end">t4</text><g class="mark"><title>t4 → t1: 0.00</title><rect class="cell" x="531.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="550.0" y="204.0" text-anchor="middle">0.00</text><g class="mark"><title>t4 → t2: 1.00</title><rect class="cell" x="571.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="590.0" y="204.0" text-anchor="middle">1.00</text><g class="mark"><title>t4 → t3: 0.00</title><rect class="cell" x="611.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="630.0" y="204.0" text-anchor="middle">0.00</text><g class="mark"><title>t4 → t4: 0.00</title><rect class="cell" x="651.0" y="181.0" width="38.0" height="38.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="670.0" y="204.0" text-anchor="middle">0.00</text><text class="t-tick" x="550.0" y="230.0" text-anchor="end" transform="rotate(-50 550.0 230.0)">t1</text><text class="t-tick" x="590.0" y="230.0" text-anchor="end" transform="rotate(-50 590.0 230.0)">t2</text><text class="t-tick" x="630.0" y="230.0" text-anchor="end" transform="rotate(-50 630.0 230.0)">t3</text><text class="t-tick" x="670.0" y="230.0" text-anchor="end" transform="rotate(-50 670.0 230.0)">t4</text></svg><figcaption>Two previous-token patterns on four tokens, and their product. In each of the first two, every token reads the one before it (token 1 reads itself). In the product, token 3 reads token 1 and token 4 reads token 2: the virtual head looks two tokens back. Every row still adds up to 1.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tc_relay"></div><figcaption>Each head hands every token the parcel of the token before it. Run one head, then two in a row: token 4 ends with the parcel of token 2. The blue arc is the virtual head, a jump of two places.</figcaption></figure>

In our model the guess is only partly true. Head 0.0 itself puts 0.23 of its weight two tokens back, so this model does have a head that looks two back. The virtual head that looks two back the most is 1.4 ∘ 0.0, with only 0.12, and removing it costs just 0.02 nats.

```text
  most important: 1.7 o 0.7: pattern [0.76, 0.0, 0.0, 0.0]; rows add up to 1 (max |sum - 1| 4.8e-07); future entries 0; V-composition score 0.036; removing it: loss +0.723
  most two-back: 1.4 o 0.0: pattern [0.35, 0.03, 0.09, 0.12]; rows add up to 1 (max |sum - 1| 7.2e-07); future entries 0; V-composition score 0.015; removing it: loss +0.021
```

Each pattern list gives the mean weight on the start token, on the token itself, one back and two back. The most important virtual head, 1.7 ∘ 0.7, puts 0.76 on the start token and almost nothing anywhere else. That is the start-token path again, now seen as a single virtual head.

> [!PAPER] · Virtual Attention Heads
> [![The paragraph saying there are a lot of virtual attention heads: normal heads grow linearly in the number of layers, virtual heads of two heads quadratically, of three cubically; normal attention heads are large, with one pattern and d_head dimensions, which is unwieldy for small tasks](/img/papers/circuits/p5-virtual-many.png)](/img/papers/circuits/p5-virtual-many.png)
>
> **What it says:** "there are a lot of virtual attention heads". The number of normal heads "grows linearly in the number of layers". The number of virtual heads of two heads "grows quadratically", of three heads cubically. "Normal attention heads are, in some sense, 'large'": one pattern and $$d_\text{head}$$ dimensions. That is unwieldy for small tasks, such as noticing whether a text is in the past or present tense.
>
> **What it means:**
>
> Count them. With 8 heads per layer and 2 layers, our model has 16 heads and $$8\times8=64$$ virtual heads of order 2. The paper's model has 24 heads and 144 virtual heads. A model with 12 layers of 12 heads has 144 heads. It has $$66\times144=9{,}504$$ virtual heads of order 2, because there are 66 pairs of layers.
>
> A normal head is a big tool: a full attention pattern and 64 dimensions to copy. Many jobs need far less, such as carrying one bit like "past tense". A virtual head can do such a job with a small part of two existing heads. That is why the paper expects virtual heads to matter more in larger models, even though they matter little in its small one.

> [!TAKEAWAYS]
> - Switch on the paths by their number of heads, and measure the loss each time.
> - In the paper: direct path 1.8 nats, single heads 5.2, virtual heads 0.3. In ours: 0.68, 4.04 and 1.13.
> - Our virtual heads mostly move the start token: 0.90 nats through it, and only 0.07 to 0.23 through real words.
> - A virtual head acts like one head, with pattern $$A^{h_2}A^{h_1}$$ and its own OV matrix.
> - The test keeps the attention patterns fixed, so it says nothing about Q- and K-composition.

## Check yourself

<details>
<summary>Why are 144 weak paths still worth a test?</summary>

Many small effects can add up. Each virtual head may be worth almost nothing, and all of them together may still matter.

</details>

<details>
<summary>In our model the virtual heads gave 1.13 nats. Why does the paper's advice still hold?</summary>

Most of this is a nearly fixed vector, copied from the start token. Paths that carry real words through two heads give only 0.07 to 0.23 nats.

</details>

<details>
<summary>Two heads each look one token back. What does the virtual head of the two do?</summary>

It looks two tokens back.

</details>

**Try it yourself.** How many virtual heads (pairs of heads in different layers) does a model with 3 layers of 4 heads have? (There are 3 pairs of layers and $$4\times4=16$$ pairs of heads in each, so 48.)

Next: one pair of heads in our model does something no single head can do. Meet [the induction head](part-6-induction-heads.md).

<details>
<summary>Run it yourself</summary>

The two scripts behind these four pages are [`circuits_part5.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part5.py) (all measurements on `attn-only-2l`) and [`circuits_part5_toy.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part5_toy.py) (the hand-sized examples). The first one uses the WikiText-2 test set from Hugging Face and runs on the CPU in a few minutes.

```bash
pip install torch datasets "transformer_lens<4"
python circuits_part5.py        # writes results/part5.json and results/part5_stdout.txt
python circuits_part5_toy.py    # writes results/part5_toy.json
```

<figure><img src="/img/papers/circuits/p5-run.png" alt="Terminal output of circuits_part5.py: the model and the number of terms, the logits rebuilt from 81 paths, the losses for each order of terms, the composition scores, the four groups of attention-score terms for every layer-1 head, and two virtual heads" loading="lazy" /><figcaption>The real output of circuits_part5.py.</figcaption></figure>

<figure><img src="/img/papers/circuits/p5-toy-run.png" alt="Terminal output of circuits_part5_toy.py: four paths adding up to a two-layer output, two previous-token patterns multiplying into a two-back pattern, one attention score as four terms, and composition scores on a three-dimensional stream" loading="lazy" /><figcaption>The real output of circuits_part5_toy.py.</figcaption></figure>

</details>

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Term Importance Analysis" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
