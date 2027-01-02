---
title: "Is the Story True? Check the Weights, Then Break It"
description: "A good story about a model is easy to tell and hard to prove. We test this one twice: with a number from the weights alone, and by switching off one head at a time."
part: 6.4
covers: "Checking the Mechanistic Theory, Criticism of Attention as Explanation, Pointer Arithmetic with Positional Embeddings"
date: 2026-10-17
tags: [interpretability, transformers, induction-heads, in-context-learning, circuits]
---

"One head leaves a note, the next head finds it, and the word is copied." It sounds right. But a story that sounds right can still be wrong. What would prove it?

The story makes two claims about matrices, and we can check these without any text. It also makes a claim about cause: remove the first head, and the second must fail. This page tests both.

The story in short: an **induction head** completes [A][B] ... [A] → [B]. In our model it is head 1.6. It [finds the place](circuits-how-two-heads-do-it.md) through a note that head 0.3, the **previous-token head**, left at each position. Then its OV circuit copies the word it found.

## Checking the theory from the weights {§Checking the Mechanistic Theory}

> [!PAPER] · Checking the Mechanistic Theory
> [![The paragraph stating that the theory predicts two things: a copying OV circuit and a same-matching QK circuit for the Id ⊗ A^{h-1} ⊗ W term; using the eigenvalue summary statistic, all the induction heads are in an extreme right-hand corner of a 2D space of QK and OV eigenvalue positivity](/img/papers/circuits/p6-checking.png)](/img/papers/circuits/p6-checking.png)
>
> **What it says:** the theory says an induction head must have a "copying" OV circuit and a "same matching" QK term. The paper uses the eigenvalue statistic of the Detecting Copying section as "a working formalization". Placed in a 2D space of QK and OV eigenvalue positivity, "all the induction heads turn out to be in an extreme right hand corner".
>
> **What it means:**
>
> The theory makes two predictions about two different matrices. The OV circuit should copy: reading token a should raise token a. The K-composition table $$W$$ should match: token a should like a source whose previous token is a.
>
> Both are claims about a matrix being "like the identity". So the paper needs one number that says how identity-like a big matrix is. It reuses [the copy score](circuits-eigenvalues-find-copying.md) of one-layer models.

> [!DEFINITION] Eigenvalue and eigenvector
> An **eigenvector** of a square matrix $$M$$ is a vector $$v$$, not zero, that $$M$$ only stretches, without turning it: $$Mv=\lambda v$$. The stretch factor $$\lambda$$ is its **eigenvalue**. A positive $$\lambda$$ keeps the direction, and a negative one flips it. The identity has every eigenvalue equal to 1.

The statistic is

$$
\text{positivity}(M)=\frac{\sum_k \lambda_k}{\sum_k \lvert\lambda_k\rvert}
$$

The top sums the eigenvalues $$\lambda_k$$ of $$M$$, and the bottom sums their sizes. If every eigenvalue that is not zero is positive, top and bottom are equal and the score is 1. If all are negative, it is $$-1$$.

Zeros add nothing. Complex eigenvalues come [in pairs](circuits-eigenvalues-find-copying.md), and only their real parts stay in the top. A copying matrix sends each token back toward itself, so its eigenvalues are mostly positive and its score is near 1. The reverse is [not guaranteed](circuits-what-the-copy-score-says.md): a score near 1 is a strong hint, so we look at the winners too.

Three 2 × 2 matrices show the range:

```text
== C. EIGENVALUE POSITIVITY sum(lambda) / sum(|lambda|)
  copy : M = [[2.0, 0.0], [0.0, 1.0]], eigenvalues [2.0, 1.0], positivity 1.00
  swap : M = [[0.0, 1.0], [1.0, 0.0]], eigenvalues [1.0, -1.0], positivity 0.00
  mixed: M = [[2.0, 0.0], [0.0, -1.0]], eigenvalues [2.0, -1.0], positivity 0.33
```

The "copy" matrix keeps each token, so it scores 1. The "swap" matrix turns a into b and b into a, so it copies nothing and scores 0. The "mixed" one keeps one token and flips the other: $$(2-1)/(2+1)=0.33$$.

The real tables are 48,262 × 48,262, too big for eigenvalues. But a product $$AB$$ and the product in the other order, $$BA$$, have the same non-zero eigenvalues. So the eigenvalues of $$W_{\mathrm{U}}W_{\mathrm{OV}}W_{\mathrm{E}}$$ are those of the 512 × 512 matrix $$W_{\mathrm{OV}}W_{\mathrm{E}}W_{\mathrm{U}}$$. The same trick works for the K-composition term.

```text
== 5. COPYING: EIGENVALUE POSITIVITY OF THE OV CIRCUIT W_U W_OV W_E (1 = all eigenvalues positive, -1 = all negative)
  layer 1 positivity: 1.0 +0.72, 1.1 +0.11, 1.2 +0.94, 1.3 +0.57, 1.4 +0.03, 1.5 +0.71, 1.6 +1.00, 1.7 +1.00
  layer 1 share of tokens 1000..2999 whose top output is the token itself: 1.0 0.01, 1.1 0.00, 1.2 0.01, 1.3 0.01, 1.4 0.00, 1.5 0.00, 1.6 0.99, 1.7 0.26
  OV of 1.6: attend to ' Paris' -> raises [' Paris', 'Paris', ' Geneva', ' São', ' Madrid']

== 6. SAME MATCHING: EIGENVALUE POSITIVITY OF THE K-COMPOSITION TERM W_E^T W_QK^h W_OV^p W_E (p = a layer-0 head)
  with the previous-token head 0.3: 1.0 +0.10, 1.1 -0.08, 1.2 -0.24, 1.3 +0.85, 1.4 -0.36, 1.5 -0.06, 1.6 +1.00, 1.7 +0.98
  share of query tokens 1000..2999 whose best note from 0.3 names the same token: 1.0 0.00, 1.1 0.00, 1.2 0.00, 1.3 0.00, 1.4 0.00, 1.5 0.00, 1.6 0.76, 1.7 0.30
```

Head 1.6 scores +1.00 on both. Its OV circuit is a near-perfect copier: for 99% of tokens 1,000 to 2,999, the top output is the token itself. Its K-composition table with head 0.3 mostly matches. For 76% of the same tokens, the best note is the one that names the token itself. For head 1.7 it is 30%. All these numbers come from the weights only, with no text.

> [!PAPER] · Checking the Mechanistic Theory
> [![The paper's scatter plot of second-layer attention heads by OV and QK eigenvalue positivity: most heads are scattered, and all the induction heads sit at the extreme top-right corner, close to (1, 1), shown in a zoomed inset](/img/papers/circuits/p6-scatter-fig.png)](/img/papers/circuits/p6-scatter-fig.png)
>
> **What it says:** each second-layer head is a point. Across is the eigenvalue positivity of its OV circuit $$W_{\mathrm{U}}W_{\mathrm{OV}}^{h}W_{\mathrm{E}}$$. Up is the positivity of $$W$$ in the K-composition term, $${W_{\mathrm{E}}}^{\top}W_{\mathrm{QK}}^{h}W_{\mathrm{OV}}^{h_{-1}}W_{\mathrm{E}}$$. "All the induction heads are at the extreme of OV and QK positivity."
>
> **What it means:**
>
> A head in the top right corner has the signs of both matching and copying. That is the recipe of an induction head, read straight from the weights. The other heads are scattered, because they do other jobs.
>
> The inset zooms into the corner, because the induction heads sit very close to the point (1, 1). They are not just positive: they are almost perfectly positive.

Here is the same plot for our model:

<figure class="fig"><svg viewBox="0 0 800 380" role="img" aria-label="The eight layer-1 heads of attn-only-2l as points. Across: the eigenvalue positivity of the OV circuit. Up: the eigenvalue positivity of the K-composition term with the previous-token head 0.3. Heads 1.6 and 1.7 sit in the top right corner, near (1, 1). The other six are spread out."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="90" y1="330.0" x2="510" y2="330.0"/><line class="grid" x1="90.0" y1="30" x2="90.0" y2="330"/><text class="t-tick" x="82.0" y="334.0" text-anchor="end">-1.0</text><text class="t-tick" x="90.0" y="348.0" text-anchor="middle">-1.0</text><line class="grid" x1="90" y1="255.0" x2="510" y2="255.0"/><line class="grid" x1="195.0" y1="30" x2="195.0" y2="330"/><text class="t-tick" x="82.0" y="259.0" text-anchor="end">-0.5</text><text class="t-tick" x="195.0" y="348.0" text-anchor="middle">-0.5</text><line class="grid" x1="90" y1="180.0" x2="510" y2="180.0"/><line class="grid" x1="300.0" y1="30" x2="300.0" y2="330"/><text class="t-tick" x="82.0" y="184.0" text-anchor="end">0</text><text class="t-tick" x="300.0" y="348.0" text-anchor="middle">0</text><line class="grid" x1="90" y1="105.0" x2="510" y2="105.0"/><line class="grid" x1="405.0" y1="30" x2="405.0" y2="330"/><text class="t-tick" x="82.0" y="109.0" text-anchor="end">+0.5</text><text class="t-tick" x="405.0" y="348.0" text-anchor="middle">+0.5</text><line class="grid" x1="90" y1="30.0" x2="510" y2="30.0"/><line class="grid" x1="510.0" y1="30" x2="510.0" y2="330"/><text class="t-tick" x="82.0" y="34.0" text-anchor="end">+1.0</text><text class="t-tick" x="510.0" y="348.0" text-anchor="middle">+1.0</text><text class="t-tick" x="300.0" y="370.0" text-anchor="middle">OV circuit positivity (copying)</text><text class="t-tick" x="10.0" y="18.0" text-anchor="start">QK term with head 0.3 (same matching)</text><g class="mark"><title>head 1.0: OV +0.72, QK +0.10, induction score 0.00</title><circle class="s2 ring" cx="451.4" cy="164.4" r="7"/></g><g class="mark"><title>head 1.1: OV +0.11, QK -0.08, induction score 0.00</title><circle class="s2 ring" cx="323.7" cy="192.0" r="7"/></g><g class="mark"><title>head 1.2: OV +0.94, QK -0.24, induction score 0.00</title><circle class="s2 ring" cx="498.2" cy="215.8" r="7"/></g><g class="mark"><title>head 1.3: OV +0.57, QK +0.85, induction score 0.00</title><circle class="s2 ring" cx="419.5" cy="53.1" r="7"/></g><g class="mark"><title>head 1.4: OV +0.03, QK -0.36, induction score 0.00</title><circle class="s2 ring" cx="305.5" cy="234.8" r="7"/></g><g class="mark"><title>head 1.5: OV +0.71, QK -0.06, induction score 0.00</title><circle class="s2 ring" cx="449.3" cy="189.6" r="7"/></g><g class="mark"><title>head 1.6: OV +1.00, QK +1.00, induction score 0.67</title><circle class="s1 ring" cx="510.0" cy="30.3" r="7"/></g><g class="mark"><title>head 1.7: OV +1.00, QK +0.98, induction score 0.04</title><circle class="s1 ring" cx="509.6" cy="32.6" r="7"/></g><text class="t-tick" x="461.4" y="154.4" text-anchor="start">1.0</text><text class="t-tick" x="333.7" y="182.0" text-anchor="start">1.1</text><text class="t-tick" x="488.2" y="205.8" text-anchor="end">1.2</text><text class="t-tick" x="429.5" y="43.1" text-anchor="start">1.3</text><text class="t-tick" x="315.5" y="224.8" text-anchor="start">1.4</text><text class="t-tick" x="459.3" y="179.6" text-anchor="start">1.5</text><text class="t-strong t-tick" x="500.0" y="18.3" text-anchor="end">1.6</text><text class="t-strong t-tick" x="499.6" y="48.6" text-anchor="end">1.7</text><circle class="s1 ring" cx="550" cy="80" r="7"/><text class="t-note" x="564.0" y="84.0" text-anchor="start">induction score above 0.02</text><circle class="s2 ring" cx="550" cy="106" r="7"/><text class="t-note" x="564.0" y="110.0" text-anchor="start">the other layer-1 heads</text><text class="t-tick" x="550.0" y="150.0" text-anchor="start">1.6: OV +1.00, QK +1.00</text><text class="t-tick" x="550.0" y="170.0" text-anchor="start">induction score 0.67</text><text class="t-tick" x="550.0" y="200.0" text-anchor="start">1.7: OV +1.00, QK +0.98</text><text class="t-tick" x="550.0" y="220.0" text-anchor="start">induction score 0.04</text></svg><figcaption>The eight layer-1 heads of attn-only-2l. Across: OV circuit positivity. Up: positivity of the K-composition term with head 0.3. Heads 1.6 and 1.7 sit in the top right corner, near (1, 1). The other six heads are spread out.</figcaption></figure>

Two heads land in the corner: 1.6, and 1.7 at (+1.00, +0.98). Head 1.7 is a surprise, because its induction score on our sequences was only 0.03. Its weights have the recipe, but on this data it rarely acts on it. When we remove it, the loss on the second copy rises from 3.41 to 3.77, so it helps a little. These numbers do not say why it attends so weakly. Its plain QK circuit, the first line of our derivation, may pull against the match.

> [!PAPER] · Checking the Mechanistic Theory
> [![The paragraph asking whether the observation is circular: the heads were chosen for large K-composition, but there was no reason that large K-composition implies positive eigenvalues, nor that the OV circuits should be positive; that is exactly what the induction algorithm predicts](/img/papers/circuits/p6-circular.png)](/img/papers/circuits/p6-circular.png)
>
> **What it says:** "One might wonder if this observation is circular." The heads were picked because of large K-composition. But the K-composition matrix is "extremely biased towards positive eigenvalues", and nothing forced that. Nor did anything force the OV circuits to be positive.
>
> **What it means:**
>
> A fair worry: if you pick heads by one property and then measure the same property, of course you find it. The paper answers that the two measures are different. The composition score asks "how much does this head read from that one?" The positivity asks "does it read in a matching way?"
>
> A strong connection could have been strongly negative, an "avoid the same token" table. It could have been a mix. It came out almost purely positive, which is what the induction story predicts and nothing else does. The OV side was not used to pick the heads at all.

Our run adds a control. The same positivity for head 1.6, but with the **other** layer-0 heads in place of 0.3:

```text
  head 1.6 with each other layer-0 head: 0.0 +0.64, 0.1 +0.01, 0.2 -0.02, 0.4 -0.59, 0.5 +0.57, 0.6 +0.13, 0.7 -0.12
  direct term W_E^T W_QK^h W_E (no layer-0 head): 1.0 +0.69, 1.1 +0.68, 1.2 +0.75, 1.3 +0.52, 1.4 +0.87, 1.5 +0.46, 1.6 -0.64, 1.7 -0.24
```

With other heads the score falls to between -0.59 and +0.64. The next best is head 0.0, the second previous-token head. And head 1.6's direct term, present token against source token, is **negative** (-0.64). So without the note, head 1.6 tends to avoid a source that equals the present token. It matches through the shifted note.

## Breaking the circuit on purpose

The weights tell a clean story. A last test is to remove a part and see what breaks. This is our own test; the paper's [test of paths](circuits-which-terms-matter.md) uses a related idea.

> [!DEFINITION] Mean ablation
> To **ablate** a head is to switch off its contribution and watch what changes. In **mean ablation** we replace the head's result vectors with their average over all positions and sequences. The head still adds its average vector, so later layers see something typical, but the head no longer responds to the text.

```python
mean = cache['blocks.0.attn.hook_z'][:, :, 3].mean((0, 1))    # head 0.3's average result vector
def hook(z, hook):
    z[:, :, 3] = mean                                         # same vector at every position
    return z
logits = model.run_with_hooks(toks, fwd_hooks=[('blocks.0.attn.hook_z', hook)])
```

```text
== 9. ABLATIONS: REPLACE ONE HEAD'S RESULT VECTORS WITH THEIR AVERAGE OVER ALL POSITIONS AND SEQUENCES
  no ablation:            loss first 15.04, second 3.41; induction score of 1.6 0.67
  ablate 0.3 (the previous-token head): loss first 13.68, second 11.85; induction score of 1.6 0.06
  ablate 0.0 (the second most previous-token head): loss first 14.27, second 6.33; induction score of 1.6 0.38
  ablate 0.7 (the least previous-token layer-0 head): loss first 17.97, second 4.15; induction score of 1.6 0.65
  ablate 1.6 (the induction head): loss first 14.25, second 13.04; induction score of 1.6 0.67
  ablate 1.7 (the second induction-like head): loss first 15.04, second 3.77; induction score of 1.6 0.67
  ablate 1.1 (the least induction-like layer-1 head): loss first 14.86, second 3.33; induction score of 1.6 0.67
```

<figure class="fig"><svg viewBox="0 0 800 266" role="img" aria-label="Loss on the second copy of the repeated random tokens. With no ablation it is 3.41 nats. Replacing the previous-token head 0.3 raises it to 11.85, and replacing the induction head 1.6 raises it to 13.04. Replacing head 0.0 raises it to 6.33. The other heads change it by less than 0.8."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="30.0" y="40.0" text-anchor="start">Loss on the second copy (nats) after replacing one head with its average output</text><text class="t-tick" x="282.0" y="68.0" text-anchor="end">no ablation</text><g class="mark"><title>no ablation: 3.41</title><rect class="s2" x="290.0" y="53.0" width="80.9" height="20.0" rx="3"/></g><text class="t-val" x="376.9" y="68.0" text-anchor="start">3.41</text><text class="t-tick" x="282.0" y="96.0" text-anchor="end">0.3 (previous-token head)</text><g class="mark"><title>0.3 (previous-token head): 11.85</title><rect class="s2" x="290.0" y="81.0" width="281.4" height="20.0" rx="3"/></g><text class="t-val" x="577.4" y="96.0" text-anchor="start">11.85</text><text class="t-tick" x="282.0" y="124.0" text-anchor="end">0.0 (second previous-token head)</text><g class="mark"><title>0.0 (second previous-token head): 6.33</title><rect class="s2" x="290.0" y="109.0" width="150.4" height="20.0" rx="3"/></g><text class="t-val" x="446.4" y="124.0" text-anchor="start">6.33</text><text class="t-tick" x="282.0" y="152.0" text-anchor="end">0.7</text><g class="mark"><title>0.7: 4.15</title><rect class="s2" x="290.0" y="137.0" width="98.6" height="20.0" rx="3"/></g><text class="t-val" x="394.6" y="152.0" text-anchor="start">4.15</text><text class="t-tick" x="282.0" y="180.0" text-anchor="end">1.6 (induction head)</text><g class="mark"><title>1.6 (induction head): 13.04</title><rect class="s2" x="290.0" y="165.0" width="309.6" height="20.0" rx="3"/></g><text class="t-val" x="605.6" y="180.0" text-anchor="start">13.04</text><text class="t-tick" x="282.0" y="208.0" text-anchor="end">1.7</text><g class="mark"><title>1.7: 3.77</title><rect class="s2" x="290.0" y="193.0" width="89.4" height="20.0" rx="3"/></g><text class="t-val" x="385.4" y="208.0" text-anchor="start">3.77</text><text class="t-tick" x="282.0" y="236.0" text-anchor="end">1.1</text><g class="mark"><title>1.1: 3.33</title><rect class="s2" x="290.0" y="221.0" width="79.1" height="20.0" rx="3"/></g><text class="t-val" x="375.1" y="236.0" text-anchor="start">3.33</text></svg><figcaption>Loss on the second copy after replacing one head with its average output. With no ablation it is 3.41 nats. Replacing head 0.3 raises it to 11.85, and replacing head 1.6 raises it to 13.04. Replacing head 0.0 raises it to 6.33. The other heads change it by less than 0.8.</figcaption></figure>

Remove head 0.3, and head 1.6 loses its way: its induction score falls from 0.67 to 0.06. That is still above an even spread (0.014), and head 0.0 may be the reason. The loss on the second copy jumps from 3.41 to 11.85. Head 1.6 itself is untouched, yet it no longer finds the right source. The note it searched for is gone.

Remove head 1.6, and its pattern is unchanged (0.67), because nothing before it changed. But its output is gone, and the loss on the second copy rises to 13.04. So the two heads are both needed: one to find the place, one to copy.

The controls behave as expected. Head 0.0 is a partial helper (6.33). Heads 1.7, 1.1 and 0.7 change the second-copy loss by less than 0.8. Head 0.7 has one odd effect: the first-copy loss rises to 17.97. That copy is random text, so the change says little about induction, and we do not explain it here.

What these tests cannot show: we removed the whole output of head 0.3, not only its way into the keys of head 1.6. Also, mean ablation is only one way to remove a head. Other ways, such as setting it to zero, can give different numbers. And random tokens are not real text. They isolate induction, but they say nothing about how much the model uses it on ordinary prose.

## What attention patterns hide {§Criticism of Attention as Explanation}

Induction heads also teach a lesson about reading attention patterns. The paper makes it in its related-work section.

> [!PAPER] · Criticism of Attention as Explanation
> [![The paragraph: induction heads show how naive interpretation of attention patterns can be both very informative and misleading; the induction head's pattern is informative, but it is totally reliant on a previous token head in the prior layer; gradient attribution may miss this because the softmax is saturated](/img/papers/circuits/p6-misleading.png)](/img/papers/circuits/p6-misleading.png)
>
> **What it says:** attention patterns can "both be very informative and also misleading". The induction head's own pattern is informative. But the head is "totally reliant on a previous token head in the prior layer" to decide where to attend. Gradient-based attribution may miss this too, because "its softmax will be saturated".
>
> **What it means:**
>
> Look only at head 1.6's pattern, and you would say "it reads the earlier wick, and predicts wick". That is true, and useful. But it hides the reason it chose that position: a note written by a different head, one layer down.
>
> Look only at head 0.3's pattern, and you would say "it reads the previous token; how dull". You would miss that this dull head is half of the most important circuit in the model. Our ablation showed it: removing it raised the loss on the second copy from 3.41 to 11.85.
>
> The last sentence is about another tool. A saturated softmax gives nearly all its weight to one source, so small changes to the key barely move it. A method that measures importance by such small changes then says the key does not matter, which is wrong.

## Another way to build one {§Pointer Arithmetic with Positional Embeddings}

The paper's appendix notes that the K-composition circuit is not the only way to build an induction head. Our model has position vectors in its stream, so this note applies to it.

> [!PAPER] · Pointer Arithmetic with Positional Embeddings
> [![The bullet on pointer arithmetic: in GPT-2 an induction head was implemented by attending to a similar token, returning its positional embedding, then building another head's query with q-composition that rotates the positional embedding forward one token](/img/papers/circuits/p6-pointer.png)](/img/papers/circuits/p6-pointer.png)
>
> **What it says:** transformers can do "pointer arithmetic" on position vectors. In GPT-2, "an induction head was implemented using this approach". One head attends to an earlier copy of the token and returns its position. Then another head's query, built by Q-composition, is made by "rotating the positional embedding forward one token".
>
> **What it means:**
>
> Think of looking up a word in a book's index. The first head finds the page where the word appeared and writes down the page number. The second head adds one to that number and turns to the next page.
>
> The result is the same induction rule, built in a different way. Here the first head works on the **query** side (Q-composition), not on the key side. This needs position vectors in the stream; the paper's own small models have none, so they could only use the key-side trick.
>
> For us it is a warning. Two models can do the same thing with different circuits. A test such as the repeated random tokens finds the behaviour; only the weights show which circuit does it. In our model the weights point to the key side: head 0.3's note gives the largest lift, and removing it breaks the head.

> [!TAKEAWAYS]
> - The story predicts two matrices close to the identity: one that copies, one that matches. Head 1.6 scores +1.00 on both.
> - Without its helper's note, head 1.6 has no sign of matching: its direct score is −0.64.
> - Switch off head 0.3, and head 1.6 loses the place: its induction score falls from 0.67 to 0.06.
> - Switch off either head, and the loss on repeated text jumps from 3.41 to more than 11 nats.
> - An attention pattern alone misleads. The dull head below is half of the circuit, and other models can build the same skill in another way.

## Check yourself

<details>
<summary>Head 0.3 was switched off. Why did head 1.6 fail, although nobody touched it?</summary>

It searches for a note that head 0.3 writes. Without this note, the right place hardly stands out.

</details>

<details>
<summary>Head 1.6 was switched off, but its attention pattern stayed the same. Why?</summary>

The pattern is computed before the output. We replaced only what the head writes.

</details>

<details>
<summary>Is it circular to pick heads by strong K-composition and then find positive eigenvalues?</summary>

No. A strong link could also be negative or mixed. The first number says how much one head reads the other. The second says in which way.

</details>

**Try it yourself.** Compute the positivity score of a matrix with eigenvalues 3, 1 and −1. ($$3/5=0.6$$.) Can you now say that the head copies each word? (No. You must [look at the words](circuits-what-the-copy-score-says.md) too.)

Next: the paper left something out, the largest part of a real model. What came [after the paper](part-7-after-the-paper.md)?

<details>
<summary>Run it yourself</summary>

The script [`circuits_part6.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part6.py) runs every real-model test of these four pages. [`circuits_part6_toy.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part6_toy.py) builds the three-token induction circuit by hand. Both run on the CPU; the first one took a few minutes while other jobs ran on the same machine.

```bash
pip install torch "transformer_lens<4"
python circuits_part6.py        # writes results/part6.json and results/part6_stdout.txt
python circuits_part6_toy.py    # writes results/part6_toy.json
```

<figure><img src="/img/papers/circuits/p6-run.png" alt="Terminal output of circuits_part6.py: the model, the loss on both copies of the repeated random tokens, the previous-token and induction scores of every head, the two patterns on a short sequence, the eigenvalue positivity of the OV circuits and of the K-composition terms, and the composition scores" loading="lazy" /><figcaption>The first part of the output of circuits_part6.py.</figcaption></figure>

<figure><img src="/img/papers/circuits/p6-toy-run.png" alt="Terminal output of circuits_part6_toy.py: the hand-built induction circuit on the sequence a b c a, its K-composition term, and eigenvalue positivity on three 2 by 2 matrices" loading="lazy" /><figcaption>The output of circuits_part6_toy.py.</figcaption></figure>

</details>

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Checking the Mechanistic Theory" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [the follow-up paper on induction heads](https://arxiv.org/abs/2209.11895) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
