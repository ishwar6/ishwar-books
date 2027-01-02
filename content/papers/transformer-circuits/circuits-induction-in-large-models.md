---
title: "Does the Small Circuit Live in Large Models?"
description: "The paper promised that induction heads also exist in large models. A year later came the evidence: a skill that appears suddenly in training, in every model with at least two layers."
part: 7.2
covers: "In-context Learning and Induction Heads (2022)"
date: 2026-10-17
tags: [interpretability, mechanistic-interpretability, mlp, neurons, superposition, circuits]
---

A reader who starts a novel guesses badly on page 1 and much better on page 20. By then they know the names and the place. Language models do the same: they predict the 500th word of a text better than the 50th. Nobody changes their weights in between. Where does this skill come from?

The first paper found a candidate in a two-layer toy: the **induction head**. It [finds an earlier copy](part-6-induction-heads.md) of the present word and says what came next. Its helper, a **previous-token head**, must sit in an earlier layer. But is a circuit from a toy also at work in large models?

This page follows the paper that asked this question. We also measure the skill on five small open models.

## The next paper: induction heads in large models (2022)

The first paper ends with a promise: large models have induction heads too. It became a second paper, *In-context Learning and Induction Heads*. It moves from two-layer toys to models of many sizes, with MLPs. First it needs a definition that works without reading weights.

> [!PAPER] In-context Learning and Induction Heads (2022) · Key Concepts
> [![The formal definition: an induction head shows prefix matching, attending back to tokens that were followed by the current and recent tokens, and copying, raising the logit of the attended-to token, on a repeated random sequence](/img/papers/circuits/p7-icl-def.png)](/img/papers/circuits/p7-icl-def.png)
>
> **What it says:** an induction head shows two properties on a repeated random sequence of tokens. **Prefix matching:** "The head attends back to previous tokens that were followed by the current and/or recent tokens." **Copying:** "The head's output increases the logit corresponding to the attended-to token."
>
> **What it means:**
>
> The first paper confirmed its induction heads by [reading their weights](circuits-prove-it-from-the-weights.md). That works in a two-layer model, but it is hard in a model with 40 layers and MLPs in between. So this paper defines an induction head by what it does, not by how it is built.
>
> The test uses [random tokens, repeated](circuits-random-tokens-test.md). On the second copy, an induction head looks at the token just after the earlier copy of the current token (prefix matching). It then raises that token's logit (copying). A head that passes both tests is an induction head, whatever its weights look like.

The paper also needs a way to measure in-context learning that does not depend on a chosen task.

> [!DEFINITION] In-context learning
> A model learns in context when it uses the text so far to predict the rest of it better, with no change to its weights. A model that has read a name once, and then predicts that name later, has learned it in context.

> [!PAPER] In-context Learning and Induction Heads (2022) · Key Concepts
> [![The definition of the in-context learning score: the loss of the 500th token in the context minus the average loss of the 50th token, averaged over dataset examples; the token indices were chosen somewhat arbitrarily](/img/papers/circuits/p7-icl-score.png)](/img/papers/circuits/p7-icl-score.png)
>
> **What it says:** the "in-context learning score" is "the loss of the 500th token in the context minus the average loss of the 50th token". It is "averaged over dataset examples". The two indices were chosen "somewhat arbitrarily".
>
> **What it means:**
>
> Think of a reader who starts a novel. On page 1 they cannot guess the next word well. By page 20 they know the names, the place and the style, so their guesses improve. The score measures how much better the guesses get between an early point and a late point of the same text.
>
> At token 50, the model already has 49 tokens of context. At token 500, it has 450 more. The difference measures how much these extra tokens help. It does not count what the model learned from the first 49.

As an equation, with $$\ell_k$$ the loss (in nats) of predicting token $$k$$, averaged over many texts:

$$
\text{ICL score}=\ell_{500}-\ell_{50}
$$

A negative score means the model is better late in the text. The more negative, the more it learns from the context. (The papers often give the size of the gain: 0.4 nats there is a score of −0.4 here.)

A tiny example from our toy script, with three texts:

```text
  loss at token 50: [5.0, 4.0, 6.0] (mean 5.00); at token 500: [4.5, 3.2, 5.8] (mean 4.50)
  score = 4.50 - 5.00 = -0.50 nats
```

The paper's central observation is about when this score appears during training.

> [!PAPER] In-context Learning and Induction Heads (2022) · Argument 1
> [![The paragraph saying in-context learning develops abruptly in a narrow window early in training, roughly 2.5 to 5 billion tokens, from less than 0.15 nats to roughly 0.4 nats, constant across model sizes except the one layer model](/img/papers/circuits/p7-icl-phase.png)](/img/papers/circuits/p7-icl-phase.png)
>
> **What it says:** in-context learning "develops abruptly in a narrow window early in training (roughly 2.5 to 5 billion tokens)". Before it there is "less than 0.15 nats" of it, after it "roughly 0.4 nats". This holds across model sizes, "except for the one layer model where not much in-context learning ever forms".
>
> **What it means:**
>
> You might expect a skill to grow slowly as a model trains. This one does not. It switches on in a short window, and the paper calls this a "phase change". In the same window, induction heads appear and the training loss shows a small bump.
>
> The exception is the key fact for this series. One-layer models never get the jump. The reason is simple: an induction head needs a previous-token head in an earlier layer, and a one-layer model has no earlier layer. The 2021 theory predicts exactly which models can make the jump.

We can measure the score on the open models of this series. We cut 300 windows of 512 tokens from the WikiText-103 test articles. Single tokens are noisy, so we also average the loss over tokens 41 to 60 and over tokens 491 to 510:

```text
  attn-only-1l  300 windows  loss at token 50: 5.537  at token 500: 4.855  score -0.682 (+/- 0.269)  [tokens 41-60 vs 491-510: -0.187]
  attn-only-2l  300 windows  loss at token 50: 5.229  at token 500: 4.205  score -1.024 (+/- 0.265)  [tokens 41-60 vs 491-510: -0.620]
  gelu-1l       300 windows  loss at token 50: 5.172  at token 500: 4.528  score -0.644 (+/- 0.260)  [tokens 41-60 vs 491-510: -0.216]
  gelu-2l       300 windows  loss at token 50: 4.843  at token 500: 3.826  score -1.017 (+/- 0.261)  [tokens 41-60 vs 491-510: -0.575]
  gpt2          300 windows  loss at token 50: 3.631  at token 500: 3.177  score -0.453 (+/- 0.225)  [tokens 41-60 vs 491-510: -0.748]
```

How sure are these numbers? The value behind "+/-" is the standard error: the spread of the 300 differences, divided by $$\sqrt{300}\approx17.3$$. A spread of 4.7 nats gives $$4.7/17.3\approx0.27$$. So one score alone is uncertain.

The averaged scores are steadier, with an error of about 0.08. And all models read the same windows, so much of the noise is shared. The gap between two models is known better: 0.43 ± 0.05 for the attention-only pair, and 0.36 ± 0.04 for the pair with MLPs.

With them the pattern is clear. Both one-layer models gain about 0.2 nats from the context (−0.187 and −0.216). Both two-layer models gain about 0.6 nats (−0.620 and −0.575), three times as much. The MLP makes almost no difference. The number of layers does.

<figure class="fig"><svg viewBox="0 0 800 340" role="img" aria-label="Mean loss at each token index of 300 Wikipedia windows of 512 tokens. All four models start near 9.6 to 9.8 nats. By token 500 the one-layer models are at 4.86 and 4.53, the two-layer models at 4.20 and 3.83."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="290.0" x2="610" y2="290.0"/><text class="t-tick" x="56.0" y="294.0" text-anchor="end">3</text><line class="grid" x1="64" y1="252.9" x2="610" y2="252.9"/><text class="t-tick" x="56.0" y="256.9" text-anchor="end">4</text><line class="grid" x1="64" y1="215.7" x2="610" y2="215.7"/><text class="t-tick" x="56.0" y="219.7" text-anchor="end">5</text><line class="grid" x1="64" y1="178.6" x2="610" y2="178.6"/><text class="t-tick" x="56.0" y="182.6" text-anchor="end">6</text><line class="grid" x1="64" y1="141.4" x2="610" y2="141.4"/><text class="t-tick" x="56.0" y="145.4" text-anchor="end">7</text><line class="grid" x1="64" y1="104.3" x2="610" y2="104.3"/><text class="t-tick" x="56.0" y="108.3" text-anchor="end">8</text><line class="grid" x1="64" y1="67.1" x2="610" y2="67.1"/><text class="t-tick" x="56.0" y="71.1" text-anchor="end">9</text><line class="grid" x1="64" y1="30.0" x2="610" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">10</text><text class="t-tick" x="64.0" y="310.0" text-anchor="middle">1</text><text class="t-tick" x="266.3" y="310.0" text-anchor="middle">10</text><text class="t-tick" x="407.7" y="310.0" text-anchor="middle">50</text><text class="t-tick" x="468.6" y="310.0" text-anchor="middle">100</text><text class="t-tick" x="610.0" y="310.0" text-anchor="middle">500</text><line class="axis" x1="64" y1="290" x2="610" y2="290"/><polyline class="l2" points="64.0,38.1 124.9,145.9 205.4,165.3 266.3,171.3 327.2,187.1 407.7,195.8 468.6,204.6 529.5,201.1 565.1,198.8 590.4,210.4 610.0,221.1"/><g class="mark"><title>attn-only-1l, 1: 9.78</title><circle class="s2 ring" cx="64.0" cy="38.1" r="5"/></g><g class="mark"><title>attn-only-1l, 2: 6.88</title><circle class="s2 ring" cx="124.9" cy="145.9" r="5"/></g><g class="mark"><title>attn-only-1l, 5: 6.36</title><circle class="s2 ring" cx="205.4" cy="165.3" r="5"/></g><g class="mark"><title>attn-only-1l, 10: 6.20</title><circle class="s2 ring" cx="266.3" cy="171.3" r="5"/></g><g class="mark"><title>attn-only-1l, 20: 5.77</title><circle class="s2 ring" cx="327.2" cy="187.1" r="5"/></g><g class="mark"><title>attn-only-1l, 50: 5.54</title><circle class="s2 ring" cx="407.7" cy="195.8" r="5"/></g><g class="mark"><title>attn-only-1l, 100: 5.30</title><circle class="s2 ring" cx="468.6" cy="204.6" r="5"/></g><g class="mark"><title>attn-only-1l, 200: 5.39</title><circle class="s2 ring" cx="529.5" cy="201.1" r="5"/></g><g class="mark"><title>attn-only-1l, 300: 5.45</title><circle class="s2 ring" cx="565.1" cy="198.8" r="5"/></g><g class="mark"><title>attn-only-1l, 400: 5.14</title><circle class="s2 ring" cx="590.4" cy="210.4" r="5"/></g><g class="mark"><title>attn-only-1l, 500: 4.86</title><circle class="s2 ring" cx="610.0" cy="221.1" r="5"/></g><polyline class="l3" points="64.0,44.5 124.9,140.1 205.4,165.3 266.3,180.9 327.2,195.7 407.7,209.3 468.6,220.1 529.5,215.3 565.1,209.6 590.4,223.0 610.0,233.2"/><g class="mark"><title>gelu-1l, 1: 9.61</title><circle class="s3 ring" cx="64.0" cy="44.5" r="5"/></g><g class="mark"><title>gelu-1l, 2: 7.04</title><circle class="s3 ring" cx="124.9" cy="140.1" r="5"/></g><g class="mark"><title>gelu-1l, 5: 6.36</title><circle class="s3 ring" cx="205.4" cy="165.3" r="5"/></g><g class="mark"><title>gelu-1l, 10: 5.94</title><circle class="s3 ring" cx="266.3" cy="180.9" r="5"/></g><g class="mark"><title>gelu-1l, 20: 5.54</title><circle class="s3 ring" cx="327.2" cy="195.7" r="5"/></g><g class="mark"><title>gelu-1l, 50: 5.17</title><circle class="s3 ring" cx="407.7" cy="209.3" r="5"/></g><g class="mark"><title>gelu-1l, 100: 4.88</title><circle class="s3 ring" cx="468.6" cy="220.1" r="5"/></g><g class="mark"><title>gelu-1l, 200: 5.01</title><circle class="s3 ring" cx="529.5" cy="215.3" r="5"/></g><g class="mark"><title>gelu-1l, 300: 5.16</title><circle class="s3 ring" cx="565.1" cy="209.6" r="5"/></g><g class="mark"><title>gelu-1l, 400: 4.80</title><circle class="s3 ring" cx="590.4" cy="223.0" r="5"/></g><g class="mark"><title>gelu-1l, 500: 4.53</title><circle class="s3 ring" cx="610.0" cy="233.2" r="5"/></g><polyline class="l1" points="64.0,37.2 124.9,148.6 205.4,161.7 266.3,178.7 327.2,201.3 407.7,207.2 468.6,230.4 529.5,230.7 565.1,225.2 590.4,236.5 610.0,245.2"/><g class="mark"><title>attn-only-2l, 1: 9.80</title><circle class="s1 ring" cx="64.0" cy="37.2" r="5"/></g><g class="mark"><title>attn-only-2l, 2: 6.81</title><circle class="s1 ring" cx="124.9" cy="148.6" r="5"/></g><g class="mark"><title>attn-only-2l, 5: 6.45</title><circle class="s1 ring" cx="205.4" cy="161.7" r="5"/></g><g class="mark"><title>attn-only-2l, 10: 6.00</title><circle class="s1 ring" cx="266.3" cy="178.7" r="5"/></g><g class="mark"><title>attn-only-2l, 20: 5.39</title><circle class="s1 ring" cx="327.2" cy="201.3" r="5"/></g><g class="mark"><title>attn-only-2l, 50: 5.23</title><circle class="s1 ring" cx="407.7" cy="207.2" r="5"/></g><g class="mark"><title>attn-only-2l, 100: 4.61</title><circle class="s1 ring" cx="468.6" cy="230.4" r="5"/></g><g class="mark"><title>attn-only-2l, 200: 4.60</title><circle class="s1 ring" cx="529.5" cy="230.7" r="5"/></g><g class="mark"><title>attn-only-2l, 300: 4.74</title><circle class="s1 ring" cx="565.1" cy="225.2" r="5"/></g><g class="mark"><title>attn-only-2l, 400: 4.44</title><circle class="s1 ring" cx="590.4" cy="236.5" r="5"/></g><g class="mark"><title>attn-only-2l, 500: 4.20</title><circle class="s1 ring" cx="610.0" cy="245.2" r="5"/></g><polyline class="l4" points="64.0,46.2 124.9,141.5 205.4,170.0 266.3,187.5 327.2,212.1 407.7,221.5 468.6,243.6 529.5,243.5 565.1,238.1 590.4,247.9 610.0,259.3"/><g class="mark"><title>gelu-2l, 1: 9.56</title><circle class="s4 ring" cx="64.0" cy="46.2" r="5"/></g><g class="mark"><title>gelu-2l, 2: 7.00</title><circle class="s4 ring" cx="124.9" cy="141.5" r="5"/></g><g class="mark"><title>gelu-2l, 5: 6.23</title><circle class="s4 ring" cx="205.4" cy="170.0" r="5"/></g><g class="mark"><title>gelu-2l, 10: 5.76</title><circle class="s4 ring" cx="266.3" cy="187.5" r="5"/></g><g class="mark"><title>gelu-2l, 20: 5.10</title><circle class="s4 ring" cx="327.2" cy="212.1" r="5"/></g><g class="mark"><title>gelu-2l, 50: 4.84</title><circle class="s4 ring" cx="407.7" cy="221.5" r="5"/></g><g class="mark"><title>gelu-2l, 100: 4.25</title><circle class="s4 ring" cx="468.6" cy="243.6" r="5"/></g><g class="mark"><title>gelu-2l, 200: 4.25</title><circle class="s4 ring" cx="529.5" cy="243.5" r="5"/></g><g class="mark"><title>gelu-2l, 300: 4.40</title><circle class="s4 ring" cx="565.1" cy="238.1" r="5"/></g><g class="mark"><title>gelu-2l, 400: 4.13</title><circle class="s4 ring" cx="590.4" cy="247.9" r="5"/></g><g class="mark"><title>gelu-2l, 500: 3.83</title><circle class="s4 ring" cx="610.0" cy="259.3" r="5"/></g><line class="grid" x1="616.0" y1="221.1" x2="626.0" y2="221.1"/><rect class="s2" x="630.0" y="216.1" width="10" height="10" rx="2"/><text class="t-note" x="646.0" y="225.1" text-anchor="start">attn-only-1l: 4.86</text><line class="grid" x1="616.0" y1="233.2" x2="626.0" y2="238.1"/><rect class="s3" x="630.0" y="233.1" width="10" height="10" rx="2"/><text class="t-note" x="646.0" y="242.1" text-anchor="start">gelu-1l: 4.53</text><line class="grid" x1="616.0" y1="245.2" x2="626.0" y2="255.1"/><rect class="s1" x="630.0" y="250.1" width="10" height="10" rx="2"/><text class="t-note" x="646.0" y="259.1" text-anchor="start">attn-only-2l: 4.20</text><line class="grid" x1="616.0" y1="259.3" x2="626.0" y2="272.1"/><rect class="s4" x="630.0" y="267.1" width="10" height="10" rx="2"/><text class="t-note" x="646.0" y="276.1" text-anchor="start">gelu-2l: 3.83</text><text class="t-tick" x="337.0" y="330.0" text-anchor="middle">token index in the window (log scale)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">loss (nats)</text></svg><figcaption>Mean loss at each token index of 300 Wikipedia windows of 512 tokens. All four models start near 9.6 to 9.8 nats at the first token. From about token 50 on, the two-layer models (attn-only-2l and gelu-2l) keep improving more than the one-layer models. At token 500 they are at 4.20 and 3.83 nats, against 4.86 and 4.53.</figcaption></figure>

Our run cannot show the phase change itself. We have only the final weights, not snapshots from training. Our numbers are also not the paper's: the text, the tokenizer and the window starts differ. The one-layer models still gain a little, which fits [what one layer can do](circuits-heads-that-copy.md): their copying skip-trigrams already use the context in a simple way. `gpt2` uses a different tokenizer, so its tokens are other pieces of text. Neither its loss nor its score compares exactly with the others.

> [!PAPER] In-context Learning and Induction Heads (2022) · Introduction
> [![The paragraph saying the claims establish a circumstantial case that induction heads might be responsible for the majority of in-context learning, and that the results are only the beginnings of evidence](/img/papers/circuits/p7-icl-case.png)](/img/papers/circuits/p7-icl-case.png)
>
> **What it says:** six lines of evidence "establish a circumstantial case that induction heads might be responsible for the majority of in-context learning". The results "are only the beginnings of evidence for such a case".
>
> **What it means:**
>
> A circumstantial case is a case without a confession. The suspect was there at the right time, had the means, and nothing else fits as well. For small attention-only models the paper has more than that: knocking out the induction heads "greatly decreases" in-context learning.
>
> For large models with MLPs, the evidence is mostly timing and correlation. The paper says so plainly, and lists other explanations it could not rule out. This honesty is a habit of the whole line of work. It is a good model for reading any claim in this field.

> [!TAKEAWAYS]
> - In large models, an induction head is defined by what it does. It looks at the right place (prefix matching) and raises the right word (copying).
> - The in-context learning score is the loss at token 500 minus the loss at token 50. More negative is better.
> - In the 2022 paper, this skill appears in a short window of training, together with the induction heads. One-layer models never get much of it.
> - In our runs, one-layer models gain about 0.2 nats from the text before, and two-layer models about 0.6.
> - For large models, the evidence is good but not a proof. The authors say so.

## Check yourself

<details>
<summary>A model has a loss of 4.0 at token 50 and 3.1 at token 500. What is its score?</summary>

$$3.1-4.0=-0.9$$ nats. It uses the text well.

</details>

<details>
<summary>Why can the jump not happen in a one-layer model?</summary>

An induction head needs a previous-token head in an earlier layer. With one layer, there is no earlier layer.

</details>

<details>
<summary>Two things appear in the same short window of training. Does one cause the other?</summary>

Not for sure. A third thing could cause both. In small attention-only models, the authors also removed the heads, and the skill fell. That is stronger evidence.

</details>

**Try it yourself.** Use the averaged scores of our five models. How many times larger is the gain of `gelu-2l` than that of `gelu-1l`? ($$0.575/0.216\approx2.7$$.) Does adding an MLP help as much as adding a layer?

Next: back to the unread two thirds. Why does one neuron [mean several things](circuits-superposition.md)?

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Where Does This Leave Us?" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)

