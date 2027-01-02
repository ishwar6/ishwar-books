---
title: "The Two Thirds That the Paper Could Not Read"
description: "Most weights of a normal transformer sit in its MLP layers, and the paper's method stops there. We see exactly where it stops, what still works, and what two real neurons do."
part: 7
covers: "Where Does This Leave Us?, MLP Layers, Comments & Replications"
date: 2026-10-17
tags: [interpretability, mechanistic-interpretability, mlp, neurons, superposition, circuits]
---

Imagine that you can read one third of a book, and the rest is in code. That is where the paper ends. It can take apart layers of attention. But a normal transformer also has **MLP layers**, and they hold two thirds of the weights.

Why does the method stop there? Which part of it still works? And what do you see when you look at single neurons anyway?

The paper's method is short. Fix the attention pattern, and a head is only a product of matrices. Then the whole model [multiplies out into paths](circuits-freeze-the-attention.md) that you can read one by one.

We count the weights of five real models, break the method with two numbers, and read two neurons of a real one-layer model.

## Where does this leave us? {§Where Does This Leave Us?}

The paper ends with an honest question. It studied models with no MLP layers and at most two layers. Real language models have dozens of layers, and each one has an MLP. Does anything learned here carry over?

> [!PAPER] · Where Does This Leave Us?
> [![Two paragraphs: normal transformers contain some circuits that appear to be primarily attentional; large models form many induction heads, built from K-composition with a previous token head, and this appears to be a central driver of in-context learning](/img/papers/circuits/p7-leave-us.png)](/img/papers/circuits/p7-leave-us.png)
>
> **What it says:** normal transformers contain some circuits that are "primarily attentional". Heads still read and write the same residual stream, even when MLP layers sit between them. And "large models form many induction heads", built by "K-composition with a previous token head, just as we saw here".
>
> **What it means:**
>
> Think of a big factory that adds new machines to an old line. The old conveyor belt still runs through the building, and the old machines still work. Someone who understood the small workshop can still find the belt and the old machines in the big factory.
>
> The residual stream is that belt. Every head reads [the stream](circuits-the-stream-is-a-sum.md) with a linear map and writes back by adding. MLP layers also read and write the same stream, so they do not block the heads from each other. A path from the embedding, through two heads, to the logits still exists in a big model. It is now one path among many more.
>
> The second claim is a promise about the next paper. The [induction head](part-6-induction-heads.md) is not a toy curiosity. The authors say they find it in large models too, built the same way. The [2022 paper](circuits-induction-in-large-models.md) delivered the evidence.

The authors are just as clear about the limit. A large part of every real model is out of reach of these methods.

> [!PAPER] · Where Does This Leave Us?
> [![The paragraph saying that MLP layers make up two thirds of a standard transformer's parameters, that the fraction understood without them is even smaller than one third, and that the clearest path forward needs individually interpretable neurons, which they had limited success finding](/img/papers/circuits/p7-mlp-share.png)](/img/papers/circuits/p7-mlp-share.png)
>
> **What it says:** "MLP layers make up 2/3rds of a standard transformer's parameters." Because many heads also interact with MLP layers, the part we can understand without them is "even smaller than 1/3rd". The clearest way forward needs "individually interpretable neurons, which we've had limited success finding".
>
> **What it means:**
>
> Imagine you can read one third of a book, and the other two thirds are in a code you cannot break. Worse, many sentences in your third refer to pages in the coded part. So you really understand less than a third.
>
> The fraction is easy to check by counting weights. An attention layer has four matrices of size $$d_\text{model}\times d_\text{model}$$ in total. An MLP layer has two matrices of size $$d_\text{model}\times 4d_\text{model}$$. That is $$4d^2$$ against $$8d^2$$, so the MLP holds two thirds. Our count on real models below gives exactly this.
>
> The last sentence names the real problem. To read an MLP, you want each neuron to mean one thing. The paper had little success in finding such neurons.

Here is the count from our script. It adds up every weight and bias inside the attention layers and inside the MLP layers, and leaves out the embedding and unembedding:

```text
  attn-only-1l  layers  1  d_model 512  attention   1,050,624  MLP           0  MLP share 0.000
  attn-only-2l  layers  2  d_model 512  attention   2,101,248  MLP           0  MLP share 0.000
  gelu-1l       layers  1  d_model 512  attention   1,050,624  MLP   2,099,712  MLP share 0.667  (d_mlp = 2048 = 4 x d_model)
  gelu-2l       layers  2  d_model 512  attention   2,101,248  MLP   4,199,424  MLP share 0.667  (d_mlp = 2048 = 4 x d_model)
  gpt2          layers 12  d_model 768  attention  28,348,416  MLP  56,669,184  MLP share 0.667  (d_mlp = 3072 = 4 x d_model)
  gpt2, one layer by hand: attention 4 x 768 x 768 + biases = 2,362,368; MLP 2 x 768 x 3072 + biases = 4,722,432
```

`gelu-1l` and `gelu-2l` come from the same family as the attention-only models of this series. They add one MLP to each layer. `gpt2` is the 124-million-parameter GPT-2. In all three, the MLP share is 0.667.

{{FIG:p7_params|How the weights inside the layers split between attention and MLP. In gelu-1l, gelu-2l and gpt2 the attention layers hold one third and the MLP layers two thirds, because each MLP has four times as many neurons as the stream has dimensions.}}

## MLP layers {§MLP Layers}

The paper has a short section on MLP layers in its "Additional Intuition and Observations". It shows why the path method stops working there, and which part of it still works.

> [!DEFINITION] MLP layer and neuron
> An MLP layer is the second kind of block in a standard transformer. It multiplies the stream by a wide matrix, and applies a curved function to every number on its own. A second matrix writes the result back. Each number of the wide middle vector is called a **neuron**. In `gelu-1l` the middle vector has 2,048 neurons.

> [!PAPER] · MLP Layers
> [![The MLP layer as a picture and three equations: the pre-activation is W_I times x, the activation is GeLU of the pre-activation, and the next stream is x plus W_O times the activation; the text says GeLU means we can't linearize through MLP layers, and that neurons were much harder to develop hypotheses for](/img/papers/circuits/p7-mlp-eq.png)](/img/papers/circuits/p7-mlp-eq.png)
>
> **What it says:** an MLP layer computes $$a^m_\text{pre}=W_{\mathrm{I}}^m x_i$$, then $$a^m=\text{GeLU}(a^m_\text{pre})$$, and adds $$W_{\mathrm{O}}^m a^m$$ to the stream. "The presence of the GeLU activation means we can't linearize through MLP layers as we did attention layers." Neurons were "much harder to develop hypotheses for".
>
> **What it means:**
>
> Every trick of the paper used one fact: once the attention pattern is fixed, a head is a product of matrices. Products of matrices can be multiplied out, and sums can be split into terms. The GeLU breaks this. It bends every number, so a sum that goes in does not come out as a sum.
>
> The paper then gives two reasons for hope, and one for worry. Neurons have a curved function, which should push each feature onto one neuron. They are four times wider than the stream, so there is room. But in practice, most neurons did not have a clear meaning.

Here is the MLP layer as one equation, in the series notation (column vectors):

$$
x_{i+1}=x_i+W_{\mathrm{O}}^m\,\text{GeLU}\!\left(W_{\mathrm{I}}^m\,x_i\right)
$$

Read it from the inside out. $$W_{\mathrm{I}}^m$$ is the input matrix of MLP layer $$m$$. In `gelu-1l` it is 2,048 × 512. It turns the 512-number stream into 2,048 pre-activations.

GeLU acts on each of the 2,048 numbers alone. $$W_{\mathrm{O}}^m$$ is 512 × 2,048 and writes the result back. The result is added to the old stream.

> [!DEFINITION] GeLU
> A smooth version of "keep positive numbers, set negative numbers to zero". Large positive inputs pass almost unchanged, large negative inputs give almost zero, and inputs near zero are bent. For example, GeLU(1) is 0.841 and GeLU(−1) is −0.159.

Why does the bend matter so much? In a model of attention layers, a sum of paths goes into the unembedding. Each path can be studied alone. Let us try the same with the GeLU and two paths that bring $$+1$$ and $$-1$$ to one neuron. Our toy script prints:

```text
  GeLU(1) = 0.841, GeLU(-1) = -0.159, their sum = 0.683
  GeLU(1 + (-1)) = GeLU(0) = 0.000  -> not the same, so the path terms of an MLP cannot be split apart
```

(The sum is 0.683 and not 0.682, because the two printed numbers are rounded.)

The two paths together give 0. Taken one by one and added, they give 0.683. So the effect of one path on a neuron depends on what every other path brings. There is no clean "term" to study alone.

### The part that still works: the edges of the MLP

The paper does not give up on MLP layers. It notices that the two sides of an MLP are still linear. Only the middle bends.

> [!PAPER] · MLP Layers
> [![The path expansion of an MLP layer in a one-layer model: the pre-activation equals W_I W_E plus a sum over heads of A^h tensor W_I W_OV W_E; W_I W_E tells how much tokens encourage or inhibit a neuron through the residual stream, and W_U W_O tells how each neuron affects the logits](/img/papers/circuits/p7-mlp-path.png)](/img/papers/circuits/p7-mlp-path.png)
>
> **What it says:** in a one-layer model, a neuron's pre-activation gets "essentially the same equation" as the logits. It has a direct term $$W_{\mathrm{I}}^m W_{\mathrm{E}}$$ plus one term per head. And $$W_{\mathrm{U}} W_{\mathrm{O}}^m$$ "tells us how the activation of each neuron affects the logits".
>
> **What it means:**
>
> Think of a neuron as a light bulb wired between two switch boards. We cannot see inside the bulb. But we can read the wires that lead into it, and the wires that lead out.
>
> The wires in are [the path expansion of the logits](part-3-paths-through-the-model.md), with $$W_{\mathrm{I}}^m$$ in place of $$W_{\mathrm{U}}$$. They say which tokens, read directly or through a head, push the neuron up. The wires out are $$W_{\mathrm{U}} W_{\mathrm{O}}^m$$. They say which next tokens the neuron votes for when it is on. Both can be read from the weights, with no text at all.

In symbols, with $$H_1$$ the heads of the only layer:

$$
a^m_\text{pre}=W_{\mathrm{I}}^m W_{\mathrm{E}}+\sum_{h\in H_1}A^h\otimes\left(W_{\mathrm{I}}^m W_{\mathrm{OV}}^h W_{\mathrm{E}}\right)
$$

$$W_{\mathrm{I}}^m W_{\mathrm{E}}$$ is a 2,048 × 48,262 table: one row per neuron, one column per token. Its entry says how much that token, at the current position, pushes that neuron through the direct path. The second term is the same with a head in between, like [the OV circuit](circuits-qk-and-ov-read-as-words.md) of a head. The direct effect of neuron $$n$$ on the logits is column $$n$$ of $$W_{\mathrm{U}} W_{\mathrm{O}}^m$$, a list of 48,262 numbers, one per next token.

We read both sides for two neurons of `gelu-1l`. We chose these two by hand, because they show two different outcomes. The text comes from the test set of WikiText-103 (Wikipedia articles), 102,000 tokens in all. The library folds the layer norm weights into $$W_{\mathrm{I}}$$. But layer norm also divides by a number that depends on the text, and we leave that out. So compare the direct-path numbers with each other only.

We shortened the output: near-repeats and the lists of lowered tokens are left out.

```text
  neuron 847: fires (> 0.1) on 10.7% of tokens; largest activation 2.34
    W_U W_O (what it writes): raises ' Friday' +1.10, ' Tuesday' +1.07, ' Monday' +1.07, ' Thursday' +1.06, ' Saturday' +1.02, ' Wednesday' +0.99, ' September' +0.97, ' November' +0.95
    W_I W_E (tokens that excite it directly): ' Ez' 0.74, ' redox' 0.70, ' voter' 0.69, ' mot' 0.68, ' Gree' 0.67, ' Royal' 0.67, ' Ras' 0.66, ' Trading' 0.65
    where it fires most (text before | the token):
       2.34  ' experience in crisis management at' | ' US'
       2.15  ' \n Kershaw struck' | ' out'
       1.98  ' to national attention . Pe' | 'pp'
       1.92  ' hearing on the charges at' | ' a'
  neuron 1996: fires (> 0.1) on 4.2% of tokens; largest activation 6.05
    W_U W_O (what it writes): raises ' ATT' +1.44, ' LOSS' +1.42, ' OF' +1.42, ' CONTR' +1.41, ' SOFTWARE' +1.40, ' METHODS' +1.39, ' COMP' +1.39, ' GOODS' +1.38
    W_I W_E (tokens that excite it directly): ' COURT' 1.37, ' RUN' 1.34, ' CHECK' 1.34, 'CREATE' 1.33, ' TEST' 1.32, ' FILE' 1.31, 'TEST' 1.30, 'SHORT' 1.29
    where it fires most (text before | the token):
       6.05  ' OF LARGE DEV' | 'EL'
       5.75  ' LARGE DEVEL' | 'OP'
```

{{FIG:p7_neurons|What two neurons of gelu-1l write, read from W_U W_O alone. Neuron 847 raises days of the week, Friday by 1.10 and Monday by 1.07. Neuron 1996 raises words in capital letters, ATT by 1.44 and LOSS by 1.42.}}

Neuron 1996 is the easy case. It fires on text in capital letters, its direct inputs are words in capitals, and it raises words in capitals. One meaning on both sides. The paper calls such a unit **monosemantic**.

Neuron 847 is the hard case. Its output side is clean: it votes for days of the week and months.

But its input side is a mix. It fires on " out" after "Kershaw struck", on " US" after "at", and in the middle of a name, "Pe|pp". Its direct inputs (" Ez", " redox", " voter") share nothing we can see. This is a **polysemantic** neuron, and it is the common case. Our sample is small, so it cannot tell how common. Later papers look at this [more closely](circuits-sparse-autoencoders.md).

> [!DEFINITION] Monosemantic and polysemantic
> A unit is **monosemantic** if it responds to one idea: text in capital letters, say. It is **polysemantic** if it responds to several unrelated ideas. Most neurons of language models turned out to be polysemantic, which makes them hard to read one by one.

The authors came back to this gap more than a year later.

> [!PAPER] · Comments & Replications
> [![The note on follow-up research as of February 2023: the biggest weakness of the paper has been little traction on understanding MLP layers, which they suspected was caused by superposition](/img/papers/circuits/p7-followup.png)](/img/papers/circuits/p7-followup.png)
>
> **What it says:** a summary of follow-up work is dated "as of February 2023". It says: "The biggest weakness of this paper has been that we have little traction on understanding MLP layers. We speculated this was due to the phenomenon of superposition."
>
> **What it means:**
>
> The authors name the gap themselves: neuron 847, multiplied by thousands. They also name a suspect, **superposition**. The idea is that a model stores more features than it has neurons, so each neuron must take part in many features.
>
> If that is true, the fix is not to look harder at neurons. It is to find a better set of units, one per feature, and read those. [Later papers](circuits-superposition.md) do exactly this, step by step.

> [!TAKEAWAYS]
> - MLP layers hold two thirds of the weights inside the layers: 0.667 for `gelu-1l`, `gelu-2l` and `gpt2`.
> - GeLU(1) + GeLU(−1) = 0.683, but GeLU(1 − 1) = 0. So the paths into a neuron cannot be split and studied one by one.
> - Both edges of an MLP are still linear. $$W_{\mathrm{I}}^m W_{\mathrm{E}}$$ says which tokens excite a neuron, and $$W_{\mathrm{U}} W_{\mathrm{O}}^m$$ says what it votes for.
> - Neuron 1996 has one clear meaning, capital letters. Neuron 847 writes days and months, but fires on unrelated text.
> - The authors suspected **superposition**: more features than neurons.

## Check yourself

<details>
<summary>Where does the two-thirds share come from?</summary>

An attention layer has four matrices of $$d\times d$$ weights in total. An MLP has two of $$d\times4d$$. That is $$4d^2$$ against $$8d^2$$.

</details>

<details>
<summary>Attention has a softmax, which is not linear either. Why is that not a problem?</summary>

The softmax only makes the pattern. Fix the pattern, and the rest of the head is linear. In an MLP, the bend acts on the information itself.

</details>

<details>
<summary>What can you learn about a neuron without running any text?</summary>

Which tokens push it directly, from $$W_{\mathrm{I}}W_{\mathrm{E}}$$, and which next tokens it raises, from $$W_{\mathrm{U}}W_{\mathrm{O}}$$.

</details>

**Try it yourself.** Replace GeLU by ReLU (negative numbers become 0). Two paths bring $$+3$$ and $$-1$$ to a neuron. What does the neuron give for both together, and what do you get if you treat them one by one and add? (2 together, $$3+0=3$$ one by one.)

Next: first the good news. Do induction heads [exist in large models](circuits-induction-in-large-models.md) too?

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "MLP Layers" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

<!--PAGE
slug: circuits-induction-in-large-models
title: "Does the Small Circuit Live in Large Models?"
description: "The paper promised that induction heads also exist in large models. A year later came the evidence: a skill that appears suddenly in training, in every model with at least two layers."
covers: "In-context Learning and Induction Heads (2022)"
-->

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

{{FIG:p7_icl|Mean loss at each token index of 300 Wikipedia windows of 512 tokens. All four models start near 9.6 to 9.8 nats at the first token. From about token 50 on, the two-layer models (attn-only-2l and gelu-2l) keep improving more than the one-layer models. At token 500 they are at 4.20 and 3.83 nats, against 4.86 and 4.53.}}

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

<!--PAGE
slug: circuits-superposition
title: "Five Things on Two Shelves"
description: "Why does one neuron answer to several unrelated ideas? A model with only two numbers of memory shows the reason: rare things can share a place, because they are seldom needed together."
covers: "Toy Models of Superposition (2022)"
-->

You have two shelves and five kinds of things. If you need all five every day, you keep the two most useful kinds and give up the rest. If you need each kind once a month, you can put them on top of each other. Two are seldom needed on the same day.

A neural network makes the same choice. This page shows it in a model so small that you can draw all its weights.

The question comes from real models. In a real language model, [one neuron](part-7-after-the-paper.md) votes for days of the week and fires on text that has nothing in common. A neuron like this is called **polysemantic**. Why would training build something so confusing?

## Toy Models of Superposition (2022)

The unread neurons got their own paper. It does not study a language model at all. It builds the smallest model that can show why neurons become polysemantic.

> [!PAPER] Toy Models of Superposition (2022) · Introduction
> [![The introduction: a toy model embeds five features of varying importance in two dimensions; with dense features it represents an orthogonal basis of the two most important features, but if the features are sparse this changes](/img/papers/circuits/p7-toy-intro.png)](/img/papers/circuits/p7-toy-intro.png)
> [![The figure: at 0 percent sparsity the two most important features get orthogonal dimensions; at 80 percent the four most important are antipodal pairs; at 90 percent all five are embedded as a pentagon with some interference](/img/papers/circuits/p7-toy-intro-fig.png)](/img/papers/circuits/p7-toy-intro-fig.png)
>
> **What it says:** train a model to store "five features of varying importance" "in two dimensions". "With dense features", it keeps an "orthogonal basis of the most important two features". But "if we make the features sparse", it stores four, then all five, at the cost of some "interference".
>
> **What it means:**
>
> Picture a cupboard with only two shelves and five kinds of things to store. If you use all five every day, you keep the two most useful ones and throw the rest away. If you use each one only once a month, you can share the shelves. The chance that two things are needed on the same day is small.
>
> That is the whole idea. A **feature** here is a property of the input, like "this text is French". Most features are off most of the time: they are **sparse**. Sparse features rarely collide, so a model can store more of them than it has dimensions. The price is a little noise when two of them happen to be on at once.

> [!DEFINITION] Feature and sparsity
> A **feature** is a property of the input that a model represents, such as "the text is in capital letters". In the toy model, the input is a list of feature values $$x_1, \ldots, x_n$$. The **sparsity** $$S$$ is the chance that a feature is 0. With $$S=0.9$$, each feature is off 90% of the time.

> [!PAPER] Toy Models of Superposition (2022) · The Superposition Hypothesis
> [![The superposition hypothesis: neural networks want to represent more features than they have neurons, using almost orthogonal vectors in high-dimensional spaces, and compressed sensing shows that a sparse vector can often be recovered from a projection](/img/papers/circuits/p7-toy-hypothesis.png)](/img/papers/circuits/p7-toy-hypothesis.png)
>
> **What it says:** networks "want to represent more features than they have neurons". In $$n$$ dimensions there are only $$n$$ orthogonal directions, but about $$\exp(n)$$ "almost orthogonal" ones. If the original vector is sparse, it is often "possible to recover the original vector" from a smaller one.
>
> **What it means:**
>
> In two dimensions you can only draw two arrows at right angles. In 1,000 dimensions you can draw a huge number of arrows that are all almost at right angles to each other. Each pair overlaps a little, but only a little.
>
> So a model can give every feature its own direction, even with far more features than dimensions. When one feature is on, the others see a small echo of it. If few features are on at once, the echoes stay small, and a curved function can cut them off. The figure in the box shows the result: no single neuron lines up with a single feature. That is polysemanticity.

> [!DEFINITION] Superposition
> A model is in **superposition** when it represents more features than it has dimensions. Each feature gets a direction, and the directions cannot all be at right angles. The result is that a single neuron responds to several features.

### The toy model

> [!PAPER] Toy Models of Superposition (2022) · The Model
> [![The model: the down projection is h = W x, each column W_i is the direction of feature x_i; the model reads back with the transpose W^T, adds a bias, and the choice of an activation function at the end is critical to whether superposition occurs](/img/papers/circuits/p7-toy-model.png)](/img/papers/circuits/p7-toy-model.png)
>
> **What it says:** the model squeezes $$x$$ into $$h=Wx$$, where "each column" $$W_i$$ is the direction of feature $$x_i$$. It reads back with "the transpose of the same matrix" $$W^T$$ and adds a bias. Whether to add an activation function at the end is "critical to whether superposition occurs".
>
> **What it means:**
>
> The model is a tiny compressor. It packs $$n$$ numbers into $$m$$ numbers, then tries to unpack them. It unpacks with the same matrix it packed with. So the direction of each feature is easy to read: it is column $$i$$ of $$W$$.
>
> The bias does two jobs. A feature the model cannot store gets its average value, which beats a guess of zero. And a negative bias can cut off the small echoes of other features. Without a final ReLU, the model is linear, and a linear model cannot cut anything off.

Here is the model as one equation, with the loss it is trained on:

$$
x'=\text{ReLU}\!\left(W^{\top}W\,x+b\right),\qquad \mathcal{L}=\sum_{x}\sum_{i} I_i\,(x_i-x'_i)^2
$$

Read it left to right. $$x$$ has $$n$$ features, $$W$$ is $$m\times n$$, so $$Wx$$ is the small $$m$$-number hidden vector $$h$$. $$W^{\top}h$$ unpacks it back to $$n$$ numbers, $$b$$ is a bias per feature, and ReLU sets negative values to zero. The loss compares the output $$x'$$ with the input $$x$$. Each error is weighted by the feature's importance $$I_i$$.

The smallest case shows why the ReLU matters. Put two features into one dimension, pointing in opposite directions: $$W=[1,\;-1]$$ and $$b=0$$. Our toy script feeds three inputs:

```text
  x = [0.7, 0.0]: h = W x = 0.7; W^T h = [0.7, -0.7]; ReLU(W^T h) = [0.7, 0.0]
  x = [0.0, 0.4]: h = W x = -0.4; W^T h = [-0.4, 0.4]; ReLU(W^T h) = [0.0, 0.4]
  x = [0.7, 0.4]: h = W x = 0.3; W^T h = [0.3, -0.3]; ReLU(W^T h) = [0.3, 0.0]
```

When one feature is on, the ReLU output is perfect: two features from one number. Without the ReLU, the first input would come back as $$(0.7, -0.7)$$, with a wrong −0.7. The third line is the price. When both are on, they cancel inside $$h$$, and the output is wrong. If both are rarely on together, the price is rarely paid.

Now the real experiment. We trained the model with $$n=5$$ features, $$m=2$$ dimensions and importances $$I_i=0.9^{i-1}$$, at three sparsities, and a linear model to compare. Each run is the best of three random starts:

```text
  ReLU model, S = 0.0  (1-S = 1.00): features represented 2/5; |W_i| = [1.0, 0.997, 0.018, 0.008, 0.018]; angles (deg) = [287.8, 197.6, 174.7, 63.4, 273.5]; b = [-0.004, -0.007, 0.496, 0.502, 0.505]; loss 0.1830
  ReLU model, S = 0.7  (1-S = 0.30): features represented 4/5; |W_i| = [1.027, 1.014, 0.991, 1.001, 0.006]; angles (deg) = [336.2, 66.8, 156.7, 246.4, 336.2]; b = [0.012, 0.013, 0.021, 0.02, 0.151]; loss 0.1019
  ReLU model, S = 0.9  (1-S = 0.10): features represented 5/5; |W_i| = [1.121, 1.079, 1.105, 1.091, 1.073]; angles (deg) = [31.1, 247.0, 104.5, 319.1, 175.8]; b = [-0.207, -0.212, -0.207, -0.205, -0.211]; loss 0.0217
  linear model, S = 0.9: features represented 2/5; |W_i| = [1.0, 1.0, 0.037, 0.02, 0.015]; angles = [357.9, 267.9, 220.7, 92.8, 220.5]; loss 0.0676
```

{{FIG:p7_toy|The columns W_i of our trained toy models, drawn in their two dimensions. Dense, with a ReLU: features 1 and 2 at right angles, the rest near zero. S = 0.7: four features in two opposite pairs. S = 0.9: all five as a pentagon, about 72 degrees apart. The linear model at S = 0.9 keeps only two.}}

Our run reproduces the paper's figure. With dense features, only features 1 and 2 have length near 1, and they sit 90.2° apart. The three others get a bias of about 0.5, which is the average of a number drawn evenly from 0 to 1. This is the "expected value" job of the bias. At $$S=0.7$$, four features are stored as two opposite pairs: 336.2° and 156.7°, then 66.8° and 246.4°.

At $$S=0.9$$, all five are stored. Sorted by angle they sit at 31.1°, 104.5°, 175.8°, 247.0° and 319.1°, with gaps of 71° to 73°: a pentagon.

**How loud is an echo?** Turn on feature 1 alone, with value 1. Then the output for feature $$j$$, before the bias, is the entry $$(j,1)$$ of $$W^{\top}W$$. This is a dot product of two columns:

$$
W_j\cdot W_1=|W_j|\,|W_1|\cos\theta_{j1}
$$

Feature 1 has length 1.121 and sits at 31.1°. Its neighbour, feature 3, has length 1.105 and sits at 104.5°. The angle between them is 73.4°, so the echo is $$1.121\times1.105\times\cos73.4°=0.35$$. The other neighbour, feature 4, gives 0.38 in the same way.

Every bias is now about −0.21. This is the noise filter. After the bias, only 0.15 and 0.17 leak through to the two neighbours. The features on the far side get a negative number, and the ReLU turns it into 0.

The linear model at the same sparsity keeps only two features. Its loss is three times higher (0.0676 against 0.0217).

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tc_features"></div><figcaption>The arrows that our toy model learned for its five features, in its two dimensions. The rarer the features, the more of them fit. At S = 0.9 all five are there, and the price is the small towers: the echo of the feature that is on.</figcaption></figure>

> [!TAKEAWAYS]
> - **Superposition** means: more features than dimensions, each with its own direction, and the directions overlap.
> - It works only if features are rare, because then two of them seldom meet.
> - It also needs a curved function such as the ReLU, which cuts off the small echoes. A linear model keeps only two features.
> - Our toy stores 2, 4 and then 5 features in two dimensions as the features become rarer.
> - In such a model, a single number in the middle belongs to several features. In a real MLP layer, this would be a polysemantic neuron.

## Check yourself

<details>
<summary>Two features share one number, as +1 and −1. When does this fail?</summary>

When both are on together. They cancel, and the output is wrong. With $$x=(0.7,0.4)$$ the model returns $$(0.3,0)$$.

</details>

<details>
<summary>Why does the dense model store only two features and not a pentagon?</summary>

All features are on all the time, so every echo would hurt on every input. It is better to store the two most important ones cleanly.

</details>

<details>
<summary>What does the negative bias do?</summary>

It pushes small echoes below zero, and the ReLU then sets them to zero.

</details>

**Try it yourself.** Each of five features is on with a chance of 0.1, independently of the others. What is the chance that two or more are on together? ($$1-0.9^5-5\times0.1\times0.9^4=0.081$$.) So in 92 inputs of 100 there is no collision.

Next: if the features are hidden in there, can we [get them out again](circuits-sparse-autoencoders.md)?

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "MLP Layers" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)

<!--PAGE
slug: circuits-sparse-autoencoders
title: "Getting the Hidden Features Out"
description: "If a model hides many features in few numbers, a second network can look for them. We test it where we know the right answer, and then read what it found in a real model."
covers: "Towards Monosemanticity (2023), Scaling Monosemanticity (2024)"
-->

One neuron of a small language model fires for citations, for English dialogue, for web requests and for Korean text. What does this neuron mean? That is the wrong question. The right one is: which hidden features pass through it?

The idea that a network stores more features than it has neurons is called [superposition](circuits-superposition.md). If it is true, there should be a way back: take the mixed numbers and split them into the features that made them.

This page explains the tool that does it, the **sparse autoencoder**. We compute one step by hand. Then we test the tool on a toy model whose true features we know. At the end we see what it found in a large model.

## Towards Monosemanticity (2023)

If features hide in superposition, then neurons are the wrong units to read. The 2023 paper tries to recover the features themselves, in a real model.

> [!PAPER] Towards Monosemanticity (2023) · Introduction
> [![The paragraph saying the neuron is not a natural unit for human understanding because many neurons are polysemantic; in a small language model, one neuron responds to academic citations, English dialogue, HTTP requests and Korean text](/img/papers/circuits/p7-mono-poly.png)](/img/papers/circuits/p7-mono-poly.png)
>
> **What it says:** "many neurons are polysemantic". In a small language model of the paper, "a single neuron responds to a mixture of academic citations, English dialogue, HTTP requests, and Korean text."
>
> **What it means:**
>
> We saw [a neuron like this](part-7-after-the-paper.md) in our own run. Four unrelated kinds of text turn on the same neuron. To explain the model with that neuron, you would say "it fires for citations or dialogue or web requests or Korean". That explains nothing.
>
> The [toy model of superposition](circuits-superposition.md) gives the reason. Each of those four kinds of text is rare, so the model can afford to store them in overlapping directions. The neuron is just where several feature directions happen to point.

> [!PAPER] Towards Monosemanticity (2023) · Introduction
> [![The goal: decompose the activations of a one-layer transformer with a 512-neuron MLP layer using sparse autoencoders trained on 8 billion data points, with 512 to 131,072 features; the detailed analysis uses 4,096 features](/img/papers/circuits/p7-mono-setup.png)](/img/papers/circuits/p7-mono-setup.png)
>
> **What it says:** they take "a one-layer transformer with a 512-neuron MLP layer". They train sparse autoencoders on its MLP activations from "8 billion data points". The sizes run "from 1× (512 features) to 256× (131,072 features)". The detailed analysis uses a run with "4,096 features".
>
> **What it means:**
>
> Note the model: one layer, like the models of this series. The authors went back to the smallest model with an MLP, to make sure the method works where it is easiest to check.
>
> The method is a second network, trained after the fact on the first one's activations. It has many more units than the MLP has neurons, but only a few of them may be on at once. The hope is that each of its units lines up with one feature.

> [!DEFINITION] Sparse autoencoder (SAE)
> A small network trained to copy its input through a wider middle layer, while keeping that middle layer mostly zero. Its input is a model's activation vector. Each unit of its middle layer is called a **feature**, and the hope is that each one means one thing. "Sparse" refers to the mostly-zero middle layer.

{{FIG:rk7_sae|A sparse autoencoder. The activation goes into a much wider middle layer, in which almost everything is off. From the few features that are on, the decoder rebuilds the activation.}}

The equations are clearest in the 2024 paper, which uses almost the same design. (The 2023 version first subtracts $$\mathbf{b}^{dec}$$ from the input. Our script below does this too.)

> [!PAPER] Scaling Monosemanticity (2024) · Sparse Autoencoders
> [![The SAE equations: x hat equals b dec plus a sum over F features of f_i(x) times decoder column i; f_i(x) equals ReLU of encoder row i dot x plus b enc i; the loss is the expected squared reconstruction error plus lambda times the sum of f_i times the decoder norm](/img/papers/circuits/p7-scale-eq.png)](/img/papers/circuits/p7-scale-eq.png)
>
> **What it says:** each feature has an activation $$f_i(\mathbf{x})=\text{ReLU}(\mathbf{W}^{enc}_{i,\cdot}\cdot\mathbf{x}+b^{enc}_i)$$. The input is rebuilt as $$\hat{\mathbf{x}}=\mathbf{b}^{dec}+\sum_i f_i(\mathbf{x})\,\mathbf{W}^{dec}_{\cdot,i}$$. The loss is the reconstruction error plus an "L1 penalty on feature activations".
>
> **What it means:**
>
> The encoder asks, for each feature: how much does this activation point along my direction? If the answer is above a threshold, the feature turns on. The decoder rebuilds the activation as a sum of feature directions, each scaled by how much its feature is on.
>
> The loss pulls two ways. The first part wants a perfect copy. The second part charges for every feature that is on, and more if it is on strongly. Together they ask: explain this activation with as few features as possible. That is exactly how superposition was built, run in reverse.

Here are the three equations in one place:

$$
\begin{aligned}
f_i(\mathbf{x})&=\text{ReLU}\!\left(\mathbf{W}^{enc}_{i,\cdot}\cdot\mathbf{x}+b^{enc}_i\right)\\
\hat{\mathbf{x}}&=\mathbf{b}^{dec}+\sum_{i=1}^{F}f_i(\mathbf{x})\,\mathbf{W}^{dec}_{\cdot,i}\\
\mathcal{L}&=\mathbb{E}_{\mathbf{x}}\Big[\lVert\mathbf{x}-\hat{\mathbf{x}}\rVert_2^2+\lambda\sum_i f_i(\mathbf{x})\,\lVert\mathbf{W}^{dec}_{\cdot,i}\rVert_2\Big]
\end{aligned}
$$

$$\mathbf{x}$$ is the activation vector with $$D$$ numbers. $$\mathbf{W}^{enc}$$ is $$F\times D$$, one row per feature, and $$\mathbf{W}^{dec}$$ is $$D\times F$$, one column (a direction) per feature. $$F$$ is much larger than $$D$$. $$\lambda$$ sets the price of a feature being on. The factor $$\lVert\mathbf{W}^{dec}_{\cdot,i}\rVert_2$$ stops the network from cheating by making $$f_i$$ tiny and its direction huge.

A tiny example by hand, in two dimensions with one feature. Its direction is $$d=(0.6, 0.8)$$, its encoder row is the same, $$b^{enc}=-0.1$$, $$b^{dec}=0$$ and $$\lambda=0.5$$:

```text
  x = [0.3, 0.4]: e . x + b_enc = 0.400; f = ReLU(...) = 0.400; x_hat = f d = [0.24, 0.32]; |x - x_hat|^2 = 0.0100; L1 part = 0.5 x 0.400 = 0.200
  x = [0.04, -0.03]: e . x + b_enc = -0.100; f = ReLU(...) = 0.000; x_hat = f d = [0.0, 0.0]; |x - x_hat|^2 = 0.0025; L1 part = 0.5 x 0.000 = 0.000
```

The first input lies along $$d$$: $$0.6\times0.3+0.8\times0.4=0.5$$, minus 0.1 gives 0.4, so the feature turns on. The rebuilt vector is a little short, because the bias shrank it; that is the small price of the threshold. The second input is at a right angle to $$d$$: $$0.6\times0.04-0.8\times0.03=0$$. So the feature stays off. Turning it on would not help, because nothing of this input lies along $$d$$. The error of 0.0025 stays.

### Our test: can an autoencoder undo superposition?

A toy model gives us something real models never give: the true feature directions. So we can check an autoencoder against the truth. We trained a bigger toy model, 40 features in 10 dimensions, each feature off 95% of the time. Then we trained a sparse autoencoder with 40 features on its 10-number hidden vectors:

```text
  toy model: 40 of 40 features represented (|W_i| > 0.5) in 10 dimensions; loss 0.1525
  features that move each of the 10 neurons by more than 0.3: [18, 17, 15, 18, 16, 14, 17, 21, 16, 17]
  best |cosine| between a feature direction and any single neuron: median 0.578, largest 0.927  (1 would mean "this neuron is this feature")
  sparse autoencoder: 40 features, L1 weight 0.3, 15,000 steps of 4,096 hidden vectors
  true features with a learned direction at cosine > 0.99: 32 of 40; > 0.9: 34 of 40; median best cosine 0.9982; worst 0.612
  the reconstruction keeps 82.8% of the variance of h; on average 1.99 true features are on per input, and the autoencoder turns on 2.86 of its features
```

The toy model stores all 40 features in 10 dimensions. Each of its 10 hidden numbers is moved strongly by 14 to 21 features, so you cannot read a feature from one number. The best match between a feature and a single number has a median cosine of 0.578. Random directions give 0.60, so the single numbers are no guide at all.

This toy has no curved function in its middle layer, so nothing ties a feature to one number. In a real MLP layer, the curved function gives features a reason to line up with neurons.

> [!DEFINITION] Cosine similarity
> A number that says how well two directions line up: 1 if they point the same way, 0 if they are at right angles. It is the dot product of the two vectors divided by both lengths.

The autoencoder does much better. For 32 of the 40 true features it found a direction at cosine above 0.99, with a median of 0.9982. Six features it did not find well. The worst match, 0.612, is no better than chance: a random direction finds a match of 0.64 among 40 random ones.

And it paid for sparsity. It keeps 82.8% of the variance, which measures how much the vectors differ from their average (100% would be a perfect copy). It also turns on 2.86 features per input where 1.99 are really on. These are the same trade-offs the papers report at a vastly larger scale.

## Scaling Monosemanticity (2024)

The 2023 paper worked on a one-layer model. The open question was whether the method scales. The 2024 paper applied it to a large production model.

> [!PAPER] Scaling Monosemanticity (2024) · Our SAE experiments
> [![Three SAEs of about 1M, 4M and 34M features; on average fewer than 300 features are active per token and the reconstruction explains at least 65 percent of the variance](/img/papers/circuits/p7-scale-runs.png)](/img/papers/circuits/p7-scale-runs.png)
>
> **What it says:** three autoencoders with about 1M, 4M and "33,554,432 (~34M) features". On a given token, "fewer than 300" features are on, and the reconstruction explains "at least 65% of the variance".
>
> **What it means:**
>
> The numbers show the same shape as our toy run, at a far larger size. Millions of possible features, a few hundred on at once, and a copy that is good but not perfect.
>
> The 65% is a warning as much as a result. Up to 35% of what happens in the stream is not explained by any feature. Whatever the model does in that part stays dark. A 2025 paper, which [the next page](circuits-circuit-tracing.md) reads, has a name for such a rest: "dark matter".

The features turned out to be strikingly specific, and they could be used to steer the model.

> [!PAPER] Scaling Monosemanticity (2024) · Influence on Behavior
> [![Clamping the Golden Gate Bridge feature to 10 times its maximum activation value makes the model start to self-identify as the Golden Gate Bridge](/img/papers/circuits/p7-scale-ggb.png)](/img/papers/circuits/p7-scale-ggb.png)
>
> **What it says:** "clamping the Golden Gate Bridge feature 34M/31164353 to 10× its maximum activation value" makes the model "self-identify as the Golden Gate Bridge".
>
> **What it means:**
>
> A feature found only by watching activations is a guess about meaning. This test checks the guess by changing the model. If the feature truly means "Golden Gate Bridge", then forcing it on should make the model talk about the bridge. It does, so much that the model describes itself as the bridge.
>
> This is the logic of [the knock-out tests](circuits-prove-it-from-the-weights.md) of induction heads. We believe an explanation when changing the part changes the behaviour as predicted.

> [!PAPER] Scaling Monosemanticity (2024) · Features vs. Neurons
> [![For 82 percent of the features, the most-correlated neuron has a correlation of 0.3 or smaller](/img/papers/circuits/p7-scale-neurons.png)](/img/papers/circuits/p7-scale-neurons.png)
>
> **What it says:** "for 82% of our features, the most-correlated neuron has a correlation of 0.3 or smaller".
>
> **What it means:**
>
> If features were just neurons in disguise, each feature would have one neuron that tracks it closely. For most features there is none. The features are spread across many neurons, as superposition predicts. In our toy run, single numbers were also no guide to the features: their median match was 0.578, no better than chance.

> [!TAKEAWAYS]
> - A sparse autoencoder copies an activation through a wide layer in which only a few units may be on.
> - Its loss has two parts: a good copy, and a price that grows with how strongly the units are on.
> - On our toy with 40 hidden features, it found 32 of them at cosine above 0.99. Single neurons match at a median of only 0.578.
> - The price: our copy keeps 82.8% of the variance. In the large model it is at least 65%.
> - A feature is a guess until you change it and see the behaviour change, as with the Golden Gate Bridge.

## Check yourself

<details>
<summary>Why is the middle layer wider than the input?</summary>

The input hides more features than it has numbers. Each feature needs its own unit.

</details>

<details>
<summary>What happens if the price for active units is zero?</summary>

Nothing asks for few units. The copy can be good, but many units are on at once and none has to mean one thing.

</details>

<details>
<summary>Why test on a toy model first?</summary>

There we know the true features. In a real model nobody can tell you whether a found direction is the right one.

</details>

**Try it yourself.** Use the feature from the hand example, with $$d=(0.6,0.8)$$ and $$b^{enc}=-0.1$$. Compute $$f$$ and $$\hat{\mathbf{x}}$$ for $$\mathbf{x}=(0.6,0.8)$$. ($$1.0-0.1=0.9$$, and $$\hat{\mathbf{x}}=(0.54,0.72)$$.)

Next: features are parts. How do they [work together](circuits-circuit-tracing.md) to give an answer?

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "MLP Layers" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html) · [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)

<!--PAGE
slug: circuits-circuit-tracing
title: "Following One Answer Through a Large Model"
description: "Ask for the capital of the state that contains Dallas. Inside the model, a word lights up that you never wrote. The method that shows it is built from the tools of the first paper, and it has a blind spot."
covers: "Circuit Tracing (2025), On the Biology of a Large Language Model (2025)"
-->

"Fact: the capital of the state containing Dallas is" ... "Austin". To get there, you think of Texas. Does the model think of Texas too? Or did it only learn that Dallas and Austin often stand together?

To answer this, we need to see which parts of a model push which other parts, for one prompt. The first paper did this for attention heads in small models. This page shows how the same tools work on a large model, with readable features in place of neurons. Then it shows what they miss.

Two ideas from the first paper return. **Virtual weights** connect layers that never touch: they are [a product of matrices](circuits-virtual-weights-and-bandwidth.md) through the shared stream. And [frozen attention patterns](circuits-freeze-the-attention.md) make everything between two parts linear. A **feature** is one readable unit that a [sparse autoencoder](circuits-sparse-autoencoders.md) finds.

## Circuit tracing (2025)

Features are the parts. The 2021 paper was about how parts connect: circuits. Two papers of 2025 bring the two together. The first, *Circuit Tracing*, gives the method. The second, *On the Biology of a Large Language Model*, shows what it finds.

> [!PAPER] Circuit Tracing (2025) · Introduction
> [![Linear Attribution Between Features: the direct interactions between features are made linear for a specific input by freezing attention patterns and normalization denominators, following reference 18](/img/papers/circuits/p7-trace-linear.png)](/img/papers/circuits/p7-trace-linear.png)
>
> **What it says:** "for a specific input, the direct interactions between features are linear", because "we freeze attention patterns and normalization denominators". The citation, number 18, is *A Mathematical Framework for Transformer Circuits*.
>
> **What it means:**
>
> This is the "freezing attention patterns" trick, four years later. Fix the patterns and the rescaling numbers that one prompt produced. Then every path between two features is a product of matrices again, and the path expansion works.
>
> The new piece replaces the MLPs. A **transcoder** is an autoencoder that reads the stream before an MLP and predicts the MLP's output from sparse features. (The paper's version may also write to the MLPs of later layers.) Its features take the place of the neurons. Since they are trained to be sparse and readable, the bend of the GeLU no longer hides the meaning.

> [!PAPER] Circuit Tracing (2025) · The Local Replacement Model
> [![The local replacement model as a large fully connected network: its weights are the summed interactions over all linear paths, including via the residual stream and through attention, called virtual weights because they are not instantiated in the underlying model](/img/papers/circuits/p7-trace-local.png)](/img/papers/circuits/p7-trace-local.png)
>
> **What it says:** its weights sum the effects over all linear paths between two features, "including via the residual stream and through attention". They are called "virtual weights" because they are "not instantiated in the underlying model".
>
> **What it means:**
>
> Virtual weights are an idea of the first paper. Two layers that never touch still talk through the stream, with a weight equal to a product of their matrices. [Composition of heads](circuits-which-heads-talk.md) is the same idea.
>
> Here the nodes are features instead of heads, and the edges are virtual weights. The result is an **attribution graph**: a map of which features pushed which, on one prompt, ending at the predicted word. The 2021 vocabulary has become the method itself.

> [!DEFINITION] Attribution graph
> A diagram of how a model reached one output on one prompt. Its nodes are input tokens, active features, the output, and "error nodes" for what the features miss. Its edges show how much each node pushed the next. They follow the linear paths that remain once the attention patterns and the rescaling steps are frozen.

### One edge, by hand

How strong is an edge? The paper multiplies two things: how active the source feature is, and the virtual weight from source to target.

$$
A_{s\to t}=a_s\,w_{s\to t}
$$

Here $$a_s$$ is the activation of the source feature $$s$$. The virtual weight $$w_{s\to t}$$ starts with the direction that $$s$$ writes, $$d_s$$. It follows every linear path to the target, and ends with the direction that $$t$$ reads, $$e_t$$. For one path through a head with frozen attention weight $$A$$, it is $$w=e_t^{\top}\,(A\,W_{\mathrm{OV}})\,d_s$$. For the plain path through the stream, it is $$w=e_t^{\top}d_s$$, a dot product: multiply the numbers in pairs, and add.

Take two dimensions. The source $$s$$ stands at place 2, writes $$d_s=(1,0)$$ and has activation 2. A head at place 5 reads place 2 with weight 0.5 and swaps the two numbers. The target $$t$$ at place 5 reads $$e_t=(0,1)$$, with bias −0.2, a fixed number that it always adds. A second feature $$u$$ at place 5 writes $$(0.2,0.1)$$ and has activation 3.

- Edge from $$s$$: the head turns $$(1,0)$$ into $$(0,1)$$, times 0.5. So $$w=0.5$$, and the edge is $$2\times0.5=1.0$$.
- Edge from $$u$$: $$w=0.1$$, and the edge is $$3\times0.1=0.3$$.

The two edges and the bias give $$1.0+0.3-0.2=1.1$$. Our toy script also runs the model in the normal way:

```text
  edge through the head: 2 x 0.5 = 1.0; edge through the stream: 3 x 0.1 = 0.3; bias -0.2
  sum of edges and bias = 1.1; normal run: stream at place 5 = [0.6, 1.3], read-out 1.1
```

The edges explain the target completely: $$s$$ gave 1.0 and $$u$$ gave 0.3. This is why frozen patterns are worth so much. Without them, the weight 0.5 would itself depend on the input, and the sum would not split.

### A hidden middle step

The companion paper uses these graphs to watch a model reason.

> [!PAPER] On the Biology of a Large Language Model (2025) · Multi-step Reasoning
> [![The prompt Fact: the capital of the state containing Dallas is, completed with Austin; the completion needs two steps, inferring that the state containing Dallas is Texas, then that the capital of Texas is Austin; the model performs genuine two-step reasoning internally alongside shortcut reasoning](/img/papers/circuits/p7-bio-dallas.png)](/img/papers/circuits/p7-bio-dallas.png)
>
> **What it says:** for "Fact: the capital of the state containing Dallas is", the model answers "Austin". This needs two steps, "first, inferring that the state containing Dallas is Texas", then the capital of Texas. The paper finds "genuine two-step reasoning internally", next to a shortcut.
>
> **What it means:**
>
> The word "Texas" never appears in the prompt or the answer. If the model uses it, it must exist only inside. The attribution graph shows "Dallas" features turning on a group of "Texas" features, which then push "Austin". When the paper turns the "Dallas" features down, the "Texas" features weaken too. And when it swaps "Texas" features for "California" features, the answer becomes "Sacramento".
>
> In 2021 the main mechanism read from weights was a two-head induction circuit in a toy model. Here, in a production model, a hidden middle step of a fact lookup can be seen and changed. That is how far the program came in four years.

{{FIG:rk7_dallas|The two routes that the 2025 paper found, much simplified. The long one goes through "Texas", a word that is in neither the prompt nor the answer. The dashed one goes straight from Dallas to Austin. Both work at the same time.}}

### The blind spot

The method also has a blind spot, and we know it well.

> [!PAPER] Circuit Tracing (2025) · Example: Induction
> [![A humble 2-layer attention-only model and the prompt I always loved visiting Aunt Sally. Whenever I was feeling sad, Aunt; induction heads attend back to Sally, and the method's answer isn't very informative](/img/papers/circuits/p7-trace-induction.png)](/img/papers/circuits/p7-trace-induction.png)
> [![This misses the entire interesting story: the induction head attends to Sally because it was preceded by Aunt, which matches the present token; this case might be seen as a kind of regression](/img/papers/circuits/p7-trace-induction2.png)](/img/papers/circuits/p7-trace-induction2.png)
>
> **What it says:** on "a humble 2-layer attention-only model", with the prompt "I always loved visiting Aunt Sally. Whenever I was feeling sad, Aunt", the graph says only that "Sally" was predicted because "Sally" appeared earlier. "This misses the entire interesting story!" The head attends to "Sally" "because it was preceded by" "Aunt".
>
> **What it means:**
>
> Freezing the attention patterns makes the math linear, but it throws away the QK circuit, which decides where a head looks. The graph sees the OV side, which decides what is copied: a "Sally" was read and copied. It cannot see why the head looked at "Sally". That reason is [the work of a previous-token head](circuits-how-two-heads-do-it.md), one layer below.
>
> The authors call this "a kind of regression": the 2021 method explained it, and the 2025 method does not. It is an old warning come true: a pattern shows where a head reads, not why. The two tools see different halves of the same circuit.

We ran this exact prompt on our two attention-only models. Head 0.3 means layer 0, head 3. The models are different, so head 0.3 of one has nothing to do with head 0.3 of the other.

```text
  attn-only-1l: tokens 15; next-token top 5: ' Sally' 0.294, 'ie' 0.144, ' Mary' 0.028, ' Sue' 0.025, ' I' 0.012
    P(" Sally") = 0.294 (rank 1); strongest head of layer 0 on " Sally": 0.3 with weight 0.28
  attn-only-2l: tokens 15; next-token top 5: ' Sally' 0.779, 'ie' 0.015, ' Susan' 0.009, ' Sue' 0.009, ' Mary' 0.006
    P(" Sally") = 0.779 (rank 1); strongest head of layer 1 on " Sally": 1.6 with weight 0.40
```

Both models guess " Sally". The two-layer model is far more sure: 0.779 against 0.294. In its second layer, head 1.6 puts 0.40 of the last token's attention on " Sally". The one-layer model gets there another way. Its [copying head](circuits-heads-that-copy.md) 0.3 also reads " Sally" (weight 0.28), as a skip-trigram: "Sally … Aunt → Sally".

This is the attention-pattern lesson in miniature. Both models look at " Sally", and an attribution graph would show both as "read Sally, say Sally". Only the QK circuits tell the two stories apart. Our run does not test which head of `attn-only-2l` is an induction head; [another test](circuits-random-tokens-test.md) shows that.

## The series in one page

One idea carries all of it: a transformer can be multiplied out into pieces, and the pieces can be read.

**The stream.** The [residual stream](part-1-the-residual-stream.md) is a shared channel. Every layer reads with a linear map and writes by adding, so layers that never touch still talk through virtual weights. A zero-layer model is only a table of word pairs, $$W_{\mathrm{U}} W_{\mathrm{E}}$$.

**One head.** [A head](part-2-one-attention-head.md) has four matrices. Its four matrices collapse into two: $$W_{\mathrm{QK}}$$ decides where to read, and $$W_{\mathrm{OV}}$$ decides what to move. Read through the embedding and unembedding, they become the QK and OV circuits, tables of tokens.

**One layer.** Freeze the attention patterns, and a one-layer model [multiplies out](part-3-paths-through-the-model.md). The logits are a direct path plus one term per head. These terms can be read as [skip-trigrams](part-4-one-layer-models.md). Many heads copy, and some tables have bugs.

**Two layers.** Now heads can [compose](part-5-two-layer-models.md) through their queries, keys or values, and the expansion grows a term for each pair. The circuit that matters most is a previous-token head feeding an induction head by K-composition. It lets a model repeat what it has seen.

**The open end.** MLP layers hold two thirds of the weights and do not multiply out. Superposition is the leading explanation of why their neurons are hard to read. Sparse autoencoders and transcoders recover readable features, and attribution graphs connect them with the same virtual weights and frozen patterns this paper introduced. And the 2025 method still needs the 2021 one to see why an induction head looks where it does.

> [!TAKEAWAYS]
> - An **attribution graph** shows which features pushed which, on one prompt.
> - An edge is the source's activation times a virtual weight. The edges add up exactly once the attention patterns and the rescaling steps are frozen, and transcoders stand in for the MLPs.
> - For the Dallas prompt, the graph shows "Texas" as a hidden middle step, next to a shortcut.
> - The graph does not say **why** a head looked where it looked. On "Aunt Sally" it misses the whole induction story.
> - So the QK circuits of the first paper are still needed.

## Check yourself

<details>
<summary>Why does a graph belong to one prompt only?</summary>

The attention patterns are frozen at the values of this prompt. Another prompt gives other patterns and other edges.

</details>

<details>
<summary>How do we know that "Texas" is used, and is not just there?</summary>

The authors replaced the "Texas" features by "California" features from a similar prompt. The model then answered "Sacramento", the capital of California. So the answer really depends on this hidden step.

</details>

<details>
<summary>Two models both look at "Sally" and say "Sally". Do they work in the same way?</summary>

Not necessarily. Our one-layer model uses a copying head. Our two-layer model uses head 1.6, an induction head, which looks there because "Aunt" stands before it.

</details>

**Try it yourself.** In the hand example, the head reads place 2 with weight 0.8 and not 0.5. Compute the edge from $$s$$ and the new sum. ($$2\times0.8=1.6$$, and $$1.6+0.3-0.2=1.7$$.)

Next: the whole story again, on [one page](circuits-the-whole-paper-on-one-page.md).

<details>
<summary>Run it yourself</summary>

The two scripts behind these five pages are [`circuits_part7.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part7.py) (all measurements on real models and the trained toy models) and [`circuits_part7_toy.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part7_toy.py) (the hand-sized examples). The first one downloads `gelu-1l`, `gelu-2l` and `gpt2` the first time, and reads the WikiText-103 test set (`Salesforce/wikitext` on Hugging Face). It runs on the CPU in about ten minutes. The screenshots of the later papers come from [`shots_part7_later.mjs`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/shots_part7_later.mjs).

```bash
pip install torch pandas pyarrow "transformer_lens<4"
python circuits_part7.py        # writes results/part7.json and results/part7_stdout.txt
python circuits_part7_toy.py    # writes results/part7_toy.json
```

<figure><img src="/img/papers/circuits/p7-run.png" alt="Terminal output of circuits_part7.py: the parameter counts, the in-context learning scores and the loss by token index, and the two MLP neurons of gelu-1l" loading="lazy" /><figcaption>The first 60 lines of the output of circuits_part7.py.</figcaption></figure>

<figure><img src="/img/papers/circuits/p7-toy-run.png" alt="Terminal output of circuits_part7_toy.py: GeLU is not linear, two features in one dimension, the trace and Frobenius norm of X Y and Y X, one sparse autoencoder feature by hand, and the in-context learning score of three windows" loading="lazy" /><figcaption>The first five examples of circuits_part7_toy.py.</figcaption></figure>

</details>

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Where Does This Leave Us?" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) · [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
