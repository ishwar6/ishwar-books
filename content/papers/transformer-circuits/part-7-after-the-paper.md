---
title: "The Two Thirds That the Paper Could Not Read"
description: "Most weights of a normal transformer sit in its MLP layers, and the paper's method stops there. We see exactly where it stops, what still works, and what two real neurons do."
part: 7.1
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

<figure class="fig"><svg viewBox="0 0 700 206" role="img" aria-label="Share of the layer parameters in attention and in the MLPs: about one third and two thirds for gelu-1l, gelu-2l and gpt2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Parameters inside the layers (embedding and unembedding not counted)</text><text class="t-tick" x="140.0" y="76.0" text-anchor="end">gelu-1l</text><g class="mark"><title>gelu-1l: attention 1,050,624</title><rect class="box-2" x="150.0" y="60.0" width="171.4" height="24.0" rx="4"/></g><g class="mark"><title>gelu-1l: MLP 2,099,712</title><rect class="box-1" x="323.4" y="60.0" width="346.6" height="24.0" rx="4"/></g><text class="t-tick" x="236.7" y="77.0" text-anchor="middle">attention 33.3%</text><text class="t-tick" x="496.7" y="77.0" text-anchor="middle">MLP 66.7%</text><text class="t-tick" x="140.0" y="116.0" text-anchor="end">gelu-2l</text><g class="mark"><title>gelu-2l: attention 2,101,248</title><rect class="box-2" x="150.0" y="100.0" width="171.4" height="24.0" rx="4"/></g><g class="mark"><title>gelu-2l: MLP 4,199,424</title><rect class="box-1" x="323.4" y="100.0" width="346.6" height="24.0" rx="4"/></g><text class="t-tick" x="236.7" y="117.0" text-anchor="middle">attention 33.3%</text><text class="t-tick" x="496.7" y="117.0" text-anchor="middle">MLP 66.7%</text><text class="t-tick" x="140.0" y="156.0" text-anchor="end">gpt2 (12 layers)</text><g class="mark"><title>gpt2 (12 layers): attention 28,348,416</title><rect class="box-2" x="150.0" y="140.0" width="171.4" height="24.0" rx="4"/></g><g class="mark"><title>gpt2 (12 layers): MLP 56,669,184</title><rect class="box-1" x="323.4" y="140.0" width="346.6" height="24.0" rx="4"/></g><text class="t-tick" x="236.7" y="157.0" text-anchor="middle">attention 33.3%</text><text class="t-tick" x="496.7" y="157.0" text-anchor="middle">MLP 66.7%</text><text class="t-muted" x="150.0" y="190.0" text-anchor="start">Each MLP has 4 × d<tspan baseline-shift="sub" style="font-size:72%">model</tspan> neurons, so it holds twice the weights of the attention layer beside it.</text></svg><figcaption>How the weights inside the layers split between attention and MLP. In gelu-1l, gelu-2l and gpt2 the attention layers hold one third and the MLP layers two thirds, because each MLP has four times as many neurons as the stream has dimensions.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 220" role="img" aria-label="The direct effect on the logits of two neurons of gelu-1l. Neuron 847 raises days of the week, Friday by 1.10. Neuron 1996 raises words in capital letters, such as ATT by 1.44."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="42.0" text-anchor="start">neuron 847: tokens W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> W<tspan baseline-shift="sub" style="font-size:72%">O</tspan> raises</text><text class="t-tick" x="122.0" y="68.0" text-anchor="end">Friday</text><g class="mark"><title>Friday: +1.10</title><rect class="s1" x="130.0" y="55.0" width="124.7" height="16.0" rx="3"/></g><text class="t-val" x="260.7" y="68.0" text-anchor="start">+1.10</text><text class="t-tick" x="122.0" y="92.0" text-anchor="end">Tuesday</text><g class="mark"><title>Tuesday: +1.07</title><rect class="s1" x="130.0" y="79.0" width="121.3" height="16.0" rx="3"/></g><text class="t-val" x="257.3" y="92.0" text-anchor="start">+1.07</text><text class="t-tick" x="122.0" y="116.0" text-anchor="end">Monday</text><g class="mark"><title>Monday: +1.07</title><rect class="s1" x="130.0" y="103.0" width="121.3" height="16.0" rx="3"/></g><text class="t-val" x="257.3" y="116.0" text-anchor="start">+1.07</text><text class="t-tick" x="122.0" y="140.0" text-anchor="end">Thursday</text><g class="mark"><title>Thursday: +1.06</title><rect class="s1" x="130.0" y="127.0" width="120.1" height="16.0" rx="3"/></g><text class="t-val" x="256.1" y="140.0" text-anchor="start">+1.06</text><text class="t-tick" x="122.0" y="164.0" text-anchor="end">Saturday</text><g class="mark"><title>Saturday: +1.02</title><rect class="s1" x="130.0" y="151.0" width="115.6" height="16.0" rx="3"/></g><text class="t-val" x="251.6" y="164.0" text-anchor="start">+1.02</text><text class="t-tick" x="122.0" y="188.0" text-anchor="end">Wednesday</text><g class="mark"><title>Wednesday: +0.99</title><rect class="s1" x="130.0" y="175.0" width="112.2" height="16.0" rx="3"/></g><text class="t-val" x="248.2" y="188.0" text-anchor="start">+0.99</text><text class="t-title" x="380.0" y="42.0" text-anchor="start">neuron 1996: tokens W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> W<tspan baseline-shift="sub" style="font-size:72%">O</tspan> raises</text><text class="t-tick" x="482.0" y="68.0" text-anchor="end">ATT</text><g class="mark"><title>ATT: +1.44</title><rect class="s2" x="490.0" y="55.0" width="163.2" height="16.0" rx="3"/></g><text class="t-val" x="659.2" y="68.0" text-anchor="start">+1.44</text><text class="t-tick" x="482.0" y="92.0" text-anchor="end">LOSS</text><g class="mark"><title>LOSS: +1.42</title><rect class="s2" x="490.0" y="79.0" width="160.9" height="16.0" rx="3"/></g><text class="t-val" x="656.9" y="92.0" text-anchor="start">+1.42</text><text class="t-tick" x="482.0" y="116.0" text-anchor="end">OF</text><g class="mark"><title>OF: +1.42</title><rect class="s2" x="490.0" y="103.0" width="160.9" height="16.0" rx="3"/></g><text class="t-val" x="656.9" y="116.0" text-anchor="start">+1.42</text><text class="t-tick" x="482.0" y="140.0" text-anchor="end">CONTR</text><g class="mark"><title>CONTR: +1.41</title><rect class="s2" x="490.0" y="127.0" width="159.8" height="16.0" rx="3"/></g><text class="t-val" x="655.8" y="140.0" text-anchor="start">+1.41</text><text class="t-tick" x="482.0" y="164.0" text-anchor="end">SOFTWARE</text><g class="mark"><title>SOFTWARE: +1.40</title><rect class="s2" x="490.0" y="151.0" width="158.7" height="16.0" rx="3"/></g><text class="t-val" x="654.7" y="164.0" text-anchor="start">+1.40</text><text class="t-tick" x="482.0" y="188.0" text-anchor="end">METHODS</text><g class="mark"><title>METHODS: +1.39</title><rect class="s2" x="490.0" y="175.0" width="157.5" height="16.0" rx="3"/></g><text class="t-val" x="653.5" y="188.0" text-anchor="start">+1.39</text></svg><figcaption>What two neurons of gelu-1l write, read from W_U W_O alone. Neuron 847 raises days of the week, Friday by 1.10 and Monday by 1.07. Neuron 1996 raises words in capital letters, ATT by 1.44 and LOSS by 1.42.</figcaption></figure>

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

