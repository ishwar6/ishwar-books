---
title: "Five Things on Two Shelves"
description: "Why does one neuron answer to several unrelated ideas? A model with only two numbers of memory shows the reason: rare things can share a place, because they are seldom needed together."
part: 7.3
covers: "Toy Models of Superposition (2022)"
date: 2026-10-17
tags: [interpretability, mechanistic-interpretability, mlp, neurons, superposition, circuits]
---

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

<figure class="fig"><svg viewBox="0 0 760 296" role="img" aria-label="The columns W_i of the trained toy models, drawn in their two dimensions. Dense ReLU: two features at right angles. S = 0.7: four features in two opposite pairs. S = 0.9: all five as a pentagon, 72 degrees apart. Linear at S = 0.9: only two."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="110.0" y="30.0" text-anchor="middle">ReLU, dense (S = 0)</text><line class="grid" x1="30.0" y1="150.0" x2="190.0" y2="150.0"/><line class="grid" x1="110.0" y1="70.0" x2="110.0" y2="230.0"/><g class="mark"><title>feature 1: length 1.00, angle 288°</title><line class="path" x1="110.0" y1="150.0" x2="129.0" y2="209.0"/><circle class="s1" cx="129.0" cy="209.0" r="4"/></g><text class="t-tick" x="133.3" y="226.4" text-anchor="middle">1</text><g class="mark"><title>feature 2: length 1.00, angle 198°</title><line class="path" x1="110.0" y1="150.0" x2="51.1" y2="168.7"/><circle class="s1" cx="51.1" cy="168.7" r="4"/></g><text class="t-tick" x="37.8" y="177.0" text-anchor="middle">2</text><g class="mark"><title>feature 3: length 0.02, angle 175°</title><line class="edge" x1="110.0" y1="150.0" x2="108.9" y2="149.9"/><circle class="s2" cx="108.9" cy="149.9" r="4"/></g><g class="mark"><title>feature 4: length 0.01, angle 63°</title><line class="edge" x1="110.0" y1="150.0" x2="110.2" y2="149.6"/><circle class="s2" cx="110.2" cy="149.6" r="4"/></g><g class="mark"><title>feature 5: length 0.02, angle 274°</title><line class="edge" x1="110.0" y1="150.0" x2="110.1" y2="151.1"/><circle class="s2" cx="110.1" cy="151.1" r="4"/></g><text class="t-tick" x="110.0" y="262.0" text-anchor="middle">2 of 5 features</text><text class="t-muted" x="110.0" y="280.0" text-anchor="middle">loss 0.1830</text><text class="t-title" x="290.0" y="30.0" text-anchor="middle">ReLU, S = 0.7</text><line class="grid" x1="210.0" y1="150.0" x2="370.0" y2="150.0"/><line class="grid" x1="290.0" y1="70.0" x2="290.0" y2="230.0"/><g class="mark"><title>feature 1: length 1.03, angle 336°</title><line class="path" x1="290.0" y1="150.0" x2="348.2" y2="175.7"/><circle class="s1" cx="348.2" cy="175.7" r="4"/></g><text class="t-tick" x="361.0" y="185.3" text-anchor="middle">1</text><g class="mark"><title>feature 2: length 1.01, angle 67°</title><line class="path" x1="290.0" y1="150.0" x2="314.7" y2="92.2"/><circle class="s1" cx="314.7" cy="92.2" r="4"/></g><text class="t-tick" x="320.2" y="83.3" text-anchor="middle">2</text><g class="mark"><title>feature 3: length 0.99, angle 157°</title><line class="path" x1="290.0" y1="150.0" x2="233.6" y2="125.7"/><circle class="s1" cx="233.6" cy="125.7" r="4"/></g><text class="t-tick" x="220.7" y="124.2" text-anchor="middle">3</text><g class="mark"><title>feature 4: length 1.00, angle 246°</title><line class="path" x1="290.0" y1="150.0" x2="265.1" y2="206.9"/><circle class="s1" cx="265.1" cy="206.9" r="4"/></g><text class="t-tick" x="259.5" y="223.7" text-anchor="middle">4</text><g class="mark"><title>feature 5: length 0.01, angle 336°</title><line class="edge" x1="290.0" y1="150.0" x2="290.4" y2="150.2"/><circle class="s2" cx="290.4" cy="150.2" r="4"/></g><text class="t-tick" x="290.0" y="262.0" text-anchor="middle">4 of 5 features</text><text class="t-muted" x="290.0" y="280.0" text-anchor="middle">loss 0.1019</text><text class="t-title" x="470.0" y="30.0" text-anchor="middle">ReLU, S = 0.9</text><line class="grid" x1="390.0" y1="150.0" x2="550.0" y2="150.0"/><line class="grid" x1="470.0" y1="70.0" x2="470.0" y2="230.0"/><g class="mark"><title>feature 1: length 1.12, angle 31°</title><line class="path" x1="470.0" y1="150.0" x2="529.6" y2="114.1"/><circle class="s1" cx="529.6" cy="114.1" r="4"/></g><text class="t-tick" x="541.6" y="110.9" text-anchor="middle">1</text><g class="mark"><title>feature 2: length 1.08, angle 247°</title><line class="path" x1="470.0" y1="150.0" x2="443.9" y2="211.6"/><circle class="s1" cx="443.9" cy="211.6" r="4"/></g><text class="t-tick" x="438.4" y="228.5" text-anchor="middle">2</text><g class="mark"><title>feature 3: length 1.10, angle 104°</title><line class="path" x1="470.0" y1="150.0" x2="452.8" y2="83.7"/><circle class="s1" cx="452.8" cy="83.7" r="4"/></g><text class="t-tick" x="449.3" y="74.2" text-anchor="middle">3</text><g class="mark"><title>feature 4: length 1.09, angle 319°</title><line class="path" x1="470.0" y1="150.0" x2="521.1" y2="194.3"/><circle class="s1" cx="521.1" cy="194.3" r="4"/></g><text class="t-tick" x="531.7" y="207.5" text-anchor="middle">4</text><g class="mark"><title>feature 5: length 1.07, angle 176°</title><line class="path" x1="470.0" y1="150.0" x2="403.6" y2="145.2"/><circle class="s1" cx="403.6" cy="145.2" r="4"/></g><text class="t-tick" x="389.6" y="148.1" text-anchor="middle">5</text><text class="t-tick" x="470.0" y="262.0" text-anchor="middle">5 of 5 features</text><text class="t-muted" x="470.0" y="280.0" text-anchor="middle">loss 0.0217</text><text class="t-title" x="650.0" y="30.0" text-anchor="middle">linear, S = 0.9</text><line class="grid" x1="570.0" y1="150.0" x2="730.0" y2="150.0"/><line class="grid" x1="650.0" y1="70.0" x2="650.0" y2="230.0"/><g class="mark"><title>feature 1: length 1.00, angle 358°</title><line class="path" x1="650.0" y1="150.0" x2="711.9" y2="152.2"/><circle class="s1" cx="711.9" cy="152.2" r="4"/></g><text class="t-tick" x="725.9" y="156.7" text-anchor="middle">1</text><g class="mark"><title>feature 2: length 1.00, angle 268°</title><line class="path" x1="650.0" y1="150.0" x2="647.7" y2="211.9"/><circle class="s1" cx="647.7" cy="211.9" r="4"/></g><text class="t-tick" x="647.2" y="229.9" text-anchor="middle">2</text><g class="mark"><title>feature 3: length 0.04, angle 221°</title><line class="edge" x1="650.0" y1="150.0" x2="648.3" y2="151.5"/><circle class="s2" cx="648.3" cy="151.5" r="4"/></g><g class="mark"><title>feature 4: length 0.02, angle 93°</title><line class="edge" x1="650.0" y1="150.0" x2="649.9" y2="148.8"/><circle class="s2" cx="649.9" cy="148.8" r="4"/></g><g class="mark"><title>feature 5: length 0.02, angle 220°</title><line class="edge" x1="650.0" y1="150.0" x2="649.3" y2="150.6"/><circle class="s2" cx="649.3" cy="150.6" r="4"/></g><text class="t-tick" x="650.0" y="262.0" text-anchor="middle">2 of 5 features</text><text class="t-muted" x="650.0" y="280.0" text-anchor="middle">loss 0.0676</text></svg><figcaption>The columns W_i of our trained toy models, drawn in their two dimensions. Dense, with a ReLU: features 1 and 2 at right angles, the rest near zero. S = 0.7: four features in two opposite pairs. S = 0.9: all five as a pentagon, about 72 degrees apart. The linear model at S = 0.9 keeps only two.</figcaption></figure>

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

