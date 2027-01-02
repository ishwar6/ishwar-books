---
title: "The Few-shot Test: One Formula, No Training"
description: "How good is a frozen model with a handful of labelled pictures? The paper answers with a closed form. We derive it, solve it with a pencil, and then run it on a real ViT."
part: 3.5
covers: "§4.1 (Metrics)"
date: 2026-10-17
tags: [vit, vision-transformer, fine-tuning, transfer-learning, computer-vision]
---

You have a trained model and ten labelled pictures, one for each of ten classes. Can you build a classifier from that, without a single training step? With a frozen Vision Transformer (ViT) we got 98.0% right on 3,925 other pictures.

The paper uses this trick as a quick test of its models. It rests on one formula from least squares. We derive the formula, solve it by hand, and then run it.

## Metrics: fine-tuning accuracy and few-shot accuracy {§4.1}

> [!PAPER] · §4.1, Metrics
> [![Metrics: we report results on downstream datasets either through few-shot or fine-tuning accuracy. Fine-tuning accuracies capture the performance of each model after fine-tuning it on the respective dataset. Few-shot accuracies are obtained by solving a regularized least-squares regression problem that maps the (frozen) representation of a subset of training images to minus one, one to the K target vectors. This formulation allows us to recover the exact solution in closed form. Though we mainly focus on fine-tuning performance, we sometimes use linear few-shot accuracies for fast on-the-fly evaluation where fine-tuning would be too costly](/img/papers/vit/p3-metrics.png)](/img/papers/vit/p3-metrics.png)
>
> **What it says:** results are "few-shot or fine-tuning accuracy". Few-shot accuracy comes from "a regularized least-squares regression problem that maps the (frozen) representation of a subset of training images to $$\{-1, 1\}^K$$ target vectors", which has an "exact solution in closed form". It is used "for fast on-the-fly evaluation where fine-tuning would be too costly".
>
> **What it means:**
>
> Fine-tuning accuracy is the real exam: adapt the whole model, then test it. It costs a full training run per model and per task. Few-shot accuracy is the quick quiz. Freeze the model, take a handful of labelled pictures per class, and fit one linear layer on their vectors.
>
> The clever part is how the layer is fitted. There are no gradient steps. The paper asks for scores of +1 for the right class and −1 for the others, and solves for the best layer in one formula. No learning rate, no epochs, just one solve of a linear system. That is why the paper can use it "on the fly", for the many models of Figure 4 and the appendix.

> [!DEFINITION] Few-shot and frozen
> **Few-shot** means learning from very few labelled examples. "5-shot" is five pictures for each class. A **frozen** model is only run, never changed. It gives one vector for each picture, its **representation**.

> [!DEFINITION] Least squares and regularization (ridge regression)
> Least squares picks the weights that make the squared errors between predictions and targets as small as possible. Adding $$\lambda$$ times the squared size of the weights keeps the weights small ("regularized", also called ridge regression). That matters when there are fewer examples than features.

## The closed form

Put the vectors of the training pictures into a table $$X$$, and the wished scores into a table $$Y$$. We look for a matrix $$W$$ so that $$XW$$ comes close to $$Y$$:

$$
W^{*} = \arg\min_{W}\ \lVert XW - Y \rVert^2 + \lambda \lVert W \rVert^2 = (X^\top X + \lambda I)^{-1} X^\top Y
$$

| Sign | Meaning |
|---|---|
| $$X$$ | one row for each training picture: its $$d$$ numbers, and a 1 at the end for a bias |
| $$Y$$ | one row for each picture: +1 in the column of its class, −1 in all others |
| $$W$$ | the linear layer that we look for, one column for each class |
| $$\lVert \cdot \rVert^2$$ | the sum of the squares of all entries |
| $$\lambda$$ | the fine for large weights, a number that we choose |
| $$I$$ | the identity matrix: 1 on the diagonal, 0 elsewhere |

The first term is the total miss. The second keeps the weights small, which matters when there are fewer pictures than numbers in a vector.

**Where the right side comes from.** At the lowest point of a curve its slope is zero.

1. The slope of $$\lVert XW - Y \rVert^2$$ with respect to $$W$$ is $$2X^\top(XW - Y)$$. The slope of $$\lambda \lVert W \rVert^2$$ is $$2\lambda W$$.
2. Set the sum to zero and divide by 2: $$X^\top X W - X^\top Y + \lambda W = 0$$.
3. Collect the terms with $$W$$: $$(X^\top X + \lambda I)\,W = X^\top Y$$.
4. Multiply by the inverse of the bracket. That is the formula.

For $$\lambda > 0$$ the inverse always exists, so there is exactly one answer. In one dimension you can see it all. Take $$x = 2$$, the target $$y = 1$$ and $$\lambda = 1$$. Then $$w = (2 \cdot 1)/(2^2 + 1) = 0.4$$. Without the fine it would be 0.5.

A new picture $$x$$ gets the scores $$xW$$, and the largest score names the class.

## Four pictures, by hand

Two pictures of class A, two of class B, two numbers for each picture. We take $$\lambda = 1$$ and leave out the bias ([`vit_part3_fewshot.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_fewshot.py)):

```text
== 1. the closed form by hand: 4 pictures, 2 features, K = 2 classes, lambda = 1 ==
  X (rows = pictures A1, A2, B1, B2) = [[2.0, 1.0], [1.0, 0.0], [0.0, 2.0], [1.0, 3.0]]
  Y (targets in {-1, 1}: class A = [1, -1], class B = [-1, 1]) = [[1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, 1.0]]
  X^T X = [[6.0, 5.0], [5.0, 14.0]]   + lambda I = [[7.0, 5.0], [5.0, 15.0]]   det = 80
  (X^T X + I)^-1 = [[0.1875, -0.0625], [-0.0625, 0.0875]]
  X^T Y = [[2.0, -2.0], [-4.0, 4.0]]
  W = (X^T X + I)^-1 X^T Y = [[0.625, -0.625], [-0.475, 0.475]]
  new picture x = [1.5, 0.5]: scores x W = [0.7, -0.7] -> class A
  training scores X W = [[0.775, -0.775], [0.625, -0.625], [-0.95, 0.95], [-0.8, 0.8]] (all on the right side of 0)
```

Check it with a pencil. The top-left entry of $$X^\top X$$ is $$2^2 + 1^2 + 0^2 + 1^2 = 6$$, and the off-diagonal entry is $$2 \cdot 1 + 1 \cdot 0 + 0 \cdot 2 + 1 \cdot 3 = 5$$. Adding $$\lambda = 1$$ on the diagonal gives $$\begin{bmatrix} 7 & 5 \\ 5 & 15 \end{bmatrix}$$, with determinant $$7 \cdot 15 - 5 \cdot 5 = 80$$, so its inverse is $$\tfrac{1}{80}\begin{bmatrix} 15 & -5 \\ -5 & 7 \end{bmatrix}$$. The first column of $$X^\top Y$$ is $$(2 + 1 - 0 - 1,\ 1 + 0 - 2 - 3) = (2, -4)$$. So the first column of $$W$$ is

$$
\tfrac{1}{80}\,(15 \cdot 2 - 5 \cdot (-4),\ -5 \cdot 2 + 7 \cdot (-4)) = \tfrac{1}{80}\,(50, -38) = (0.625, -0.475)
$$

The new picture $$(1.5, 0.5)$$ gets $$1.5 \times 0.625 + 0.5 \times (-0.475) = 0.7$$ for class A and −0.7 for class B. So it is class A. With two classes, the second column is the first with its sign turned. With more classes, each column is its own line of "this class against all others".

<figure class="fig"><svg viewBox="0 0 800 330" role="img" aria-label="Four training points in two dimensions, two of class A and two of class B, the line where the two class scores of the ridge solution are equal, and a new point that falls on the class A side."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">The few-shot classifier of the tiny example</text><line class="grid" x1="110.0" y1="50" x2="110.0" y2="290.0"/><text class="t-tick" x="110.0" y="306.0" text-anchor="middle">0</text><line class="grid" x1="80" y1="260.0" x2="320.0" y2="260.0"/><text class="t-tick" x="72.0" y="264.0" text-anchor="end">0</text><line class="grid" x1="170.0" y1="50" x2="170.0" y2="290.0"/><text class="t-tick" x="170.0" y="306.0" text-anchor="middle">1</text><line class="grid" x1="80" y1="200.0" x2="320.0" y2="200.0"/><text class="t-tick" x="72.0" y="204.0" text-anchor="end">1</text><line class="grid" x1="230.0" y1="50" x2="230.0" y2="290.0"/><text class="t-tick" x="230.0" y="306.0" text-anchor="middle">2</text><line class="grid" x1="80" y1="140.0" x2="320.0" y2="140.0"/><text class="t-tick" x="72.0" y="144.0" text-anchor="end">2</text><line class="grid" x1="290.0" y1="50" x2="290.0" y2="290.0"/><text class="t-tick" x="290.0" y="306.0" text-anchor="middle">3</text><line class="grid" x1="80" y1="80.0" x2="320.0" y2="80.0"/><text class="t-tick" x="72.0" y="84.0" text-anchor="end">3</text><line class="key-line" x1="87.2" y1="290.0" x2="269.6" y2="50.0"/><circle class="s1 ring" cx="230.0" cy="200.0" r="8"/><text class="t-tick" x="242.0" y="192.0" text-anchor="start">A1</text><circle class="s1 ring" cx="170.0" cy="260.0" r="8"/><text class="t-tick" x="182.0" y="252.0" text-anchor="start">A2</text><circle class="s3 ring" cx="110.0" cy="140.0" r="8"/><text class="t-tick" x="122.0" y="132.0" text-anchor="start">B1</text><circle class="s3 ring" cx="170.0" cy="80.0" r="8"/><text class="t-tick" x="182.0" y="72.0" text-anchor="start">B2</text><circle class="s4 ring" cx="200.0" cy="230.0" r="7"/><text class="t-tick" x="212.0" y="246.0" text-anchor="start">new</text><text class="t-tick" x="400.0" y="70.0" text-anchor="start">features x = (x₁, x₂); class A (blue), class B (green)</text><text class="t-tick" x="400.0" y="89.0" text-anchor="start">W = (XᵀX + I)⁻¹ XᵀY</text><text class="t-tick" x="400.0" y="108.0" text-anchor="start">  = [[0.6250, -0.6250],</text><text class="t-tick" x="400.0" y="127.0" text-anchor="start">     [-0.4750, 0.4750]]</text><text class="t-tick" x="400.0" y="146.0" text-anchor="start"></text><text class="t-tick" x="400.0" y="165.0" text-anchor="start">score A − score B = 0 on the orange line;</text><text class="t-tick" x="400.0" y="184.0" text-anchor="start">class A below it, class B above it.</text><text class="t-tick" x="400.0" y="203.0" text-anchor="start">new picture (1.5, 0.5): scores 0.700 and -0.700</text><text class="t-tick" x="400.0" y="222.0" text-anchor="start">  → class A</text></svg><figcaption>The tiny example as a picture. Two class-A pictures (blue) and two class-B pictures (green) in a plane of two features. The orange line is where the two class scores of W are equal; the new picture (1.5, 0.5) falls on the class-A side with scores 0.7 and −0.7.</figcaption></figure>

## On a real ViT

We freeze ViT-B/16 with its ImageNet-21k weights. Our pictures are Imagenette, ten easy ImageNet classes. ImageNet is part of ImageNet-21k, so the model has probably seen most of these pictures before. Our scores are therefore too kind. For each test we draw 1, 5 or 10 pictures per class, five times, and solve the formula:

```python
X = np.hstack([features[idx], np.ones((len(idx), 1))])     # n x 769: 768 features and a bias
Y = -np.ones((len(idx), 10)); Y[np.arange(len(idx)), labels[idx]] = 1
W = np.linalg.solve(X.T @ X + lam * np.eye(769), X.T @ Y)  # the closed form
pred = (np.hstack([val_features, ones]) @ W).argmax(1)
```

```text
== 2. frozen ViT-B/16 (ImageNet-21k weights), device mps: features of 500 training pictures (a pool of 50 per class) and 3925 validation pictures ==
  representation "pre-logits": the tanh layer on the [class] token, 768 numbers;  "class token": the final LayerNorm output (Eq. 4)
  accuracy on the 3,925 validation pictures, mean +- std over 5 random draws of the training pictures
  pre-logits  lambda   0.01:  1-shot  98.0 +-  0.6%   5-shot  99.0 +-  0.2%   10-shot  99.0 +-  0.1%
  pre-logits  lambda      1:  1-shot  98.0 +-  0.6%   5-shot  99.1 +-  0.1%   10-shot  99.0 +-  0.1%
  pre-logits  lambda    100:  1-shot  98.2 +-  0.5%   5-shot  99.1 +-  0.2%   10-shot  99.2 +-  0.1%
  class token lambda   0.01:  1-shot  98.1 +-  0.5%   5-shot  99.0 +-  0.1%   10-shot  99.0 +-  0.0%
  class token lambda      1:  1-shot  98.1 +-  0.5%   5-shot  99.1 +-  0.1%   10-shot  99.0 +-  0.1%
  class token lambda    100:  1-shot  98.3 +-  0.3%   5-shot  99.2 +-  0.1%   10-shot  99.2 +-  0.1%
  chance is 10%; 1-shot means 10 training pictures in total, one per class
  5-shot, draw 0, pre-logits, lambda 1: X is (50, 769) (50 pictures x 768 features + bias), Y is (50, 10), W is (769, 10); one solve of a 769x769 system
  per-class accuracy (5-shot, draw 0): tench 100%, springer 100%, cassette player 99%, chain saw 96%, church 99%, French horn 99%, garbage truck 99%, gas pump 99%, golf ball 99%, parachute 99%
  scores of the first validation picture (a tench): +0.92 -0.96 -1.01 -1.04 -1.02 -0.97 -0.97 -0.94 -0.95 -1.02  -> class tench
```

One picture for each class already gives 98.0% on the 3,925 other pictures. Five give 99.1%. The value of $$\lambda$$ hardly matters here. The scores of one tench picture show the targets at work: +0.92 for tench, and about −1 for every other class.

<figure class="fig"><svg viewBox="0 0 800 366" role="img" aria-label="Horizontal bars of the ten class scores that the 5-shot ridge layer gives one tench picture: plus 0.92 for tench and about minus 1 for each other class."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">The 10 scores x W of one validation picture (a tench), 5-shot, frozen ViT-B/16</text><line class="grid" x1="348.3" y1="44" x2="348.3" y2="310.0"/><text class="t-tick" x="348.3" y="324.0" text-anchor="middle">-1</text><line class="axis" x1="540.0" y1="44" x2="540.0" y2="310.0"/><text class="t-tick" x="540.0" y="324.0" text-anchor="middle">0</text><line class="grid" x1="731.7" y1="44" x2="731.7" y2="310.0"/><text class="t-tick" x="731.7" y="324.0" text-anchor="middle">+1</text><text class="t-tick t-strong" x="230.0" y="66.0" text-anchor="end">tench</text><g class="mark"><title>tench: +0.92</title><rect class="s3" x="540.0" y="54" width="176.5" height="16" rx="3"/></g><text class="t-tick" x="722.5" y="67.0" text-anchor="start">+0.92</text><text class="t-tick" x="230.0" y="92.0" text-anchor="end">springer</text><g class="mark"><title>springer: -0.96</title><rect class="s2" x="355.9" y="80" width="184.1" height="16" rx="3"/></g><text class="t-tick" x="349.9" y="93.0" text-anchor="end">-0.96</text><text class="t-tick" x="230.0" y="118.0" text-anchor="end">cassette player</text><g class="mark"><title>cassette player: -1.01</title><rect class="s2" x="346.9" y="106" width="193.1" height="16" rx="3"/></g><text class="t-tick" x="340.9" y="119.0" text-anchor="end">-1.01</text><text class="t-tick" x="230.0" y="144.0" text-anchor="end">chain saw</text><g class="mark"><title>chain saw: -1.04</title><rect class="s2" x="340.9" y="132" width="199.1" height="16" rx="3"/></g><text class="t-tick" x="334.9" y="145.0" text-anchor="end">-1.04</text><text class="t-tick" x="230.0" y="170.0" text-anchor="end">church</text><g class="mark"><title>church: -1.02</title><rect class="s2" x="345.1" y="158" width="194.9" height="16" rx="3"/></g><text class="t-tick" x="339.1" y="171.0" text-anchor="end">-1.02</text><text class="t-tick" x="230.0" y="196.0" text-anchor="end">French horn</text><g class="mark"><title>French horn: -0.97</title><rect class="s2" x="354.3" y="184" width="185.7" height="16" rx="3"/></g><text class="t-tick" x="348.3" y="197.0" text-anchor="end">-0.97</text><text class="t-tick" x="230.0" y="222.0" text-anchor="end">garbage truck</text><g class="mark"><title>garbage truck: -0.97</title><rect class="s2" x="353.1" y="210" width="186.9" height="16" rx="3"/></g><text class="t-tick" x="347.1" y="223.0" text-anchor="end">-0.97</text><text class="t-tick" x="230.0" y="248.0" text-anchor="end">gas pump</text><g class="mark"><title>gas pump: -0.94</title><rect class="s2" x="360.1" y="236" width="179.9" height="16" rx="3"/></g><text class="t-tick" x="354.1" y="249.0" text-anchor="end">-0.94</text><text class="t-tick" x="230.0" y="274.0" text-anchor="end">golf ball</text><g class="mark"><title>golf ball: -0.95</title><rect class="s2" x="358.0" y="262" width="182.0" height="16" rx="3"/></g><text class="t-tick" x="352.0" y="275.0" text-anchor="end">-0.95</text><text class="t-tick" x="230.0" y="300.0" text-anchor="end">parachute</text><g class="mark"><title>parachute: -1.02</title><rect class="s2" x="343.9" y="288" width="196.1" height="16" rx="3"/></g><text class="t-tick" x="337.9" y="301.0" text-anchor="end">-1.02</text><text class="t-muted" x="20.0" y="340.0" text-anchor="start">The layer was fitted to targets of +1 for the right class and −1 for the others, and it nearly hits them on a new picture:</text><text class="t-muted" x="20.0" y="356.0" text-anchor="start">tench +0.92, every other class close to −1. The largest score names the class.</text></svg><figcaption>The ten scores that the 5-shot layer gives one new tench picture. It was fitted to targets of +1 for the right class and −1 for the others, and on this picture, which was not used for the fit, it gives +0.92 for tench and between −0.94 and −1.04 for the other nine classes.</figcaption></figure>

Do not read this as "ViT learns anything from one picture". Imagenette is easy, and ImageNet-21k has labels for such things. So the vectors already separated the ten classes. That is exactly what the test measures: how much of the work is done *before* the new task.

| | Fine-tuning | Few-shot |
|---|---|---|
| What changes | the whole model | only one linear layer |
| How | thousands of steps | one system of equations |
| The question | how good can the model become? | how good are its vectors already? |
| In the paper | the main tables | where many models must be tested, as in Figure 4 |

[Two Experiments of Our Own](vit-two-experiments.md) runs the same test on seven models and two harder tasks.

> [!TAKEAWAYS]
> - The few-shot test freezes the model and fits one linear layer to targets of +1 and −1.
> - The layer has an exact formula, $$W = (X^\top X + \lambda I)^{-1} X^\top Y$$. It comes from setting a slope to zero.
> - $$\lambda$$ keeps the weights small, and makes sure that the inverse exists.
> - On frozen ViT-B/16 vectors, one picture for each class gave 98.0% on ten easy classes.
> - The test shows how good the vectors are. Fine-tuning shows how good the model can become.

## Check yourself

<details><summary>Why does the paper not use fine-tuning everywhere?</summary>

It costs thousands of training steps for each model and each task. The few-shot test needs one run of the frozen model over a few pictures, and one system of equations.

</details>

<details><summary>What would happen with λ = 0 and only 10 pictures of 768 numbers?</summary>

There are more unknowns than pictures, so $$X^\top X$$ has no inverse. Endlessly many layers would fit the ten pictures perfectly. The fine picks the one with the smallest weights that still fits well.

</details>

**Try it yourself.** In the example by hand, which class does the new picture $$(1, 2)$$ get?

<details><summary>Answer</summary>

Class A scores $$1 \times 0.625 + 2 \times (-0.475) = -0.325$$, and class B scores 0.325. So it is class B.

<figure class="fig"><svg viewBox="0 0 700 340" role="img" aria-label="The tiny few-shot example drawn. Two class-0 images at (1, 0) and (2, 1), two class-1 images at (0, 2) and (1, 3). The closed-form weights split the plane along the line where both scores are equal; the new image (1, 2) falls on the class-1 side, with scores -0.325 and 0.325."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="70" y1="290" x2="70" y2="29.599999999999966"/><text class="t-tick" x="70.0" y="308.0" text-anchor="middle">0</text><line class="grid" x1="70" y1="290" x2="330.40000000000003" y2="290"/><text class="t-tick" x="60.0" y="294.0" text-anchor="end">0</text><line class="grid" x1="132" y1="290" x2="132" y2="29.599999999999966"/><text class="t-tick" x="132.0" y="308.0" text-anchor="middle">1</text><line class="grid" x1="70" y1="228" x2="330.40000000000003" y2="228"/><text class="t-tick" x="60.0" y="232.0" text-anchor="end">1</text><line class="grid" x1="194" y1="290" x2="194" y2="29.599999999999966"/><text class="t-tick" x="194.0" y="308.0" text-anchor="middle">2</text><line class="grid" x1="70" y1="166" x2="330.40000000000003" y2="166"/><text class="t-tick" x="60.0" y="170.0" text-anchor="end">2</text><line class="grid" x1="256" y1="290" x2="256" y2="29.599999999999966"/><text class="t-tick" x="256.0" y="308.0" text-anchor="middle">3</text><line class="grid" x1="70" y1="104" x2="330.40000000000003" y2="104"/><text class="t-tick" x="60.0" y="108.0" text-anchor="end">3</text><line class="grid" x1="318" y1="290" x2="318" y2="29.599999999999966"/><text class="t-tick" x="318.0" y="308.0" text-anchor="middle">4</text><line class="grid" x1="70" y1="42" x2="330.40000000000003" y2="42"/><text class="t-tick" x="60.0" y="46.0" text-anchor="end">4</text><line class="key-line" x1="70" y1="290" x2="267.9" y2="29.6"/><text class="t-tick" x="279.5" y="46.0" text-anchor="start">scores equal</text><g class="mark"><title>image (1, 0), class 0</title><rect class="s1 ring" x="124.0" y="282.0" width="16" height="16" rx="1.5"/></g><text class="t-tick" x="144.0" y="282.0" text-anchor="start">(1, 0)</text><g class="mark"><title>image (2, 1), class 0</title><rect class="s1 ring" x="186.0" y="220.0" width="16" height="16" rx="1.5"/></g><text class="t-tick" x="206.0" y="220.0" text-anchor="start">(2, 1)</text><g class="mark"><title>image (0, 2), class 1</title><circle class="s3 ring" cx="70.0" cy="166.0" r="8"/></g><text class="t-tick" x="80.0" y="188.0" text-anchor="start">(0, 2)</text><g class="mark"><title>image (1, 3), class 1</title><circle class="s3 ring" cx="132.0" cy="104.0" r="8"/></g><text class="t-tick" x="144.0" y="96.0" text-anchor="start">(1, 3)</text><circle class="ring" cx="132" cy="166" r="8" style="fill:none;stroke:var(--text-strong);stroke-width:2;stroke-dasharray:3 2"/><text class="t-note" x="132.0" y="152.0" text-anchor="middle">new (1, 2)</text><text class="t-note" x="311.8" y="259.0" text-anchor="end">class 0 side</text><text class="t-note" x="79.3" y="54.4" text-anchor="start">class 1 side</text><rect class="box" x="390.0" y="60.0" width="290.0" height="182.0" rx="10"/><text class="t-title" x="406.0" y="86.0" text-anchor="start">W (from the closed form, λ = 1)</text><text class="t-tick" x="406.0" y="112.0" text-anchor="start">class 0 column:  ( 0.625, −0.475)</text><text class="t-tick" x="406.0" y="132.0" text-anchor="start">class 1 column:  (−0.625,  0.475)</text><text class="t-tick" x="406.0" y="162.0" text-anchor="start">new image x = (1, 2):</text><text class="t-tick" x="406.0" y="182.0" text-anchor="start">score 0 = 0.625 − 0.950 = −0.325</text><text class="t-tick" x="406.0" y="202.0" text-anchor="start">score 1 = −0.625 + 0.950 = 0.325</text><text class="t-note" x="406.0" y="222.0" text-anchor="start">larger score wins: class 1</text><text class="t-tick" x="200.0" y="330.0" text-anchor="middle">feature 1</text><text class="t-tick" x="14.0" y="22.0" text-anchor="start">feature 2</text></svg><figcaption>The tiny example as a picture. The pictures of class A (squares, "class 0" in the drawing) and class B (circles, "class 1") sit on either side of the line where both scores are equal. The new picture (1, 2) lands on the side of class B.</figcaption></figure>

</details>

Next: the race. [ViT against the best convolutional networks of 2020](part-4-results.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [the model from ImageNet-21k](https://huggingface.co/google/vit-base-patch16-224-in21k) · [vit_part3_fewshot.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_fewshot.py)

<figure><img src="/img/papers/vit/part3_fewshot-run.png" alt="Terminal output of vit_part3_fewshot.py: the closed-form example by hand, and the 1, 5 and 10-shot accuracies of frozen ViT-B/16 for three values of lambda and two representations" loading="lazy" /><figcaption>The real output of vit_part3_fewshot.py.</figcaption></figure>
