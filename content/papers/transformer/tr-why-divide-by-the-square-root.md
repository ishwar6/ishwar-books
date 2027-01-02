---
title: "Why Divide by the Square Root?"
description: "Long vectors give scores that lie far apart. Then the softmax becomes all or nothing, and learning slows down. The argument of the paper, derived step by step and measured."
part: 3.2
covers: "§3.2.1, footnote 4"
date: 2026-10-18
tags: [transformer, attention, multi-head-attention, nlp, deep-learning]
---

Turn the heating up a little and the room gets a little warmer. Now imagine a dial that knows only "off" and "full". You cannot find the right setting by small steps, because a small step does nothing.

[Attention](part-3-attention.md) has such a dial. It scores a query against each key with a dot product, and a softmax turns the scores into weights. If one score is much larger than the others, its weight is almost 1 and the rest are almost 0. The paper prevents this with one small division, by $$\sqrt{d_k}$$, where $$d_k$$ is the length of the query and key vectors. This page shows where that number comes from, and why the authors wanted dot products at all.

## Dot product or additive attention {§3.2.1}

> [!PAPER] · §3.2.1
> [![The paragraph that compares additive attention and dot-product attention, with additive attention [2], except for the scaling factor and much faster and more space-efficient in practice highlighted](/img/papers/transformer/p3-additive.png)](/img/papers/transformer/p3-additive.png)
>
> **What it says:** the two common kinds of attention are "additive attention [2]" and dot-product attention. Dot-product attention is the same as theirs "except for the scaling factor". It is "much faster and more space-efficient in practice", because it uses "highly optimized matrix multiplication code".
>
> **What it means:**
>
> Reference [2] is [Bahdanau attention](tr-the-first-attention.md) of 2015. It scores a query against a key with a small neural network. Each vector goes through a matrix, the two are added, and tanh and one more dot product give the score. That is a good score, but each pair of tokens needs its own trip through the network.
>
> The dot product needs no network. All scores come out of one matrix product, $$Q K^\top$$. Graphics cards are built for exactly this operation, so it runs fast and needs no extra memory for hidden layers. The authors chose the cheaper score and fixed its one weakness with the scale factor.

## Why divide by the square root of d_k {§3.2.1}

> [!PAPER] · §3.2.1
> [![The paragraph about large values of dk, with additive attention outperforms, dot products grow large in magnitude and extremely small gradients highlighted](/img/papers/transformer/p3-scale-why.png)](/img/papers/transformer/p3-scale-why.png)
>
> **What it says:** for small $$d_k$$ the two kinds of attention perform alike, but "additive attention outperforms" unscaled dot-product attention for large $$d_k$$. The authors suspect that the "dot products grow large in magnitude", which pushes the softmax into regions with "extremely small gradients". So they scale the dot products by $$1/\sqrt{d_k}$$.
>
> **What it means:**
>
> Large scores usually also lie far apart. Three equal scores of 1,000 would still share the weight. When the scores differ by much, one weight goes to almost 1 and the others to almost 0. The choice is no longer soft. Think of a thermostat that only knows "off" and "full power". You cannot tune it by a small step, because a small step changes nothing.
>
> This is the problem with gradients. Training computes how the loss would change if a weight changed a little. When the softmax is almost at 0 or 1, a small change of a score hardly moves the shares. So very little signal goes back to the matrices that make the queries and keys, and they learn slowly. The values can still learn.
>
> Note the word "suspect". The authors give a reason that fits the facts, and a footnote backs it with a short calculation. It is an argument, not a proof.

> [!DEFINITION] Gradient
> How much the output of a function changes when one input changes by a tiny amount. Training uses gradients to decide which way to move each weight. A gradient close to zero means "a small change here does almost nothing", so that weight hardly moves.

> [!PAPER] · Footnote 4
> [![Footnote 4 of the paper, with mean 0 and variance 1 and has mean 0 and variance dk highlighted](/img/papers/transformer/p3-footnote.png)](/img/papers/transformer/p3-footnote.png)
>
> **What it says:** "assume that the components of $$q$$ and $$k$$ are independent random variables with mean 0 and variance 1. Then their dot product, $$q \cdot k = \sum_{i=1}^{d_k} q_i k_i$$, has mean 0 and variance $$d_k$$."
>
> **What it means:**
>
> A dot product is a sum of $$d_k$$ small products. Each product $$q_i k_i$$ is random, sometimes positive and sometimes negative, with variance 1. When you add up independent random numbers, their variances add up. So the sum of 64 of them has variance 64, and a typical size of $$\sqrt{64} = 8$$.
>
> Now the fix is clear. Divide by $$\sqrt{d_k}$$, and the typical size goes back to 1, whatever $$d_k$$ is. The scale factor is not a tuned number. It is exactly the number that cancels the growth.

> [!DEFINITION] Variance and standard deviation
> The **variance** measures how far random values spread around their mean: the average of the squared distances from the mean. The **standard deviation** (std) is its square root, in the same units as the values. For a variance of 64, the std is 8.

The equation behind the footnote, with its assumption:

$$
\operatorname{Var}(q \cdot k) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = d_k \quad\Rightarrow\quad \operatorname{Var}\!\left( \frac{q \cdot k}{\sqrt{d_k}} \right) = \frac{d_k}{d_k} = 1
$$

Read it: the variance of the dot product is the sum of the variances of its $$d_k$$ terms. This holds when the terms are independent. Each term has variance 1: its mean is $$E[q_i]\,E[k_i] = 0$$, so its variance is $$E[q_i^2 k_i^2] = E[q_i^2]\,E[k_i^2] = 1 \times 1 = 1$$. Here $$E$$ means "the average over many draws". Dividing a random number by $$c$$ divides its variance by $$c^2$$, so dividing by $$\sqrt{d_k}$$ divides the variance by $$d_k$$.

A tiny check by hand with $$d_k = 4$$: let each number be +1 or −1, with equal chances. Then each of the four products is also +1 or −1.

Of the 16 equally likely cases, 1 gives −4, 4 give −2, 6 give 0, 4 give 2 and 1 gives 4. The variance is $$(1 \times 16 + 4 \times 4 + 4 \times 4 + 1 \times 16)/16 = 4$$, so the typical size is $$\sqrt{4} = 2$$.

Our script drew 100,000 random pairs for four sizes, from the normal distribution:

```text
== 2. dot products of random vectors (mean 0, variance 1), 100,000 pairs each
d_k=   4  mean +0.003  variance     3.99  std   2.00  scaled std 0.999
d_k=  16  mean +0.012  variance    15.92  std   3.99  scaled std 0.997
d_k=  64  mean -0.034  variance    64.01  std   8.00  scaled std 1.000
d_k= 512  mean -0.077  variance   514.16  std  22.68  scaled std 1.002
```

The variance follows $$d_k$$, as the footnote says, and the scaled std stays at 1.00.

Next, what does this do to the softmax? We need its gradient. Let $$w_i$$ be the weight of key $$i$$ and $$s_j$$ the score of key $$j$$.

Write $$w_i = e^{s_i}/Z$$, where $$Z$$ is the sum of all $$e^{s_j}$$. A change of $$s_i$$ moves the top and the bottom of this fraction, and the quotient rule gives $$(e^{s_i} Z - e^{s_i} e^{s_i})/Z^2 = w_i - w_i^2$$. A change of another score $$s_j$$ moves only the bottom, which gives $$-e^{s_i} e^{s_j}/Z^2$$. So the derivative of the softmax is:

$$
\frac{\partial w_i}{\partial s_i} = w_i (1 - w_i), \qquad \frac{\partial w_i}{\partial s_j} = -w_i w_j \quad (i \ne j)
$$

Read the left formula: a small change of a score moves its own weight by $$w_i(1 - w_i)$$ times that change. The right one says that the other weights shrink in return. Put in numbers. For $$w_i = 0.5$$, the derivative is $$0.5 \times 0.5 = 0.25$$, the largest possible value. For $$w_i = 0.9999$$, it is $$0.9999 \times 0.0001 = 0.0001$$. A weight that is almost 1 or almost 0 hardly moves, so it hardly learns.

We took one random query and ten random keys, and computed the weights with and without the scale. We also took the largest entry of the table of all these derivatives (the **Jacobian**).

```text
== softmax over 10 keys, one query, d_k = 64 (same random draw, scaled and not scaled)
unscaled64  scores range [-15.8, +9.5]  top weight 0.8407  largest gradient entry 0.1339
scaled64    scores range [-2.0, +1.2]  top weight 0.2484  largest gradient entry 0.1867
== softmax over 10 keys, one query, d_k = 512 (same random draw, scaled and not scaled)
unscaled512 scores range [-60.1, +46.0]  top weight 1.0000  largest gradient entry 0.0000
scaled512   scores range [-2.7, +2.0]  top weight 0.5176  largest gradient entry 0.2497
```

With $$d_k = 512$$ and no scale, the scores spread from $$-60$$ to $$+46$$. The softmax puts a weight of 1.0000 on one key, and every gradient entry rounds to 0.0000. An attention head in this state hardly learns. With the scale, the same vectors give a top weight of 0.52 and a gradient entry of 0.25, the largest a softmax allows. This is a toy with random vectors, not a trained model, but it shows the effect the paper describes.

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="Weight of the best of ten keys for random vectors of 512 numbers. Without the scale it is 1.00, and the slope is 0. With the scale it is 0.52, and the slope is 0.25."><text class="sk-t sk-b" x="300" y="28" font-size="22" text-anchor="middle">the weight of the best key</text><text class="sk-t sk-b" x="14" y="94" font-size="21" text-anchor="start">no scale</text><path class="sk-fbad" d="M136 56L504 56Q510 56 510 62L510 110Q510 116 504 116L136 116Q130 116 130 110L130 62Q130 56 136 56Z"/><path class="sk-lbad sk-hatch" d="M133.2 58.8 C133.2 58.8, 133.2 58.8, 133.2 58.8 M133.2 58.8 C133.2 58.8, 133.2 58.8, 133.2 58.8 M131.1 74.6 C137.9 69.2, 140.8 66.3, 146.6 58.7 M132 73.1 C136.4 69.7, 139.8 66.4, 144.3 59 M133.8 88.1 C143.2 78, 152 65.6, 157.3 60 M132.2 87.1 C138.5 78.6, 146 70.8, 156.7 59.2 M131.3 99.3 C144.2 88.6, 157.1 75, 167.2 57.5 M132.3 100.5 C143.5 87.5, 154.5 76.9, 168.7 58.8 M133.8 112.1 C144 99.8, 152.4 87.7, 180 60.8 M134.4 112.4 C151.2 94.9, 168.8 74.5, 180.4 59.9 M146.2 111.8 C157.4 99.1, 170.9 85.5, 190.7 58.3 M145.9 113.1 C161.3 94.2, 177.2 76.6, 192.9 59.6 M157.9 112.7 C170.3 95.1, 184.5 77.3, 204.1 57.4 M157.5 113.8 C169.1 100.3, 179.1 87.7, 204 58 M169.4 114 C176.6 101.7, 190.3 90, 214.8 61.4 M168.2 112.8 C181 99.5, 191.4 85.9, 216.6 60.3 M182.2 112.9 C190.8 100.1, 202.2 87.6, 228.4 58.2 M180.6 112.9 C198.2 94.1, 213.7 74.7, 229.2 58.9 M191.1 113.4 C209.1 99.4, 219.5 81, 238.6 57.5 M193.7 112.5 C204.5 100.7, 214.4 88.6, 241.1 59.3 M203.1 112.8 C219.9 95.3, 237 76.6, 253 57.3 M205.6 113.3 C221 95.4, 236 77.9, 251.6 60 M215.6 111.1 C235.4 92.4, 253.8 71.9, 264.4 60.7 M216.5 112.7 C234.2 91.4, 254.4 71.4, 264.2 59 M228.7 114 C239.9 101.1, 253 90.1, 278.2 58 M228.3 113.8 C245.5 93.2, 263.9 74.4, 276.1 58.7 M240.3 115.7 C256.4 95.9, 274.4 77.1, 288.7 61 M241.5 113.8 C249.9 101.8, 261.7 90.6, 287.2 59.7 M252.6 111.7 C272.2 92.7, 289.5 70.2, 299.8 60.4 M252.7 113.3 C266.7 98.4, 278.8 83.4, 299.3 60 M264.2 112.4 C277.1 100.9, 289.5 85, 311 59 M265.7 112.5 C280 95.9, 296 78.6, 311.8 59.1 M275.9 111.4 C290.3 97.8, 307 79.4, 325.9 60.5 M276.2 112.2 C289.4 99.3, 301.9 83.6, 324.2 59.9 M286.5 113.4 C306.9 92, 321.8 74.8, 336.2 59.2 M288.2 112.4 C300.6 100.6, 310.9 87.6, 336.9 59.6 M300.5 114.1 C315 94, 331.8 75.5, 349.6 57.8 M300.4 114 C314.3 96.6, 327.6 81.8, 348.5 59.7 M310.4 114.5 C323.6 101.5, 338.7 84, 361.3 57.3 M311.5 113.4 C325 98.7, 337.2 84.9, 359.5 58.6 M324.9 111.6 C342.8 93.9, 358.2 73.8, 370.3 58.8 M324.9 114.4 C339.8 94.6, 357.1 77, 371.8 58.6 M334.4 111.8 C347.5 102.5, 356.9 88.1, 383.7 57.2 M335.1 113.1 C347.9 100.7, 359 88, 382.5 58.3 M348.1 112.9 C358 100.9, 371.1 84.5, 393.3 60 M348.3 114.2 C364.3 92, 382.4 74.4, 394.4 58.9 M359 113.6 C370.7 104.9, 377.9 93.3, 408.8 60.4 M360.2 112.3 C374.6 96.8, 389.8 79.3, 406.9 57.9 M372.1 112.3 C383.7 103.3, 393.3 90.1, 419 59.4 M371.5 114.2 C386.2 96.5, 400.4 78.8, 418.3 58.9 M382.3 113.3 C395.9 102.1, 405.6 87.9, 431.8 57.1 M382.9 114 C400.7 94.4, 417.5 74.5, 431.1 59.4 M395.2 111.6 C407.8 98, 423.8 81.9, 441.3 57.2 M395.2 112.7 C410.4 96.8, 425.5 78.5, 442.5 59.7 M408.6 111.9 C419.9 102, 429.3 88.5, 455 57.1 M407.1 113.1 C420.9 97.7, 435.4 81.8, 455.8 59.7 M419.5 114.6 C430.2 97.6, 444.1 84.6, 467.5 58.7 M420.6 113.9 C434.3 95.8, 449.6 80.3, 468 59.8 M433.5 111.1 C442.3 101, 455.1 86.1, 477.4 56.5 M432 113.6 C442.7 100.9, 454.9 87.9, 478.8 58.3 M441.1 113.8 C461.3 95, 481.6 72.6, 491.2 61.5 M443.7 113.7 C462.4 91.3, 480.2 71.1, 490.6 58.9 M456.5 113.3 C473.2 95.4, 487.2 78.5, 503.3 60.1 M455.7 113.5 C470.3 93.1, 488.7 73.9, 503 58.4 M467.9 112.2 C479.8 101.3, 490.7 85.4, 507.3 67.5 M467.5 113.9 C479.5 100.4, 491.3 85, 506.9 66.8 M481.1 113.1 C484.8 102.3, 495 97.5, 505.6 80.7 M480.4 113 C488 104.8, 494.6 95.7, 506.7 81.2 M491 112.9 C498.4 105.9, 501.7 98.1, 506.4 93 M492.2 112.3 C496.5 108.5, 499.9 101.7, 508.5 94.6 M503.7 112.8 C504.5 111.7, 507 110.3, 507 108.6 M503.2 113.1 C504.3 112.3, 505 110.8, 507.1 108.8"/><path class="sk-lbad" d="M136.6 57.2 C209.2 53.7, 284.3 54.2, 503.8 56.8 M135.9 55.4 C272.8 54.3, 408.7 55.3, 504.2 55.3 M504 56 C509.8 54.1, 510 56.7, 510.9 60.5 M503.8 56.4 C506.8 57.2, 508.8 58.7, 511.1 63.4 M510.3 60.1 C508.7 74, 510 85.4, 508 112 M510.3 62.3 C510.2 73, 509.4 82.2, 509 109.9 M510 110 C510.7 112, 506.6 118.1, 502.8 115.7 M511.1 108.5 C511.3 114.3, 507.7 116.1, 503.9 118 M503.1 116.2 C361.1 115.1, 217.4 116.2, 137.3 117.1 M504.4 116.6 C402.5 115.9, 299.7 115.6, 136 116 M136 116 C134.1 115.9, 132 111.9, 131.5 108.1 M134.3 114.4 C132.9 117.3, 129.9 114.9, 128.6 108.8 M128.6 108.5 C129.9 96.7, 130.7 81.2, 130.8 63.8 M130.2 109.5 C129.9 96.2, 129.2 83.3, 129.9 61.2 M130 62 C131.1 55.8, 133.6 55.1, 134.6 55.9 M131.2 62.9 C131.4 56.1, 131.1 54.4, 136 55.5 M136 56 C136 56, 136 56, 136 56 M136 56 C136 56, 136 56, 136 56"/><text class="sk-t sk-b" x="524" y="94" font-size="20" text-anchor="start">1.00</text><text class="sk-t sk-cbad" x="130" y="144" font-size="20" text-anchor="start">slope 0.00: stuck</text><text class="sk-t sk-b" x="14" y="212" font-size="21" text-anchor="start">÷ √512</text><path class="sk-f3" d="M136 174L321.6 174Q327.6 174 327.6 180L327.6 228Q327.6 234 321.6 234L136 234Q130 234 130 228L130 180Q130 174 136 174Z"/><path class="sk-l3 sk-hatch" d="M133.2 176.8 C133.2 176.8, 133.2 176.8, 133.2 176.8 M133.2 176.8 C133.2 176.8, 133.2 176.8, 133.2 176.8 M131.9 191.2 C138.5 186.9, 140.1 182.3, 144.5 179.1 M132.8 191.7 C137.3 185.2, 141.9 180.6, 145.4 178.1 M134.7 204.6 C137.3 200.2, 145.1 193.8, 158.8 178.2 M132.3 205.3 C138.6 197.4, 145.9 189.7, 157.1 176.2 M133.3 218.3 C143.2 207.7, 151 198.5, 167.5 176.2 M133.7 216.8 C140.5 208.5, 149.6 198.6, 168.1 176 M132.1 232.2 C152 209.8, 170.7 189.3, 181.7 175.5 M133.8 230.4 C147.2 218, 159.1 201, 179.7 176.5 M146.4 232.5 C157.3 219.4, 164.9 209.3, 193.9 177.3 M144.8 230.4 C161.6 213.3, 179.3 194.8, 193 176.8 M159.3 231.1 C173.2 215.4, 187.2 201.8, 202.7 178.7 M156.9 231.3 C168.6 217.5, 180.7 202.9, 205.7 177.6 M170.8 231.5 C178.2 218.7, 187.5 206.2, 216.3 176.2 M168.1 231.7 C180.5 218.2, 190.8 206.6, 216.7 177.5 M181.4 232.6 C198.3 210.8, 213.9 189.5, 227.2 177.2 M181.8 232.5 C197.4 214.4, 212.8 193.7, 227.9 178 M193.8 230.7 C213.5 210.6, 230 192.5, 238.8 176.2 M194 230.8 C209.3 213.5, 225.3 194.3, 240.7 176.7 M203.2 232.4 C224.1 211.9, 242.2 188, 253.2 175.4 M204.3 230.7 C220.9 213.4, 236.4 195.5, 251.5 177 M216.5 229.7 C234.3 213.1, 250 193.2, 266.3 174.8 M217.6 231.8 C227.3 219, 239.3 204, 264.5 177.6 M230.4 229.7 C245.7 210.4, 261.4 193.8, 274.4 177.7 M228.8 231.6 C244.4 215.2, 257.1 197.3, 275.7 176.1 M242.2 229.9 C255.3 216.5, 268.6 198.1, 287.1 177 M241.2 232.1 C251.5 219.1, 264.6 205.7, 288.4 176.2 M252 231 C271 210.3, 289.7 190.1, 301.7 179.3 M252.1 231.8 C263.4 220.6, 273.5 208.4, 299.1 177.6 M266.6 230 C283.4 210.9, 299.6 189.3, 312.1 177.6 M263.8 232.1 C274.4 219.8, 284.5 209.4, 312.5 177.7 M275.1 232.6 C295 215.7, 308.1 195.5, 323.4 175.2 M277.4 232.1 C292.7 211.8, 309.7 193.7, 325 177.2 M290.3 229 C299.6 216.6, 311.2 205.7, 332.4 182.7 M289.7 230.2 C301.8 215.2, 315.6 202.3, 330.7 183.9 M300.4 232.5 C306.3 221.9, 317 214.5, 330.6 195.1 M299.4 231.7 C306.8 225, 312.2 217.5, 330.1 195.4 M313.1 229.5 C316.8 224.9, 324.9 218.4, 330.5 207.8 M311.3 231.9 C317.4 224.7, 322.5 219, 331.7 209.5 M325 231.2 C325.4 229.3, 327.8 225.4, 330.7 224.9 M324.2 231.4 C325.3 229.6, 327.5 227.6, 330.5 223.6"/><path class="sk-l3" d="M134.4 173.6 C171.8 178.2, 210.7 177.2, 319.5 176.1 M136.6 173.6 C175 174.7, 215.1 175.1, 320.7 174.6 M321.6 174 C324 175.5, 328.2 177.1, 329.3 180.8 M319.7 173.9 C327.3 173.6, 328 173.7, 329.6 179.9 M328.5 179.2 C325.4 192.2, 328.1 209.8, 326.7 230 M327.6 180.6 C326.8 195.9, 328.6 212, 328.3 228.2 M327.6 228 C327.9 231.2, 327.7 236, 320.6 233 M328.5 226.7 C328.5 230.5, 324.6 232.2, 320.8 234.7 M321.5 236.1 C276.5 231.9, 234.7 232, 138.2 232.3 M320.9 235 C258.5 234.1, 193.4 234, 136.3 234.2 M136 234 C130.8 234.4, 131.9 231, 129.2 229.5 M136.6 232.5 C133.8 233.7, 131.8 232.5, 131.5 227.2 M130.9 228.8 C131.2 219.2, 130 205.8, 131.6 178.4 M129.4 228.8 C131.2 213.9, 130.3 199.1, 129 181 M130 180 C132 175, 131.2 174.5, 138.2 173.3 M132.1 179.5 C131.1 176.8, 132.8 172.7, 137.9 173.9 M136 174 C136 174, 136 174, 136 174 M136 174 C136 174, 136 174, 136 174"/><text class="sk-t sk-b" x="341.6" y="212" font-size="20" text-anchor="start">0.52</text><text class="sk-t sk-c3" x="130" y="262" font-size="20" text-anchor="start">slope 0.25: it can learn</text></svg><figcaption>In short: the same random vectors of 512 numbers, with and without the division. The bar is the weight of the best of ten keys.</figcaption></figure>

> [!TIP] Try it yourself
> The vectors now have 256 numbers. What is the typical size of a raw score? What do you divide by?
>
> <details><summary>Show the answer</summary>
>
> The variance is 256, so the typical size is $$\sqrt{256} = 16$$. You divide by 16.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **A dot product is fast,** because all the scores come from one matrix product. Its weakness is its size for long vectors.
> - **The variance of a dot product grows like $$d_k$$.** So a typical score of random vectors is about $$\sqrt{d_k}$$: 8 for 64 numbers.
> - **Scores that lie far apart make the softmax all or nothing.** Its slope is $$w(1-w)$$, which is almost 0 at both ends.
> - **Dividing by $$\sqrt{d_k}$$** brings the typical score back to 1, for any length.

## Check yourself

<details><summary>Why not divide by <i>d</i><sub>k</sub> itself?</summary>

Then the typical score would be $$1/\sqrt{d_k}$$, which is very small for long vectors. All weights would be almost equal, and attention could not focus.

</details>

<details><summary>The scores (2, 0) give the weights 0.881 and 0.119. What is the slope of the first weight? And for the scores (16, 0)?</summary>

$$0.881 \times 0.119 = 0.105$$. For (16, 0) the weight is 0.9999999, and the slope is about 0.0000001. The same choice, but almost no learning.

</details>

<details><summary>Does the footnote prove that this is why unscaled attention works less well?</summary>

No. It shows that the scores grow. That this hurts training is what the authors "suspect".

</details>

**Next:** one set of weights is one way to read a sentence, so the paper [reads it eight ways at once](tr-multi-head-attention.md).

## The paper and the code

`tx_part3.py` draws the random vectors and measures the softmax.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.2.1 · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

