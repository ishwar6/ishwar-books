---
title: "VICReg and Barlow Twins: Three Terms Against Collapse"
description: "Variance, invariance, covariance: the VICReg loss worked out by hand on four points, its relative Barlow Twins, and what neither of them can see."
date: 2027-01-02
tags: [jepa, self-supervised-learning, maths]
series: "JEPA, From the Ground Up"
group: 2
motif: blocks
accent: "#4fd1a1"
---

Eight reporters go to many football matches. Each one sends **one number** per match, twice, from two different seats. You pay for two things. The numbers from the two seats must agree, and they must change from match to match. What do you get? Eight times the number of goals.

So you add a third rule: no copying. Now one reports the goals, one the fouls and one the rain, and you learn something.

The eight numbers of an embedding behave just like the reporters. We trained our toy network without the third rule, and all eight numbers told nearly the same story: their effective rank was **1.16 of 8**. With the third rule it was 5.15.

VICReg is these three rules as a loss. It has no negatives, no slow copy and no predictor. You can work out every term by hand, and that is what we do here.

> [!TIP] The whole idea in one minute
> - **Invariance:** two looks at the same thing get nearly the same embedding.
> - **Variance:** each number must keep a standard deviation of at least 1 over the batch. This forbids the point.
> - **Covariance:** two different numbers must not move together. This forbids the line.
> - **Barlow Twins** puts the same wish into one matrix: the correlation between the looks should be the identity matrix.
> - The blind spot: all this looks at pairs of numbers, and only at straight-line relations. A copy in disguise can pass the test.

{{SK:g2_terms|The three rules. The first alone allows collapse, so the two others hold the cloud open.}}

## The setting

Two looks at the same $$N$$ inputs go through an encoder and a [projector](jepa-push-apart-or-balance.md). We get two tables of embeddings, $$S$$ and $$S'$$. Each has $$N$$ rows, one per input, and $$d$$ columns. We write $$s_{ij}$$ for the number in row $$i$$ and column $$j$$.

The paper writes $$Z$$ for these tables, and it calls the projector an *expander*, because it makes the embedding longer. We keep $$z$$ for the latent variable only.

For the hand work we use a batch of four points with two numbers each:

| | number 1 | number 2 |
|---|---|---|
| ball A | 1 | 0.6 |
| ball B | 1 | −0.2 |
| ball C | −1 | 0.2 |
| ball D | −1 | −0.6 |

Both columns have the mean 0. In the second look, every point is shifted by 0.3 in number 1.

## Term 1: invariance

The two looks should agree. This is the squared distance, averaged over the batch:

$$
\text{inv}(S, S') = \frac{1}{N} \sum_{i=1}^{N} \lVert s_i - s'_i \rVert^2
$$

By hand: every pair differs by 0.3 in one number, so the term is $$0.3^2 = 0.09$$.

This term alone allows the [cheat](jepa-collapse.md) from the collapse page: a constant makes it zero.

## Term 2: variance

Each column should keep a spread of at least $$\gamma = 1$$. The price is zero above this line, and it grows below it:

$$
\text{var}(S) = \frac{1}{d} \sum_{j=1}^{d} \max\Bigl(0,\; \gamma - \sqrt{\text{Var}(s_{\cdot j}) + \epsilon}\Bigr)
$$

$$\text{Var}(s_{\cdot j})$$ is the variance of column $$j$$ over the batch. $$\epsilon = 0.0001$$ keeps the root away from zero.

By hand, with the divisor $$N - 1 = 3$$:

- Number 1: the squares are 1, 1, 1, 1, so the variance is 4/3 and the standard deviation is 1.155. This is above 1. Price 0.
- Number 2: the squares are 0.36, 0.04, 0.04, 0.36, so the variance is 0.8/3 = 0.267 and the standard deviation is 0.516. Price $$1 - 0.516 = 0.484$$.

The average over the two columns is **0.242**.

The shape of this term is called a hinge. It does not ask for a spread of exactly 1. A column with the spread 5 is fine.

### Why the root matters

Why not put the variance itself into the hinge? Take two points at $$+\delta$$ and $$-\delta$$. Their variance is $$2\delta^2$$ and their standard deviation is $$\sqrt 2\, \delta$$. Now ask how strongly each one pushes the points apart when $$\delta$$ is small:

$$
\frac{d}{d\delta}\, 2\delta^2 = 4\delta \;\to\; 0, \qquad\qquad \frac{d}{d\delta} \sqrt{2}\,\delta = \sqrt{2}
$$

Near the collapse, the push of the variance fades away, exactly when you need it. The push of the standard deviation stays. (Only at a spread below about 0.01 does $$\epsilon$$ flatten this push too.) The authors call the root "crucial" for this reason.

## Term 3: covariance

Different columns should not move together. Take the covariance matrix of the batch,

$$
C = \frac{1}{N-1} \sum_{i=1}^{N} (s_i - \bar s)(s_i - \bar s)^\top,
$$

where $$\bar s$$ is the mean embedding. The diagonal holds the variances. The term charges for everything **off** the diagonal:

$$
\text{cov}(S) = \frac{1}{d} \sum_{j \ne k} C_{jk}^2
$$

By hand, multiply the two columns row by row: $$0.6 - 0.2 - 0.2 + 0.6 = 0.8$$. Divided by 3, this gives $$C_{12} = 0.267$$. The matrix is symmetric, so the entry appears twice: $$\text{cov} = \frac{1}{2}(0.0711 + 0.0711) = 0.071$$.

## Together

$$
L = \lambda\, \text{inv}(S, S') + \mu\, [\text{var}(S) + \text{var}(S')] + \nu\, [\text{cov}(S) + \text{cov}(S')]
$$

The authors use $$\lambda = \mu = 25$$ and $$\nu = 1$$. (This is the formula of the paper. The released code also takes averages in the first two terms, so the same weights mean something else there.)

A shift changes neither the variance nor the covariance, so the second look has the same values as the first one:

| Term | Value | Weight | Share of the loss |
|---|---|---|---|
| invariance | 0.09 | 25 | 2.25 |
| variance, both looks | 2 × 0.2418 | 25 | 12.09 |
| covariance, both looks | 2 × 0.071 | 1 | 0.14 |
| **sum** | | | **14.48** |

Most of the loss comes from number 2, which is too quiet.

Now give the three batches of the collapse page to the two cloud terms:

| Batch | var | cov | Verdict |
|---|---|---|---|
| square (±1, ±1) | 0 | 0 | healthy |
| line (1, 1), (1, 1), (−1, −1), (−1, −1) | 0 | **1.78** | the copies are found |
| speck, 1,000 times smaller than the square | **0.99** | 0 | the collapse is found |

On that page the spread missed the line and the rank missed the speck. Here each term covers the hole of the other one.

In code the whole loss fits in a few lines. This is the function of our toy:

```python
def vicreg(a, b, lam, mu, nu):                       # a, b: two looks, each batch x d
    def reg(s):
        s = s - s.mean(0)
        c = s.T @ s / (len(s) - 1)                   # covariance matrix, d x d
        off = c - torch.diag(torch.diag(c))          # without the diagonal
        var = F.relu(1 - torch.sqrt(s.var(0) + 1e-4)).mean()
        return var, off.square().sum() / s.size(1)
    (va, ca), (vb, cb) = reg(a), reg(b)
    inv = (a - b).square().sum(1).mean()
    return lam * inv + mu * (va + vb) + nu * (ca + cb)
```

> [!PAPER] Bardes, Ponce and LeCun (2022), VICReg · §1 · page 2
> [![Two branches with an encoder and an expander each. Variance and covariance act inside each branch, and the distance acts between them](/img/jepa/papers/g2-vicreg.png)](/img/jepa/papers/g2-vicreg.png)
>
> **What it says:** the distance $$s$$ connects the two branches. The "variance" term $$v$$ and the covariance term $$c$$ act inside each branch, on a batch.
>
> **What it means:** look at where the arrows go. The two terms against the collapse never compare one branch with the other. Each branch keeps its own cloud alive. So the two branches may have different networks, different sizes, even different kinds of data, such as an image and a text. Methods with a slow copy cannot do this so easily, because the copy must have the same shape.
>
> Watch the letters: here $$s$$ is a distance and $$Z$$ an embedding.

## Remove one term at a time

What does each rule do? Take it away and look. We trained our toy from the [collapse page](jepa-collapse.md) five times for each row. It has 4 hidden numbers of a ball, 32 sensors, embeddings of 8 numbers, and 2,000 steps.

| Loss | Weights | Spread | Effective rank, of 8 | Probe $$R^2$$ (lowest to highest) |
|---|---|---|---|---|
| all terms | 25, 25, 1 | 1.05 | 5.15 | **0.62** (0.51 to 0.71) |
| no covariance | 25, 25, 0 | 1.14 | **1.16** | 0.58 (0.53 to 0.62) |
| no variance | 25, 0, 1 | **0.0003** | 7.22 | 0.00 (−0.02 to 0.02) |
| no invariance | 0, 25, 1 | 1.17 | 7.99 | 0.35 (0.30 to 0.38) |
| weak variance, 2 runs | 25, 1, 1 | **0.0003** | 7.48 | −0.02 (both) |
| weak variance, 3 runs | 25, 1, 1 | 0.30 | **1.04** | 0.24 (0.19 to 0.29) |
| untrained | | 0.16 | 7.41 | 0.19 (0.17 to 0.21) |

{{SCENE:jp_g2_tiles|The covariance matrix of one run during the training. Green towers are the variances, red ones the covariances, drawn without their sign. Switch a term off and watch which towers fall or rise.}}

Three lessons:

- **Variance is the life insurance.** Without it our probe finds nothing, and the covariance term does not help: zero has no covariance either. With a weak variance term, two runs died like this and three became almost a line.
- **Covariance gives the width.** Without it the spread is perfect, and all eight numbers are nearly copies. But look at the last column: the probe hardly suffers. The information hides in seven tiny directions, and [our probe stretches them](jepa-collapse.md). Plain distances would not show it.
- **Invariance gives the meaning.** Without it the cloud has a rank of 7.99, but 81% of its variance is dust.

The authors did the same test on ImageNet, with a large network and 100 epochs:

> [!PAPER] Bardes, Ponce and LeCun (2022), VICReg · Appendix D · page 19, Table 7
> [![Table 7: invariance alone collapses, invariance with covariance collapses, invariance with variance gives 57.5, the full loss with weights 25, 25, 1 gives 68.6](/img/jepa/papers/g2-vicreg-table7.png)](/img/jepa/papers/g2-vicreg-table7.png)
>
> **What it says:** without the variance term the result is "collapse". Without covariance the network learns something, 57.5%. With all three terms and the right weights it reaches 68.6%.
>
> **What it means:** as in our toy, nothing lives without the variance term. The covariance term brings 11 points here, much more than in our toy. Now look at the rows (1, 1, 1), (1, 10, 1) and (10, 1, 1). All three terms are there, and it still collapses. The terms alone are no guarantee, the **weights** matter. Between (5, 5, 1) and (50, 50, 1) the result hardly moves, so there is a wide safe area. You only have to find it.

(The third row of the table says "Inv + Cov" with a weight of 0 for the invariance and 25 for the variance. Name and numbers do not fit together there, so we do not use this row.)

### Why a weak variance term shrinks the cloud

A model with one number shows it. Take $$d = 1$$, with the spread $$s$$. Some part $$\rho$$ of its variance is dust that differs between two looks. Two independent parts of dust make the mean squared distance $$2\rho s^2$$. Below the line, the loss is

$$
L(s) = 2\lambda\rho\, s^2 + 2\mu\,(1 - s)
$$

The first part wants a small cloud, and the second one a large cloud. Set the slope to zero, $$4\lambda\rho\, s - 2\mu = 0$$:

$$
s^* = \min\Bigl(1,\; \frac{\mu}{2\lambda\rho}\Bigr)
$$

With $$\lambda = \mu$$ and $$\rho = 0.5$$ the cloud rests exactly at 1. With $$\rho = 0.8$$ it rests at 0.625, because most of the number is dust. Now make $$\mu$$ ten times smaller than $$\lambda$$, and it rests at 0.0625. The network can lower $$\rho$$ by looking at the ball. But early in the training most of it is dust, and then a weak $$\mu$$ keeps little.

This is our own model, and it explains the shrinking only. With one number there is no covariance, so it cannot say why (1, 1, 1) failed on ImageNet.

## Barlow Twins: one matrix for everything

Barlow Twins appeared two months before VICReg, in March 2021. It is named after the neuroscientist Horace Barlow, who proposed that the brain removes redundancy from its signals.

It calculates one matrix between the two looks. Entry $$(j, k)$$ is the correlation of number $$j$$ in look one with number $$k$$ in look two, over the batch, with centred columns:

$$
\mathcal{C}_{jk} = \frac{\sum_i s_{ij}\, s'_{ik}}{\sqrt{\sum_i s_{ij}^2}\, \sqrt{\sum_i s'^{\,2}_{ik}}}
$$

> [!PAPER] Zbontar et al. (2021), Barlow Twins · §1 · page 1
> [![Two looks, two equal networks, a grey correlation matrix, and the target: a matrix with a black diagonal](/img/jepa/papers/g2-barlow.png)](/img/jepa/papers/g2-barlow.png)
>
> **What it says:** both looks pass the same network. The loss compares the correlation matrix of the outputs with the identity and tries to "make this matrix close to the identity".
>
> **What it means:** the picture on the right is the whole loss. Black diagonal: the looks agree. White elsewhere: no number repeats another one.

The goal is the identity matrix. Ones on the diagonal: each number, after scaling, agrees with itself in the other look. Zeros elsewhere: no straight-line relation between different numbers.

With 2,048 images and 8,192 numbers this goal cannot be reached. Centred tables with 2,048 rows have a rank of at most 2,047. The same holds for VICReg. Both losses pull towards a goal, and do not arrive.

$$
L_{BT} = \sum_j (1 - \mathcal{C}_{jj})^2 + \lambda \sum_{j \ne k} \mathcal{C}_{jk}^2
$$

with $$\lambda = 0.005$$ in the paper. By hand, with two identical looks:

| Batch | $$\mathcal{C}_{11}, \mathcal{C}_{22}$$ | $$\mathcal{C}_{12}$$ | Loss |
|---|---|---|---|
| square | 1, 1 | 0 | 0 |
| line | 1, 1 | 1 | 0.005 × 2 = 0.01 |
| our ball batch | 1, 1 | 0.447 | 0.005 × 2 × 0.2 = 0.002 |
| speck | 1, 1 | 0 | **0**, on paper |

The price of 0.01 for a pair of copies looks like nothing. But the real embedding has 8,192 numbers, so there are 67 million pairs. If all numbers were copies, the second term would be 335,503.

And the speck? A correlation has no size. Shrink both looks by the same factor, and the loss stays the same. So nothing in this formula holds the spread at 1, as VICReg's hinge does.

What about the exact point? A constant has no correlation at all: it is 0 divided by 0. The released code divides with a batch normalisation, which adds a tiny number below. Then a constant counts as correlation 0 and costs 1 for each number. So the point is expensive, and the size of the cloud is free. What counts is how well two looks agree, **compared with** the differences between inputs.

| | VICReg | Barlow Twins |
|---|---|---|
| Against the point | variance hinge | a constant cannot have correlation 1 |
| Size of the cloud | held near 1 or above | free |
| Against copies | covariance inside each look | correlation across the looks |
| Weights to tune | three, in fact two ratios | one |
| ResNet-50 and ResNet-101 as branches (100 epochs) | 68.1% | 65.3% |

## What the authors measured

All numbers are ImageNet with a ResNet-50, as the VICReg paper lists them. The linear classifier sits on the encoder, and the projector is gone:

| Method | Top-1 |
|---|---|
| SimCLR | 69.3% |
| Barlow Twins | 73.2% |
| VICReg, 1,000 epochs | 73.2% (mean of three runs) |
| BYOL | 74.3% |
| SwAV, without and with many small crops | 71.8% and 75.3% |
| with labels | 76.5% |

So the clean loss does not win the race. It reaches the group of the best of 2021 with fewer tricks, and the authors say "on par".

It has its own hunger. The projector must be **wide**. With 256 numbers in all its layers VICReg got 55.9%, with 8,192 it got 68.6% (100 epochs). Later work by Garrido and co-authors kept the hidden layers wide and changed only the output. They got 65.0% with 256 numbers, and 68.1% with 1,024 or 8,192. So most of the width is needed **inside**.

The batch matters less: 67.3% with 128 images, and 68.6% with 2,048. For this the authors tuned the learning rate for each size.

The terms also help other methods. SimSiam without batch normalisation in the projector and predictor fell to 35.1%. With the variance term added it came back to 67.3%.

## What second moments cannot see

Variance and covariance are **second moments**: averages of products of two numbers. How much can hide from them? Take three points:

$$
(-1, 1), \quad (0, -2), \quad (1, 1)
$$

Both columns have the mean 0. The spreads are 1 and 1.73, so the variance term is 0. The covariance is $$(-1 \cdot 1 + 0 \cdot (-2) + 1 \cdot 1)/2 = 0$$, so the covariance term is 0 as well. If the two looks agree, VICReg gives full marks.

But number 2 is $$3u^2 - 2$$, where $$u$$ is number 1. It holds **no** new information. It is a copy in disguise.

{{SK:g2_blind|Covariance asks one question only: is there a straight-line relation?}}

A wide projector makes such disguises easy, because it can calculate squares and products of a few numbers. So the matrix behind the projector can look good, while the encoder in front of it uses few directions.

Should one worry? Nobody has shown that this hurts in every case. Yet it is a clear hole. There are two ways to close it. One can test more than pairs, or one can name the **whole** shape that the cloud should have. The second way leads to LeJEPA, and to the question why this shape is a [Gaussian](jepa-why-a-gaussian.md).

## Summary

- VICReg has three terms: two looks agree, each number keeps a spread of 1, and no two numbers are correlated. The weights are 25, 25 and 1.
- In our toy, no variance means total collapse, and no covariance means eight near copies (rank 1.16). No invariance means a full cloud that is mostly dust.
- On ImageNet the authors report collapse without variance, 57.5% without covariance, and 68.6% with all.
- The terms need the right weights. With (1, 1, 1) the real network collapsed too.
- The standard deviation pushes near zero, and the variance does not. That is why the root is there.
- Barlow Twins asks for a correlation matrix equal to the identity, with one weight.
- Both see only variances and straight-line relations. A number that is the square of another one can pass.

There is one more way to stay alive, and it is the strangest. It adds no term at all, and its loss would love to collapse. [The next page](jepa-the-slow-teacher.md) asks why it does not.

## References

- A. Bardes, J. Ponce, Y. LeCun, [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906), 2021, ICLR 2022.
- J. Zbontar, L. Jing, I. Misra, Y. LeCun, S. Deny, [Barlow Twins: Self-Supervised Learning via Redundancy Reduction](https://arxiv.org/abs/2103.03230), 2021.
- Q. Garrido, Y. Chen, A. Bardes, L. Najman, Y. LeCun, [On the Duality between Contrastive and Non-Contrastive Self-Supervised Learning](https://arxiv.org/abs/2206.02574), 2022, ICLR 2023.
- Our scripts: `code/jepa/g2_toy.py` and `code/jepa/g2_hand.py`.
