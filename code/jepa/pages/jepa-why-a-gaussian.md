---
title: "JEPA: Why a Round Gaussian Cloud"
description: "LeJEPA says that embeddings should form a round Gaussian cloud. The two theorems behind this, shown by hand in two dimensions, and their limits."
date: 2027-01-02
tags: [jepa, maths, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 3
motif: graph
accent: "#4fd1a1"
---

Take two clouds of embeddings. Each has 100 labelled points in two dimensions, and each has the same total variance. One cloud is round, the other is stretched. Now train the same linear probe on both, with the same weight decay. On the round cloud the probe keeps 91% of the true weight on average, whatever direction the task has. On the stretched cloud it keeps 95% for one direction and only 50% for another.

Nobody told the encoder which task would come. That is the whole problem of this page. A [collapse](jepa-collapse.md) is easy to call bad. But among all the clouds that did not collapse, is there a best one?

In November 2025, Randall Balestriero and Yann LeCun gave an answer with a proof: the round Gaussian cloud. Their paper is called LeJEPA. The assumptions behind it deserve as much attention as the answer.

> [!TIP] The whole idea in one minute
> - An encoder is trained before anyone knows the task. So we ask which cloud is safest for the **worst** task.
> - For a linear probe, a **round** cloud is safest. Every direction has the same spread, so no task is unlucky.
> - For a probe that averages neighbours, the shape matters too. For straight tasks and tiny neighbourhoods, the round **Gaussian** has the smallest bias.
> - Both results compare clouds while the task is unknown. They do not say that real features are round, or that a round cloud holds anything useful.

## A bet against an unknown task

The encoder $$f_\theta$$ turns each input into an embedding $$s$$ with $$d$$ numbers. Later somebody freezes the encoder and puts a small [probe](jepa-i-jepa.md) on top. The probe may look for dogs, for the weather, or for a crack in a pipe.

The earlier methods in this section chose the shape of the cloud by experience. [VICReg](jepa-vicreg.md) asks for a standard deviation of at least 1 and for no correlation. The [slow teacher](jepa-the-slow-teacher.md) asks for nothing and hopes that the training stays away from the collapse. Neither comes with a reason why its cloud is the best one.

LeJEPA starts from the other end. First find the cloud that serves an unknown task best. Then build a loss that pushes the embeddings towards it. This page is the first half, and [the next one](jepa-sigreg.md) is the second.

> [!DEFINITION] Isotropic
> A cloud is isotropic when it has the same variance in every direction. Its covariance matrix is then a number times the identity matrix. This page says "round" for it. Round is about the spread only: a cube full of points is isotropic too.

## The linear case, by hand

Use two clouds with mean 0. The round one has the variances 1 and 1. The stretched one has the variances 1.9 and 0.1. The sum is 2 for both, so neither cloud wins just by being larger.

{{SK:g3_clouds|The round and the stretched cloud. The task that points along the thin direction gets the weakest signal.}}

A linear probe can fail in two ways. It can be wrong on average, which is **bias**. Or it can jump around when the labels change a little, which is **variance**. The cloud influences both.

### Bias: weight decay eats the thin direction

Our probe makes two things small: the squared errors, added up over all points, and $$\gamma$$ times its squared weights. This is a ridge regression. Say the label is one coordinate of the embedding with the weight 1, plus noise. What does the probe learn on average? Only a part of it:

$$
\text{learned part} = \frac{\mu_j}{\mu_j + \gamma}
$$

Here $$\mu_j$$ is the strength of direction $$j$$ in the data: the number of points times the variance. $$\gamma$$ is the strength of the weight decay. We take 100 points and $$\gamma = 10$$.

| Cloud | Task along | Strength $$\mu_j$$ | Learned part | Lost |
|---|---|---|---|---|
| round | either axis | 100 | 100 / 110 = 0.91 | 0.09 |
| stretched | the long axis | 190 | 190 / 200 = 0.95 | 0.05 |
| stretched | the thin axis | 10 | 10 / 20 = 0.50 | 0.50 |

The stretched cloud is a gamble. If the task happens to lie along the long axis, it even beats the round cloud. If the task lies along the thin axis, half of the signal is gone. We checked these values with 20,000 random sets of labels: the probe learned 0.91, 0.95 and 0.50.

So the honest sentence is this. The round cloud is not better for every task. It is better for the **worst** task. The paper says it with equal care: for a stretched cloud "there always exists a downstream task" with a higher bias.

### Variance: a sheet on a ridge

Now switch the weight decay off. The probe is right on average. But every new set of noisy labels gives slightly different weights. For least squares, the total variance of the weights is

$$
\text{variance of the weights} = \sigma^2 \sum_{j=1}^{d} \frac{1}{\mu_j}
$$

where $$\sigma^2$$ is the variance of the noise in the labels. With $$\sigma = 1$$ the round cloud gives 1/100 + 1/100 = 0.020. The stretched one gives 1/190 + 1/10 = 0.105, which is 5.3 times more. Our simulation gave 0.0200 and 0.1054.

You can see the reason. A linear probe in two dimensions is a flat sheet, and the labelled points hold it up. Points all around hold it well. Points in one narrow row do not.

{{SCENE:jp_g3_probe|The same noise on two clouds. Choose the cloud and watch how far the sheet swings from one set of labels to the next.}}

<details><summary>The proof that equal strengths are best</summary>

Fix the sum of the strengths, $$\mu_1 + \dots + \mu_d = S$$. The function $$1/\mu$$ is convex, so the average of $$1/\mu_j$$ is at least 1 divided by the average of $$\mu_j$$ (Jensen's inequality). This gives

$$
\sum_{j=1}^{d} \frac{1}{\mu_j} \;\ge\; \frac{d^2}{S},
$$

with equality only if all $$\mu_j$$ are equal. For two directions and $$S = 200$$ the bound is 4/200 = 0.020. The round cloud reaches it.

For the ridge, the lost part is largest along the weakest direction: $$\gamma / (\mu_{\min} + \gamma)$$. The weakest direction can never be stronger than the average one. So the worst loss is smallest when all directions are equal.
</details>

> [!PAPER] Balestriero and LeCun (2025), LeJEPA · §3.1 · page 5
> [![Lemma 1 and Lemma 2 of LeJEPA: anisotropy amplifies bias, and anisotropy amplifies variance](/img/jepa/papers/g3-lemmas.png)](/img/jepa/papers/g3-lemmas.png)
>
> **What it says:** a stretched cloud always has some task where the ridge probe is more biased than on a round cloud. Without weight decay, the total variance of the weights "is minimized for" the round one.
>
> **What it means:** the first lemma is about the worst task, the second about the weights. In the lemmas, the symbol λ with an index is a strength of the cloud. The λ without an index is the weight decay. It is not the λ of the JEPA loss.
>
> Look at what is missing. The word Gaussian does not appear. In these two lemmas a ball, a ring and a cube are equally good, if they carry the same information.

The authors also draw it. With 100 training points and a stretched cloud of condition number 20, the variance of their logistic probe rises from 0.0056 to 0.0801.

### What the variance result hides

There is a catch that a quick reader misses. The formula measures how much the **weights** shake. Does the **prediction** shake as much?

On new points from the same cloud, no. The weight of direction $$j$$ shakes with the variance $$1/\mu_j$$, but the points reach only $$\mu_j/100$$ into that direction. The product is 1/100 for every direction, thin or not. So both clouds add an error of 2/100 = 0.020 to the noise. Our simulation gave 0.0200 and 0.0196.

Without weight decay, the stretched cloud therefore predicts just as well on data like the training data. The round cloud helps when you care about the weights, or when new data moves into the thin direction.

With weight decay, it depends on the task. The round cloud has an error of 0.025 for both directions. The stretched one has 0.016 for a task along its long axis and 0.037 for one along its thin axis. Again the round cloud is not the winner, but the safe bet.

## When the probe looks at neighbours

Roundness alone does not pick the Gaussian. For that, the paper turns to probes that are not linear. A neighbour probe answers a question with the average label of all points within a radius $$r$$. A kernel probe does the same with soft weights. (The usual k-NN probe fixes the number of neighbours and not the radius. The theorem is about a fixed radius.)

Such a probe has its own kind of bias. Picture a question in the slope of a bell curve. The crowd is on the left, so the neighbourhood holds more points on the left than on the right. Their average is pulled towards the crowd.

{{SK:g3_pull|A probe that averages neighbours is pulled towards the crowd. A steeper density pulls harder.}}

Let $$\eta(s)$$ be the true average label at the point $$s$$. For a small radius $$r$$ and a smooth $$\eta$$, the pull at a point $$q$$ in $$d$$ dimensions is

$$
\text{bias}(q) \approx \frac{r^2}{d+2}\Big( \nabla\eta(q) \cdot \nabla \log p(q) + \tfrac{1}{2}\Delta\eta(q) \Big)
$$

Here $$p$$ is the density of the cloud. The first part is a dot product of two slopes: how the label changes, and where the crowd is. It counts only if the label changes **towards** the crowd. The second part, $$\Delta\eta$$, is the bend of the task: its second derivatives, added up.

Try it with one dimension, the task $$\eta(s) = s$$, and the question $$q = 1$$. The slope of $$\log p$$ for a Gaussian is $$-q$$, here −1. With $$r = 0.3$$ the formula gives 0.09 / 3 × (−1) = −0.030. We also computed the average of the neighbours on a fine grid, and it is off by −0.0295.

### One number for the whole cloud

Take tasks that are straight, so the bend is zero. We do not know their direction, so let all directions be equally likely. Now square the bias and average it over all tasks and all questions. The unknown direction disappears, and the cloud enters through a single number, the average squared slope of its log density:

$$
J(p) = \int p(s)\, \lVert \nabla \log p(s) \rVert^2 \, ds
$$

Statisticians call it the **Fisher information**. It is large when the density has steep walls and small when it is gentle. So the question "which cloud is best?" becomes "which density with this spread has the gentlest slopes?"

In one dimension with variance 1, the answer can be read from a short list. The Gaussian has $$J = 1$$. The logistic curve, which looks almost the same, has $$J = \pi^2/9 = 1.10$$. The Laplace curve, with its sharp peak, has $$J = 2$$.

No density with variance 1 has less than 1. The reason fits into a few lines.

<details><summary>The proof, in one dimension and in many</summary>

One dimension, mean 0, variance 1. Write $$u(s) = (\log p)'(s)$$ for the slope. Partial integration gives $$\int s\, u\, p\, ds = \int s\, p'\, ds = -1$$. The Cauchy-Schwarz inequality then says $$1 \le \int s^2 p\, ds \cdot \int u^2 p\, ds = 1 \cdot J$$. Equality needs $$u(s) = -s$$, and the density with this slope is the Gaussian.

Many dimensions, step 1. Among all densities with mean 0 and the covariance matrix $$\Sigma$$, the same argument gives $$J(p) \ge \operatorname{tr}(\Sigma^{-1})$$. Equality holds only for the Gaussian.

Step 2. Let the total variance be fixed, $$\operatorname{tr}(\Sigma) = S$$. Then Cauchy-Schwarz gives $$\operatorname{tr}(\Sigma^{-1}) \ge d^2 / S$$, with equality only if all variances are equal.

Together: the smallest $$J$$ belongs to a cloud that is Gaussian and round. The paper does step 2 also for a fixed determinant, a fixed Frobenius norm and a fixed largest variance.
</details>

> [!PAPER] Balestriero and LeCun (2025), LeJEPA · §3.2 · page 6
> [![Theorem 1 of LeJEPA with the integrated square bias of the k-NN probe and of the kernel probe](/img/jepa/papers/g3-theorem1.png)](/img/jepa/papers/g3-theorem1.png)
>
> **What it says:** the squared bias over all questions is a constant times J(p), plus a rest. Under a fixed total spread, "the isotropic Gaussian is the unique minimizer".
>
> **What it means:** ISB is the squared bias of the probe, averaged over questions. In the first line, K is the dimension that we call d, and r₀ is the radius of the neighbourhood. In the second line, h is the width of the kernel. That line is only an upper bound.
>
> Look at the rest in the first line, O(r₀⁴). It is as large as the term in front of it. It holds the bend of the task, and the list of assumptions below shows what that can do. For straight tasks it is gone, and the ranking is clean.

### How small is small?

The theorem is about a radius that goes to zero. We can test what happens before that. For four densities with variance 1 and the task $$\eta(s) = s$$, we computed the squared bias on a fine grid, without sampling. Then we divided it by $$r^4/9$$, so that the theory predicts $$J$$.

{{FIG:g3_knn|Squared bias of a neighbour probe, divided by r⁴/9. Our calculation on a fine grid, no sampling. Lower is better.}}

At $$r = 0.1$$ the theory is good: 0.99 for the Gaussian, 1.09 for the logistic curve, 1.85 for the Laplace curve. At $$r = 0.8$$ the order changes. A flat box now has 0.54 and beats the Gaussian with 0.70.

The box has no finite $$J$$, because its walls are infinitely steep. So the theorem excludes it, and strictly it also excludes the sharp peak of the Laplace curve. But a probe with a wide neighbourhood likes the box. In hundreds of dimensions you may need far more points than you have before the neighbours are truly near. The theorem gives a direction there, not a guarantee.

## The assumptions, one by one

The appendix of the paper lists them. In words:

1. **The cloud has a smooth density.** It needs three bounded derivatives and a finite $$J$$. A cloud on a thin curved surface has no such density.
2. **The task is smooth, and its bend must not matter.** A class label that jumps at a border is not smooth. The paper treats the bend as independent of the cloud, and that is not always true. We built a wavy task that meets the other conditions. There a cloud with two humps beats the Gaussian, 20.1 against 21.4 in the units of the chart.
3. **The questions come from the same cloud** as the labelled points.
4. **The task has no preferred direction.** On average over tasks, its slope is zero and equally large in all directions. This is the "unknown task" in the language of mathematics.
5. **The total spread is fixed.** Without this, a larger cloud would always win.
6. **The neighbourhood shrinks** to zero.

Number 4 carries most of the weight. If you know which directions matter, a stretched cloud can be better. You would give those directions more room. This is a fair point against the theorem, and others have made it.

In November 2026 Das and Chaudhari wrote that such a claim "holds only in the worst case over all downstream tasks". Their title says the rest: LeJEPA features are not isotropic, and should not be. Balestriero himself answered a question on GitHub in the same spirit in April 2026. The theory works "in a pure adversarial way", and "you may never encounter such worst-case tasks".

## What the theorem does not say

**It does not say that a Gaussian cloud is useful.** Number your training images at random and give each one a random Gaussian vector. The cloud is as round as chance allows, and it tells you nothing about a new image. The shape is a condition on the container. What is inside comes from the prediction loss.

**It does not say that the world is Gaussian.** The embedding is a choice of the encoder. An encoder that can bend space can turn almost any density into a Gaussian one. Whether this bending hurts is a question for experiments.

**It does not promise that training arrives there.** The loss sees a batch of a few hundred points, and the encoder is trained through a projector. The page [LeJEPA, tested](jepa-lejepa-tested.md) shows how far the real features stay from the round cloud.

There is also a second road to the Gaussian, and it does not use worst-case tasks. A paper by Klindt, LeCun and Balestriero, at NeurIPS 2026, assumes a world of independent Gaussian factors that all change at the same speed. The embedding has one number for each factor and is round and Gaussian. Then the best predictable embedding recovers the factors, up to a rotation or a mirror image. A curved function of a factor loses, because it is harder to predict.

A short check shows why. In such a world, let a factor keep a correlation of 0.9 from one moment to the next. Its square then keeps only 0.9 × 0.9 = 0.81. The plain factor is easier to predict, so the loss prefers it. The price is again an assumption, this time about the world.

## Summary

- The question is which cloud of embeddings is best **before** the task is known. The theorems answer it for the worst task, or for the average over all directions.
- For a linear probe, **round** is enough. With 100 points and weight decay 10, a round cloud keeps 91% of every task. A stretched one keeps between 50% and 95%.
- The variance result is about the weights. On new points from the same cloud, both clouds add the same error, 0.020, if there is no weight decay.
- For a probe that averages neighbours, the bias on straight tasks grows with the Fisher information $$J(p)$$. With a fixed total spread, the round **Gaussian** has the smallest one.
- That result needs a smooth cloud, a tiny neighbourhood, and a task without a preferred direction or a strong bend. With a wide neighbourhood, a flat box beat the Gaussian in our calculation.
- The theorem describes the container. It says nothing about what the embeddings contain.

We know the target now. Next comes the tool that measures how far a batch is from it: [SIGReg, the test behind LeJEPA](jepa-sigreg.md).

## References

- Randall Balestriero and Yann LeCun (2025). [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544). Version 3, 14 November 2025. Sections 3.1 and 3.2, appendices A and B.
- Richeek Das and Pratik Chaudhari (2026). [LeJEPA Features Are Not Isotropic, and Should Not Be](https://arxiv.org/abs/2611.31216). Preprint, November 2026.
- David Klindt, Yann LeCun and Randall Balestriero (2026). [When Does LeJEPA Learn a World Model?](https://arxiv.org/abs/2605.26379). NeurIPS 2026. Theorem 1.
- Randall Balestriero (April 2026). [Answer in issue 43 of the LeJEPA repository](https://github.com/galilai-group/lejepa/issues/43).
