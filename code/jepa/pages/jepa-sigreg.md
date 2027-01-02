---
title: "SIGReg: Testing a Cloud by Its Shadows"
description: "How SIGReg measures if embeddings form a round Gaussian cloud: random directions, arrows on a circle, three points by hand, and code we checked."
date: 2027-01-02
tags: [jepa, maths, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 3
motif: waves
accent: "#4fd1a1"
---

Here is a cloud that passes every simple test. Its mean is 0, its variance is 1 in both directions, and its two coordinates are not correlated. Each coordinate alone is a perfect bell curve. And still the cloud is not a round Gaussian. It is a big letter X.

The recipe is short. Draw a number from a bell curve and use it for both coordinates. Then flip a coin, and change the sign of the second one if the coin shows heads.

A loss that checks only variance and correlation is happy with the X. It is also happy with a ring. The [page before this one](jepa-why-a-gaussian.md) asked for more: the embeddings should form a round **Gaussian** cloud. So we need a number that is small for such a cloud and grows for others. It must also be cheap, and a network must be able to learn from its gradient.

This number is called **SIGReg**, short for Sketched Isotropic Gaussian Regularization. Balestriero and LeCun introduced it in the LeJEPA paper in November 2025. Our version has fewer than 15 lines, and we will build all of them.

> [!TIP] The whole idea in one minute
> - A cloud in many dimensions is hard to test. Its **shadow** on one line is easy to test.
> - If every shadow is a standard bell curve, the cloud is a round Gaussian. SIGReg looks at a few hundred random shadows and draws new ones at each step.
> - For one shadow, every point becomes an **arrow** on a circle. The average arrow is compared with the one that a bell curve would give.
> - The cost grows only linearly with the batch. The push on a single point has a fixed upper limit.

## One shadow at a time

Hold a lamp far away from a cloud of points and look at the shadow on a line. Every point falls on one number. In symbols, we take a direction $$a$$ of length 1, and the number for the point $$s$$ is the dot product $$a \cdot s$$.

> [!DEFINITION] Slice
> A slice is one random direction, together with the shadow of the whole batch on it. A batch of N embeddings with d numbers each becomes N plain numbers.

A classic theorem makes this useful. In 1936 Cramér and Wold showed that a cloud is fixed completely by the set of all its shadows. So if the shadow is a standard bell curve from **every** direction, the cloud is the round Gaussian with variance 1. Nothing else can hide behind it.

Every direction matters, and the X shows why. From 0° and from 90° its shadow is a perfect bell. From 45° one of its two arms is seen end-on. Half of all points fall on the same spot.

{{SK:g3_slices|The X-shaped cloud from three directions. Only the diagonal one gives it away.}}

Turn the direction yourself. The pancake is the more common case in practice: a cloud that has lost one of its directions.

{{SCENE:jp_g3_shadow|A turning direction, the shadow of the cloud on it, and the bell curve it should have.}}

The paper uses the same X to compare several tests. Its next figure moves the points, and the better tests unfold the X into a round cloud.

> [!PAPER] Balestriero and LeCun (2025), LeJEPA · Figure 5 · page 8
> [![Figure 5 of LeJEPA: an X-shaped density, ten directions on the half circle, the ten shadows, and the value of several test statistics for each direction](/img/jepa/papers/g3-xshape.png)](/img/jepa/papers/g3-xshape.png)
>
> **What it says:** the authors built a density "whose marginals are standard Gaussian and whose covariance is identity". They project it on ten directions. The right picture shows several tests for each direction.
>
> **What it means:** the two coordinates look perfect one by one, and their covariance is perfect too. Yet the cloud is far from Gaussian. You need the directions in between. Follow the stars in the right picture, the Epps-Pulley test. They have two peaks, where one arm stands end-on.

## Arrows on a circle

Now we have $$N$$ numbers, and we want to know if they came from a bell curve. We could compare histograms. But a histogram has hard edges: a point jumps from one bar to the next, and the gradient is zero or undefined. We could compare the mean, the variance and higher powers. But high powers explode, and a finite list of them never fixes the shape.

The **Epps-Pulley** test from 1983 has a smoother idea. It turns every point into an arrow. The original first shifts and scales the points to mean 0 and variance 1. LeJEPA leaves this out, so that a wrong width costs something too.

Draw a circle of radius 1. A point with the value $$x$$ gets an arrow that is turned by the angle $$t \cdot x$$. The number $$t$$ is ours to choose. It says how strongly a point turns its arrow. Then take the average of all arrows.

> [!DEFINITION] Characteristic function
> The characteristic function of a set of numbers gives, for each t, the average arrow. If the points are all in one place, the arrows agree and the average has length 1. If the points are spread out, the arrows point to many sides and mostly cancel each other.

For a standard bell curve, the average arrow is known exactly. It lies on the horizontal axis, because left and right balance. Its length is $$e^{-t^2/2}$$: 1 at $$t = 0$$, 0.61 at $$t = 1$$, 0.14 at $$t = 2$$.

Take three points, −1, 0 and 1, and $$t = 1$$. The arrows are turned by −1, 0 and 1 radian. The up and down parts cancel. The horizontal parts are 0.540, 1 and 0.540, and their average is 0.6935.

{{SK:g3_arrows|Three points become three arrows. Their average is a little longer than the one of a bell curve.}}

The gap is 0.6935 − 0.6065 = 0.0870. For this $$t$$, our three points look slightly too narrow. Other values of $$t$$ ask other questions. A small $$t$$ sees the rough width of the cloud, and a large $$t$$ sees finer details.

{{FIG:g3_curve|The horizontal part of the average arrow for many values of t. Points collapsed at 0 never leave the value 1. Three spread points follow the bell up to about t = 2.}}

## From arrows to one number

We need one number from the whole curve. So we square the gap at each $$t$$, weigh it and add it up:

$$
T = N \int_{-\infty}^{\infty} \Big| \frac{1}{N}\sum_{n=1}^{N} e^{\,i t x_n} - e^{-t^2/2} \Big|^2 \, w(t)\, dt
$$

Read it from the inside. $$x_n$$ is the shadow of point $$n$$. The term $$e^{i t x_n}$$ is its arrow, with the horizontal part $$\cos(t x_n)$$ and the vertical part $$\sin(t x_n)$$. The sum over $$n$$ is the average arrow. Then comes the arrow of the bell.

The bars with the square give the squared distance between the two. The window $$w(t)$$ makes large $$t$$ count less, and $$N$$ in front scales the result with the batch.

For the window, the text of the paper names $$e^{-t^2/\sigma^2}$$ with σ usually 1. Its code uses $$e^{-t^2/2}$$. We follow the code.

> [!PAPER] Balestriero and LeCun (2025), LeJEPA · §4.2.3 · page 9
> [![The Epps-Pulley statistic in the LeJEPA paper, with the empirical characteristic function as a simple average](/img/jepa/papers/g3-ep.png)](/img/jepa/papers/g3-ep.png)
>
> **What it says:** the test "compares in weighted" squared distance the average arrow of the data with the one of the target. The data side is a "simple average of complex exponentials".
>
> **What it means:** ECF is the average arrow of the batch, and CF is the one of the bell curve. An average is the friendliest thing in parallel computing. Each GPU averages its own points, and the GPUs then exchange a few numbers. Nobody needs to sort anything or to compare all pairs of points.

### Three points by hand

The integral becomes a sum over a few values of $$t$$. Take $$t = 0, 1, 2, 3$$ and our three points. Negative $$t$$ gives the same gaps, so we count everything twice.

| $$t$$ | average arrow | bell | gap² | × window |
|---|---|---|---|---|
| 0 | 1.0000 | 1.0000 | 0.0000 | 0.00000 |
| 1 | 0.6935 | 0.6065 | 0.0076 | 0.00459 |
| 2 | 0.0559 | 0.1353 | 0.0063 | 0.00085 |
| 3 | −0.3267 | 0.0111 | 0.1141 | 0.00127 |

Look at the last row. The gap is largest there, but the window makes it almost harmless. The rule for the area under a curve counts the two ends half: 0.00459 + 0.00085 + 0.00127/2 = 0.00608. Twice that, times $$N = 3$$, gives $$T = 0.036$$.

Now let the three points collapse to 0, 0, 0. All arrows agree, and the average arrow is 1 for every $$t$$. The same sum gives $$T = 1.20$$, which is 33 times more. The collapse is expensive.

These four values of $$t$$ are already close. The full integral gives 0.035 and 1.227.

### What is a good value?

Zero is the wrong expectation. Even $$N$$ independent draws from the bell curve have gaps, because they are a sample. The average squared gap at $$t$$ is $$(1 - e^{-t^2})/N$$: larger samples have smaller gaps. The factor $$N$$ in front cancels this. Adding up over all $$t$$ gives the average score of a fair sample, for every batch size:

$$
\int_{-\infty}^{\infty} (1 - e^{-t^2})\, e^{-t^2/2}\, dt = \sqrt{2\pi}\,\big(1 - \tfrac{1}{\sqrt{3}}\big) = 1.06
$$

Single batches scatter around this value. A trained batch can go far below it. Its points then stand more regularly than chance would place them, as our three points do.

For a batch that has collapsed at 0, $$T$$ is about $$0.41 \cdot N$$. With 512 points that is 209. So the scale runs from around 1 for a good batch to hundreds for a collapsed one.

## The code

SIGReg is the average of $$T$$ over many random slices. We wrote this from the formula, in plain PyTorch:

```python
def epps_pulley(x, t_max=3.0, points=17):
    """x: (n, slices), one column for each shadow. Returns one number for each shadow."""
    t = torch.linspace(0, t_max, points)
    bell = torch.exp(-t ** 2 / 2)                       # the average arrow of a Gaussian: it lies on the axis
    angle = x[:, :, None] * t                           # each point turns its arrow by t * x
    right, up = angle.cos().mean(0), angle.sin().mean(0)
    gap = (right - bell) ** 2 + up ** 2                 # squared distance between the two average arrows
    return 2 * len(x) * torch.trapezoid(gap * bell, t, dim=1)    # 2: negative t gives the same gap

def sigreg(z, slices=256):
    a = F.normalize(torch.randn(z.shape[1], slices), dim=0)      # random directions of length 1
    return epps_pulley(z @ a).mean()
```

In the code, `z` is the batch of embeddings. Two choices differ from paper to paper. The listing in the LeJEPA paper uses 17 points from −5 to 5. We use 17 points from 0 to 3 and count them twice, which puts more points where the window is large.

Does it work? We tried it on clouds whose answer we know. Each has 512 points in two dimensions. The last column shows the variance and covariance terms of [VICReg](jepa-vicreg.md) for the same clouds.

| Cloud | SIGReg | VICReg terms |
|---|---|---|
| round Gaussian | 1.08 | 0.30 |
| two lumps | 7.34 | 0.21 |
| X shape | 9.88 | 0.34 |
| ring | 18.91 | 0.15 |
| line | 51.38 | 1.32 |
| Gaussian of half the size | 78.20 | 12.53 |
| one point | 205.85 | 24.75 |

The values are averages over 200 batches. The Gaussian lands at 1.08. Theory gives 1.06 for the integral and 1.05 for our 17 values of $$t$$.

The lumps, the X and the ring are the interesting ones. Their variance is 1 and their correlation is 0, so the VICReg terms see nothing unusual. They even like the ring best. SIGReg puts all three far above the Gaussian.

## What the push does to free points

A test only measures. To see what it does as a loss, we removed the network. We took 512 free points in two dimensions and let the Adam optimizer move them for 3,000 steps. Each step used 64 fresh slices. One run used SIGReg, the other the two VICReg terms.

{{FIG:g3_free|Free points after 3,000 steps, seed 0. Up to 200 of the 512 points are drawn.}}

SIGReg turned the X, the ring and a tiny clump into round clouds. We also measured the kurtosis of the cloud: scale it to covariance 1, take the fourth power of each distance from the middle, and average. A Gaussian in two dimensions has 8. Over three seeds and these three starts it ended between 7.7 and 7.9.

Look closely at the green points, though: they stand in small threads. The sampled shadows fit very well on average, and still this is not a random sample.

The VICReg terms stopped as soon as variance and correlation were right. The X stayed an X, and the ring stayed a ring. The clump split into four small lumps, one in each corner. Its kurtosis is 4.0, far from 8. That is not an error of VICReg. It was asked for two properties, and it delivered two.

One start was harder. From a perfect line, SIGReg reached almost zero as well, but a few points stayed far outside, up to 9.7 from the middle. The kurtosis was between 11.8 and 19.2. The arrow of a far point spins quickly as $$t$$ grows, so its pushes at different $$t$$ point both ways and cancel. The loss hardly feels single outliers.

## How many slices?

There are infinitely many directions and we check 256. Is that enough? The paper has two answers.

The first is smoothness. If the density of the cloud is smooth, neighbouring directions give similar shadows. The checked slices then limit the **average** error of the others. This is no promise for a fixed number like 256.

The second is simpler: draw new directions at every step. A flaw that hides today has a new chance to be seen tomorrow. In an experiment of the paper, 16 fresh directions for each step beat thousands of fixed ones. It is the same trick as with mini-batches.

But more slices do not repair everything. A random slice mixes all $$d$$ coordinates. If 16 of 64 coordinates are dead, nearly every shadow is still a bell, only a little too wide or too narrow. A small batch can miss that, above all if a network has learned to hide it. [The next page](jepa-lejepa-tested.md) measures this, because it became the main point of the critics.

## The bill

For $$N$$ points, $$M$$ slices and 17 values of $$t$$, we turn $$17 \cdot N \cdot M$$ arrows. With $$N = M = 512$$ that is 4.5 million, which is small next to one pass through a vision transformer. Before that, the $$M$$ projections cost $$N \cdot M \cdot d$$ multiplications.

The cost is linear in the batch and in the number of slices. The paper timed it on a 16 GB V100, with 512 slices and 16 values of $$t$$:

| Points | 512 | 2,048 | 8,192 | 32,768 |
|---|---|---|---|---|
| Time | 0.5 ms | 1.4 ms | 6.2 ms | 26.4 ms |

Compare the alternatives. A loss that takes its [negatives](jepa-push-apart-or-balance.md) from the batch compares all pairs, so its cost grows with $$N^2$$. A covariance matrix grows with $$d^2$$.

Memory is the weaker side. The code keeps $$17 \cdot N \cdot M$$ angles for the backward pass. In November 2026 the authors of a rival method measured a heavy case: 2,048 images with 10 views each, and 4,096 slices. SIGReg needed 34 GB, VISReg 2.4 GB, and their own PolarReg 0.14 GB.

The gradient is the strong side. A sine and a cosine never leave the range from −1 to 1. So the push on a single point has a fixed limit: in our version at most 8, for any batch size and any distance. A test with fourth powers has no such limit, and one far point could rule the whole step. (The paper prints the bound $$4\sigma^2/N$$. Its proof leaves out the factor $$N$$ in front of the integral.)

Near a collapse at 0, the push has the opposite problem: it almost vanishes. There all arrows lie along the axis, and a small turn moves their tips up or down, but hardly shorter. The gap to the bell, which is also on the axis, does not feel it. The next page puts numbers on that.

## Summary

- A cloud is a round Gaussian exactly if all its shadows are standard bell curves. SIGReg checks random shadows and averages the result.
- For one shadow, each point becomes an arrow turned by $$t \cdot x$$. The average arrow of a bell curve is $$e^{-t^2/2}$$. The Epps-Pulley number adds up the squared gaps.
- By hand: the points −1, 0, 1 give 0.036, and three collapsed points give 1.20.
- A fair Gaussian sample gives about 1.06 on average, for any batch size. A batch collapsed at 0 gives about 0.41 times its size.
- In our test, SIGReg found the X, the ring and the two lumps. Variance and covariance terms did not. Free points ended as round clouds, except for a few outliers from the line.
- Time and memory are linear in points and slices. The push on a point is limited, so outliers cannot take over. Near a collapse it almost vanishes.

Now we put the test to work: [LeJEPA, tested](jepa-lejepa-tested.md) has the full loss, its results, and what a year of critics found.

## References

- Randall Balestriero and Yann LeCun (2025). [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544). Version 3. Section 4, algorithm 1 and table 6.
- T. W. Epps and Lawrence B. Pulley (1983). [A test for normality based on the empirical characteristic function](https://doi.org/10.1093/biomet/70.3.723). Biometrika 70.
- Harald Cramér and Herman Wold (1936). [Some theorems on distribution functions](https://doi.org/10.1112/jlms/s1-11.4.290). Journal of the London Mathematical Society.
- Richeek Das and Pratik Chaudhari (2026). [LeJEPA Features Are Not Isotropic, and Should Not Be](https://arxiv.org/abs/2611.31216). Preprint, November 2026. The memory comparison.
- Our code: `g3_sigreg_code.py` and `g3_sigreg.py`, plain PyTorch on a CPU.
