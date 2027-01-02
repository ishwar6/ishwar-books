---
title: "Representation Collapse: Perfect Loss, Nothing Learned"
description: "Why a model that predicts its own embeddings can cheat with a constant, how this looks in a real run, and five measures that show it or miss it."
date: 2027-01-02
tags: [jepa, self-supervised-learning, maths]
series: "JEPA, From the Ground Up"
group: 2
motif: waves
accent: "#4fd1a1"
---

We trained a small network to give the same embedding to two looks at the same ball. The loss fell from 0.36 to less than 0.00001. You would be proud of this curve.

Then we asked a linear probe what the embeddings know about the ball. A network with **random** weights had scored 0.19 out of 1. Ours scored **0.00**. After two thousand training steps with an almost perfect loss, the probe found less than in a network that had learned nothing.

The network had found a cheap trick. It says nearly the same thing to every input. Two looks at the same ball agree, because everything agrees with everything.

> [!TIP] The whole idea in one minute
> - A model that makes both the guess **and** the target, and only has to make them agree, gets a perfect loss with a constant. This is **collapse**.
> - There are two kinds. **Total** collapse: all embeddings are one point. **Dimensional** collapse: they fill only a few of the $$d$$ directions.
> - The loss cannot warn you. Zero can mean "solved" or "dead".
> - So we measure the cloud of embeddings. The spread finds the point, a rank finds the line. Each of them misses something.
> - Use at least two measures and a probe.

## The cheat

A model that predicts pixels cannot cheat like this. The pixels are given, and nobody can change them. A [JEPA](jepa-predict-the-meaning.md) compares two things that it makes itself: the guess $$\hat s_y = g_\phi(f_\theta(x))$$ and the target embedding $$s_y$$. Suppose the encoder is a constant, $$f(x) = c$$ for every input, and the predictor passes it on. Then

$$
D(\hat s_y, s_y) = \lVert c - c \rVert^2 = 0
$$

for every pair in the world. No other solution has a lower loss. This is not a local trap next to the goal. As long as agreement is all that the loss asks for, it **is** a global minimum.

{{SK:g2_cheat|One answer for everything. The loss only asks whether two embeddings agree.}}

> [!DEFINITION] Collapse
> The encoder gives the same embedding, or nearly the same, to all inputs. In the language of [energy](jepa-energy.md): the landscape is flat, and every answer fits every question.

> [!DEFINITION] Dimensional collapse
> The embeddings differ, but they use only some of their $$d$$ directions. Example: 128 numbers of which 127 always repeat the first one.

The second kind is the sneaky one. A quick look at a few numbers finds nothing wrong.

> [!PAPER] Jing et al. (2022), Understanding Dimensional Collapse in Contrastive Self-supervised Learning · §3 · page 3
> [![A sphere on which all arrows end in one point, and a sphere on which they fill a thin disc](/img/jepa/papers/g2-two-collapses.png)](/img/jepa/papers/g2-two-collapses.png)
>
> **What it says:** in complete collapse all vectors shrink to one point. In dimensional collapse they "only span a lower dimensional space".
>
> **What it means:** the authors trained SimCLR, a method that pushes different images apart. For such a loss the point is an expensive answer. Yet they found that several of the 128 directions of the embedding had dropped to zero. So a method that works against the first kind can still suffer from the second.
>
> In this paper $$z$$ is an embedding. On our pages $$z$$ is only the latent variable, and embeddings are $$s$$.

## It looks fine first

The 2006 tutorial has a lovely small experiment. Two little networks must learn the curve $$y = x^2$$. The energy is the distance between their outputs, $$E(x, y) = \lVert G_1(x) - G_2(y) \rVert_1$$. Training only lowers the energy of the true pairs. Within 9 epochs, the authors report, the surface goes flat.

We rebuilt it: two networks with 10 hidden units, 200 points and five seeds. Then we asked a fair question at each stage. For a given $$x$$, which $$y$$ has the lowest energy, and how far is it from $$x^2$$? The mean distance is our **curve error**.

| Epoch | Energy of the true pairs | Energy of all pairs | Curve error |
|---|---|---|---|
| 0 | 4.58 | 4.51 | 0.865 |
| 5 | 0.069 | 0.329 | 0.045 |
| 300 | 0.025 | 0.141 | 0.033 |
| 700 | 0.024 | 0.077 | 0.084 |
| 1,500 | 0.014 | 0.024 | **0.258** |

In the last row, the curve error of the five seeds lies between 0.09 and 0.40.

Read the last column slowly. After 5 epochs the model knew the curve. But the loss went on falling, and somewhere after epoch 300 the answers turned bad. The third column tells why: the energy of **all** pairs, right and wrong, sinks as well. At the end the whole surface lies near 0.02, and small bumps decide where its lowest point is.

{{FIG:g2_flat|Our run, mean of five seeds. The red line only lowers the energy of true pairs. The green one also pushes the strongest wrong answer up.}}

The second line in the chart uses a loss from the same tutorial. For each $$x$$ take the wrong answer $$\bar y$$ with the lowest energy, and push it up until it reaches the margin $$m = 1$$. "Wrong" must mean clearly wrong: we search among 20 values that are at least 0.3 away from the true one.

$$
L = E(x, y)^2 + \max\bigl(0,\; m - E(x, \bar y)\bigr)^2
$$

By hand: a true pair with the energy 0.2 and a wrong one with 0.4 give $$0.04 + 0.36 = 0.40$$. Almost the whole loss now comes from the wrong answer. With this loss the curve error ends at 0.002 for every seed. That is as good as our grid of possible answers allows.

> [!PAPER] LeCun et al. (2006), A Tutorial on Energy-Based Learning · §5.1 · page 25
> [![Four energy surfaces during training: the surface gets flatter and flatter](/img/jepa/papers/g2-flat-2006.png)](/img/jepa/papers/g2-flat-2006.png)
>
> **What it says:** the surface at the start and after 3, 6 and 9 epochs. "Clearly the energy is collapsing to a flat surface." Nothing stops the two networks from ignoring their inputs and giving identical outputs.
>
> **What it means:** this is the danger of every JEPA, drawn in 2006, in a toy with one number in and one number out. Our version took longer to go flat. The start, the step size and the optimiser differ, so only the direction counts.

## Our toy for the next pages

To see both kinds of collapse we use a slightly larger toy, and we keep it for the next three pages. A ball has **4 hidden numbers**, for its place and its speed. 32 sensors look at it. Each look also picks up 16 other numbers that are new every time: light, dust, shadows. They are twice as strong as the ball. Two looks at the same ball are a pair.

The encoder is a small network that turns 32 sensor values into an embedding of 8 numbers. Here is the core of the run:

```python
for step in range(2000):
    ball = torch.randn(256, 4)             # the hidden truth: never shown to the network
    a, b = net(look(ball)), net(look(ball))  # two looks, different dust
    loss = (a - b).square().sum(1).mean()    # "agree!", and nothing else
    opt.zero_grad(); loss.backward(); opt.step()
```

At the end a linear probe tries to read the 4 hidden numbers from the embedding of new balls. Its score is $$R^2$$: 1 is perfect, and 0 is no better than always guessing the average. The probe first stretches every direction of the cloud to the same size. So a cloud is not punished for being small, only for being empty.

{{SCENE:jp_g2_cloud|Real snapshots of this toy, with embeddings of 3 numbers so that you can see them. Blue and green are two looks at one ball. Compare the three losses.}}

In the first run the cloud shrinks to a point. In the second we ask each number to keep its spread. The network obeys, and makes the three numbers nearly copies of each other, some with the sign turned: almost a line. Only the third loss, which also forbids copies, keeps a cloud with a volume. This is [VICReg](jepa-vicreg.md), and its page explains the terms.

## Five ways to look at the cloud

The loss is blind, so we need gauges. Collect the embeddings of many inputs as rows of a matrix $$S$$ with $$N$$ rows and $$d$$ columns, and subtract the mean of each column. Use these batches of four points in two dimensions for the hand work:

- **square:** (1, 1), (1, −1), (−1, 1), (−1, −1)
- **line:** (1, 1), (1, 1), (−1, −1), (−1, −1)
- **speck:** the square, one thousand times smaller

### 1. The spread

The standard deviation of each of the $$d$$ numbers, and then the average over them:

$$
\text{std}_j = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N} (s_{ij} - \bar s_j)^2}
$$

For the square, each column holds 1, 1, −1, −1. The sum of squares is 4, so std = $$\sqrt{4/3}$$ = 1.15. For the line it is the same 1.15. For the speck it is 0.00115.

The spread catches the total collapse. It does not see that the line is a line.

### 2. The effective rank

The singular values $$\sigma_1 \ge \sigma_2 \ge \dots$$ of $$S$$ are the sizes of the cloud along its own main directions. Divide them by their sum to get shares $$p_k$$. Then ask: to how many **equal** directions does this correspond? The entropy answers it:

$$
\text{RankMe} = \exp\Bigl(-\sum_{k} p_k \ln p_k\Bigr), \qquad p_k = \frac{\sigma_k}{\sum_j \sigma_j} + \epsilon
$$

> [!DEFINITION] Effective rank
> A smooth count of the directions that a cloud really uses. It is 1 for a line and $$d$$ for a cloud with the same size in all $$d$$ directions. There are several formulas for it. **RankMe** is the one above.

$$\epsilon$$ is a tiny number that protects the logarithm. By hand:

| Batch | Singular values | Shares | RankMe |
|---|---|---|---|
| square | 2, 2 | ½, ½ | $$e^{\ln 2}$$ = 2 |
| line | 2.83, 0 | 1, 0 | $$e^0$$ = 1 |
| speck | 0.002, 0.002 | ½, ½ | **2** |
| square, stretched to (±1.5, ±0.5) | 3, 1 | ¾, ¼ | 1.75 |

The rank finds the line. But it gives the speck full marks. The shares do not know the size: a cloud that shrinks keeps its shape. (At a spread of exactly zero there are no shares at all. So look at the spread first.)

{{SK:g2_batches|The three batches and two measures. Each one has its blind spot.}}

The authors of RankMe warn about a second limit: compare only runs of the **same method** with it, not one method with another.

### 3. Participation ratio

The same idea without a logarithm. With $$\lambda_k = \sigma_k^2 / N$$, the variances along the main directions:

$$
\text{PR} = \frac{\bigl(\sum_k \lambda_k\bigr)^2}{\sum_k \lambda_k^2}
$$

The stretched square has $$\lambda \propto 9, 1$$, so $$\text{PR} = 100/82 = 1.22$$. RankMe said 1.75. Both are "the effective rank" in some paper, so look up the formula before you compare two numbers.

### 4. LiDAR

A direction can be wide because of the dust. LiDAR asks for directions that separate **different** inputs and stay quiet for two looks at the **same** input. It needs two covariance matrices. $$\Sigma_b$$ measures between the averages of the inputs. $$\Sigma_w$$ measures within the looks at one input, plus a tiny number on its diagonal.

$$
\Sigma_{\text{lidar}} = \Sigma_w^{-1/2}\, \Sigma_b\, \Sigma_w^{-1/2}
$$

Then apply the formula of RankMe to the eigenvalues of this matrix. By hand, with two directions that do not mix: both have the variance 1 between inputs. The first has 0.01 within, and the second has 1, so it is half dust. The ratios are 100 and 1, the shares 0.990 and 0.010, and LiDAR gives **1.06**. RankMe works with the sizes $$\sqrt{1.01}$$ and $$\sqrt{2}$$ of the whole cloud, and gives 1.97. LiDAR says "one useful direction", RankMe says "two".

### 5. The slope of the spectrum

Sort the eigenvalues of the covariance matrix and ask how fast they fall. Often they follow a power law, $$\lambda_j \propto j^{-\alpha}$$. The values 1, ½, ⅓, ¼ have $$\alpha = 1$$. Equal values have $$\alpha = 0$$, and a collapse to few directions gives a large $$\alpha$$. Work by Agrawal and co-authors, known as α-ReQ, connects good features to an $$\alpha$$ near 1. A warning comes from the authors of RankMe: on collapsed embeddings the spectrum does not follow a power law, so the slope means little there.

## All gauges on the same runs

Now the test. One untrained network and five ways to train it, with five seeds each and 2,000 steps. The gauges are means over the seeds, on 4,000 new balls. The probe learns on one half of them and is scored on the other. The rows in the middle use tricks from the next pages.

| Run | Loss | Spread | RankMe | PR | LiDAR | α | Probe $$R^2$$ |
|---|---|---|---|---|---|---|---|
| untrained | 0.36 | 0.16 | 7.41 | 4.87 | 7.17 | 1.1 | 0.19 |
| agree only | **0.00** | 0.0003 | 7.22 | 4.67 | **7.94** | 1.3 | **0.00** |
| agree, keep the spread | 0.95 | 1.14 | 1.16 | 1.00 | 1.70 | 6.0 | 0.58 |
| all terms of VICReg | 4.02 | 1.05 | 5.15 | 4.54 | 5.19 | 4.5 | 0.62 |
| VICReg, but pairs need not agree | 0.12 | 1.17 | **7.99** | **7.90** | 5.38 | 0.2 | 0.35 |
| predictor and slow copy | 0.59 | 3.23 | 5.82 | 3.01 | 6.26 | 3.0 | **0.94** |

Each gauge alone would have fooled us:

- **Loss** picks the dead network. (The losses of different rows are different formulas, so you may not compare them at all.)
- **Spread** is happy with the third row, where eight numbers are almost copies of one.
- **RankMe** and **PR** give their best mark to the fifth row. Its cloud has full rank, but 81% of the variance is dust: it differs between two looks at the same ball.
- **LiDAR** gives its best mark to the dead network. Its rank counts how **even** the ratios are, and not how large. In the dead network all eight are equally poor: the largest is 0.4. In the VICReg row it is 770.
- **α** is closest to 1 for the untrained and the dead network.

A low rank is no proof that the information is gone. In the third row, more than 99.9% of the variance lies in one direction, and this direction alone gives the probe only 0.25. But the seven tiny ones still hold information, and with them the probe reaches 0.58. Our probe stretches them and can read them. Plain distances would not show them.

Together the gauges work. Spread says that somebody is alive. Rank says that more than one direction is used. The probe says whether any of it is about the ball. Only the probe needs the hidden truth, and that is why people want the others.

Do not read the table as a race between methods. It is one toy, and we tuned nothing.

## A falling loss does not tell you

One more look at the last row, over time. Between step 400 and step 2,000 its loss went **up**, from 0.14 to 0.59. The probe did not mind: 0.93, then 0.94. The embeddings grew, and larger embeddings have larger distances.

So for these models the curve of the loss can be read in no direction:

| Loss | Embeddings | Seen in our toy |
|---|---|---|
| falls to 0 | dead | agree only |
| falls | get worse | the curve $$y = x^2$$, after epoch 300 |
| rises | stay good | predictor and slow copy |

Somebody who trains a large JEPA for weeks wants to know on day three whether it goes well. Can the gauges help there?

The first question: can a gauge **rank trained models**? The authors of LiDAR tested it on I-JEPA, on ImageNet, with many settings. They report Kendall's τ between the ranking by gauge and the ranking by a linear probe, where 1 means the same order. For the student network and a grid of settings, RankMe reached 0.58, RankMe on augmented images 0.75, and LiDAR 0.82. With randomly drawn settings the picture changed: RankMe on augmented images reached 0.90 and LiDAR 0.84. So these are useful gauges, and none of them wins always.

The second question: can a gauge **raise an alarm during one run**? Here the news is worse. The same authors saw that the rank of I-JEPA "inflates early on in training, only to rapidly diminish", and the best features come far from its highest point.

A preprint of November 2026 trained LeJEPA models on synthetic images. In nine of ten seeds the networks suddenly lost part of what they knew. The loss kept falling, and most of the eleven label-free signals kept improving.

## What to watch in practice

1. **The spread of each number.** It costs nothing, so log it from the first step. Scale the embeddings to length 1 as well: then a healthy spread is near $$1/\sqrt d$$, and far below it is total collapse.
2. **One effective rank.** Watch its course within one run, and not its value across methods.
3. **A small probe**, every now and then, on labels that you have. Nothing replaces it.
4. **An untrained copy as a baseline.** If your probe is below it, the training made this knowledge harder to read.

## Summary

- A model that makes its own targets, and only has to agree with them, can get a perfect loss with a constant. In our toy the loss fell below 0.00001 and the probe fell from 0.19 to 0.00.
- Total collapse is one point. Dimensional collapse is a cloud that uses only a few directions.
- It can look good first. Our energy model knew the curve after 5 epochs and had lost it after 1,500, with a lower loss.
- The spread finds the point and misses the line. RankMe finds the line and misses the speck. LiDAR also uses two looks at one input, and it misses the speck too.
- There are several formulas called "effective rank". For the same cloud they gave 1.75 and 1.22.
- The loss of a healthy run may rise. Read spread, rank and a probe together.

We know the disease and how to measure it. [The next page](jepa-push-apart-or-balance.md) looks at the first cures: push the others away, or balance the answers.

## References

- Y. LeCun, S. Chopra, R. Hadsell, M. Ranzato, F. J. Huang, [A Tutorial on Energy-Based Learning](https://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf), 2006. Section 5.1.
- L. Jing, P. Vincent, Y. LeCun, Y. Tian, [Understanding Dimensional Collapse in Contrastive Self-supervised Learning](https://arxiv.org/abs/2110.09348), 2022.
- Q. Garrido, R. Balestriero, L. Najman, Y. LeCun, [RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank](https://arxiv.org/abs/2210.02885), 2023.
- V. Thilak et al., [LiDAR: Sensing Linear Probing Performance in Joint Embedding SSL Architectures](https://arxiv.org/abs/2312.04000), 2023.
- N. Kakati, [Improving Signals, Declining Encoder: A Known-Answer Test of Label-Free Monitoring in Self-Supervised Learning](https://arxiv.org/abs/2610.35766), November 2026.
- Our scripts: `code/jepa/g2_energy.py` and `code/jepa/g2_toy.py`.
