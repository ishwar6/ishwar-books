---
title: "Why Predicting Pixels Gives a Blur, and Who Disagrees"
description: "Squared error makes a network answer with the average of all futures. The proof, a small experiment, and the honest reply of the image generators."
date: 2027-01-02
tags: [jepa, maths, computer-vision]
series: "JEPA, From the Ground Up"
group: 1
motif: waves
accent: "#4fd1a1"
---

A ball rolls towards a small stone. It will jump to the left or to the right, and nobody can say which. Call left −1 and right +1.

We trained a small network on this game, with squared error, and asked where the ball will be. In all three runs its average answer was **0.00**: straight through the stone. Then we looked at 20,000 simulated balls. Not one of them was near 0.

The network is not broken. It found the best possible answer to the question that we asked. This page shows why, and what it has to do with blurry pictures. Then it lets the other side speak, because the usual version of this argument is out of date.

> [!TIP] The whole idea in one minute
> A network that must give **one** answer under squared error gives the **average** of all possible answers. If these differ, the average of many sharp pictures is a blurred picture.
>
> JEPA reacts by not predicting pixels at all. Image generators react in another way: they do not give one answer, they **draw** one of the possible ones, usually step by step. That works, so "pixels always give a blur" is false today. A better argument remains: many details are not worth the effort.

{{SK:fork|In short: the two real futures are left and right. The best single guess under squared error is the place between them, where the ball never goes.}}

## The best single guess is the average

Let $$y$$ be the truth, which varies, and let $$c$$ be our one guess. Write $$\mu$$ for the average of $$y$$. We want the $$c$$ that makes the mean squared error small:

$$
\begin{aligned}
\mathbb E\,\lVert y - c\rVert^2
&= \mathbb E\,\lVert (y-\mu) + (\mu-c)\rVert^2 \\[2pt]
&= \mathbb E\,\lVert y-\mu\rVert^2 + 2(\mu-c)^\top\underbrace{\mathbb E[\,y-\mu\,]}_{=\,0} + \lVert \mu-c\rVert^2 \\[2pt]
&= \underbrace{\mathrm{Var}(y)}_{\text{not in our hands}} + \underbrace{\lVert \mu-c\rVert^2}_{\text{0 when } c\,=\,\mu}
\end{aligned}
$$

$$\mathbb E$$ means the average over all cases. The first line only adds and subtracts $$\mu$$. The middle term of the second line is zero, because the distances above and below an average cancel.

In the last line, only one term contains $$c$$. So the best guess is $$c = \mu$$, and what is left is the variance. For a picture, $$\mathrm{Var}(y)$$ is the sum of the variances of all its pixels. That is the whole proof. If the network sees a context $$x$$, the same holds for each $$x$$, and its best answer is the average of $$y$$ given $$x$$.

**By hand.** Left and right are equally likely, so the average is 0.

| Guess | Error if left | Error if right | Mean |
|---|---|---|---|
| −1 | 0 | 2² = 4 | 2 |
| 0 | 1 | 1 | **1** |
| +1 | 4 | 0 | 2 |

To say "left" is right half of the time, and squared error likes it less than an answer that is never right. Try other chances yourself.

{{SCENE:jp_g1_guess|Move the chance and the guess. The bars show both errors for your guess, and the sum shows them with your numbers. Squared error is smallest at the average. Absolute error is smallest at the more likely side.}}

## Absolute error gives the median, and the ball can vanish

What if we do not square? Take the mean of $$|y - c|$$. Move the guess a little to the right, by $$\delta$$, without jumping over a truth. Every truth at $$c$$ or on its left gets further away by $$\delta$$. Every truth on the right gets closer by $$\delta$$:

$$
\text{change of the error} = \delta\,\big(P(y \le c) - P(y > c)\big)
$$

So it pays to move right as long as more than half of the truths lie on the right. The same holds for the left. At the best place, neither side has more than half, and that is the **median**.

If the ball goes right in 70% of the cases, the average is $$0.7 \times 1 + 0.3 \times (-1) = 0.4$$. The median is 1, the likely side. That is a place where the ball really goes, so it looks better. But now the network never mentions the left side.

And with pictures something strange happens. Take a row of 10 pixels. The ball is a white pixel (1) on black (0), and each of the 10 places is equally likely. Each pixel has its own guess:

| The picture that we answer | Squared error, sum | Absolute error, sum |
|---|---|---|
| every pixel at 0.1, a grey smear | 0.9² + 9 × 0.1² = **0.90** | 0.9 + 9 × 0.1 = 1.80 |
| all black, no ball | 1² = 1.00 | 1 = **1.00** |

Squared error smears the ball over all places. Absolute error removes it, because each single pixel is black in 9 of 10 cases. Notice that the average of two **pictures** is not a ball in the middle. It is two pale balls. The ball in the middle appears when you average **positions**.

LeCun's own group had described this problem in 2015, when it tried to predict the next frames of a video.

> [!PAPER] Mathieu, Couprie and LeCun (2015), Deep multi-scale video prediction beyond mean square error · Section 2 · page 3
> [![A paragraph about blurry predictions: if a pixel has two equally likely values, their average minimises the squared error even if that average has a very low probability](/img/jepa/papers/g1-two-modes.png)](/img/jepa/papers/g1-two-modes.png)
>
> **What it says:** When a pixel has two equally likely values, squared error is smallest at the value between them, "even if $$v_{avg}$$ has very low probability". With absolute error the effect is smaller but still there.
>
> **What it means:**
>
> This is our ball, for one pixel. The blur gets worse when you look further into the future, because then more different things can happen.
>
> The paper did not conclude that pixels are hopeless. It changed the loss and trained against a second network that tries to recognise false pictures (a GAN). So in 2015, one of the authors of the blur argument was also working on a cure for it.

## Run it: three learners and one stone

We gave the game to three learners. Two of them give one guess, with squared and with absolute error. The third is a small **diffusion model**, the method behind most image generators. We return to it below.

In the first world the ball goes right in 50% of the cases, in the second one in 70%. Each ball also wobbles by 0.05. The input of the networks is pure noise, because nothing before the stone tells the side. This is the output for one of three seeds:

```text
     world seed         learner mean answer sq. error abs. error right side in between
       0.5    0   squared error        0.00      1.00       1.00      69.4%     100.0%
       0.5    0  absolute error       -0.23      1.05       1.00       0.0%      99.8%
       0.5    0       diffusion       -0.02      2.02       1.05      49.1%       0.6%
       0.7    0   squared error        0.40      0.84       0.84     100.0%     100.0%
       0.7    0  absolute error        0.97      1.17       0.62     100.0%       0.0%
       0.7    0       diffusion        0.37      1.71       0.90      68.6%       0.4%
```

The last column says how many answers lie between −0.5 and 0.5, where none of our test balls went. Read the rows like this:

- **Squared error** says 0.00 and 0.40, the two averages. All its answers lie in the forbidden zone. (The 69.4% only says that many of them are a tiny bit above 0.)
- **Absolute error** says 0.97 in the second world, the median. In the fair world it has no favourite. Every guess between the two sides costs nearly the same, and the three runs ended at three different places.
- **Diffusion** sends 49% of its answers to the right in the first world and 69% in the second. At most 0.64% of its answers are in the forbidden zone, over all six runs.

Now look at the column "sq. error". The diffusion model is the only one that finds both sides, and it has about **twice** the error of the blurred guess. That is no accident. Draw an answer $$y'$$ from the same world as the truth, but independently of it. Then two variances add up:

$$
\mathbb E\,(y - y')^2 = \mathrm{Var}(y) + \mathrm{Var}(y') = 2\,\mathrm{Var}(y)
$$

So a low error does not mean a good picture. In 2017, Blau and Michaeli [proved a general limit](https://arxiv.org/abs/1711.06077). Take a method that is as good as it can be. It can only lower its error by making its images, as a group, look less real. For squared error they also found the price of perfect realism: never more than this factor of two.

## The honest answer of the generators

Here is how diffusion escapes. It takes the clean data, adds noise from a bell curve, and trains a network to say which noise was added:

$$
L = \mathbb E_{t,\,y,\,\epsilon}\,\big\lVert \epsilon - \epsilon_\theta\big(\underbrace{\sqrt{\bar\alpha_t}\;y + \sqrt{1-\bar\alpha_t}\;\epsilon}_{y_t,\ \text{the noisy data}},\ t\big)\big\rVert^2
$$

$$\epsilon$$ is the noise, and $$t$$ says how much of it there is. $$\bar\alpha_t$$ is the share of the data that is left: near 1 is clean, near 0 is only noise. The network is $$\epsilon_\theta$$.

Look at the loss. It is **squared error again**. So by our proof this network also learns an average. Why is there no blur?

Because it is never asked for the final answer in one step. It learns the average noise in a noisy point. The noisy point is a known mix of clean data and noise. So this also gives the average of the possible clean points:

$$
\mathbb E[\,y \mid y_t\,] = \frac{y_t - \sqrt{1-\bar\alpha_t}\;\mathbb E[\,\epsilon \mid y_t\,]}{\sqrt{\bar\alpha_t}}
$$

For our fair ball, without the wobble, you can calculate this average. Compare the two bell curves around $$+\sqrt{\bar\alpha_t}$$ and $$-\sqrt{\bar\alpha_t}$$ at the point $$y_t$$. Their ratio is $$e^{2u}$$, and the average of +1 and −1 with these weights is

$$
\mathbb E[\,y \mid y_t\,] = \frac{e^{2u}-1}{e^{2u}+1} = \tanh u, \qquad u = \frac{\sqrt{\bar\alpha_t}\; y_t}{1-\bar\alpha_t}
$$

The function tanh turns any number into one between −1 and 1. Take three moments:

| Moment | $$\bar\alpha_t$$ | $$y_t$$ | Average of the possible clean points |
|---|---|---|---|
| pure noise | 0 | 0.5 | tanh(0) = 0, the blur |
| half way | 0.5 | 0.5 | tanh(0.707) = 0.61, leans to the right |
| almost clean | 0.9 | 0.9 | tanh(8.54) = 1.00, it has chosen |

Each step combines the current point with the current average, and all steps but the last add a little new noise. Small accidents tip the point to one side. From there the average itself lies on that side, and it gets harder and harder to turn back. So the choice that an average cannot make is made by chance, bit by bit.

The chance is what counts, not the number of steps. [Consistency models](https://arxiv.org/abs/2303.01469) turn random noise into a picture in a single step.

{{SCENE:jp_g1_blur|One of our runs, 20,000 answers, in the world where 70% go right. Green at the back: where the simulated balls go. In front: the answers. One guess puts everything on one spot, drawn as one bar. The diffusion model starts as a violet hill of noise and splits into the two right places, in the right shares.}}

So the sentence "generative models in pixel space give blurry pictures" mixes two things. One guess with squared error blurs wherever the future is open. A good model that draws samples does not have to.

DIAMOND, a diffusion model of Atari games, shows both in one figure. With a single step, the boxer whose moves nobody can predict gets blurred. With three steps the same boxer is sharp.

Its agent trains inside these predicted images. The authors report a mean score of 1.46 over 26 games, after 100,000 actions in each. On this scale 0 is random play and 1 is a human player. The agent beat the human on 11 of the games.

The price is time. In a robot test of the [V-JEPA 2 paper](https://arxiv.org/abs/2506.09985), planning with a video diffusion model (Cosmos, 7 billion weights) took 4 minutes for one action. The JEPA needed 16 seconds, with ten times as many samples. This compares two whole systems, not only pixels with embeddings. And it is the JEPA team's own comparison.

## The stronger argument: wasted effort

Blur is the old argument. The newer one asks where a pixel loss spends its effort. Two researchers, one of them LeCun, tested this on photos.

> [!PAPER] Balestriero and LeCun (2024), Learning by Reconstruction Produces Uninformative Features For Perception · abstract · page 1
> [![Part of the abstract: with the subspace that holds 90 percent of the pixel variance a classifier reaches 45 percent, and with a subspace that holds only 20 percent of the variance it reaches 55 percent](/img/jepa/papers/g1-top-and-bottom.png)](/img/jepa/papers/g1-top-and-bottom.png)
>
> **What it says:** Keep the part of the images with 90% of the pixel variance, and a classifier reaches 45%. Keep "the bottom subspace instead", with only 20% of the variance, and it reaches 55%.
>
> **What it means:**
>
> Think of a photo as a large soft shape plus a thin layer of edges and texture. The soft part holds nearly all the brightness changes, so a pixel loss cares mostly about it. The thin layer hardly moves the loss, but it tells a cat from a dog. (The two parts of this test overlap a little, so 90% and 20% do not add up to 100%.)
>
> So a network that rebuilds pixels learns the soft part first and the useful part last. The authors use this to explain why such models need very long training. It is a test with TinyImageNet and a small network, so the two numbers are an example, not a law.

{{SK:effort|In short: the large part of the picture pays most of the pixel loss and says less about the object. The small part pays little and says more.}}

Others had seen this before. In 2018 the [CPC paper](https://arxiv.org/abs/1807.03748) wrote that models which rebuild every detail "waste capacity". An image holds thousands of bits, it said, and the name of its class only 10, if there are 1,024 classes.

## What JEPA does in this place

Use the proof once more, but now let the target be an embedding $$s_y$$. V-JEPA 2 takes absolute error and so the median, but the idea is the same. The best possible predictor gives the average of $$s_y$$. The error that remains is

$$
\min_{g}\ \mathbb E\,\lVert s_y - g(s_x)\rVert^2 = \mathbb E\big[\mathrm{Var}(s_y \mid s_x)\big]
$$

Before, the variance was not in our hands. Now it is, because the encoder decides what $$s_y$$ contains. Take the fair world. Say the encoder reports three facts about the ball after the stone: its distance from it, its speed, and its side.

- Distance and speed are the same on both sides, so their variance is 0. The average is a true answer.
- The side is −1 or +1, so its variance is 1. The encoder can lower the loss by leaving the side out.

No blur, and no effort for the side. But three problems come with it:

1. **What if you need the side?** Once the encoder has dropped it, nothing in this loss brings it back. And if it is kept, one guess cannot say "left or right". For that the plan has the latent variable $$z$$, and [most published JEPAs have none](jepa-predict-the-meaning.md).
2. **Why stop at the side?** An encoder that reports nothing at all has variance 0 for everything. That is [collapse](jepa-collapse.md).
3. **Shrinking also helps.** Report the side as ±0.1, and the variance falls to 0.01, although nothing was forgotten. So a small error alone proves nothing about what the encoder has learned.

The freedom that cures the blur also allows the collapse. This one sentence connects this page with half of the section.

## What the other side replies

A fair list, as strong as we can make it. The sentences in bold are in our words:

- **"We do not blur."** Correct, for good models that draw samples.
- **"You cannot know in advance which detail matters."** The DIAMOND authors say that small visual details helped their agent in some games. An encoder that dropped them cannot bring them back.
- **"Our target cannot collapse."** Also correct. A group around Eric Xing argues in [a long critique](https://arxiv.org/abs/2507.05169) that rebuilding the observation is "a natural safeguard". The same page calls the aim of JEPA, to learn what is predictable, "well-founded".
- **"We can look at our predictions."** A wrong video shows its mistake. A wrong list of 1,280 numbers does not.

And JEPA's answer: drawing every leaf costs time and capacity at each step, and a plan does not need the leaves. Which side is right depends on the task. [Why it is good](jepa-why-it-is-good.md) and [why it is bad](jepa-why-it-is-bad.md) collect the measurements.

## Summary

- Under squared error the best single guess is the average. What remains is the variance.
- Under absolute error it is the median. With ten equally likely places, the best picture by this measure has no ball at all.
- In our test, the squared-error network answered 0.00 and 0.40, where no ball goes.
- A diffusion model also trains with squared error, but on small steps. It draws one future and puts at most 0.64% of its answers in the wrong zone.
- Its squared error is about twice as high. Low error and real looks are different goals.
- The argument that still stands is effort. In one test, the top 90% of the pixel variance gave 45% accuracy, and the bottom 20% gave 55%.
- JEPA lets the encoder remove the variance. That cures the blur and opens the door to collapse.

**Next:** [LeCun's plan](jepa-lecuns-plan.md). Predicting was only one part of it. The goal is a machine that uses its predictions to decide what to do.

<details>
<summary>Run it yourself</summary>

The experiment is [`code/jepa/g1_blur.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/jepa/g1_blur.py). It takes about half a minute on a laptop, without a GPU. All rows, for three seeds and both worlds, are in `results/g1_blur.json`.

</details>

## References

1. M. Mathieu, C. Couprie, Y. LeCun. [*Deep multi-scale video prediction beyond mean square error*](https://arxiv.org/abs/1511.05440). 2015.
2. J. Ho, A. Jain, P. Abbeel. [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239). 2020. The loss is their Equation 14.
3. Y. Blau, T. Michaeli. [*The Perception-Distortion Tradeoff*](https://arxiv.org/abs/1711.06077). 2017.
4. E. Alonso et al. [*Diffusion for World Modeling: Visual Details Matter in Atari*](https://arxiv.org/abs/2405.12399). 2024.
5. R. Balestriero, Y. LeCun. [*Learning by Reconstruction Produces Uninformative Features For Perception*](https://arxiv.org/abs/2402.11337). 2024.
6. A. van den Oord, Y. Li, O. Vinyals. [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748). 2018.
7. M. Assran et al. [*V-JEPA 2*](https://arxiv.org/abs/2506.09985). 2025. The planning times are on page 13 and in Table 3.
8. E. Xing et al. [*Critique of World Model*](https://arxiv.org/abs/2507.05169). 2025.
9. Y. Song, P. Dhariwal, M. Chen, I. Sutskever. [*Consistency Models*](https://arxiv.org/abs/2303.01469). 2023.
