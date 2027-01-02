---
title: "Why Predicting Pixels Gives a Blur, and Who Disagrees"
description: "Squared error makes a network answer with the average of all futures. The proof, a small experiment, and the honest reply of the image generators."
date: 2027-01-02
tags: [jepa, maths, computer-vision]
series: "JEPA, From the Ground Up"
motif: waves
accent: "#4fd1a1"
series_part: 2
---

A ball rolls towards a small stone. It will jump to the left or to the right, and nobody can say which. Call left −1 and right +1.

We trained a small network on this game, with squared error, and asked where the ball will be. In all three runs its average answer was **0.00**: straight through the stone. Then we looked at 20,000 simulated balls. Not one of them was near 0.

The network is not broken. It found the best possible answer to the question that we asked. This page shows why, and what it has to do with blurry pictures. Then it lets the other side speak, because the usual version of this argument is out of date.

> [!TIP] The whole idea in one minute
> A network that must give **one** answer under squared error gives the **average** of all possible answers. If these differ, the average of many sharp pictures is a blurred picture.
>
> JEPA reacts by not predicting pixels at all. Image generators react in another way: they do not give one answer, they **draw** one of the possible ones, usually step by step. That works, so "pixels always give a blur" is false today. A better argument remains: many details are not worth the effort.

<figure class="fig sketch"><svg viewBox="0 0 600 356" role="img" aria-label="A ball rolls towards a stone. It can go left or right, each in half of the cases. The average of the two lies in the middle, behind the stone, where the ball never goes."><circle class="sk-f1" cx="300" cy="322" r="22"/><path class="sk-l1" d="M293 301 C296.6 299.1, 302.1 298.7, 306.3 300.5 C310.6 302.2, 316.4 307.3, 318.6 311.4 C320.8 315.6, 320.3 320.9, 319.4 325.4 C318.5 329.8, 316.4 334.8, 313.1 338.1 C309.8 341.3, 304.1 344.8, 299.6 344.9 C295.1 345, 289.7 342, 286.2 338.9 C282.8 335.7, 279.3 330.8, 278.7 326 C278.1 321.3, 280.5 314.6, 282.9 310.4 C285.3 306.1, 291.1 302.2, 293.1 300.7 C295 299.2, 294.2 300.9, 294.4 301.3 M309.9 302 C313.5 304, 317.7 309.7, 319.3 314.1 C320.9 318.5, 320.5 324.1, 319.3 328.6 C318.2 333.1, 316.1 338.3, 312.6 341 C309.2 343.7, 303.4 345.5, 298.8 344.8 C294.1 344.1, 287.9 340.5, 284.9 336.8 C281.9 333.1, 281.2 327.3, 280.8 322.5 C280.3 317.7, 280 311.5, 282.2 307.9 C284.5 304.2, 289.9 301.3, 294.3 300.5 C298.7 299.7, 305.9 302.8, 308.6 303 C311.3 303.1, 310.2 301.1, 310.3 301.5"/><path class="sk-l1 sk-thick" d="M300.9 295.9 C299.1 280.8, 301.4 269.4, 299.6 233.3 M299.8 293 C301.2 270.5, 300.3 249.1, 300.4 230.9"/><path class="sk-l1" d="M299.9 232.3 C301.8 233.6, 302.3 236.6, 307 243 M300.1 232.1 C302.6 236.1, 305.6 240.8, 307 243.4"/><path class="sk-l1" d="M299.4 231.9 C298.2 234.8, 297.5 236.7, 292.5 243.9 M300.2 231.9 C298.4 234, 297.1 236.5, 293 243.3"/><path class="sk-f0" d="M272 216L284 192L314 188L330 206L326 224L278 226Z"/><path class="sk-l0" d="M273.6 214.5 C274.7 212, 278.5 207.4, 283.2 192.3 M273 217 C275.9 211.3, 278.8 205.4, 283.6 192.3 M285 192.8 C295.8 191.9, 307.2 190.8, 313.2 186.3 M283.2 191.1 C295.3 191.4, 305.1 189.7, 314.5 187.9 M313.5 189.8 C319.4 196.6, 327.8 201.1, 330.2 205.5 M313.6 188.5 C318.2 195.2, 325.4 200.1, 330.4 206.5 M330.1 206.9 C330.5 211.5, 326 220.7, 324.5 222.7 M330.4 207 C328.8 210.5, 327.6 213.4, 326.9 224.9 M325.9 222.7 C316.1 222.3, 305.9 224.1, 276.5 227.9 M325.1 224.8 C308.8 223.9, 288.6 225.2, 278.9 225.8 M277.4 225.9 C275.6 223.5, 275.7 219.6, 270.8 215.1 M277.5 226.4 C275.9 223.1, 275.1 220.2, 271.9 216.3"/><text class="sk-t sk-cq" x="348" y="216" font-size="19.5" text-anchor="start">stone</text><path class="sk-l3 sk-thick" d="M268.3 191.7 C239.6 169.3, 213.2 151.1, 130.5 90.6 M267.1 190.2 C232.6 166.1, 197 140, 130 92"/><path class="sk-l3" d="M129.7 92.2 C132.5 91.8, 135.5 92.9, 143.6 93.4 M129.8 91.8 C133.5 92.5, 136.8 92.3, 143.1 92.9"/><path class="sk-l3" d="M129.2 91.8 C131.6 93.7, 131.3 97.5, 134.8 103.7 M130 92.3 C131.2 95.7, 133.2 99.3, 135.5 103.7"/><path class="sk-l3 sk-thick" d="M332.9 182.3 C359.3 168.9, 387.3 146.8, 470.1 94.1 M332.3 184 C376.2 153.9, 418.9 123.8, 469.2 91.2"/><path class="sk-l3" d="M469.9 92.6 C469.2 94.6, 468.2 96.1, 465 103.9 M470.2 91.7 C468.1 96, 466.3 100.4, 464.3 103.4"/><path class="sk-l3" d="M469.4 92.2 C466.8 92, 464.2 91.6, 456.4 92.1 M470.4 92.2 C465.1 92.1, 460.4 92.4, 457.1 92.9"/><circle class="sk-f3" cx="106" cy="76" r="23"/><path class="sk-l3" d="M102.1 52.7 C106.3 51.7, 112.4 53.8, 116.6 56.5 C120.8 59.3, 125.5 64.6, 127.3 69 C129.1 73.4, 129.1 78.4, 127.3 83.1 C125.5 87.7, 120.9 94.2, 116.7 96.9 C112.5 99.7, 106.6 100.3, 101.9 99.4 C97.3 98.5, 91.6 95.4, 88.7 91.5 C85.9 87.7, 84.7 81.5, 84.9 76.3 C85.1 71.1, 85.8 64.2, 90 60.3 C94.3 56.3, 105.7 53.1, 110.2 52.4 C114.6 51.7, 117.2 55.5, 116.8 56 M101.4 54.3 C105.9 53.2, 111.8 54.2, 115.7 56 C119.5 57.9, 122.8 61.2, 124.6 65.3 C126.4 69.5, 127.6 76.3, 126.7 81 C125.7 85.8, 122.9 90.8, 119.1 93.7 C115.3 96.7, 108.4 98.6, 103.9 98.5 C99.4 98.4, 95.6 96.5, 92 93.2 C88.5 89.9, 83.7 83.7, 82.8 78.6 C82 73.5, 83.9 66.9, 86.9 62.6 C89.9 58.3, 98.8 54.2, 100.9 53 C103 51.7, 99.1 55, 99.3 55.3"/><circle class="sk-f3" cx="494" cy="76" r="23"/><path class="sk-l3" d="M485 54.7 C488.8 52.4, 495.3 51.9, 499.6 53 C503.8 54.2, 507.7 57.8, 510.4 61.8 C513.1 65.8, 516.2 71.9, 515.9 77 C515.6 82.1, 512.1 88.8, 508.7 92.4 C505.4 96, 500.2 98.1, 495.9 98.7 C491.6 99.4, 486.5 99.1, 482.7 96.5 C479 93.9, 475.1 87.9, 473.5 83 C471.9 78.1, 470.7 72.1, 473.2 67.1 C475.7 62.1, 485.3 55.3, 488.5 53 C491.6 50.6, 492.2 52.4, 492.1 53 M484.8 56.1 C488.7 54.1, 494.4 53.9, 499.1 54.9 C503.8 55.9, 510 58.1, 512.8 62.1 C515.6 66.1, 516.4 73.7, 515.7 78.9 C515.1 84.2, 512.2 90, 508.9 93.6 C505.6 97.3, 500.2 100.6, 495.8 100.8 C491.5 101, 486.6 98.2, 482.8 95.1 C479 91.9, 474.3 86.5, 472.9 81.6 C471.6 76.8, 472.9 70.7, 474.6 66.1 C476.3 61.5, 481.4 55.6, 483.2 54 C485 52.3, 485 55.4, 485.3 56"/><text class="sk-t sk-c3 sk-b" x="106" y="36" font-size="20" text-anchor="middle">left, 50%</text><text class="sk-t sk-c3 sk-b" x="494" y="36" font-size="20" text-anchor="middle">right, 50%</text><circle class="sk-f2" cx="300" cy="90" r="23"/><path class="sk-l2" d="M306.8 67.6 C310.9 69, 315.5 74.8, 317.8 79.3 C320.1 83.8, 321.3 89.8, 320.6 94.6 C319.9 99.4, 316.9 105, 313.5 108.1 C310.1 111.2, 305 113.2, 300.3 113.3 C295.5 113.4, 288.8 112.1, 285.2 108.8 C281.6 105.5, 279.1 98.4, 278.5 93.4 C277.8 88.4, 278.9 83.1, 281.3 78.7 C283.6 74.4, 287.7 69.2, 292.4 67.4 C297.1 65.6, 306.5 67.8, 309.4 68.1 C312.4 68.4, 310.4 68.5, 310.3 69.1 M309.2 68 C313.4 69.6, 319.9 74.9, 321.8 79.8 C323.7 84.6, 322 92.2, 320.3 97.1 C318.7 102.1, 316 106.6, 311.9 109.3 C307.7 112, 300 113.9, 295.4 113.3 C290.7 112.8, 286.6 109.8, 283.9 105.9 C281.3 102, 279.5 95.1, 279.6 89.8 C279.6 84.5, 282 78, 284.4 74.2 C286.9 70.4, 289.9 68.2, 294.1 67.2 C298.4 66.2, 306.8 67.8, 309.8 68.3 C312.7 68.8, 311.8 69.7, 311.8 70.1"/><text class="sk-t sk-b" x="300" y="96.8" font-size="20" text-anchor="middle">0</text><text class="sk-t sk-c2 sk-b" x="300" y="36" font-size="20" text-anchor="middle">the best single guess</text><path class="sk-lbad sk-thick" d="M287.8 132.3 C295.6 136.4, 298.4 139.6, 309.3 152.3 M290.4 131.5 C293.9 136.2, 299.5 141.2, 309.8 151.8"/><path class="sk-lbad sk-thick" d="M310.9 131.1 C305.1 135.4, 304 139.8, 290.6 150.5 M310.8 132.9 C305.3 138.5, 300.2 143.3, 290.3 151.5"/><text class="sk-t sk-cq" x="170" y="250" font-size="19.5" text-anchor="middle">the ball never</text><text class="sk-t sk-cq" x="170" y="276" font-size="19.5" text-anchor="middle">goes there</text><path class="sk-l0 sk-dash" d="M189.7 226 C206.2 204.7, 221.4 185.1, 275.9 123.1 M189 228.1 C213.5 198, 237.8 165.9, 274.7 121.2"/><path class="sk-l0" d="M273.4 122.4 C272.9 125.3, 273.5 127.3, 271.9 134.7 M273.8 121.7 C273.3 126.2, 272.6 130.4, 272 134.5"/><path class="sk-l0" d="M274.6 122 C271.5 123.3, 269.9 124, 261.9 127.3 M273.9 122.2 C270.3 123.7, 265.9 125.2, 261.6 126.9"/></svg><figcaption>In short: the two real futures are left and right. The best single guess under squared error is the place between them, where the ball never goes.</figcaption></figure>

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

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g1_guess"></div><figcaption>Move the chance and the guess. The bars show both errors for your guess, and the sum shows them with your numbers. Squared error is smallest at the average. Absolute error is smallest at the more likely side.</figcaption></figure>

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

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g1_blur"></div><figcaption>One of our runs, 20,000 answers, in the world where 70% go right. Green at the back: where the simulated balls go. In front: the answers. One guess puts everything on one spot, drawn as one bar. The diffusion model starts as a violet hill of noise and splits into the two right places, in the right shares.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Two bars for two parts of a photo. The soft part holds 90 percent of the pixel variance and gives 45 percent accuracy. A part with 20 percent of the variance, edges and texture, gives 55 percent."><text class="sk-t sk-b" x="14" y="34" font-size="20" text-anchor="start">large soft shapes</text><text class="sk-t" x="30" y="76" font-size="19.5" text-anchor="start">share of pixel variance</text><path class="sk-f1" d="M276 54L489 54Q495 54 495 60L495 80Q495 86 489 86L276 86Q270 86 270 80L270 60Q270 54 276 54Z"/><path class="sk-l1" d="M274.1 52.8 C320.3 55.6, 361.3 55.3, 487.5 52.8 M275.5 53.9 C349.5 56.1, 425.5 56.1, 488.9 53.3 M489 54 C492.1 52.6, 494.7 55.7, 495.5 61.7 M489.7 54.6 C495.4 53.5, 495.5 55.7, 495.7 62.2 M495 61.9 C495.5 68, 496.1 72.5, 494.6 82 M494.3 60.1 C494.2 65.8, 495.4 70, 495.4 80.9 M495 80 C493.6 83.7, 492.1 85.9, 487.7 88.2 M496.3 80.6 C493.9 82.7, 490.5 87, 486.7 83.7 M489.1 85.6 C412.1 88.1, 332.1 86.6, 277.9 87.1 M488.1 86.9 C437.8 85.2, 385.5 85.6, 276.9 85.8 M276 86 C273.6 87.8, 272 83.5, 268.3 78.6 M277.5 84.3 C272.5 88.1, 269 85.1, 272.3 81.2 M269.6 81.7 C272.1 71.6, 271.7 68.7, 270.4 61.3 M269.5 78.9 C269.5 71.8, 270 65.5, 270.3 60.6 M270 60 C270.7 57.7, 272.5 52.4, 277.3 52 M270.8 61.6 C271.5 55.3, 272.8 54.8, 277.6 55.7 M276 54 C276 54, 276 54, 276 54 M276 54 C276 54, 276 54, 276 54"/><text class="sk-t" x="382.5" y="76.8" font-size="20" text-anchor="middle">90%</text><text class="sk-t" x="30" y="122" font-size="19.5" text-anchor="start">names the object</text><path class="sk-f2" d="M276 100L376.5 100Q382.5 100 382.5 106L382.5 126Q382.5 132 376.5 132L276 132Q270 132 270 126L270 106Q270 100 276 100Z"/><path class="sk-l2" d="M276.9 101.9 C295.5 98.4, 317.9 99.4, 376.1 101.3 M275.8 99 C313.8 98.9, 350.2 100.4, 376.9 98.9 M376.5 100 C382.3 98.1, 382.5 100.7, 383.4 104.5 M376.3 100.4 C379.3 101.2, 381.3 102.7, 383.6 107.4 M382.8 104.1 C380.9 111.3, 382.3 116.1, 380.5 128 M382.8 106.3 C382.6 110.8, 381.9 113.8, 381.5 125.9 M382.5 126 C383.2 128, 379.1 134.1, 375.3 131.7 M383.6 124.5 C383.8 130.3, 380.2 132.1, 376.4 134 M375.1 132.4 C337.7 131.5, 297.5 133.3, 278.2 133.7 M377.1 133 C349.3 132.5, 320 132, 276 131.9 M276 132 C274.1 131.9, 272 127.9, 271.5 124.1 M274.3 130.4 C272.9 133.3, 269.9 130.9, 268.6 124.8 M268.6 124.5 C270.1 121, 270.9 113.6, 270.8 107.8 M270.2 125.5 C270 120, 269.3 114.9, 269.9 105.2 M270 106 C271.1 99.8, 273.6 99.1, 274.6 99.9 M271.2 106.9 C271.4 100.1, 271.1 98.4, 276 99.5 M276 100 C276 100, 276 100, 276 100 M276 100 C276 100, 276 100, 276 100"/><text class="sk-t" x="326.25" y="122.8" font-size="20" text-anchor="middle">45%</text><path class="sk-l0 sk-dash" d="M13.9 156.3 C128.9 155.9, 242.4 156.7, 586.4 155.8 M14.1 156.2 C238.3 156, 463 156.4, 586.3 156.3"/><text class="sk-t sk-b" x="14" y="194" font-size="20" text-anchor="start">edges and texture</text><text class="sk-t" x="30" y="236" font-size="19.5" text-anchor="start">share of pixel variance</text><path class="sk-f1" d="M276 214L314 214Q320 214 320 220L320 240Q320 246 314 246L276 246Q270 246 270 240L270 220Q270 214 276 214Z"/><path class="sk-l1" d="M274.4 213.6 C282.3 216.3, 291.6 215.3, 311.9 216.1 M276.6 213.6 C283.4 213.4, 292.1 213.7, 313.1 214.6 M314 214 C316.4 215.5, 320.6 217.1, 321.7 220.8 M312.1 213.9 C319.7 213.6, 320.4 213.7, 322 219.9 M320.9 219.2 C318.1 223.9, 320.9 233.2, 319.1 242 M320 220.6 C319.2 226.7, 321.1 233.7, 320.7 240.2 M320 240 C320.3 243.2, 320.1 248, 313 245 M320.9 238.7 C320.9 242.5, 317 244.2, 313.2 246.7 M313.9 248.1 C303.7 244.1, 296.7 244.1, 278.2 244.3 M313.3 247 C301.9 246.1, 287.9 246.1, 276.3 246.2 M276 246 C270.8 246.4, 271.9 243, 269.2 241.5 M276.6 244.5 C273.8 245.7, 271.8 244.5, 271.5 239.2 M270.9 240.8 C271 237.3, 269.8 230, 271.6 218.4 M269.4 240.8 C271 234.3, 270.2 227.9, 269 221 M270 220 C272 215, 271.2 214.5, 278.2 213.3 M272.1 219.5 C271.1 216.8, 272.8 212.7, 277.9 213.9 M276 214 C276 214, 276 214, 276 214 M276 214 C276 214, 276 214, 276 214"/><text class="sk-t" x="295" y="236.8" font-size="20" text-anchor="middle">20%</text><text class="sk-t" x="30" y="282" font-size="19.5" text-anchor="start">names the object</text><path class="sk-f3" d="M276 260L401.5 260Q407.5 260 407.5 266L407.5 286Q407.5 292 401.5 292L276 292Q270 292 270 286L270 266Q270 260 276 260Z"/><path class="sk-l3" d="M277.6 258.5 C301.6 260.5, 328.2 260.7, 400.7 260.3 M277 261 C306.4 259.8, 336 259.5, 401.1 260.3 M401.5 260 C406.6 261, 408.3 262.1, 409.5 268 M403.2 259.7 C403.5 261.3, 406.1 260.7, 410 265.1 M408.7 265.8 C408 271.6, 407 276.7, 409.4 287.9 M408.5 266.8 C407.7 271.7, 407.5 277.5, 406.8 285.2 M407.5 286 C405.4 292, 407.2 291.8, 400.7 292.9 M408.2 287 C405.8 290.1, 406.6 294.4, 402.9 292 M399.9 290.6 C366.8 295.3, 337.7 294.5, 278.2 290.8 M402.4 293 C352.8 293.1, 305.7 292.1, 275.3 292.3 M276 292 C271.4 290.5, 271.9 291.7, 268 286.9 M277.7 290.6 C274.2 290.9, 267.7 290.3, 267.8 287.8 M269.9 288 C269 278.2, 269 271.4, 272 264.9 M270.2 285.2 C269.3 282.5, 269.5 277.4, 270.8 265.7 M270 266 C268 261.5, 272.2 261.2, 275.5 261.2 M268.1 264.8 C270.9 261.6, 271.1 261.3, 276.3 257.7 M276 260 C276 260, 276 260, 276 260 M276 260 C276 260, 276 260, 276 260"/><text class="sk-t" x="338.75" y="282.8" font-size="20" text-anchor="middle">55%</text><text class="sk-t sk-c3 sk-b" x="414" y="282" font-size="20" text-anchor="start">more</text></svg><figcaption>In short: the large part of the picture pays most of the pixel loss and says less about the object. The small part pays little and says more.</figcaption></figure>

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
