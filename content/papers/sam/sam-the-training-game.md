---
title: "The Training Game: Click, Look, Correct"
description: "A program plays the person: it clicks on an object, looks at the mask and clicks again where it is wrong. We read the rules of the eleven rounds and play them with the real SAM."
part: 2.2
covers: "§2 (Pre-training), Appendix A (Training algorithm)"
date: 2026-10-17
tags: [sam, segmentation, prompts, ambiguity, computer-vision]
---

A teacher looks at a drawing of a cat. The tail is missing, so the teacher puts a finger there: "add this". A piece of sofa is coloured in: "remove this". The student draws again, with the old drawing still on the desk.

SAM learns in the same way, but nobody has time to be the teacher for a billion masks. So a program does it. **How do you write a program that behaves like a person who clicks and corrects?** This page reads the rules, turns each one into a small formula, and then plays the game.

## Pre-training: a game of prompts {§2}

The task of SAM is to give a valid mask for any prompt. That sentence already contains the training method:

> [!PAPER] · §2 · page 4
> [![The start of the Pre-training paragraph: the task suggests a pre-training algorithm that simulates a sequence of prompts for each sample and compares the masks with the ground truth](/img/papers/sam/p2-pretrain-1.png)](/img/papers/sam/p2-pretrain-1.png)
>
> **What it says:** pre-training "simulates a sequence of prompts" for each mask and "compares the model's mask predictions against the ground truth".
>
> **What it means:**
>
> For a language model, the training data writes its own questions: hide the next word, and ask the model for it. Masks can do the same. A program pretends to be a person who wants one object of the dataset. It clicks on it, looks at the model's answer, and clicks again where the answer is wrong. Each answer is compared with the true mask, and the difference trains the model. Of three masks, only the one closest to the truth is corrected ([how SAM learns](sam-how-sam-learns.md)).
>
> So the model learns from a short conversation: a first, vague hint, then corrections.

The **ground truth** is the correct mask of a training example. Appendix A of the paper gives the exact rules of the game.

> [!PAPER] · Appendix A · page 17
> [![The Training algorithm paragraph of Appendix A: the first prompt is a random foreground point or a noisy box, with box noise of 10% of the side length, at most 20 pixels](/img/papers/sam/p2-algo-1.png)](/img/papers/sam/p2-algo-1.png)
>
> **What it says:** the first prompt is a random point in the mask or a noisy box, with equal probability. The box noise has a "standard deviation equal to 10% of the box sidelength, to a maximum of 20 pixels".
>
> **What it means:**
>
> The first move of the game is a coin toss: a point or a box. A point lands on a random pixel of the object, so each pixel has the same chance. Large parts get more clicks than small ones, but a click can land on the tail. This is how ambiguity enters the training.
>
> A box is never perfect in real life. A person drags it by hand, and a detector makes small errors. So the training box shakes a little around the true box. A large object gets larger shifts, but the shift has a limit.

> [!DEFINITION] Standard deviation and normal noise
> **Normal noise** is a random number from the bell-shaped normal distribution, centred on 0. The **standard deviation** $$\sigma$$ (sigma) gives its usual size. About two thirds of the values fall between $$-\sigma$$ and $$+\sigma$$, and about 95% between $$-2\sigma$$ and $$+2\sigma$$.

The paper does not give a formula for the noise. This is the one of our script, for the left edge $$x_0$$ of a box of width $$w$$:

$$
\tilde{x}_0 = x_0 + \varepsilon, \qquad \varepsilon = \max\big(-20,\ \min(20,\ z)\big), \qquad z \sim \mathcal{N}\big(0,\ (0.1\, w)^2\big)
$$

Read it from left to right:

- $$\tilde{x}_0$$ (say "x-nought tilde") is the noisy left edge, and $$x_0$$ is the true left edge.
- $$\varepsilon$$ (epsilon) is the shift, and $$z$$ is the random number behind it. $$\sim \mathcal{N}(0, \sigma^2)$$ means "is drawn from a normal distribution with centre 0 and standard deviation $$\sigma$$". Here $$\sigma = 0.1\,w$$.
- $$\max$$ and $$\min$$ cut the shift at 20 pixels to each side. The same rule applies to the other three edges, with the height for $$y_0$$ and $$y_1$$.

A small example: a box 100 pixels wide gets $$\sigma = 10$$. Its left edge usually moves by up to 10 pixels, and rarely by up to 20. Our right cat has a tight box of 291 × 343 pixels, so $$\sigma = 29.1$$ for the x edges and $$34.3$$ for the y edges. Here the 20-pixel limit cuts the larger shifts.

(The paper's sentence can also mean a limit on $$\sigma$$ itself. This script limits each shift.) [One model, many jobs](sam-one-model-many-jobs.md) tests such boxes on the photo.

> [!PAPER] · Appendix A · page 17
> [![The rest of the Training algorithm: later points come from the error region, the previous mask logits go back in as a prompt, and there are 11 iterations in total](/img/papers/sam/p2-algo-2.png)](/img/papers/sam/p2-algo-2.png)
>
> **What it says:** each next point comes "uniformly from the error region". The last mask goes back in as "unthresholded mask logits", and with three masks the game goes on with "the one with the highest predicted IoU". There are "11 total iterations".
>
> **What it means:**
>
> This is the teacher with the drawing. One finger goes on a mistake: "add this" where the student missed a piece, "remove this" where the student coloured too much. The student draws again, with the old drawing still on the desk. The old drawing is the mask prompt. It goes back in as raw scores, not 0s and 1s, so "very sure" and "only just yes" stay different.
>
> The 11 rounds are one first prompt, 8 corrections, and 2 rounds with no new point. In those 2 rounds, the model gets its last mask and the old clicks, but no new one. So it can learn to clean up its own work.

> [!DEFINITION] False negative and false positive
> A **false negative** is a pixel of the object that the mask missed. A **false positive** is a pixel outside the object that the mask included. The **error region** is all pixels of both kinds.

> [!DEFINITION] Logits
> The raw scores of a network before the last step changes them into probabilities. A logit of 0 means a probability of 0.5. Large positive logits mean "almost surely yes", and large negative logits mean "almost surely no". SAM's mask logits form a grid of 256 × 256 numbers.

How likely is the next point to be a foreground point? The point is a random pixel of the error region, so the answer is the share of missed pixels in that region:

$$
E = \underbrace{(Y \setminus M)}_{\text{missed}} \;\cup\; \underbrace{(M \setminus Y)}_{\text{extra}}, \qquad \Pr(\text{next point is foreground}) = \frac{|Y \setminus M|}{|E|}
$$

Read it from left to right:

- $$Y$$ is the ground truth mask and $$M$$ is the model's mask.
- $$Y \setminus M$$ (say "Y without M") is the set of pixels in the truth but not in the mask: the false negatives. $$M \setminus Y$$ is the false positives.
- $$\cup$$ joins the two sets into the error region $$E$$, and $$|\ldots|$$ counts pixels.

A small example: the mask missed 30 pixels and added 10 extra pixels. Then $$|E| = 40$$, and the next point is a foreground point with probability $$30 / 40 = 0.75$$. Large errors attract more points, because they hold more pixels.

<figure class="fig"><svg viewBox="0 0 760 296" role="img" aria-label="The training loop of the paper: a first prompt goes to SAM, the mask is compared with the ground truth, a new point is taken from the error region, and the points and the previous mask logits go back in as the next prompt."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-1" x="20.0" y="40.0" width="150.0" height="64.0" rx="10"/><text class="t-note" x="95.0" y="66.0" text-anchor="middle">first prompt</text><text class="t-tick" x="95.0" y="86.0" text-anchor="middle">point or noisy box</text><line class="edge" x1="174.0" y1="72.0" x2="216.0" y2="72.0" marker-end="url(#ah)"/><rect class="box-on" x="220.0" y="40.0" width="140.0" height="64.0" rx="10"/><text class="t-title" x="290.0" y="66.0" text-anchor="middle">SAM</text><text class="t-tick" x="290.0" y="86.0" text-anchor="middle">decoder only</text><line class="edge" x1="364.0" y1="72.0" x2="406.0" y2="72.0" marker-end="url(#ah)"/><rect class="box-2" x="410.0" y="40.0" width="150.0" height="64.0" rx="10"/><text class="t-note" x="485.0" y="66.0" text-anchor="middle">predicted mask</text><text class="t-tick" x="485.0" y="86.0" text-anchor="middle">best score if 3</text><line class="edge" x1="564.0" y1="72.0" x2="600.0" y2="72.0" marker-end="url(#ah)"/><rect class="box-3" x="604.0" y="40.0" width="140.0" height="64.0" rx="10"/><text class="t-note" x="674.0" y="66.0" text-anchor="middle">compare with</text><text class="t-note" x="674.0" y="86.0" text-anchor="middle">ground truth</text><line class="edge" x1="674.0" y1="108.0" x2="674.0" y2="150.0" marker-end="url(#ah)"/><rect class="box-ghost" x="560.0" y="154.0" width="184.0" height="78.0" rx="10"/><text class="t-note" x="652.0" y="176.0" text-anchor="middle">error region</text><text class="t-tick" x="652.0" y="196.0" text-anchor="middle">missed pixels → + point</text><text class="t-tick" x="652.0" y="214.0" text-anchor="middle">extra pixels → − point</text><line class="edge" x1="556.0" y1="193.0" x2="440.0" y2="193.0" marker-end="url(#ah)"/><rect class="box-1" x="220.0" y="160.0" width="216.0" height="66.0" rx="10"/><text class="t-note" x="328.0" y="184.0" text-anchor="middle">next prompt</text><text class="t-tick" x="328.0" y="204.0" text-anchor="middle">all points so far</text><text class="t-tick" x="328.0" y="220.0" text-anchor="middle">+ previous mask logits</text><path class="edge" d="M290,156 L290,108" marker-end="url(#ah)"/><text class="t-muted" x="20.0" y="264.0" text-anchor="start">11 rounds for each mask: the first prompt, 8 new points, and 2 rounds with no new point (only the previous mask).</text><text class="t-muted" x="20.0" y="284.0" text-anchor="start">The loss is computed after each round. The image encoder runs once; only the light decoder runs 11 times.</text></svg><figcaption>The training game for one mask. The first prompt goes to SAM. The mask is compared with the ground truth. A point from the error region, plus the last mask logits, makes the next prompt. Only the small parts run again in each round: the prompt encoder and the mask decoder.</figcaption></figure>

## We played the game

We cannot train SAM again, but we can play the same game with the trained model and watch the IoU after each round. We have no hand-drawn mask for our photo, so the target was the whole left cat (49,520 pixels). SAM drew that mask after [one click on the ear](sam-one-click-three-masks.md). The first point was the tail click, and all later points came from the error region. In the log, "only the previous mask" means that no point was added; the old points stay.

```text
target: the whole left cat (Part 1, ear click, mask 3), 49,520 pixels; its tight box [14, 56, 314, 472]
  round  1: first prompt: point (180, 305)                                                   ->   2,347 px, IoU 0.027 (score 0.980)
  round  2: + point (308, 214); error region 48,170 missed + 997 extra, P(+) = 0.980         ->  50,826 px, IoU 0.972 (score 0.998)
  round  3: - point (196, 293); error region 65 missed + 1,371 extra, P(+) = 0.045           ->  50,341 px, IoU 0.977 (score 0.996)
  round  4: - point (209, 294); error region 160 missed + 981 extra, P(+) = 0.140            ->  50,216 px, IoU 0.979 (score 0.993)
  ...
  round  8: no new point, only the previous mask                                             ->  50,318 px, IoU 0.978 (score 0.997)
  ...
  round 11: no new point, only the previous mask                                             ->  50,052 px, IoU 0.981 (score 0.993)
```

<figure><img src="/img/papers/sam/p2-sim-rounds.png" alt="Four crops of the left cat with a yellow outline of the target. Round 1: one green dot on the tail, only the tail is blue, IoU 0.027. Round 2: a second green dot on a front paw, the whole cat is blue, IoU 0.972. Round 3: a red dot near the tail, IoU 0.977. Round 11: nine dots, green and red, IoU 0.981" loading="lazy" /><figcaption>Rounds 1, 2, 3 and 11 of the game. The yellow line is the target, the whole left cat. Green dots are foreground points and red dots are background points. One foreground point in round 2 changes the tail into the whole cat.</figcaption></figure>

Round 1 shows two choices at work. SAM's third mask already fitted the whole cat, but SAM ranked the tail first. So the game went on with the tail.

Now use the formula on round 2. The tail mask missed 48,170 pixels of the cat and added 997 extra pixels. (Our target was drawn by SAM too, and it leaves out a part of the tail. That is why some tail pixels count as extra.)

So $$|E| = 49{,}167$$, and the next point is a foreground point with probability $$48{,}170 / 49{,}167 = 0.980$$. It was: a point on the front paw. In round 3, almost all of the error is extra pixels. The probability falls to 0.045, and the game sent a background point.

After round 2, the IoU stays near 0.98. The error that remains is a thin band of about 1,100 pixels along the edge of the fur. A point in that band adds little. The paper saw the same effect: "diminishing returns after 8 iteratively sampled points".

We also played 20 games with random first prompts, as the paper does: 7 started with a point and 13 with a noisy box. We played each game twice, with and without the mask prompt.

```text
  round:                  1      2      3      4      5      6      7      8      9     10     11
  with mask prompt:   0.974  0.971  0.973  0.975  0.975  0.976  0.979  0.979  0.979  0.979  0.979
  without:            0.974  0.969  0.970  0.954  0.965  0.972  0.965  0.965  0.964  0.967  0.967
```

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="IoU with the target after each of the 11 rounds. The run that starts on the tail goes from 0.027 to 0.972 after one more point. The mean of 20 runs goes from 0.974 to 0.979 with the mask prompt and to 0.967 without it."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="510" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0.00</text><line class="grid" x1="64" y1="195.0" x2="510" y2="195.0"/><text class="t-tick" x="56.0" y="199.0" text-anchor="end">0.25</text><line class="grid" x1="64" y1="140.0" x2="510" y2="140.0"/><text class="t-tick" x="56.0" y="144.0" text-anchor="end">0.50</text><line class="grid" x1="64" y1="85.0" x2="510" y2="85.0"/><text class="t-tick" x="56.0" y="89.0" text-anchor="end">0.75</text><line class="grid" x1="64" y1="30.0" x2="510" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1.00</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">1</text><text class="t-tick" x="108.6" y="270.0" text-anchor="middle">2</text><text class="t-tick" x="153.2" y="270.0" text-anchor="middle">3</text><text class="t-tick" x="197.8" y="270.0" text-anchor="middle">4</text><text class="t-tick" x="242.4" y="270.0" text-anchor="middle">5</text><text class="t-tick" x="287.0" y="270.0" text-anchor="middle">6</text><text class="t-tick" x="331.6" y="270.0" text-anchor="middle">7</text><text class="t-tick" x="376.2" y="270.0" text-anchor="middle">8</text><text class="t-tick" x="420.8" y="270.0" text-anchor="middle">9</text><text class="t-tick" x="465.4" y="270.0" text-anchor="middle">10</text><text class="t-tick" x="510.0" y="270.0" text-anchor="middle">11</text><line class="axis" x1="64" y1="250" x2="510" y2="250"/><polyline class="l2" points="64.0,244.1 108.6,36.2 153.2,35.0 197.8,34.5 242.4,34.8 287.0,34.9 331.6,34.9 376.2,34.9 420.8,34.9 465.4,34.3 510.0,34.2"/><g class="mark"><title>run from the tail click, 1: 0.03</title><circle class="s2 ring" cx="64.0" cy="244.1" r="5"/></g><g class="mark"><title>run from the tail click, 2: 0.97</title><circle class="s2 ring" cx="108.6" cy="36.2" r="5"/></g><g class="mark"><title>run from the tail click, 3: 0.98</title><circle class="s2 ring" cx="153.2" cy="35.0" r="5"/></g><g class="mark"><title>run from the tail click, 4: 0.98</title><circle class="s2 ring" cx="197.8" cy="34.5" r="5"/></g><g class="mark"><title>run from the tail click, 5: 0.98</title><circle class="s2 ring" cx="242.4" cy="34.8" r="5"/></g><g class="mark"><title>run from the tail click, 6: 0.98</title><circle class="s2 ring" cx="287.0" cy="34.9" r="5"/></g><g class="mark"><title>run from the tail click, 7: 0.98</title><circle class="s2 ring" cx="331.6" cy="34.9" r="5"/></g><g class="mark"><title>run from the tail click, 8: 0.98</title><circle class="s2 ring" cx="376.2" cy="34.9" r="5"/></g><g class="mark"><title>run from the tail click, 9: 0.98</title><circle class="s2 ring" cx="420.8" cy="34.9" r="5"/></g><g class="mark"><title>run from the tail click, 10: 0.98</title><circle class="s2 ring" cx="465.4" cy="34.3" r="5"/></g><g class="mark"><title>run from the tail click, 11: 0.98</title><circle class="s2 ring" cx="510.0" cy="34.2" r="5"/></g><polyline class="l1" points="64.0,35.6 108.6,36.4 153.2,36.0 197.8,35.6 242.4,35.4 287.0,35.2 331.6,34.7 376.2,34.7 420.8,34.7 465.4,34.6 510.0,34.6"/><g class="mark"><title>mean of 20 runs, with mask prompt, 1: 0.97</title><circle class="s1 ring" cx="64.0" cy="35.6" r="5"/></g><g class="mark"><title>mean of 20 runs, with mask prompt, 2: 0.97</title><circle class="s1 ring" cx="108.6" cy="36.4" r="5"/></g><g class="mark"><title>mean of 20 runs, with mask prompt, 3: 0.97</title><circle class="s1 ring" cx="153.2" cy="36.0" r="5"/></g><g class="mark"><title>mean of 20 runs, with mask prompt, 4: 0.97</title><circle class="s1 ring" cx="197.8" cy="35.6" r="5"/></g><g class="mark"><title>mean of 20 runs, with mask prompt, 5: 0.98</title><circle class="s1 ring" cx="242.4" cy="35.4" r="5"/></g><g class="mark"><title>mean of 20 runs, with mask prompt, 6: 0.98</title><circle class="s1 ring" cx="287.0" cy="35.2" r="5"/></g><g class="mark"><title>mean of 20 runs, with mask prompt, 7: 0.98</title><circle class="s1 ring" cx="331.6" cy="34.7" r="5"/></g><g class="mark"><title>mean of 20 runs, with mask prompt, 8: 0.98</title><circle class="s1 ring" cx="376.2" cy="34.7" r="5"/></g><g class="mark"><title>mean of 20 runs, with mask prompt, 9: 0.98</title><circle class="s1 ring" cx="420.8" cy="34.7" r="5"/></g><g class="mark"><title>mean of 20 runs, with mask prompt, 10: 0.98</title><circle class="s1 ring" cx="465.4" cy="34.6" r="5"/></g><g class="mark"><title>mean of 20 runs, with mask prompt, 11: 0.98</title><circle class="s1 ring" cx="510.0" cy="34.6" r="5"/></g><polyline class="l3" points="64.0,35.6 108.6,36.8 153.2,36.5 197.8,40.1 242.4,37.7 287.0,36.1 331.6,37.7 376.2,37.7 420.8,38.0 465.4,37.4 510.0,37.4"/><g class="mark"><title>mean of 20 runs, no mask prompt, 1: 0.97</title><circle class="s3 ring" cx="64.0" cy="35.6" r="5"/></g><g class="mark"><title>mean of 20 runs, no mask prompt, 2: 0.97</title><circle class="s3 ring" cx="108.6" cy="36.8" r="5"/></g><g class="mark"><title>mean of 20 runs, no mask prompt, 3: 0.97</title><circle class="s3 ring" cx="153.2" cy="36.5" r="5"/></g><g class="mark"><title>mean of 20 runs, no mask prompt, 4: 0.95</title><circle class="s3 ring" cx="197.8" cy="40.1" r="5"/></g><g class="mark"><title>mean of 20 runs, no mask prompt, 5: 0.96</title><circle class="s3 ring" cx="242.4" cy="37.7" r="5"/></g><g class="mark"><title>mean of 20 runs, no mask prompt, 6: 0.97</title><circle class="s3 ring" cx="287.0" cy="36.1" r="5"/></g><g class="mark"><title>mean of 20 runs, no mask prompt, 7: 0.97</title><circle class="s3 ring" cx="331.6" cy="37.7" r="5"/></g><g class="mark"><title>mean of 20 runs, no mask prompt, 8: 0.97</title><circle class="s3 ring" cx="376.2" cy="37.7" r="5"/></g><g class="mark"><title>mean of 20 runs, no mask prompt, 9: 0.96</title><circle class="s3 ring" cx="420.8" cy="38.0" r="5"/></g><g class="mark"><title>mean of 20 runs, no mask prompt, 10: 0.97</title><circle class="s3 ring" cx="465.4" cy="37.4" r="5"/></g><g class="mark"><title>mean of 20 runs, no mask prompt, 11: 0.97</title><circle class="s3 ring" cx="510.0" cy="37.4" r="5"/></g><line class="grid" x1="516.0" y1="34.2" x2="526.0" y2="34.2"/><rect class="s2" x="530.0" y="29.2" width="10" height="10" rx="2"/><text class="t-note" x="546.0" y="38.2" text-anchor="start">run from the tail click: 0.98</text><line class="grid" x1="516.0" y1="34.6" x2="526.0" y2="51.2"/><rect class="s1" x="530.0" y="46.2" width="10" height="10" rx="2"/><text class="t-note" x="546.0" y="55.2" text-anchor="start">mean of 20 runs, with mask prompt: 0.98</text><line class="grid" x1="516.0" y1="37.4" x2="526.0" y2="68.2"/><rect class="s3" x="530.0" y="63.2" width="10" height="10" rx="2"/><text class="t-note" x="546.0" y="72.2" text-anchor="start">mean of 20 runs, no mask prompt: 0.97</text><text class="t-tick" x="287.0" y="290.0" text-anchor="middle">round</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">IoU with the target</text></svg><figcaption>The IoU with the target after each round. The run from the tail click jumps from 0.027 to 0.972 in round 2. The mean of 20 games ends at 0.979 with the mask prompt and at 0.967 without it.</figcaption></figure>

With a random first prompt on the whole cat, the mean starts high, at 0.974. The mask prompt keeps the answer steady. Without it, each new point on the fuzzy edge can push the mask the wrong way. The mean then ends at 0.967 instead of 0.979. Our target came from SAM itself, so this game cannot show how close SAM gets to a human mask. [The zero-shot experiments](part-5-zero-shot-experiments.md) do that.

> [!TAKEAWAYS] Key takeaways
> - **The game has 11 rounds:** one first prompt, 8 corrections and 2 rounds with no new point.
> - **The first prompt** is a random point of the mask or a noisy box, with equal chance. The noise is 10% of the side, at most 20 pixels.
> - **Each correction** is a random pixel of the error region. It is a foreground point with probability missed / (missed + extra).
> - **The old mask goes back in as logits,** so the model still knows where it was sure and where it was not.
> - **In our game** one point took the IoU from 0.027 to 0.972. Over 20 games, the mask prompt ended at 0.979, and without it the mean was 0.967.

## Check yourself

<details>
<summary>A mask missed 12 pixels and has 36 extra ones. How likely is the next point a background point?</summary>

The error region has 48 pixels, and 36 of them are extra. So the chance of a background point is $$36 / 48 = 0.75$$.

</details>

<details>
<summary>A box is 300 pixels wide. What is σ for its left edge, and how often does the limit of 20 pixels matter?</summary>

$$\sigma = 0.1 \times 300 = 30$$ pixels. About a third of the shifts lie beyond $$\pm 30$$, so more than a third lie beyond 20. The exact share is about half, 50%, and our script cuts them to 20.

</details>

<details>
<summary>Why are there two rounds without a new point?</summary>

The model then gets its last mask and the old clicks, but no new hint. It can learn to clean up its own work.

</details>

## Try it yourself

Play one round by hand. Draw the letter T on squared paper as the truth. Ask a friend to copy it from memory on a second sheet. Count the missed and the extra squares, and compute the chance that the next click is a foreground click. Then pick one wrong square at random and see if it matches.

**Next:** [One model, many jobs](sam-one-model-many-jobs.md) uses the trained model for work that it never practised.

<details>
<summary>Run it yourself</summary>

The script [`code/papers/sam/sam_part2.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_part2.py) runs SAM ViT-H on the cat photo. It makes the three masks of each click, checks which masks are valid, and tries one output, a second point and a box. It plays the training game of Appendix A and tests noisy boxes. Every number goes to `results/part2.json`.

```bash
pip install torch transformers datasets pillow
python sam_part1.py        # the second script uses two masks that the first one saves
python sam_part2.py        # downloads facebook/sam-vit-huge (2.6 GB) if it is not cached
```

<figure><img src="/img/papers/sam/part2-run.png" alt="Terminal output of sam_part2.py: the three masks of the tail, paw and remote clicks, the validity check of the head click, the single-output test, the second point, the point and box on the tail, the 11 rounds of the training game and the noisy boxes" loading="lazy" /><figcaption>The first 60 lines of the output of sam_part2.py, as it ran for this article.</figcaption></figure>

</details>

