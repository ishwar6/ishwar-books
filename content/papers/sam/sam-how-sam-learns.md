---
title: "How SAM Learns: Grade Only the Best of Three"
description: "The same click can have two right answers. SAM makes three masks and only the best one is corrected. We build the whole loss, focal, dice and the score, and compute it on real masks."
part: 3.4
covers: "§3 (Resolving ambiguity, Losses), Appendix A"
date: 2026-10-17
tags: [sam, segmentation, vision-transformer, attention, computer-vision]
---

A teacher says "draw what I point at" and touches a cat's ear. One day the right answer is the ear. The next day, for the same touch, it is the whole cat. A student with one sheet of paper ends up with a blur of both.

SAM faces this in training: a click on an ear comes with different correct masks. **How do you grade a model fairly when one question has several right answers, and how do you turn "wrong" into a number?** This page builds the loss of SAM from its pieces and then computes all of it for one real click.

## Resolving ambiguity {§3}

> [!PAPER] · §3 · page 5
> [![The Resolving ambiguity paragraph of Section 3: three mask outputs, whole, part and subpart, and the minimum loss](/img/papers/sam/p3-ambiguity-1.png)](/img/papers/sam/p3-ambiguity-1.png)
>
> [![The end of the paragraph: a confidence score, the estimated IoU, ranks the masks](/img/papers/sam/p3-ambiguity-2.png)](/img/papers/sam/p3-ambiguity-2.png)
>
> **What it says:** "With one output, the model will average multiple valid masks if given an ambiguous prompt." So SAM predicts several masks, and "3 mask outputs is sufficient to address most common cases (nested masks are often at most three deep: whole, part, and subpart)". "During training, we backprop only the minimum loss [15, 45, 64] over masks." A confidence score, the "estimated IoU", ranks the masks.
>
> **What it means:**
>
> The student has one drawing for two answers. Half of the time, the teacher wanted the ear; the other half, the cat. The safest single drawing is a blur: the ear in full, and the cat at half strength. That blur matches no answer well. This is "average multiple valid masks".
>
> The fix is to let the student give three drawings, and to grade only the best one. Now the student can draw the ear in one slot and the cat in another, and neither drawing is punished for the other meaning. Why three? Objects nest: a whole (the cat), a part (the head), a subpart (the ear). Three levels cover most clicks.
>
> "Backprop" is short for backpropagation, the step that computes how to change each weight. "Only the minimum" means that the two other masks get no correction from this example at all.

We can see the blur with real numbers. Take two valid answers for the ear click: "the ear" and "the cat". Nobody released a single-output SAM, so we build the blur ourselves. We average SAM's probabilities for its ear mask and its cat mask:

<figure><img src="/img/papers/sam/p3-average.png" alt="Three panels. Left: a small yellow mask on the cat's ear, 465 pixels. Middle: a blue mask over the whole left cat, 50,517 pixels. Right: a dark photo where the ear is bright and the whole cat glows at half strength, 46,982 pixels near probability 0.5" loading="lazy" /><figcaption>Two valid answers, made with box prompts, and the average of SAM's own click masks 1 and 3. The average is sure about the ear but unsure about the rest of the cat: 46,982 pixels have a probability between 0.4 and 0.6.</figcaption></figure>

```text
one output that averages "ear" and "cat" (probability 0.5 on the cat body):
  against the ear: mask loss 1.3399  (best of the three masks: 0.0152)
  against the cat: mask loss 0.5388  (best of the three masks: 0.0471)
  pixels with a probability between 0.4 and 0.6: 46,982 (a blurred, unsure mask)
```

The averaged mask is bad for both meanings. We build the loss step by step on this page. Here it is 88 times the best of SAM's three masks if the user wanted the ear. It is 11 times worse if the user wanted the cat. Three outputs remove the problem.

Appendix A gives the details:

> [!PAPER] · §A · page 17
> [![Appendix A: several output tokens predict several masks, only the lowest loss is backpropagated, and a small head estimates the IoU](/img/papers/sam/p3-a-ambiguity.png)](/img/papers/sam/p3-a-ambiguity.png)
>
> **What it says:** SAM uses "a small number of output tokens and predict[s] multiple masks simultaneously". It computes the loss for each mask, "but only backpropagate[s] from the lowest loss". A small head on "an additional output token" "estimates the IoU between each predicted mask and the object it covers".
>
> **What it means:**
>
> One output token gives one mask, so three masks need three mask tokens. The tokens start as three different learned vectors. Training then lets them move apart, so that each one can become good at one level. Nobody fixes the levels, and two of the three can still give nearly the same mask. In our runs, token 3 gave the largest mask. It gave the whole cat here, and a large region of the sofa for [a click on the remote control](sam-one-click-three-masks.md).
>
> The IoU head is a small network with its own token. It does not draw a mask, it grades the masks. It answers "how good is each of my three masks?". The user has no correct mask at prediction time, so the model must estimate the score by itself. These are the scores that you see next to each mask.

And one more detail explains the strange fourth mask token:

> [!PAPER] · §A · page 17
> [![Appendix A: a fourth output token gives the single mask for several prompts](/img/papers/sam/p3-a-fourth.png)](/img/papers/sam/p3-a-fourth.png)
>
> **What it says:** "we only predict a single mask when more than one prompt is given. This is accomplished by adding a fourth output token for an additional mask prediction. This fourth mask is never returned for a single prompt and is the only mask returned for multiple prompts."
>
> **What it means:**
>
> With two clicks, one on the ear and one on the body, the meaning is clear: the cat. Three masks would all be the cat, and the "best of three" rule would train only one slot by chance. So SAM has a separate token for the clear case. It gets a normal training signal every time.
>
> The decoder always computes all four masks. A switch, `multimask_output` in the code, only chooses which ones to return.

We printed all four masks for the single ear click:

```text
the four mask tokens for the single ear click (token 0 is the single-mask output for several prompts):
  token 0: predicted IoU 0.926       465 pixels
  token 1: predicted IoU 0.946       427 pixels
  token 2: predicted IoU 0.944       470 pixels
  token 3: predicted IoU 0.980    49,520 pixels
```

<figure><img src="/img/papers/sam/p3-four-tokens.png" alt="Four copies of the photo with the click on the ear. Token 0, token 1 and token 2 each show a small mask on the ear, of 465, 427 and 470 pixels. Token 3 shows an orange mask over the whole left cat, 49,520 pixels" loading="lazy" /><figcaption>All four mask tokens for the one click on the ear. Tokens 1 to 3 are the three masks that SAM returns for one click. Token 0 is the single-mask slot for several clicks; for one click, it gives the ear (465 pixels).</figcaption></figure>

Token 0 chose the ear. The paper uses this token when there are several prompts. In the released code, the caller chooses: three masks, or only this one. Tokens 1, 2 and 3 are the three masks that a user sees.

## The losses {§3}

> [!PAPER] · §3 · page 5
> [![The Losses and training paragraph of Section 3: focal loss and dice loss, and prompts sampled in 11 rounds per mask](/img/papers/sam/p3-losses-training.png)](/img/papers/sam/p3-losses-training.png)
>
> **What it says:** SAM supervises the masks "with the linear combination of focal loss [65] and dice loss [73]". It trains with "a mixture of geometric prompts". It "simulate[s] an interactive setup by randomly sampling prompts in 11 rounds per mask".
>
> **What it means:**
>
> "Supervise" means "compare with the correct answer and correct the model". The paragraph names two measures of error, focal loss and dice loss, and one training game. "Geometric prompts" are points, boxes and masks: prompts that describe a place, not words.
>
> "Linear combination" means a weighted sum: so much of one loss, plus so much of the other. Appendix A gives the weights:

> [!PAPER] · §A · page 17
> [![Appendix A: focal and dice loss in a 20:1 ratio, no deep supervision, and a mean-square-error loss for the IoU head](/img/papers/sam/p3-a-losses.png)](/img/papers/sam/p3-a-losses.png)
>
> **What it says:** "a 20:1 ratio of focal loss to dice loss". "Auxiliary deep supervision after each decoder layer is unhelpful." The IoU head is trained "with mean-square-error loss between the IoU prediction and the predicted mask's IoU with the ground truth mask", added "with a constant scaling factor of 1.0".
>
> **What it means:**
>
> There are three parts. Focal loss grades each pixel. Dice loss grades the overlap of the whole mask. The squared error grades the IoU head. The focal loss gets 20 times the weight of the dice loss, because it is usually a much smaller number.
>
> "Auxiliary deep supervision" means extra losses in the middle of a network, for example a mask after decoder layer 1 as well as after layer 2. The models that SAM borrows from, DETR [14] and MaskFormer [20], do this. SAM tried it and found no gain. With only two layers, there is little "middle" to supervise.

Now we take each part in turn, and then compute all of it on SAM's real masks.

We need a correct mask for that. Our photo has no hand-drawn mask, so we made two stand-in references with SAM itself, from box prompts. "The ear" is SAM's mask for a tight box around the ear (465 pixels). "The cat" is SAM's mask for a box around the left cat (50,517 pixels). The masks that we grade are the three masks of the single ear click.

> [!DEFINITION] Loss
> One number that measures how wrong the model is on one example. Training changes the weights a little at a time to make the loss smaller. The most common one for yes-or-no questions is **cross-entropy**, $$-\log$$ of the probability of the right answer.

### Focal loss: grade the hard pixels

Most pixels are easy. For our ear click, more than 99% of the photo is clearly "not the ear". Plain cross-entropy charges a small amount for each of these easy pixels, and hundreds of thousands of small amounts add up. The few hard pixels at the edge, where the model is really unsure, get lost in the crowd. Focal loss turns down the easy pixels.

$$
\text{FL}(p_t) = -\alpha_t \, (1 - p_t)^{\gamma} \log p_t, \qquad p_t = \begin{cases} p & \text{if } y = 1 \\ 1 - p & \text{if } y = 0 \end{cases}
$$

Read it from the right:

- $$p$$ is the probability that SAM gives to "inside" at one pixel, and $$y$$ is the correct answer (1 inside, 0 outside). $$p_t$$ is the probability of the *correct* answer. If the pixel is outside and $$p = 0.2$$, then $$p_t = 0.8$$.
- $$-\log p_t$$ is the cross-entropy: near 0 when $$p_t$$ is near 1, and large when $$p_t$$ is small.
- $$(1 - p_t)^{\gamma}$$ is the new factor, with $$\gamma = 2$$. For an easy pixel, $$p_t$$ is near 1, so the factor is near 0. For a hard pixel, the factor is near 1.
- $$\alpha_t$$ is a fixed weight for the two classes: $$\alpha = 0.25$$ for "inside" pixels and $$1 - \alpha = 0.75$$ for "outside" pixels. The paper does not give $$\alpha$$ or $$\gamma$$. We use $$\gamma = 2$$ and $$\alpha = 0.25$$, the values of the focal-loss paper [65] and of the code that SAM follows.
- The loss of the mask is the average over all pixels.

Three pixels show the effect:

| pixel | $$p_t$$ | cross-entropy $$-\log p_t$$ | $$(1 - p_t)^2$$ | focal loss |
|---|---|---|---|---|
| easy, inside, $$p = 0.9$$ | 0.9 | 0.1054 | 0.0100 | $$0.25 \times 0.0100 \times 0.1054 = 0.00026$$ |
| hard, inside, $$p = 0.3$$ | 0.3 | 1.2040 | 0.4900 | $$0.25 \times 0.4900 \times 1.2040 = 0.14749$$ |
| wrong, outside, $$p = 0.6$$ | 0.4 | 0.9163 | 0.3600 | $$0.75 \times 0.3600 \times 0.9163 = 0.24740$$ |

In cross-entropy, the hard pixel costs 11 times the easy one. In focal loss, it costs about 560 times as much. The easy pixel almost disappears from the sum. The factor $$(1 - p_t)^2$$ alone does this. It cuts the easy pixel from 0.105 to 0.001, and the hard one only from 1.20 to 0.59.

<figure class="fig"><svg viewBox="0 0 780 300" role="img" aria-label="Loss of one pixel against p_t, the probability that the model gives to the correct answer. Cross-entropy is minus log p_t. Focal loss multiplies it by (1 minus p_t) squared, so pixels that the model already gets right cost almost nothing."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="550" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0</text><line class="grid" x1="64" y1="195.0" x2="550" y2="195.0"/><text class="t-tick" x="56.0" y="199.0" text-anchor="end">1</text><line class="grid" x1="64" y1="140.0" x2="550" y2="140.0"/><text class="t-tick" x="56.0" y="144.0" text-anchor="end">2</text><line class="grid" x1="64" y1="85.0" x2="550" y2="85.0"/><text class="t-tick" x="56.0" y="89.0" text-anchor="end">3</text><line class="grid" x1="64" y1="30.0" x2="550" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">4</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">2</text><text class="t-tick" x="104.1" y="270.0" text-anchor="middle">10</text><text class="t-tick" x="154.2" y="270.0" text-anchor="middle">20</text><text class="t-tick" x="204.3" y="270.0" text-anchor="middle">30</text><text class="t-tick" x="254.4" y="270.0" text-anchor="middle">40</text><text class="t-tick" x="304.5" y="270.0" text-anchor="middle">50</text><text class="t-tick" x="354.6" y="270.0" text-anchor="middle">60</text><text class="t-tick" x="404.7" y="270.0" text-anchor="middle">70</text><text class="t-tick" x="454.8" y="270.0" text-anchor="middle">80</text><text class="t-tick" x="504.9" y="270.0" text-anchor="middle">90</text><text class="t-tick" x="550.0" y="270.0" text-anchor="middle">99</text><line class="axis" x1="64" y1="250" x2="550" y2="250"/><polyline class="l2" points="64.0,34.8 79.0,85.2 104.1,123.4 154.2,161.5 204.3,183.8 254.4,199.6 304.5,211.9 354.6,221.9 404.7,230.4 454.8,237.7 504.9,244.2 530.0,247.2 550.0,249.4"/><g class="mark"><title>cross-entropy  −log p_t, 2: 3.91</title><circle class="s2 ring" cx="64.0" cy="34.8" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 5: 3.00</title><circle class="s2 ring" cx="79.0" cy="85.2" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 10: 2.30</title><circle class="s2 ring" cx="104.1" cy="123.4" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 20: 1.61</title><circle class="s2 ring" cx="154.2" cy="161.5" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 30: 1.20</title><circle class="s2 ring" cx="204.3" cy="183.8" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 40: 0.92</title><circle class="s2 ring" cx="254.4" cy="199.6" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 50: 0.69</title><circle class="s2 ring" cx="304.5" cy="211.9" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 60: 0.51</title><circle class="s2 ring" cx="354.6" cy="221.9" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 70: 0.36</title><circle class="s2 ring" cx="404.7" cy="230.4" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 80: 0.22</title><circle class="s2 ring" cx="454.8" cy="237.7" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 90: 0.11</title><circle class="s2 ring" cx="504.9" cy="244.2" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 95: 0.05</title><circle class="s2 ring" cx="530.0" cy="247.2" r="5"/></g><g class="mark"><title>cross-entropy  −log p_t, 99: 0.01</title><circle class="s2 ring" cx="550.0" cy="249.4" r="5"/></g><polyline class="l3" points="64.0,43.4 79.0,101.3 104.1,147.4 154.2,193.3 204.3,217.6 254.4,231.9 304.5,240.5 354.6,245.5 404.7,248.2 454.8,249.5 504.9,249.9 530.0,250.0 550.0,250.0"/><g class="mark"><title>focal  −(1 − p_t)² log p_t, 2: 3.76</title><circle class="s3 ring" cx="64.0" cy="43.4" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 5: 2.70</title><circle class="s3 ring" cx="79.0" cy="101.3" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 10: 1.87</title><circle class="s3 ring" cx="104.1" cy="147.4" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 20: 1.03</title><circle class="s3 ring" cx="154.2" cy="193.3" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 30: 0.59</title><circle class="s3 ring" cx="204.3" cy="217.6" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 40: 0.33</title><circle class="s3 ring" cx="254.4" cy="231.9" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 50: 0.17</title><circle class="s3 ring" cx="304.5" cy="240.5" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 60: 0.08</title><circle class="s3 ring" cx="354.6" cy="245.5" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 70: 0.03</title><circle class="s3 ring" cx="404.7" cy="248.2" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 80: 0.01</title><circle class="s3 ring" cx="454.8" cy="249.5" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 90: 0.00</title><circle class="s3 ring" cx="504.9" cy="249.9" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 95: 0.00</title><circle class="s3 ring" cx="530.0" cy="250.0" r="5"/></g><g class="mark"><title>focal  −(1 − p_t)² log p_t, 99: 0.00</title><circle class="s3 ring" cx="550.0" cy="250.0" r="5"/></g><line class="grid" x1="556.0" y1="249.4" x2="566.0" y2="249.4"/><rect class="s2" x="570.0" y="244.4" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="253.4" text-anchor="start">cross-entropy  −log p_t: 0.01</text><line class="grid" x1="556.0" y1="250.0" x2="566.0" y2="266.4"/><rect class="s3" x="570.0" y="261.4" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="270.4" text-anchor="start">focal  −(1 − p_t)² log p_t: 0.00</text><text class="t-tick" x="307.0" y="290.0" text-anchor="middle">p_t, the probability of the correct answer (%)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">loss of one pixel</text></svg><figcaption>The loss of one pixel against p_t, the probability that the model gives to the correct answer (without the factor α). Cross-entropy still charges about 0.1 at p_t = 90%. Focal loss charges almost nothing once p_t is above 70%, and keeps most of the penalty for the hard pixels on the left.</figcaption></figure>

### Dice loss: grade the overlap

Focal loss looks at one pixel at a time. It does not care about the size of the object. A small ear of 465 pixels is less than 0.2% of the 307,200 pixels of the photo. So even a missing ear changes the average focal loss very little. Dice loss looks at the whole mask at once.

$$
L_{\text{dice}} = 1 - \frac{2 \sum_{i} p_i \, y_i + 1}{\sum_{i} p_i + \sum_{i} y_i + 1}
$$

Read it from the inside:

- $$\sum_i p_i y_i$$ adds the probabilities at the pixels that are truly inside. It is a soft version of the overlap $$|A \cap B|$$ of two masks.
- $$\sum_i p_i + \sum_i y_i$$ is the soft size of the predicted mask plus the size of the correct mask.
- The fraction is the **dice score**. Without the +1, it is 1 for a perfect mask and 0 for no overlap. The +1 keeps the fraction safe when both masks are empty. For masks of 0 and 1, it is a close relative of IoU: $$2|A \cap B| / (|A| + |B|)$$.
- The "+1" on the top and the bottom keeps the fraction defined when both masks are empty.
- $$1 -$$ the score changes "good" into "loss".

A tiny example with 4 pixels: $$p = (0.9, 0.8, 0.3, 0.1)$$ and $$y = (1, 1, 1, 0)$$. Without the +1:

$$
\text{dice} = \frac{2 \times (0.9 + 0.8 + 0.3)}{(0.9 + 0.8 + 0.3 + 0.1) + 3} = \frac{4.0}{5.1} = 0.7843, \qquad L_{\text{dice}} = 0.2157
$$

For masks of 0 and 1, dice and IoU always agree on the order of two masks, but dice is the milder number. Two masks of 427 and 470 pixels that share 424 have a dice score of $$2 \times 424 / (427 + 470) = 0.945$$. Their IoU is $$424 / 473 = 0.896$$.

The dice loss does not depend on the size of the picture. Take a mask that finds only half of a small ear and adds nothing wrong. Its dice score is $$2 \times 50 / (50 + 100) = 0.667$$ for 50 of 100 pixels. A mask that finds half of a cat gets the same. So dice loss protects the small objects, and focal loss sharpens the edges.

### The IoU head: grade the grader

$$
L_{\text{IoU}} = \big( \hat{s} - \text{IoU}(M, Y) \big)^2
$$

$$\hat{s}$$ is the score that the IoU head predicts for mask $$M$$. $$\text{IoU}(M, Y)$$ is the real IoU of $$M$$ with the correct mask $$Y$$, after the threshold at $$p = 0.5$$. The square of the difference is the **mean squared error**: a predicted 0.90 for a real IoU of 0.80 costs $$(0.90 - 0.80)^2 = 0.0100$$.

### All together: the minimum over three masks

Put the parts together. For one prompt with the three masks $$M_1, M_2, M_3$$, scores $$\hat{s}_1, \hat{s}_2, \hat{s}_3$$ and correct mask $$Y$$:

$$
L = \min_{k \in \{1, 2, 3\}} \Big[ 20 \, \text{FL}(M_k, Y) + L_{\text{dice}}(M_k, Y) \Big] \; + \; 1.0 \cdot \frac{1}{3} \sum_{k=1}^{3} \big( \hat{s}_k - \text{IoU}(M_k, Y) \big)^2
$$

The first part is the mask loss of the best mask only. The second part grades the IoU head. The paper does not say whether the IoU term uses all three masks or only the best one. We take the average of all three, because the head must score every mask that it returns.

Now the real numbers. The same three masks, graded against the two references:

```text
target: the ear
  mask    pixels    focal  20 x focal    dice  mask loss  true IoU  pred. IoU  (pred - true)^2  CE (for comparison)
  1          427   0.0001      0.0027  0.0472     0.0498     0.914      0.946           0.0010               0.0006
  2          470   0.0000      0.0006  0.0145     0.0152     0.981      0.944           0.0013               0.0001
  3       49,520   0.4899      9.7974  0.9820    10.7793     0.009      0.980           0.9431               0.6826
  the minimum mask loss is mask 2: 0.0152. Only mask 2 gets a gradient from the mask loss.
  IoU term (mean over the 3 masks): 0.3152;  total = 0.0152 + 1.0 x 0.3152 = 0.3303
target: the cat
  mask    pixels    focal  20 x focal    dice  mask loss  true IoU  pred. IoU  (pred - true)^2  CE (for comparison)
  1          427   1.0322     20.6436  0.9839    21.6275     0.008      0.946           0.8804               4.1283
  2          470   0.9960     19.9192  0.9819    20.9011     0.009      0.944           0.8750               3.9836
  3       49,520   0.0008      0.0157  0.0314     0.0471     0.976      0.980           0.0000               0.0128
  the minimum mask loss is mask 3: 0.0471. Only mask 3 gets a gradient from the mask loss.
  IoU term (mean over the 3 masks): 0.5851;  total = 0.0471 + 1.0 x 0.5851 = 0.6323
```

<figure class="fig"><svg viewBox="0 0 780 318" role="img" aria-label="The mask loss of each of the three masks for the ear click, against two targets. If the target is the ear, mask 2 has the smallest loss, 0.0152. If the target is the cat, mask 3 has the smallest loss, 0.0471. Only the mask with the minimum loss gets a gradient."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Mask loss (20 × focal + dice) of each of the 3 masks, log scale</text><line class="grid" x1="200.0" y1="40.0" x2="200.0" y2="290.0"/><text class="t-muted" x="200.0" y="306.0" text-anchor="middle">0.01</text><line class="grid" x1="316.6" y1="40.0" x2="316.6" y2="290.0"/><text class="t-muted" x="316.6" y="306.0" text-anchor="middle">0.1</text><line class="grid" x1="433.2" y1="40.0" x2="433.2" y2="290.0"/><text class="t-muted" x="433.2" y="306.0" text-anchor="middle">1</text><line class="grid" x1="549.8" y1="40.0" x2="549.8" y2="290.0"/><text class="t-muted" x="549.8" y="306.0" text-anchor="middle">10</text><text class="t-note" x="20.0" y="58.0" text-anchor="start">target: the ear</text><text class="t-tick" x="190.0" y="81.0" text-anchor="end">mask 1 (427 px)</text><g class="mark"><title>the ear, mask 1 (427 px): 0.0498</title><rect class="s4" x="200" y="68" width="81.3" height="18" rx="3"/></g><text class="t-val" x="287.3" y="82.0" text-anchor="start">0.0498</text><text class="t-tick t-strong" x="190.0" y="107.0" text-anchor="end">mask 2 (470 px)</text><g class="mark"><title>the ear, mask 2 (470 px): 0.0152</title><rect class="s3" x="200" y="94" width="21.1" height="18" rx="3"/></g><text class="t-on" x="227.1" y="108.0" text-anchor="start">0.0152   ← the minimum: only this mask learns</text><text class="t-tick" x="190.0" y="133.0" text-anchor="end">mask 3 (49,520 px)</text><g class="mark"><title>the ear, mask 3 (49,520 px): 10.7793</title><rect class="s4" x="200" y="120" width="353.6" height="18" rx="3"/></g><text class="t-val" x="559.6" y="134.0" text-anchor="start">10.7793</text><text class="t-note" x="20.0" y="174.0" text-anchor="start">target: the cat</text><text class="t-tick" x="190.0" y="197.0" text-anchor="end">mask 1 (427 px)</text><g class="mark"><title>the cat, mask 1 (427 px): 21.6275</title><rect class="s4" x="200" y="184" width="388.9" height="18" rx="3"/></g><text class="t-val" x="594.9" y="198.0" text-anchor="start">21.6275</text><text class="t-tick" x="190.0" y="223.0" text-anchor="end">mask 2 (470 px)</text><g class="mark"><title>the cat, mask 2 (470 px): 20.9011</title><rect class="s4" x="200" y="210" width="387.1" height="18" rx="3"/></g><text class="t-val" x="593.1" y="224.0" text-anchor="start">20.9011</text><text class="t-tick t-strong" x="190.0" y="249.0" text-anchor="end">mask 3 (49,520 px)</text><g class="mark"><title>the cat, mask 3 (49,520 px): 0.0471</title><rect class="s3" x="200" y="236" width="78.5" height="18" rx="3"/></g><text class="t-on" x="284.5" y="250.0" text-anchor="start">0.0471   ← the minimum: only this mask learns</text></svg><figcaption>The mask loss of each of the three masks, on a log scale. If the user wanted the ear, mask 2 wins with 0.0152. If the user wanted the cat, mask 3 wins with 0.0471. The other two masks get no gradient from the mask loss.</figcaption></figure>

Read the table in four steps.

**The minimum moves with the target.** The same three masks get the minimum at mask 2 for the ear, and at mask 3 for the cat. For the cat, the two ear masks have losses of about 21. For the ear, the cat mask has 10.8. With a plain sum over the three masks, these large numbers would force every mask toward the same answer.

The minimum ignores them. This is the whole trick of ambiguity in one line.

**Why the factor 20?** The focal loss is an average over 307,200 pixels, and most of them are easy, so it is usually tiny. For mask 3 against the cat, it is 0.0008, and the dice loss is 0.0314. Times 20, the focal loss becomes 0.0157, the same size as the dice loss. For a bad mask, the focal part dominates: 20.64 against 0.98 for mask 1 against the cat.

**The IoU term is large here.** Mask 3 predicted 0.980, but its IoU with "the ear" is only 0.009. That costs 0.94 alone. So the IoU head is punished whenever the annotator wanted a different level of the nest, and it cannot know which level that is.

With our average over the three scores, the best guess is the *expected* IoU over the possible meanings. The paper does not say if all three scores learn or only the one of the winning mask. We chose the average for this example.

> [!TAKEAWAYS] Key takeaways
> - **Best of three.** SAM makes three masks, and only the one with the lowest loss learns from the mask loss. So each one can keep its own meaning.
> - **Focal loss** grades each pixel and turns down the easy ones. **Dice loss** grades the overlap of the whole mask, so small objects count.
> - **The mask loss** is 20 × focal + dice. For the ear click, mask 2 wins for the target "ear" (0.0152) and mask 3 for "cat" (0.0471).
> - **The score is trained too,** with the squared error between the predicted and the true IoU.
> - **One blurred answer is bad for everybody:** 88 times worse for the ear and 11 times worse for the cat.

## Check yourself

<details>
<summary>The three mask losses are 0.9, 0.2 and 5.0. What does the mask part of the loss add, and which masks learn from it?</summary>

It adds 0.2, and only the second mask learns from it. The IoU part still grades the scores.

</details>

<details>
<summary>A pixel outside the object gets <i>p</i> = 0.1. What is its <i>p</i><sub>t</sub>, and is it easy or hard?</summary>

$$p_t = 1 - 0.1 = 0.9$$, so it is easy. Its focal loss is $$0.75 \times 0.01 \times 0.105 = 0.0008$$.

</details>

<details>
<summary>Why is there a fourth mask token?</summary>

With several prompts the meaning is clear, and three masks would all be the same. One separate token then gets a normal training signal every time.

</details>

## Try it yourself

Take the tiny dice example with $$y = (1, 1, 1, 0)$$ and change the third probability from 0.3 to 0.9. The overlap becomes 2.6 and the sum of the probabilities 2.7. Show that the dice loss falls from 0.2157 to about 0.0877.

**Next:** [The training recipe](sam-the-training-recipe.md) puts this loss into a run of 90,000 steps and counts what each part costs.

