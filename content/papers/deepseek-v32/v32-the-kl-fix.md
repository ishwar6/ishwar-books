---
title: "The KL Fix: A Leash That Pulls the Right Way"
description: "What KL divergence is, how to estimate it from a few words, why the usual estimate can give one rare word a weight of almost -5,000, and how one ratio repairs it."
part: 6.2
covers: "§3.1, Equation 7"
date: 2027-01-01
tags: [deepseek, reinforcement-learning, grpo, llm]
---

A dog on a leash may explore, but it cannot run away. Now imagine a leash with a fault. Most of the time it is fine. But now and then it pulls back far too hard.

In training, the dog is the new model. You are the **reference**, a saved copy of an earlier model. The leash is a fee, the KL term of Equation 5. The model can learn from its marks, and the fee helps it stay close to normal writing. This page finds the fault and repairs it.

## What the leash measures

Mira is at the shelf again: "she looked inside the blue ...". To keep it small, our models know only three words.

| Word | New model | Old model | Reference |
|---|---|---|---|
| teapot | 0.70 | 0.60 | 0.50 |
| cup | 0.25 | 0.30 | 0.25 |
| box | 0.05 | 0.10 | 0.25 |

Each model has its own job:

| Model | Its job |
|---|---|
| **old** | wrote the answers that we practise on |
| **new** | learns from them, so its chances change |
| **reference** | stays fixed, so that we can measure how far the new model went |

Two ratios come from this table. Keep them apart. **New ÷ old** corrects how often a word appears in our sample. **Reference ÷ new** helps to measure how differently the two models treat a word.

How far is the new model from the reference? We need one number.

> [!DEFINITION] KL divergence
> An average **extra** surprise. A model is more surprised by a word that it finds unlikely. Draw words from the new model, and ask how much more they surprise the reference. For each word this is the logarithm of (new chance / reference chance). Average these with the **new** chances. The result is 0 if the two models agree everywhere, and above 0 if they do not.

$$
\mathrm{KL}(\pi_\theta \,\|\, \pi_{ref}) = \sum_{\text{words}} \pi_\theta \,\log\frac{\pi_\theta}{\pi_{ref}}
$$

$$\pi_\theta$$ is the new model and $$\pi_{ref}$$ the reference. The double bar reads "compared with". The order matters: swap the two and you get another number.

By hand, with the natural logarithm (`math.log` in Python):

1. teapot: $$0.70 \times \log(0.70/0.50) \approx 0.70 \times 0.33647 \approx 0.23553$$
2. cup: $$0.25 \times \log(1) = 0$$
3. box: $$0.05 \times \log(0.05/0.25) = 0.05 \times (-1.60944) \approx -0.08047$$

The sum is about **0.1551**. We keep the long numbers and round only at the end. This is the true KL. Every method below tries to hit it.

## Why not just compute it?

V3.2 gives 129,280 scores at each place, not three. (Its tokenizer uses 128,815 of them.) The full sum needs all those chances, from two models, at every place in every answer. It is much lighter to store one number for each model and place: the chance of the word that was written.

Can we estimate the whole sum from the words that we saw? John Schulman wrote a short, much used [note on this](http://joschu.net/blog/kl-approx.html) in 2020. Let $$x = \pi_{ref}/\pi_\theta$$ for the word that we saw. GRPO uses his third estimate:

$$
k_3 = x - \log x - 1
$$

| | teapot | cup | box | Average, words from the new model |
|---|---|---|---|---|
| $$k_3$$ | 0.0508 | 0 | 2.3906 | 0.1551, correct |

<details><summary>Why not his first or second estimate?</summary>

| Estimate | Formula | teapot | cup | box | Average, words from the new model |
|---|---|---|---|---|---|
| $$k_1$$ | $$-\log x$$ | 0.3365 | 0 | -1.6094 | 0.1551, correct |
| $$k_2$$ | $$\frac{1}{2}(\log x)^2$$ | 0.0566 | 0 | 1.2951 | 0.1044, wrong |

$$k_1$$ is just the definition, one word at a time. It is right on average, but one word can give a negative value. $$k_2$$ is never negative, but its average is off. $$k_3$$ has both good sides.

</details>

> [!DEFINITION] Unbiased
> An estimate is unbiased if its average over all possible samples is the true value. Single samples can still be far off.

### Where k3 comes from

Start with the definition for one word, $$-\log x$$. Now add something that is zero on average. Look at the average of $$x$$, with words from the new model:

$$
\sum_{\text{words}} \pi_\theta \cdot \frac{\pi_{ref}}{\pi_\theta} = \sum_{\text{words}} \pi_{ref} = 1
$$

So $$x - 1$$ is zero on average, and we may add it for free. (This needs one condition: every word that the reference can say must be possible for the new model. A plain softmax gives every word some chance. If unlikely words are cut off, as on [a later page](v32-keep-routing-and-mask.md), the reference needs care too.)

$$
k_3 = -\log x + (x - 1)
$$

And why is it never negative? The line $$x - 1$$ touches the curve $$\log x$$ at $$x = 1$$ and lies above it everywhere else. $$k_3$$ is the gap.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="The curve log x and its tangent line x minus 1 touch at x = 1. Elsewhere the line lies above the curve. The height of the gap between them is the k3 estimate, so it is never negative. At x = 2 the line is at 1 and the curve at 0.69: the gap is 0.31. At x = 4 the line is at 3 and the curve at 1.39: the gap is 1.61."><path class="sk-l0" d="M39.1 261.4 C148.8 263.7, 256.1 263.6, 579.3 261.4 M39.8 261.9 C228.3 264.7, 417.7 264.7, 580 261.7"/><path class="sk-l2 sk-thick" d="M72.2 327.6 C166.6 266.6, 263.1 208.6, 549.5 35.7 M71.7 326.4 C250.5 217.3, 427.4 109.8, 549.9 34.8"/><text class="sk-t sk-c2 sk-b" x="425.8" y="46" font-size="21" text-anchor="end">line: x - 1</text><path class="sk-l1 sk-thick" d="M83.4 377.7 C86.8 370.7, 96.6 347.6, 102.8 336.1 C109 324.6, 114.4 316.3, 120.6 308.6 C126.9 300.9, 134.1 295.7, 140.4 290.2 C146.8 284.6, 152.7 280.1, 158.9 275.4 C165.2 270.7, 171.6 265.9, 177.9 261.9 C184.3 257.9, 190.7 255.1, 197 251.7 C203.3 248.2, 209.3 244.3, 215.7 241.4 C222.1 238.4, 228.9 236.3, 235.4 234 C241.8 231.6, 248 229.5, 254.2 227.1 C260.5 224.7, 266.8 221.7, 272.9 219.5 C279.1 217.4, 285.1 216.2, 291.3 214.4 C297.6 212.6, 304.1 210.7, 310.3 208.8 C316.5 206.8, 322.2 204.5, 328.6 202.7 C335 200.9, 342.1 199.7, 348.5 198 C354.9 196.3, 360.6 193.8, 366.9 192.4 C373.2 191, 380.1 190.7, 386.5 189.5 C392.8 188.4, 399 187, 405.2 185.6 C411.4 184.2, 417.5 182.6, 423.6 181.2 C429.7 179.9, 435.5 178.9, 441.8 177.6 C448 176.2, 454.4 174.2, 460.9 173.1 C467.3 172, 474 171.7, 480.5 170.9 C486.9 170.1, 493.7 169.1, 499.8 168.1 C505.9 167.1, 510.9 166, 516.9 165 C523 163.9, 529.4 162.9, 535.9 161.9 C542.5 160.9, 552.9 159.3, 556.2 158.9 M82.2 376.9 C85.6 369.5, 95.5 346, 102.2 334.7 C108.9 323.5, 116.1 317.1, 122.5 309.4 C128.9 301.6, 134.4 294.4, 140.7 288.4 C147.1 282.4, 154.1 277.9, 160.5 273.3 C166.9 268.8, 172.8 264.8, 179 261 C185.2 257.3, 191.6 254.2, 197.6 250.8 C203.6 247.4, 208.8 243.8, 214.9 240.8 C221 237.8, 228.2 235.3, 234.4 233 C240.7 230.7, 245.9 229.3, 252.4 227.1 C258.9 225, 267.1 222.3, 273.5 220.2 C279.8 218.1, 284.1 216.4, 290.3 214.5 C296.4 212.6, 304.3 210.6, 310.5 208.6 C316.8 206.6, 321.4 204.4, 327.8 202.6 C334.3 200.8, 342.4 199.3, 349 197.7 C355.7 196.1, 361.6 194.7, 367.7 193 C373.9 191.3, 379.8 189.2, 385.9 187.6 C392 186, 398.4 184.5, 404.5 183.4 C410.6 182.4, 416.4 182.8, 422.6 181.6 C428.8 180.4, 435.6 177.5, 441.8 176.3 C448 175.2, 453.4 175.7, 459.9 174.6 C466.4 173.6, 474.2 171.2, 480.9 170 C487.6 168.9, 494.1 168.7, 500.2 167.8 C506.4 166.9, 511.7 165.5, 517.7 164.6 C523.8 163.7, 530.6 163.2, 536.8 162.3 C542.9 161.3, 551.3 159.4, 554.6 158.9"/><text class="sk-t sk-c1 sk-b" x="384.5" y="226" font-size="21" text-anchor="start">curve: log x</text><path class="sk-l3 sk-thick" d="M294.4 189.6 C294.9 196.3, 296.6 199.7, 293.9 214.4 M296.6 189.6 C295.5 193.8, 296.1 198.9, 295.1 212.9"/><text class="sk-t sk-c3 sk-b" x="284.2" y="169.84" font-size="20" text-anchor="end">x = 2: gap 0.31</text><path class="sk-l3 sk-thick" d="M533.6 44.5 C533.9 70.1, 535.4 93.4, 531.2 162.3 M533 47 C532.1 74.3, 532.3 101.2, 531.6 162.2"/><text class="sk-t sk-c3 sk-b" x="522.56" y="138.16" font-size="20" text-anchor="end">gap 1.61</text><circle class="sk-f3" cx="178" cy="262" r="7"/><path class="sk-l3" d="M180.4 256.7 C181.8 257, 183.7 257.2, 184.2 258.5 C184.8 259.7, 184.3 262.6, 183.9 264 C183.5 265.3, 183.1 265.7, 182 266.5 C181 267.4, 179 268.9, 177.7 268.9 C176.3 268.9, 175.2 267.8, 174.2 266.8 C173.1 265.7, 171.6 264.2, 171.3 262.7 C171.1 261.1, 171.9 258.5, 172.6 257.2 C173.3 256, 174.1 255.4, 175.7 255.3 C177.2 255.3, 180.8 256.6, 181.8 257 C182.9 257.4, 182 257.7, 181.8 257.5 M176.9 255.6 C178.4 255.1, 180 254.1, 181.1 254.8 C182.2 255.4, 182.9 258.5, 183.5 259.7 C184.1 260.9, 185.1 261, 184.8 262 C184.6 263, 183 264.6, 182.1 265.8 C181.2 266.9, 180.7 268.8, 179.5 268.9 C178.4 268.9, 176.7 267.2, 175.2 266 C173.8 264.8, 171.6 262.8, 171 261.9 C170.5 260.9, 171 261.2, 172 260.2 C172.9 259.2, 175.8 256.5, 176.6 255.8 C177.4 255.1, 176.7 255.9, 176.7 256.1"/><text class="sk-t sk-c3" x="192" y="290" font-size="20" text-anchor="start">x = 1: no gap</text><text class="sk-t" x="532" y="290" font-size="19.5" text-anchor="middle">x = 4</text><text class="sk-t sk-b" x="300" y="386" font-size="22" text-anchor="middle">the gap is k3: never below zero</text></svg><figcaption>At x = 2 the gap is 2 - 0.69 - 1 = 0.31. At x = 4 it is 4 - 1.39 - 1 = 1.61.</figcaption></figure>

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1, Equation 4 · page 14
> [![DeepSeekMath estimates the KL with k3](/img/papers/deepseek-v32/p6-math-k3.png)](/img/papers/deepseek-v32/p6-math-k3.png)
>
> **What it says:** This is an "unbiased estimator", "which is guaranteed to be positive".
>
> **What it means:**
>
> GRPO has used $$k_3$$ since its first paper. To be exact, one value is zero when the two chances are equal. And "unbiased" has a condition that is easy to miss: the words must come from the **new** model.

## The first fault: the wrong model wrote the words

In GRPO the words come from the **old** model. The free term was free only for words from the new model. Average $$k_3$$ with the old chances:

$$
0.60 \times 0.0508 + 0.30 \times 0 + 0.10 \times 2.3906 = 0.2695
$$

The truth is 0.1551. The estimate is 74% too high, because the old model says "box" twice as often as the new one does.

So give each "box" half the weight. This is importance sampling again:

| The word "box" | Calculation | Result |
|---|---|---|
| what the old samples give | $$0.10 \times 2.3906$$ | 0.2391 |
| the correction, new ÷ old | $$0.05 / 0.10$$ | 0.5 |
| after the correction | $$0.10 \times 0.5 \times 2.3906$$ | 0.1195 |
| what we want | $$0.05 \times 2.3906$$ | 0.1195 |

> [!PAPER] · §3.1, Equation 7 · page 7
> [![Equation 7: k3 times the ratio of the current and the old policy](/img/papers/deepseek-v32/p6-equation7.png)](/img/papers/deepseek-v32/p6-equation7.png)
>
> **What it says:** They correct the K3 estimator "to obtain an unbiased KL estimate using the importance-sampling ratio".
>
> **What it means:**
>
> It is the old estimate with one factor in front. The factor is the ratio of Equation 6, which the program has already computed. So the repair is almost free.

$$
\mathbb{D}_{KL} = \frac{\pi_\theta}{\pi_{old}}\left(\frac{\pi_{ref}}{\pi_\theta} - \log\frac{\pi_{ref}}{\pi_\theta} - 1\right)
$$

All chances are for the one word that was written, after the same text before it. Check the average over words from the old model. As before, the old model must be able to say every word that the new one can:

$$
\sum_{\text{words}} \pi_{old}\cdot\frac{\pi_\theta}{\pi_{old}}\,k_3 = \sum_{\text{words}} \pi_\theta\, k_3 = \mathrm{KL}(\pi_\theta \,\|\, \pi_{ref})
$$

By hand, the ratios are $$0.70/0.60 = 1.1667$$, $$0.8333$$ and $$0.5$$. So the average is $$0.60 \times 1.1667 \times 0.0508 + 0 + 0.10 \times 0.5 \times 2.3906 = 0.1551$$. Correct again.

## The second fault: how hard it pulls

Two lines can cross at the same point and still have different slopes. Two formulas can do the same. They give the same number today, but they react differently when the model changes.

Training follows the slope, called the **gradient**: in which direction, and how hard, to push each weight. This is where the larger trouble was.

> [!PAPER] · §3.1 · page 7
> [![The gradient of K3 gives unbounded weights when the new chance is far below the reference](/img/papers/deepseek-v32/p6-gradient.png)](/img/papers/deepseek-v32/p6-gradient.png)
>
> **What it says:** With the repair, "the gradient of this KL estimator becomes unbiased". The original K3 "assigns disproportionately large, unbounded weights to maximize the likelihood of these tokens" when $$\pi_\theta \ll \pi_{ref}$$.
>
> **What it means:**
>
> Take a word that the reference likes and the new model almost never says. The leash should pull it back a little. The old formula can give it a huge weight, and one rare word can then rule the whole step.

We can show it in two short steps. Write $$g = \nabla_\theta \log \pi_\theta$$. This is the direction that makes the written word more likely. Two rules are enough: $$\nabla \pi_\theta = \pi_\theta\, g$$, and the old model and the reference are fixed.

**The gradient of k3.** Here $$x = \pi_{ref}/\pi_\theta$$, so $$\nabla x = -x\,g$$ and $$\nabla(-\log x) = +g$$. Add them:

$$
\nabla k_3 = (1 - x)\,g = \left(1 - \frac{\pi_{ref}}{\pi_\theta}\right) g
$$

If $$\pi_\theta$$ goes to 0 and the reference stays, the fraction grows without end. That is the "unbounded weight".

**The gradient of Equation 7.** First multiply out the brackets:

$$
\mathbb{D}_{KL} = \frac{\pi_{ref}}{\pi_{old}} + \frac{\pi_\theta}{\pi_{old}}\log\frac{\pi_\theta}{\pi_{ref}} - \frac{\pi_\theta}{\pi_{old}}
$$

The dangerous fraction is now $$\pi_{ref}/\pi_{old}$$. The new model is not in it, so its gradient is 0. The middle term is a product, so it gives two parts. The last term gives one:

$$
\nabla\left[\frac{\pi_\theta}{\pi_{old}}\log\frac{\pi_\theta}{\pi_{ref}}\right] = \frac{\pi_\theta}{\pi_{old}}\left(\log\frac{\pi_\theta}{\pi_{ref}} + 1\right) g, \qquad \nabla\left[-\frac{\pi_\theta}{\pi_{old}}\right] = -\frac{\pi_\theta}{\pi_{old}}\, g
$$

The $$+1$$ cancels against the last term:

$$
\nabla \mathbb{D}_{KL} = \frac{\pi_\theta}{\pi_{old}}\log\frac{\pi_\theta}{\pi_{ref}}\; g
$$

Now let $$\pi_\theta$$ go to 0, with the old and the reference chance fixed. The logarithm becomes more negative, but its size grows slowly, and the factor $$\pi_\theta$$ in front shrinks faster. The weight goes to **zero**.

Try the word "box" with new chance 0.05. $$k_3$$ gives $$1 - 0.25/0.05 = -4$$. Equation 7 gives $$0.5 \times \log(0.2) = -0.805$$.

Equation 5 **subtracts** the fee, so training moves against this sign. A negative weight therefore pushes the word up. Now let the new chance fall further. In the picture, read from right to left.

<figure class="fig"><svg viewBox="0 0 560 362" role="img" aria-label="Two curves on logarithmic axes, sizes without signs. As the new chance of the word box falls from 0.1 to 0.00005, the k3 weight grows from 1.5 to 4,999. The weight of Equation 7 falls from 0.92 to 0.004."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">How strongly one "box" in the text affects training</text><line class="grid" x1="74" y1="310.0" x2="514" y2="310.0"/><text class="t-tick" x="66.0" y="314.0" text-anchor="end">0.001</text><line class="grid" x1="74" y1="247.5" x2="514" y2="247.5"/><text class="t-tick" x="66.0" y="251.5" text-anchor="end">0.1</text><line class="grid" x1="74" y1="185.0" x2="514" y2="185.0"/><text class="t-tick" x="66.0" y="189.0" text-anchor="end">10</text><line class="grid" x1="74" y1="122.5" x2="514" y2="122.5"/><text class="t-tick" x="66.0" y="126.5" text-anchor="end">1,000</text><line class="grid" x1="74" y1="60.0" x2="514" y2="60.0"/><text class="t-tick" x="66.0" y="64.0" text-anchor="end">100,000</text><text class="t-tick" x="74.0" y="330.0" text-anchor="middle">0.00001</text><text class="t-tick" x="174.0" y="330.0" text-anchor="middle">0.0001</text><text class="t-tick" x="274.1" y="330.0" text-anchor="middle">0.001</text><text class="t-tick" x="374.1" y="330.0" text-anchor="middle">0.01</text><text class="t-tick" x="474.2" y="330.0" text-anchor="middle">0.1</text><line class="axis" x1="74" y1="310" x2="514" y2="310"/><polyline class="l2" points="74.0,78.8 79.4,80.5 84.9,82.2 90.3,83.9 95.7,85.6 101.2,87.3 106.6,89.0 112.0,90.7 117.4,92.4 122.9,94.1 128.3,95.8 133.7,97.5 139.2,99.2 144.6,100.9 150.0,102.6 155.5,104.3 160.9,106.0 166.3,107.7 171.8,109.4 177.2,111.0 182.6,112.7 188.0,114.4 193.5,116.1 198.9,117.8 204.3,119.5 209.8,121.2 215.2,122.9 220.6,124.6 226.1,126.3 231.5,128.0 236.9,129.7 242.3,131.4 247.8,133.1 253.2,134.8 258.6,136.5 264.1,138.2 269.5,139.9 274.9,141.6 280.4,143.3 285.8,145.0 291.2,146.7 296.7,148.5 302.1,150.2 307.5,151.9 312.9,153.6 318.4,155.3 323.8,157.0 329.2,158.7 334.7,160.5 340.1,162.2 345.5,163.9 351.0,165.6 356.4,167.4 361.8,169.1 367.3,170.9 372.7,172.6 378.1,174.4 383.5,176.2 389.0,178.0 394.4,179.8 399.8,181.6 405.3,183.4 410.7,185.3 416.1,187.2 421.6,189.1 427.0,191.0 432.4,193.0 437.8,195.0 443.3,197.1 448.7,199.3 454.1,201.5 459.6,203.8 465.0,206.3 470.4,208.8 475.9,211.6 481.3,214.7 486.7,218.1 492.2,222.0 497.6,226.8 503.0,233.2 508.4,243.3"/><polyline class="l1" points="74.0,309.8 79.4,308.3 84.9,306.8 90.3,305.3 95.7,303.7 101.2,302.2 106.6,300.7 112.0,299.2 117.4,297.7 122.9,296.2 128.3,294.7 133.7,293.2 139.2,291.6 144.6,290.2 150.0,288.7 155.5,287.2 160.9,285.7 166.3,284.2 171.8,282.7 177.2,281.2 182.6,279.8 188.0,278.3 193.5,276.8 198.9,275.3 204.3,273.9 209.8,272.4 215.2,271.0 220.6,269.5 226.1,268.1 231.5,266.7 236.9,265.2 242.3,263.8 247.8,262.4 253.2,261.0 258.6,259.5 264.1,258.1 269.5,256.7 274.9,255.3 280.4,254.0 285.8,252.6 291.2,251.2 296.7,249.9 302.1,248.5 307.5,247.2 312.9,245.8 318.4,244.5 323.8,243.2 329.2,241.9 334.7,240.6 340.1,239.3 345.5,238.0 351.0,236.8 356.4,235.6 361.8,234.3 367.3,233.1 372.7,231.9 378.1,230.8 383.5,229.6 389.0,228.5 394.4,227.4 399.8,226.4 405.3,225.3 410.7,224.3 416.1,223.4 421.6,222.4 427.0,221.6 432.4,220.7 437.8,220.0 443.3,219.3 448.7,218.7 454.1,218.2 459.6,217.8 465.0,217.5 470.4,217.4 475.9,217.5 481.3,217.9 486.7,218.7 492.2,220.0 497.6,222.2 503.0,225.9 508.4,233.5"/><g class="mark"><title>k3, new chance 0.1: 1.5</title><circle class="s2 ring" cx="474.2" cy="210.7" r="5"/></g><g class="mark"><title>Equation 7, new chance 0.1: 0.9163</title><circle class="s1 ring" cx="474.2" cy="217.4" r="5"/></g><g class="mark"><title>k3, new chance 0.05: 4</title><circle class="s2 ring" cx="444.1" cy="197.4" r="5"/></g><g class="mark"><title>Equation 7, new chance 0.05: 0.8047</title><circle class="s1 ring" cx="444.1" cy="219.2" r="5"/></g><g class="mark"><title>k3, new chance 0.005: 49</title><circle class="s2 ring" cx="344.0" cy="163.4" r="5"/></g><g class="mark"><title>Equation 7, new chance 0.005: 0.1956</title><circle class="s1 ring" cx="344.0" cy="238.4" r="5"/></g><g class="mark"><title>k3, new chance 0.0005: 499</title><circle class="s2 ring" cx="244.0" cy="131.9" r="5"/></g><g class="mark"><title>Equation 7, new chance 0.0005: 0.03107</title><circle class="s1 ring" cx="244.0" cy="263.4" r="5"/></g><g class="mark"><title>k3, new chance 5e-05: 4999</title><circle class="s2 ring" cx="143.9" cy="100.7" r="5"/></g><g class="mark"><title>Equation 7, new chance 5e-05: 0.004259</title><circle class="s1 ring" cx="143.9" cy="290.3" r="5"/></g><text class="t-strong" x="174.0" y="94.7" text-anchor="start">k3: no upper limit</text><text class="t-strong" x="191.7" y="295.2" text-anchor="start">Equation 7: here never above 0.92</text><text class="t-note" x="514.0" y="74.0" text-anchor="end">← "box" becomes rarer</text><text class="t-tick" x="20.0" y="40.0" text-anchor="start">size of the weight, ignoring its sign</text><text class="t-tick" x="294.0" y="352.0" text-anchor="middle">chance that the new policy gives to "box" (old 0.10, reference 0.25)</text></svg><figcaption>The size of each weight, without its sign. Both axes grow by factors. At a new chance of 0.00005, k3 has weight 4,999 and Equation 7 has 0.004.</figcaption></figure>

In this example, the size of the weight of Equation 7 never passes 0.92 while the new chance is below the reference.

<details><summary>Where does 0.92 come from?</summary>

Set the slope of $$\pi_\theta \log(\pi_{ref}/\pi_\theta)$$ to zero. The top is at $$\pi_\theta = \pi_{ref}/e$$, where $$e \approx 2.718$$. The limit is:

$$
\frac{\pi_{ref}}{e\;\pi_{old}} = \frac{0.25}{2.718 \times 0.10} = 0.92
$$

It depends on the old chance. If the old chance is tiny too, the limit is high. With new chance 0.01, reference 0.25 and old chance 0.000001, the weight of Equation 7 is about -32,189. The weight of $$k_3$$ is only -24 there.

</details>

### Does it pull the right way?

A weight for one word is not the whole story. A model gives each word a **score**, and softmax turns the scores into chances. So we measured the average slope for each score, with exact sums, and compared it with the true KL. Training lowers the fee, so it moves **against** the slope.

<details><summary>From the weights to a slope for each score</summary>

Let $$z_j$$ be the score of word $$j$$, and $$p_j$$ its new chance. If word $$i$$ was written, the slope of $$\log p_i$$ for the score $$z_j$$ is $$1 - p_j$$ when $$i = j$$, and $$-p_j$$ otherwise. Let $$b_i$$ be the chance that word $$i$$ is written, and $$w_i$$ its weight. The average slope is:

$$
b_j w_j - p_j \sum_i b_i w_i
$$

Take "cup" under plain $$k_3$$, with words from the old model. Its own weight is 0. But the other words still push its score: $$0 - 0.25 \times (0.60 \times 0.2857 + 0.10 \times (-4)) = +0.0571$$.

</details>

[![Terminal: exact averages, one million samples, the slopes for each word, and the weights for the word box](/img/papers/deepseek-v32/v32_part6_kl-run.png)](/img/papers/deepseek-v32/v32_part6_kl-run.png)

<figure class="fig"><svg viewBox="0 0 670 344" role="img" aria-label="For teapot, cup and box the slopes of the true KL are 0.127, -0.039 and -0.088. Equation 7 gives the same. k3 with old samples gives 0.331, 0.057 and -0.389."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Average slope for the score of each word</text><text class="t-strong" x="20.0" y="94.0" text-anchor="start">teapot</text><text class="t-note" x="216.0" y="67.0" text-anchor="end">true KL</text><rect class="s3" x="440.0" y="52" width="50.8" height="19" rx="3"/><text class="t-val" x="497.8" y="66.0" text-anchor="start">+0.127</text><text class="t-note" x="216.0" y="91.0" text-anchor="end">Equation 7</text><rect class="s1" x="440.0" y="76" width="50.8" height="19" rx="3"/><text class="t-val" x="497.8" y="90.0" text-anchor="start">+0.127</text><text class="t-note" x="216.0" y="115.0" text-anchor="end">k3, old samples</text><rect class="s2" x="440.0" y="100" width="132.6" height="19" rx="3"/><text class="t-val" x="579.6" y="114.0" text-anchor="start">+0.331</text><text class="t-strong" x="20.0" y="186.0" text-anchor="start">cup</text><text class="t-note" x="216.0" y="159.0" text-anchor="end">true KL</text><rect class="s3" x="424.5" y="144" width="15.5" height="19" rx="3"/><text class="t-val" x="417.5" y="158.0" text-anchor="end">-0.039</text><text class="t-note" x="216.0" y="183.0" text-anchor="end">Equation 7</text><rect class="s1" x="424.5" y="168" width="15.5" height="19" rx="3"/><text class="t-val" x="417.5" y="182.0" text-anchor="end">-0.039</text><text class="t-note" x="216.0" y="207.0" text-anchor="end">k3, old samples</text><rect class="s2" x="440.0" y="192" width="22.9" height="19" rx="3"/><text class="t-val" x="469.9" y="206.0" text-anchor="start">+0.057</text><text class="t-strong" x="20.0" y="278.0" text-anchor="start">box</text><text class="t-note" x="216.0" y="251.0" text-anchor="end">true KL</text><rect class="s3" x="404.7" y="236" width="35.3" height="19" rx="3"/><text class="t-val" x="397.7" y="250.0" text-anchor="end">-0.088</text><text class="t-note" x="216.0" y="275.0" text-anchor="end">Equation 7</text><rect class="s1" x="404.7" y="260" width="35.3" height="19" rx="3"/><text class="t-val" x="397.7" y="274.0" text-anchor="end">-0.088</text><text class="t-note" x="216.0" y="299.0" text-anchor="end">k3, old samples</text><rect class="s2" x="284.6" y="284" width="155.4" height="19" rx="3"/><text class="t-val" x="277.6" y="298.0" text-anchor="end">-0.389</text><line class="axis" x1="440" y1="44" x2="440" y2="312"/><text class="t-tick" x="432.0" y="332.0" text-anchor="end">training raises the score</text><text class="t-tick" x="448.0" y="332.0" text-anchor="start">training lowers the score</text></svg><figcaption>Equation 7 has the same slopes as the true KL. The plain k3 pushes too hard, and it moves the score of "cup" in the wrong direction.</figcaption></figure>

Look at the "cup" row. The true KL raises its score, and the plain $$k_3$$ lowers it. (Its chance depends on all three scores, so the chance need not fall.)

Roll down both slopes:

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_v32_leash"></div><figcaption>The true KL as a valley over the scores of "cup" and "box". The ball starts at the new model and rolls to the reference. With Equation 7 it first climbs towards a higher score for "cup", as the true KL asks. With plain k3 it leaves the thin line on the other side from the first step. This is our small descent with exact averages.</figcaption></figure>

The paper's claim holds: the slope of Equation 7 is unbiased. The printout shows two more facts that the paper does not spell out.

1. **Fresh words do not save k3.** Even with words from the new model, its slope is $$+0.2, 0, -0.2$$. That is the slope of the **other** KL, the one with the two models swapped. The value was right, but the slope was not.
2. **Training must see the ratio change.** If a program treats the ratio as a fixed number, the slope is again $$+0.2, 0, -0.2$$. The repair works only if the gradient flows through the ratio too.

<details><summary>Why is it the slope of the other KL?</summary>

Average the weight $$1 - x$$ over words from the new model. Because $$\pi_\theta\, x = \pi_{ref}$$:

$$
\sum_{\text{words}} \pi_\theta\,(1 - x)\, g = \sum_{\text{words}} \pi_\theta\, g - \sum_{\text{words}} \pi_{ref}\, g
$$

The first sum is $$\sum \nabla\pi_\theta$$. All chances add up to 1, always, so it is 0. The rest is $$-\sum \pi_{ref} \nabla \log \pi_\theta$$. That is the gradient of $$\mathrm{KL}(\pi_{ref} \,\|\, \pi_\theta)$$.

The point: we changed $$k_3$$ for fixed words. But when the model changes, the words that it picks change too. Equation 7 counts that through its ratio, and plain $$k_3$$ does not.

</details>

> [!WARNING] A common mistake
> Do not write `ratio.detach()` in Equation 7. `detach()` keeps the value of the ratio, but hides its changes from training. The result looks right, and the gradient is wrong. The open library [TRL](https://github.com/huggingface/trl) has this repair switched on in its current version, and its notes say the same about the gradient. But its $$\beta$$ is 0 by default, so you must first switch on the KL fee.

## On a real model

Three words are easy. What happens with a real model, which gives 151,936 scores at each place? We took Qwen2.5-0.5B as the reference and its Instruct version as the new model.

The old model is a mix of their weights. In the first test, each weight is 90% new and 10% reference. In the second, it is half and half, so the old model is far from the new one. The old model wrote about 7,000 tokens in each test.

We computed all the chances afterwards, from the finished answers. For these chances we get the exact average of both formulas, and compare it with the true KL.

[![Terminal: k3 and Equation 7 on a real model with a fresh and a stale old policy](/img/papers/deepseek-v32/v32_part6_real-run.png)](/img/papers/deepseek-v32/v32_part6_real-run.png)

| | k3 | Equation 7 |
|---|---|---|
| **Old model close to the new one (90%)** | | |
| error of the exact average | 3.6% | 0.0% |
| error of the slope | 60.5% | 0.0% |
| **Old model far away (50%)** | | |
| error of the exact average | 9,931% | 0.0% |
| largest size of a weight, the 28 written tokens far below the reference | 7,278 | 2.4 |
| largest size of a weight, all 7,200 written tokens | 7,278 | 26.5 |

The true KL is different at each place in the text, so we average it over all places. The error of the slope is measured on the scores of all words. We add up the sizes of the errors over all places, and divide by the summed sizes of the true slopes. "Far below" means that the new chance is under a tenth of the reference chance.

With the close old model, the average of $$k_3$$ is 3.6% too high, and the error of its slope is much larger. With the far one, $$k_3$$ breaks: a single token has a weight of -7,278.

> [!NOTE] What this test does not show
> We did not train with either formula, so this is not proof of more stable training. Mixing weights is also not how a real old model is made. And "0.0%" is for the exact average. From the written tokens alone, Equation 7 gave 0.177 where the truth is 0.199 (first test). A fair estimate still has noise.

Be fair to $$k_3$$ too. With the close old model, the largest weight of Equation 7 had the size 25.1, more than the 15.5 of $$k_3$$. It came from a word with a new chance of 0.98 that the reference almost never says (about 3 in 100 billion). The weight is large there because the two models really disagree.

The side that the paper names is $$\pi_\theta \ll \pi_{ref}$$. On that side, Equation 7 had the smaller largest weight in both tests. This need not hold if the old chance is extremely small.

There is one more limit. The ratio repairs the choice of **this** word. The words before it were also chosen by the old model, and nothing corrects for that.

## How strong should the leash be?

> [!PAPER] · §3.1 · page 7
> [![Different domains need different KL strength, and maths can do without](/img/papers/deepseek-v32/p6-strength.png)](/img/papers/deepseek-v32/p6-strength.png)
>
> **What it says:** "different domains benefit from varying strengths of KL regularization". For mathematics, a weak penalty "or even omitting it entirely can yield improved performance".
>
> **What it means:**
>
> The paper gives no reason, and it prints no value of $$\beta$$. Our guess: a final answer in maths can be checked by a program, so the mark is hard to fool. For writing, another model gives the marks, and a judge can be fooled. There a shorter leash may help.

> [!TIP] Try it yourself
> In `v32_part6_kl.py`, set `old = new`. Before you run it, predict: which of the two averages for k3 changes, and which slope stays wrong?

> [!TAKEAWAYS]
> - The KL term is a leash. It measures how far the new model is from a saved reference.
> - $$k_3 = x - \log x - 1$$ is never negative. It is right on average only for words from the new model, and only if that model can say every word of the reference.
> - In GRPO the old model wrote the words. In our example this makes $$k_3$$ 74% too high. Multiplying by new/old repairs it.
> - The weight of $$k_3$$ is $$1 - \pi_{ref}/\pi_\theta$$, which has no limit. For fixed old and reference chances, the weight of Equation 7 goes to 0 when $$\pi_\theta$$ does.
> - The repair needs the gradient to flow through the ratio.

## Check yourself

<details><summary>Why estimate the KL if there is an exact formula?</summary>

The formula adds up every word of the vocabulary, for two models, at each place in the text. It is much lighter to keep only the chance of the written word, one number for each of the three models: new, old and reference.

</details>

<details><summary>Why may we add x - 1 to the estimate?</summary>

Its average is zero if the words come from the new model, and if that model can say every word of the reference. It changes single values but not the average.

</details>

<details><summary>The new chance is 0.01 and the reference chance is 0.5. What weight does k3 give?</summary>

1 - 0.5 / 0.01 = -49. The minus sign means that this KL part pushes strongly for a higher chance of the word.

</details>

<details><summary>If old = new, is k3 fine?</summary>

In our example its average value is right: 0.1551 in both columns. Its slope is still that of the other KL. This is the answer to the exercise.

</details>

The leash now pulls the right way. But the old model's answers can still do harm in the main part of the lesson. [Part 7](part-7-keeping-rl-stable.md) shows when DeepSeek switches off the reward part of an answer.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 724" role="group" aria-label="Mind map: The KL fix"><path class="sk-f0" d="M264 322L336 322Q352 322 352 338L352 386Q352 402 336 402L264 402Q248 402 248 386L248 338Q248 322 264 322Z"/><path class="sk-l0" d="M264.3 320.1 C280.5 320.1, 294.3 321.2, 337 321.4 M263.6 320.9 C279.2 321.2, 293.2 322.5, 337.1 322.3 M336 322 C347.4 323.3, 350.6 328.3, 352.7 336.3 M335.3 319.8 C346 322, 352 329.3, 353 336 M351.2 338.1 C353.7 350.2, 354 363.4, 354.1 387.8 M352.2 338 C350.9 351.8, 352.2 367.3, 351.4 386.2 M352 386 C352.7 394.5, 344.7 401.7, 336.2 400.4 M351.6 387.7 C354.1 394.5, 345 401.9, 334.7 401.5 M335.2 403.2 C318.4 401, 298.6 402, 266.1 400.4 M336.4 402.8 C318.3 403.4, 298.8 402, 264.5 401.1 M264 402 C252.6 402.6, 249.7 398.5, 249.7 387.2 M266.2 401.1 C253.9 399.7, 248.1 395.3, 247 384.1 M248.7 384.3 C249.8 371.4, 250.6 361.9, 248.6 336.5 M247.3 385.9 C247.9 371.3, 247.4 359.2, 247.6 338 M248 338 C249.3 326.9, 252.9 320.1, 264.4 320.9 M249.6 339.9 C247.8 327.6, 254.1 324.3, 261.7 321.7 M264 322 C264 322, 264 322, 264 322 M264 322 C264 322, 264 322, 264 322"/><text class="sk-t sk-b" x="300" y="356.1" font-size="19.5" text-anchor="middle">The KL</text><text class="sk-t sk-b" x="300" y="381.1" font-size="19.5" text-anchor="middle">fix</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="196.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 342.0C242 342.0 242 28.5 236 28.5"/><path class="sk-l1" d="M248 343.6C242 343.6 242 30.1 236 30.1"/><path class="sk-f1" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l1" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">1. What is the KL?</text><g class="mm-n"><path class="sk-l1" d="M7.9 54.9 C7 79.6, 9.3 108, 6.6 191.3 M6.8 52 C6.1 103.3, 5.2 155.7, 7.4 188.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">how far the new</text><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">model is from a fixed</text><text class="sk-t" x="20" y="128" font-size="19.5" text-anchor="start">reference</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">our three words:</text><text class="sk-t" x="20" y="187" font-size="19.5" text-anchor="start">0.1551</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="242.5" width="234" height="205.0" rx="10"/><path class="sk-l4 sk-thick" d="M248 362.0C242 362.0 242 275.5 236 275.5"/><path class="sk-l4" d="M248 363.6C242 363.6 242 277.1 236 277.1"/><path class="sk-f4" d="M11 242.5L223 242.5Q233 242.5 233 252.5L233 298.5Q233 308.5 223 308.5L11 308.5Q1 308.5 1 298.5L1 252.5Q1 242.5 11 242.5Z"/><path class="sk-l4" d="M10.7 243.2 C54.5 241.5, 94.8 243.3, 223.8 242 M11.2 242.9 C94.1 242.1, 178 243, 223.8 243.3 M223 242.5 C229.8 244.5, 233.3 247.9, 234.3 252.2 M222 242.6 C229.9 240.4, 235.1 247.6, 234.6 253.2 M233.6 251.2 C234 268.7, 231.7 287.3, 233.8 300.5 M232 253 C233.2 270, 232.6 287.8, 232.9 297.4 M233 298.5 C231.3 306, 227.8 308.3, 221.9 310.1 M234 299.3 C231.6 307.1, 231.5 307.7, 225.1 309.8 M224.3 309.6 C177.5 309.6, 132.9 310.4, 12.9 306.6 M223 309.4 C157.7 307.7, 91.6 308.4, 10.2 308.6 M11 308.5 C2.6 306.5, 3 305.8, 1.4 300.5 M10.4 306.9 C5.7 309, 1.8 305.9, 1.1 300 M2.9 298.2 C-1.2 285.8, 0.8 276.2, 2.2 250.4 M1.9 298.7 C1.5 280.5, 1.8 262.7, 0.5 252.6 M1 252.5 C2.5 244.2, 2.5 242.3, 11.4 244.3 M2.7 252.7 C2.2 247.8, 6.8 243.6, 9.4 244.7 M11 242.5 C11 242.5, 11 242.5, 11 242.5 M11 242.5 C11 242.5, 11 242.5, 11 242.5"/><text class="sk-t sk-b" x="117" y="269.6" font-size="19.5" text-anchor="middle">2. How is it</text><text class="sk-t sk-b" x="117" y="294.6" font-size="19.5" text-anchor="middle">estimated?</text><g class="mm-n"><path class="sk-l4" d="M5.4 312.1 C6.8 338.5, 8.6 361.7, 4.9 435.6 M7.6 312.1 C7.5 337.4, 8 363.6, 6.1 434.1"/><text class="sk-t" x="20" y="337.5" font-size="19.5" text-anchor="start">from the written</text><text class="sk-t" x="20" y="362.5" font-size="19.5" text-anchor="start">words only</text><text class="sk-t" x="20" y="396.5" font-size="19.5" text-anchor="start">k3 = x - log x - 1</text><text class="sk-t" x="20" y="430.5" font-size="19.5" text-anchor="start">x = reference ÷ new</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="486.0" width="234" height="230.0" rx="10"/><path class="sk-lbad sk-thick" d="M248 382.0C242 382.0 242 506.5 236 506.5"/><path class="sk-lbad" d="M248 383.6C242 383.6 242 508.1 236 508.1"/><path class="sk-fbad" d="M11 486L223 486Q233 486 233 496L233 517Q233 527 223 527L11 527Q1 527 1 517L1 496Q1 486 11 486Z"/><path class="sk-lbad" d="M12.4 484.6 C53.9 486.2, 97.6 486.4, 222.3 486.3 M11.8 486.9 C61.6 485.1, 111.5 484.8, 222.6 486.3 M223 486 C230.8 487, 233.8 489.4, 235 498 M224.7 485.7 C227.7 487.3, 231.6 488.1, 235.5 495.1 M234.2 495.8 C233.4 501.8, 232.5 507.1, 234.9 518.9 M234 496.8 C233.2 502, 233 508.1, 232.3 516.2 M233 517 C230.9 525.7, 231.3 526.8, 222.2 527.9 M233.7 518 C231.3 523.8, 230.8 529.4, 224.4 527 M221.6 525.8 C166.1 530.9, 114.2 530.2, 12.9 526 M223.8 527.8 C141.5 528, 61.4 527.2, 10.4 527.3 M11 527 C3.7 525.5, 2.9 525.4, -1 517.9 M12.7 525.6 C6.6 525.9, -1.3 524, -1.2 518.8 M0.9 519 C0 508.8, 0 501.6, 3 494.9 M1.2 516.2 C0.3 513.3, 0.5 508, 1.8 495.7 M1 496 C-1 488.8, 4.6 487.2, 10.5 487.2 M-0.9 494.8 C1.9 489, 3.4 487.3, 11.3 483.7 M11 486 C11 486, 11 486, 11 486 M11 486 C11 486, 11 486, 11 486"/><text class="sk-t sk-b" x="117" y="513.1" font-size="19.5" text-anchor="middle">3. What goes wrong?</text><g class="mm-n"><path class="sk-lbad" d="M7.3 532.7 C2.8 565.2, 4 600.8, 7.5 700.6 M6.1 531.2 C7.9 575.7, 7.6 618.5, 7 702"/><text class="sk-t" x="20" y="556" font-size="19.5" text-anchor="start">the old model wrote</text><text class="sk-t" x="20" y="581" font-size="19.5" text-anchor="start">the words: 0.2695</text><text class="sk-t" x="20" y="615" font-size="19.5" text-anchor="start">weight 1 - ref ÷ new</text><text class="sk-t" x="20" y="640" font-size="19.5" text-anchor="start">has no limit</text><text class="sk-t" x="20" y="674" font-size="19.5" text-anchor="start">new chance 0.00005:</text><text class="sk-t" x="20" y="699" font-size="19.5" text-anchor="start">weight -4,999</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="8.0" width="234" height="289.0" rx="10"/><path class="sk-l3 sk-thick" d="M352 342.0C358 342.0 358 41.0 364 41.0"/><path class="sk-l3" d="M352 343.6C358 343.6 358 42.6 364 42.6"/><path class="sk-f3" d="M377 8L589 8Q599 8 599 18L599 64Q599 74 589 74L377 74Q367 74 367 64L367 18Q367 8 377 8Z"/><path class="sk-l3" d="M376.2 8.5 C419.3 5.6, 462.5 7.9, 590.6 9.1 M376.6 7.5 C435.6 9.5, 493.8 8.2, 589.4 7.8 M589 8 C597.8 8, 600.4 9.4, 597.4 18 M589 7.2 C596.6 7.7, 599.2 12.1, 597.3 15.6 M600.8 19 C599.5 29.6, 600 42.3, 597.7 65.9 M599.8 17 C598.5 35.6, 598.7 53.2, 600 63.4 M599 64 C600.9 69.4, 596.4 73.8, 588.4 74.3 M599.5 65.2 C596.9 68.9, 596.1 74.5, 589.7 72.6 M588.7 74.3 C524.6 72, 457.6 73.6, 378.9 73.8 M588.7 74.8 C535.6 75, 483.8 74.5, 376.7 74.5 M377 74 C370.8 73, 368.8 69.1, 367 63.9 M376.6 72.7 C368.4 76.4, 366.5 70.5, 367.7 66.2 M364.9 64 C366.1 50.6, 368.5 36, 365.3 17.9 M366.4 64.5 C366.6 52.6, 366.6 42.4, 366.9 17.2 M367 18 C365.8 12, 368.2 6.2, 375.6 8.6 M366 19.7 C367.7 13.7, 371.1 9.6, 379.2 6.2 M377 8 C377 8, 377 8, 377 8 M377 8 C377 8, 377 8, 377 8"/><text class="sk-t sk-b" x="483" y="35.1" font-size="19.5" text-anchor="middle">4. What is the</text><text class="sk-t sk-b" x="483" y="60.1" font-size="19.5" text-anchor="middle">repair?</text><g class="mm-n"><path class="sk-l3" d="M371 77.5 C373 117.3, 369.7 161.8, 371.9 282.5 M372.9 78.7 C371.7 139.7, 372.7 201, 373.9 282.5"/><text class="sk-t" x="386" y="103" font-size="19.5" text-anchor="start">multiply by new ÷ old</text><text class="sk-t" x="386" y="137" font-size="19.5" text-anchor="start">does the value agree?</text><text class="sk-t" x="386" y="162" font-size="19.5" text-anchor="start">0.1551 again</text><text class="sk-t" x="386" y="196" font-size="19.5" text-anchor="start">does the slope agree?</text><text class="sk-t" x="386" y="221" font-size="19.5" text-anchor="start">yes, for every score</text><text class="sk-t" x="386" y="255" font-size="19.5" text-anchor="start">its weight there:</text><text class="sk-t" x="386" y="280" font-size="19.5" text-anchor="start">-0.004</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="323.0" width="234" height="196.0" rx="10"/><path class="sk-l2 sk-thick" d="M352 362.0C358 362.0 358 356.0 364 356.0"/><path class="sk-l2" d="M352 363.6C358 363.6 358 357.6 364 357.6"/><path class="sk-f2" d="M377 323L589 323Q599 323 599 333L599 379Q599 389 589 389L377 389Q367 389 367 379L367 333Q367 323 377 323Z"/><path class="sk-l2" d="M377.8 321.5 C418.6 326.8, 461.4 323.5, 589.1 324.8 M377.3 323 C445.5 322, 512.1 321.5, 588.3 322.3 M589 323 C594.4 322, 600.9 326.9, 598.2 331 M587.3 321.7 C594.4 321.1, 600.8 324.1, 598.2 334.1 M597 335.2 C599.9 349.2, 597.4 363.5, 598.8 380.8 M599.6 332.3 C599.8 346.1, 600.3 359, 599.5 378.7 M599 379 C600.5 385.6, 595.5 388.7, 588.7 388.7 M599.2 380.4 C596.6 387.2, 595.4 387.6, 589.1 391.2 M589.8 390.8 C513.2 385.9, 438.9 386, 378.9 389.7 M589.6 389.8 C521.4 389.9, 453.6 389.8, 376.9 389.7 M377 389 C371.8 388.5, 368.8 385.2, 369.1 377.9 M379 387.9 C369.2 389.8, 368.4 385.1, 365.4 381.5 M367.3 377 C367.4 369.9, 367.8 357.3, 366.1 333.9 M367.8 378.5 C367.9 367.4, 367.7 355.3, 366.1 333.9 M367 333 C366.6 328.1, 370.2 322.7, 379.1 323 M366.8 333.3 C367.4 326.3, 372.8 324.8, 376 321.7 M377 323 C377 323, 377 323, 377 323 M377 323 C377 323, 377 323, 377 323"/><text class="sk-t sk-b" x="483" y="350.1" font-size="19.5" text-anchor="middle">What did a real</text><text class="sk-t sk-b" x="483" y="375.1" font-size="19.5" text-anchor="middle">model show?</text><g class="mm-n"><path class="sk-l2" d="M372.7 394.6 C373.6 416.1, 373.7 436, 374.4 505.3 M373.7 392.2 C372.1 431.3, 372.5 470.5, 372.7 503.9"/><text class="sk-t" x="386" y="418" font-size="19.5" text-anchor="start">close old model: slope</text><text class="sk-t" x="386" y="443" font-size="19.5" text-anchor="start">of k3 off by 60.5%</text><text class="sk-t" x="386" y="477" font-size="19.5" text-anchor="start">far old model: weight</text><text class="sk-t" x="386" y="502" font-size="19.5" text-anchor="start">-7,278 on one token</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="545.0" width="234" height="171.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 382.0C358 382.0 358 565.5 364 565.5"/><path class="sk-l0" d="M352 383.6C358 383.6 358 567.1 364 567.1"/><path class="sk-f0" d="M377 545L589 545Q599 545 599 555L599 576Q599 586 589 586L377 586Q367 586 367 576L367 555Q367 545 377 545Z"/><path class="sk-l0" d="M375.6 545.4 C418 546.1, 460.4 545, 587.6 543.7 M377.9 545.5 C453.4 546.5, 530.4 546.8, 589.1 545.8 M589 545 C595.4 542.9, 597.1 546.9, 598.9 555.3 M590 543.3 C597.2 546.6, 597.4 548.2, 599.1 554.5 M597.6 553.9 C600.1 561.3, 599.1 562.9, 600 577.8 M599.4 554.7 C598.8 562.9, 599.7 572.6, 599 575.9 M599 576 C600.1 583.7, 594.6 585.7, 588.9 585 M598.9 577.6 C601.4 582.4, 594.7 587.8, 588.4 586.9 M587.1 585.5 C548 585.7, 504.9 584.3, 378.9 587.6 M588.5 586.8 C507.1 586.8, 425.2 587.1, 377.2 587 M377 586 C368.5 586, 368.7 583.3, 366.7 573.9 M376.9 585 C370.1 585.3, 365.2 581.7, 368.2 573.8 M365.3 576.3 C367.6 570.8, 366 559.7, 366.8 556.9 M367 576.8 C366.7 571, 366.3 563.7, 367.4 555.5 M367 555 C367.5 546.8, 372.3 546.1, 378.3 544.4 M367.7 553.9 C367.1 545.9, 369.4 547, 377.9 544.2 M377 545 C377 545, 377 545, 377 545 M377 545 C377 545, 377 545, 377 545"/><text class="sk-t sk-b" x="483" y="572.1" font-size="19.5" text-anchor="middle">What to watch</text><g class="mm-n"><path class="sk-l0" d="M374.6 589.3 C373.4 611.2, 373 633.6, 372.7 703.2 M372.3 589.7 C375.3 632.7, 374.9 675.4, 373.6 702.6"/><text class="sk-t" x="386" y="615" font-size="19.5" text-anchor="start">keep the gradient in</text><text class="sk-t" x="386" y="640" font-size="19.5" text-anchor="start">the ratio</text><text class="sk-t" x="386" y="674" font-size="19.5" text-anchor="start">maths may need no KL</text><text class="sk-t" x="386" y="699" font-size="19.5" text-anchor="start">fee at all</text></g></g></svg><figcaption>The whole page: one ratio in front of k3 repairs both its value and its slope.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [Schulman's note on KL estimates](http://joschu.net/blog/kl-approx.html) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
