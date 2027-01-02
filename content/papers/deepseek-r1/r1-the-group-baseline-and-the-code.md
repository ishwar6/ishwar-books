---
title: "The Group Baseline, and GRPO in Code"
description: "Equation 3 of DeepSeek-R1: what the group mean and the standard deviation do to the push. Then GRPO from scratch, checked against TRL."
part: 2.3
covers: "§2.2.1, Equation 3"
date: 2026-11-21
tags: [deepseek, grpo, reinforcement-learning, ppo, reasoning]
---

[The page before](r1-the-grpo-objective.md#equation-1-term-by-term) read the ratio, the clip and the KL term. One symbol is still open: the advantage $$A_i$$, the number that says which answers to push up. This page derives it from a group of answers. Then it puts the three equations into code and takes one real step on a small model.

## Equation 3: the group is the baseline {§2.2.1}

> [!PAPER] · Equation 3 · page 5
> [![The text after Equation 2 and Equation 3, with are hyper-parameters and computed using a group of rewards highlighted, and Equation 3 marked: A i equals r i minus the mean of r 1 to r G, divided by the std of r 1 to r G](/img/papers/deepseek-r1/p2-eq3.png)](/img/papers/deepseek-r1/p2-eq3.png)
>
> **What it says:** $$\varepsilon$$ and $$\beta$$ "are hyper-parameters", and the advantage $$A_i$$ is "computed using a group of rewards": $$A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\})}$$.
>
> **What it means:**
>
> This is the baseline without a critic. Subtract the group's mean reward: answers above the mean get a positive advantage, answers below get a negative one. Divide by the group's standard deviation: every question then gives advantages of about the same size, whether its rewards spread a lot or a little.
>
> Note what the paper does not say: the values of $$\varepsilon$$, $$\beta$$ and $$G$$. Version 1 gives none of them. We come back to this below.

In full, with $$r_j$$ for the reward of answer $$j$$ and $$G$$ for the size of the group:

$$
A_i = \frac{r_i - \text{mean}}{\text{std}}, \qquad \text{mean} = \frac{1}{G}\sum_{j=1}^{G} r_j, \qquad \text{std} = \sqrt{\frac{1}{G}\sum_{j=1}^{G} (r_j - \text{mean})^2}
$$

The mean is the usual reward for this question. The std, the standard deviation, is the typical distance from that mean: square each distance, average the squares, and take the root. The rule comes from DeepSeekMath (§4.1.2). It is a choice, not a theorem, and the sections below test each half of it.

### Four answers, by hand

One question, $$G = 4$$ answers. Answers 1 and 4 are right (reward 1), answers 2 and 3 are wrong (reward 0).

The mean is $$(1 + 0 + 0 + 1)/4 = 0.5$$. Each answer is 0.5 away from the mean, so the standard deviation is 0.5. Then:

$$
A_1 = \frac{1 - 0.5}{0.5} = +1, \qquad A_2 = \frac{0 - 0.5}{0.5} = -1, \qquad A_3 = -1, \qquad A_4 = +1
$$

The right answers are pushed up and the wrong ones down, with advantages of equal size. The changes of the weights can still differ, because each advantage multiplies a different gradient.

There is one detail the paper leaves open: the standard deviation can divide by $$G$$ or by $$G - 1$$. PyTorch's `torch.std` and TRL divide by $$G - 1$$ (Bessel's correction), which makes the standard deviation 0.577 here and the advantages $$\pm 0.866$$. The direction is the same. Only the size changes, by a fixed factor for a given $$G$$. That makes the reward part a little weaker against the KL part. Our code uses $$G - 1$$, like TRL, so the two methods match.

Now a harder question: only answer 1 is right.

```text
rewards [1.0, 0.0, 0.0, 0.0]: mean 0.250, std (divide by G) 0.433, std (divide by G-1) 0.500
   A, std divides by G:   [1.732, -0.577, -0.577, -0.577]   sum 0.000
   A, std divides by G-1: [1.500, -0.500, -0.500, -0.500]   sum 0.000
```

The one right answer gets a large push (+1.732), and each wrong one a small push down (-0.577). This is the useful part of the rule. A rare success on a hard question is exactly what the model should learn from, and the curve makes it count most. In every case the advantages of a group sum to zero. That is a fact about these numbers. The changes of the weights need not cancel.

The curve cuts both ways. Turn the group round, to rewards 1, 1, 1, 0, and the one failure gets $$-1.732$$. A rare slip on an easy question counts as much as a rare success on a hard one.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Advantages when one answer of four is right, drawn to scale. The right answer gets plus 1.732. Each of the three wrong answers gets minus 0.577. The advantages add up to zero."><text class="sk-t sk-b" x="584" y="32" font-size="22" text-anchor="end">rewards 1, 0, 0, 0</text><path class="sk-l0 sk-thick" d="M59.1 235.4 C165.6 237.7, 269.7 237.6, 583.3 235.4 M59.8 235.9 C242.7 238.6, 426.5 238.6, 584 235.7"/><text class="sk-t" x="54" y="243" font-size="20" text-anchor="end">0</text><path class="sk-f3" d="M102 62.80000000000001L174 62.80000000000001Q180 62.80000000000001 180 68.80000000000001L180 230Q180 236 174 236L102 236Q96 236 96 230L96 68.80000000000001Q96 62.80000000000001 102 62.80000000000001Z"/><path class="sk-l3 sk-hatch" d="M98.8 66 C98.8 66, 98.8 66, 98.8 66 M98.8 66 C98.8 66, 98.8 66, 98.8 66 M99.8 80.4 C101.4 77, 106.3 72.7, 111.5 66.8 M98.7 78.9 C103 75, 106 70.2, 110.8 66.4 M100.5 93.8 C103.8 87.1, 109.8 80.4, 122.1 64.4 M98.6 92.6 C107.5 81.7, 118.4 71.2, 123.1 65.2 M100.1 109.2 C113.6 92.5, 127.8 76.7, 133.6 66.5 M98.6 108 C113 93, 124.7 77.3, 135.7 66 M98.6 122.6 C115.3 105.7, 129 84.7, 147.1 63.4 M99.7 119.6 C110.3 109.9, 120.4 97.7, 147.5 65.7 M97.9 133.9 C114.8 117.9, 130.5 102.8, 160.1 68.2 M100.3 134.7 C114.4 118.2, 127.1 102.4, 157.5 66.4 M97.7 148.1 C120.3 125.2, 141.8 98.9, 171.2 64.1 M99.7 147.6 C117.2 128, 134.2 106.4, 169.4 64.9 M98.1 161.7 C114.6 141.1, 131.1 123, 179.2 67.1 M99.5 162.4 C127 129.1, 154.7 97.8, 179.2 69.4 M97.3 176.1 C115.2 158.6, 133.2 137, 181.8 84 M97.9 174.9 C127.5 141.8, 156 110.3, 180.4 81.4 M98.4 189 C127.8 157.8, 155 124.1, 178.7 96.7 M98.6 189.7 C120.2 164, 142.8 137.4, 179.8 96.8 M97.3 203.1 C116.4 178.5, 137.7 157.4, 178.5 108.4 M99 203.6 C118.8 182.7, 135.7 161.9, 180.2 109.4 M99.9 217.5 C120.6 195.2, 141.7 170.3, 181.1 123.4 M99.8 216 C115.9 196.1, 134.8 175.4, 180.1 122.8 M99.4 232.5 C122.9 202.8, 147.3 175.3, 180.3 137.1 M99.5 231.1 C127.4 199.6, 155.4 168.1, 179.8 137.7 M105.1 238 C123.8 219.2, 139 196.4, 180.1 149.6 M104.1 238.1 C129.8 208.8, 154.1 180.3, 178.8 150.7 M116.2 236.6 C141.1 207.9, 167.8 179.1, 181 166.2 M117.4 238.8 C137.5 212.7, 161.2 187.2, 180.6 164.1 M127.2 238.6 C144.2 216.6, 159.9 198.4, 182.3 178.2 M128.7 238.7 C147.9 215.7, 166.2 193.4, 179.6 177.3 M139.4 239.4 C149.4 228.9, 160 217.1, 180.7 194.3 M139.6 237.4 C152.1 223.6, 165.5 210.6, 179.5 192.8 M151.7 239.4 C156.9 229.8, 164.4 224.9, 179 205.8 M152.2 238.4 C160.6 230.5, 167.2 220.3, 179.6 205.5 M164 238.9 C168 233.9, 175 228.7, 178.9 220.3 M163.5 237.4 C167.4 233.7, 171.9 228.4, 180.3 219.2"/><path class="sk-l3" d="M101.7 63.5 C117.6 61.3, 129.7 63.4, 174.9 62.3 M102.2 63.2 C130.2 62.2, 159.3 63.1, 174.9 63.7 M174 62.8 C178.1 64.8, 180.3 66.9, 181.3 68.5 M173 62.9 C178.2 60.7, 182.1 66.5, 181.6 69.5 M180.6 67.5 C182.3 127.4, 179.9 188.3, 180.8 232 M179 69.3 C178.7 129.3, 178.2 190.2, 179.9 228.9 M180 230 C178.3 234.8, 176.2 235.8, 172.9 237.6 M181 230.8 C178.6 235.9, 179.9 235.2, 176.1 237.3 M175.5 237.3 C158.1 235.8, 143.3 236.7, 104.2 233.8 M174 237 C152.5 235.2, 129.9 236.1, 101.1 236.1 M102 236 C96.3 234, 98 234.6, 96.4 232 M101.4 234.4 C99.4 236.5, 96.8 234.7, 96.1 231.5 M97.9 229.7 C92.4 187.8, 94.3 148.8, 97.2 66.7 M96.9 230.2 C96.6 167.1, 96.9 104.3, 95.5 68.9 M96 68.8 C97.5 63.2, 96.2 62.6, 102.4 64.6 M97.7 69 C97.2 66.8, 100.5 63.9, 100.4 65 M102 62.8 C102 62.8, 102 62.8, 102 62.8 M102 62.8 C102 62.8, 102 62.8, 102 62.8"/><text class="sk-t sk-c3 sk-b" x="138" y="50.80000000000001" font-size="20" text-anchor="middle">+1.732</text><path class="sk-fbad" d="M232 236L304 236Q310 236 310 242L310 287.7Q310 293.7 304 293.7L232 293.7Q226 293.7 226 287.7L226 242Q226 236 232 236Z"/><path class="sk-lbad" d="M230.4 235.6 C245.1 238.7, 261.2 237.7, 301.9 238.1 M232.6 235.6 C246.7 235.7, 262.6 236, 303.1 236.6 M304 236 C306.4 237.5, 310.6 239.1, 311.7 242.8 M302.1 235.9 C309.7 235.6, 310.4 235.7, 312 241.9 M310.9 241.2 C307.8 253.6, 310.6 270.5, 309.1 289.7 M310 242.6 C309.2 257.1, 311 272.5, 310.7 287.9 M310 287.7 C310.3 290.9, 310.1 295.7, 303 292.7 M310.9 286.4 C310.9 290.2, 307 291.9, 303.2 294.4 M303.9 295.8 C285.7 291.7, 270.6 291.8, 234.2 292 M303.3 294.7 C280.2 293.8, 254.4 293.8, 232.3 293.9 M232 293.7 C226.8 294.1, 227.9 290.7, 225.2 289.2 M232.6 292.2 C229.8 293.4, 227.8 292.2, 227.5 286.9 M226.9 288.5 C227.2 279.4, 226 266.5, 227.6 240.4 M225.4 288.5 C227.1 274.3, 226.3 260.2, 225 243 M226 242 C228 237, 227.2 236.5, 234.2 235.3 M228.1 241.5 C227.1 238.8, 228.8 234.7, 233.9 235.9 M232 236 C232 236, 232 236, 232 236 M232 236 C232 236, 232 236, 232 236"/><text class="sk-t sk-cbad" x="268" y="319.7" font-size="20" text-anchor="middle">−0.577</text><path class="sk-fbad" d="M362 236L434 236Q440 236 440 242L440 287.7Q440 293.7 434 293.7L362 293.7Q356 293.7 356 287.7L356 242Q356 236 362 236Z"/><path class="sk-lbad" d="M363.6 234.5 C376.9 236.7, 392.8 236.8, 433.2 236.3 M363 237 C379.8 236.3, 396.9 236, 433.6 236.3 M434 236 C439.1 237, 440.8 238.1, 442 244 M435.7 235.7 C436 237.3, 438.6 236.7, 442.5 241.1 M441.2 241.8 C440.2 253.4, 439.2 264.4, 441.9 289.6 M441 242.8 C440.4 254.9, 440.3 267.9, 439.3 286.9 M440 287.7 C437.9 293.7, 439.7 293.5, 433.2 294.6 M440.7 288.7 C438.3 291.8, 439.1 296.1, 435.4 293.7 M432.4 292.3 C413.2 296.3, 398 295.5, 364.2 292.5 M434.9 294.7 C405.7 294.7, 378.9 293.7, 361.3 294 M362 293.7 C357.4 292.2, 357.9 293.4, 354 288.6 M363.7 292.3 C360.2 292.6, 353.7 292, 353.8 289.5 M355.9 289.7 C355.1 270.2, 355 253.6, 358 240.9 M356.2 286.9 C355.6 278.8, 355.7 268.3, 356.8 241.7 M356 242 C354 237.5, 358.2 237.2, 361.5 237.2 M354.1 240.8 C356.9 237.6, 357.1 237.3, 362.3 233.7 M362 236 C362 236, 362 236, 362 236 M362 236 C362 236, 362 236, 362 236"/><text class="sk-t sk-cbad" x="398" y="319.7" font-size="20" text-anchor="middle">−0.577</text><path class="sk-fbad" d="M492 236L564 236Q570 236 570 242L570 287.7Q570 293.7 564 293.7L492 293.7Q486 293.7 486 287.7L486 242Q486 236 492 236Z"/><path class="sk-lbad" d="M492.3 237.7 C504.4 236.5, 520 237.9, 564.5 234.6 M491.1 236.2 C510.7 236.7, 528.9 235.7, 564 236 M564 236 C567.4 236.5, 571.1 237.1, 568 240.8 M564.8 235.4 C567.5 234, 572 237.8, 567.9 240.3 M571.5 242.4 C568.2 258.1, 567.9 276.6, 570.3 289.6 M569.8 243 C570.5 252.6, 570.5 263.3, 570.2 288.1 M570 287.7 C569.9 292.1, 569.2 295.7, 563.3 292.1 M570.6 286.6 C570.6 293.4, 566.3 295.1, 562.5 293 M565.2 293.2 C545.1 294.6, 525.3 292.9, 494.2 293 M564.3 294.6 C547.8 293.4, 532.2 293.7, 492.6 294.1 M492 293.7 C487.9 294.6, 487.9 291.8, 487.2 288.1 M490.5 292.3 C485.6 291.8, 484.6 291.8, 485.2 287.2 M484.9 286.5 C487.3 270.1, 484.1 254.5, 483.9 241.4 M486.9 287.6 C485 274.1, 486.1 258.1, 486.4 242.5 M486 242 C484.4 238.1, 489.3 237.9, 493.3 234.7 M484.6 240 C486.8 236.4, 490.5 234.9, 490.7 236.4 M492 236 C492 236, 492 236, 492 236 M492 236 C492 236, 492 236, 492 236"/><text class="sk-t sk-cbad" x="528" y="319.7" font-size="20" text-anchor="middle">−0.577</text><text class="sk-t sk-cq" x="138" y="262" font-size="19.5" text-anchor="middle">right</text><text class="sk-t sk-cq" x="268" y="224" font-size="19.5" text-anchor="middle">wrong</text><text class="sk-t sk-cq" x="398" y="224" font-size="19.5" text-anchor="middle">wrong</text><text class="sk-t sk-cq" x="528" y="224" font-size="19.5" text-anchor="middle">wrong</text><text class="sk-t" x="300" y="372" font-size="20" text-anchor="middle">One rare success gets the biggest advantage.</text></svg><figcaption>In short: when one answer of four is right, it gets an advantage of +1.732 and each wrong answer gets -0.577. The bars are drawn to scale.</figcaption></figure>

### A shortcut for rewards of 0 and 1

With rewards of 0 and 1, one number decides everything: the pass rate $$\hat{p}$$, the share of right answers in the group. The mean is $$\hat{p}$$. A right answer is $$1 - \hat{p}$$ above it, and a wrong one is $$\hat{p}$$ below it.

So the average of the squares is $$\hat{p}(1-\hat{p})^2 + (1-\hat{p})\hat{p}^2$$. Take out the common factor $$\hat{p}(1-\hat{p})$$, and the rest is $$(1-\hat{p}) + \hat{p} = 1$$. The std is thus $$\sqrt{\hat{p}(1-\hat{p})}$$. Divide the two distances by it:

$$
A_{\text{right}} = \frac{1-\hat{p}}{\sqrt{\hat{p}(1-\hat{p})}} = \sqrt{\frac{1-\hat{p}}{\hat{p}}}, \qquad A_{\text{wrong}} = \frac{-\hat{p}}{\sqrt{\hat{p}(1-\hat{p})}} = -\sqrt{\frac{\hat{p}}{1-\hat{p}}}
$$

Check it with one right answer of four: $$\hat{p} = 1/4$$ gives $$\sqrt{3} = 1.732$$ and $$-\sqrt{1/3} = -0.577$$, as above. In a group of 16 with one right answer, that answer gets $$\sqrt{15} = 3.873$$ and each wrong one $$-0.258$$. The rarer the success, the larger its push. If the std divides by $$G-1$$, multiply every advantage by $$\sqrt{(G-1)/G}$$.

The scene puts such a group of 16 on a ring.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_r2_ring"></div><figcaption>Sixteen answers to one question stand on a ring. Right answers rise and wrong ones sink, as far as their advantage says. One right answer gets +3.873, and each of the other fifteen only -0.258. With eight right, all pushes have size 1. With fifteen right, the one mistake gets -3.873. With sixteen right nothing moves.</figcaption></figure>

### What the group mean does to the average push

[The baseline proof](part-2-grpo.md#the-baseline-why-it-is-allowed-and-why-it-helps) had a condition: the baseline must not depend on the answer that it judges. The group mean breaks it, because $$r_i$$ is one of the numbers in the mean. How bad is that? Take $$r_i$$ out of the mean:

$$
r_i - \frac{1}{G}\sum_{j=1}^{G} r_j = \frac{G-1}{G}\left( r_i - \frac{1}{G-1}\sum_{j \ne i} r_j \right)
$$

To check it, multiply out the right side. The first part gives $$\frac{G-1}{G} r_i$$, which is $$r_i$$ minus its own share $$\frac{1}{G} r_i$$ of the mean. The second gives $$-\frac{1}{G}$$ times the other rewards.

Now read the bracket. It is the reward minus the mean of the **other** answers. They were sampled separately, so their mean is an allowed baseline, and the bracket gives the true gradient on average. The factor in front makes the push a little smaller and does not turn it.

In our two-answer model with $$p = 0.2$$ and groups of $$G = 4$$, we went through all 16 possible groups. The average push is 0.12, which is $$3/4$$ of the true 0.16. With $$G = 16$$ the factor is $$15/16$$.

This clean result is for whole answers and the mean alone. The division by the std comes next, and it is different for each group. So the average push is no longer a fixed share of the true one. In the same 16 groups it becomes 0.265.

To check that, count by the number of right answers. For 1, 2 and 3 of four the chances are 0.4096, 0.1536 and 0.0256. The push of such a group equals its std, as the next section shows: 0.433, 0.5 and 0.433. So the average is $$0.4096 \times 0.433 + 0.1536 \times 0.5 + 0.0256 \times 0.433 = 0.265$$. Groups with equal rewards add 0. (With the std that divides by $$G - 1$$, the result is 0.230.)

### Why divide by the standard deviation?

The mean decides who goes up and who goes down. The std decides how loudly each question speaks. The division has a clear benefit: it takes away the unit of the reward. Pay 10 points for a right answer in place of 1, and the advantages stay the same. With the std that divides by $$G$$, and rewards that are not all equal, the average squared advantage of a group is always 1:

$$
\frac{1}{G}\sum_{i=1}^{G} A_i^2 = \frac{1}{\text{std}^2} \cdot \frac{1}{G}\sum_{i=1}^{G} (r_i - \text{mean})^2 = \frac{\text{std}^2}{\text{std}^2} = 1
$$

The division also has a price. Go back to the model with one weight, where a right answer has the slope $$1-p$$ and a wrong one $$-p$$. The distances from the mean add up to 0, so the shared part $$-p$$ cancels. Only the right answers are left, with a slope of 1. They are a share $$\hat{p}$$ of the group, and each lies $$1-\hat{p}$$ above the mean. So the push of one group is:

$$
\text{without the division: } \hat{p}(1-\hat{p}) = \text{std}^2, \qquad \text{with it: } \frac{\text{std}^2}{\text{std}} = \text{std}
$$

Take $$G = 16$$. With 8 right answers, the push grows from 0.25 to 0.5, a factor of 2. With 1 right answer it grows from 0.0586 to 0.2421, a factor of 4.1. So the division helps a rare success on a hard question to be heard. It does the same for a rare slip on an easy one: 15 right answers of 16 give the same factor.

Questions near 0% or 100% thus count for more than the plain gradient would give them. [Liu et al. (2025)](https://arxiv.org/abs/2503.20783) call this a difficulty bias, and advise against the division. In DeepSeek-V3.2, the advantage is the reward minus the mean, without the division ([its §3.1](https://arxiv.org/abs/2512.02556)).

### When every answer gets the same reward

If all four answers are right, the mean is 1 and every $$r_i - \text{mean}$$ is 0. The standard deviation is also 0, so Equation 3 is $$0/0$$. Code needs a small number in the denominator, and TRL adds $$10^{-4} = 0.0001$$:

```text
rewards [1.0, 1.0, 1.0, 1.0]: std 0.000; no eps: [nan, nan, nan, nan]; eps 1e-4: [0.000, 0.000, 0.000, 0.000]
rewards [0.0, 0.0, 0.0, 0.0]: std 0.000; no eps: [nan, nan, nan, nan]; eps 1e-4: [0.000, 0.000, 0.000, 0.000]
```

Without the small number, every advantage is "not a number", and one such value spoils the whole gradient. With it, every advantage is 0, and the reward part of the loss gives no signal for this question. Only the KL term can still move the model, by pulling it toward the reference. In our real run below that term is 0 as well, because the reference is a copy of the current weights.

Giving no reward signal is correct: if all answers are equally good, there is nothing to prefer, but it has a cost. A group that comes out all right or all wrong wastes its $$G$$ samples. That happens most with questions far too easy or far too hard for the model. R1-Zero also pays for the format, so its total rewards can differ when all answers are wrong. [Part 3](r1-reward-hacking-and-the-template.md#how-often-does-a-group-teach-anything) works out how often a group is useful.

### All three equations on one group, by hand

Now put the pieces together on the group of four from above. The rewards are 1, 0, 0, 1, so the advantages are $$+1, -1, -1, +1$$. Say the trainer has already made a few steps on this batch, and the four answers now have the ratios 1.3, 0.9, 0.7 and 1.1. To keep the sum short, each answer has one ratio here; real code has one per token. Take $$\varepsilon = 0.2$$ and $$\beta = 0.04$$.

| Answer | $$A_i$$ | ratio $$\rho_i$$ | $$\rho_i A_i$$ | clipped ratio times $$A_i$$ | the min |
|---|---|---|---|---|---|
| 1 | $$+1$$ | 1.3 | $$+1.3$$ | $$1.2 \times 1 = +1.2$$ | $$+1.2$$ |
| 2 | $$-1$$ | 0.9 | $$-0.9$$ | $$0.9 \times -1 = -0.9$$ | $$-0.9$$ |
| 3 | $$-1$$ | 0.7 | $$-0.7$$ | $$0.8 \times -1 = -0.8$$ | $$-0.8$$ |
| 4 | $$+1$$ | 1.1 | $$+1.1$$ | $$1.1 \times 1 = +1.1$$ | $$+1.1$$ |

Answer 1 rose past 1.2, so the clip cuts its gain to 1.2. Answer 3 fell below 0.8, and the min picks the lower value, $$-0.8$$. The mean of the last column is $$(1.2 - 0.9 - 0.8 + 1.1)/4 = 0.15$$.

For the KL term, suppose the reference is the old policy, so $$x = \pi_{ref}/\pi_\theta = 1/\rho$$. Equation 2 gives $$x - \log x - 1$$ for each answer. For answer 1, $$x = 1/1.3 = 0.7692$$ and the value is $$0.7692 + 0.2624 - 1 = 0.0316$$. The other three give 0.0058, 0.0719 and 0.0044. Their mean is 0.0284, and $$\beta$$ times that is $$0.04 \times 0.0284 = 0.0011$$.

So $$\mathcal{J}_{GRPO} = 0.15 - 0.0011 = 0.1489$$ for this group. The reward part is more than a hundred times larger than the KL part. With R1-Zero's $$\beta = 0.001$$ (see below), the KL part would be 0.00003.

### The settings v1 does not give

R1 v1 names $$\varepsilon$$ and $$\beta$$ but gives no values, and it does not give $$G$$. The later long version of the paper does. It followed the Nature article of September 2025, and it is on arXiv as version 2 since 4 January 2026.

> [!PAPER] DeepSeek-AI, DeepSeek-R1, arXiv v2 (4 January 2026) · §2.1 · page 3
> [![The R1-Zero training settings in the long version, with learning rate to 3e-6, the KL coefficient to 0.001, sample 16 outputs, replace the reference model with the latest policy model and single inner epoch highlighted](/img/papers/deepseek-r1/p2-long-settings.png)](/img/papers/deepseek-r1/p2-long-settings.png)
>
> **What it says:** for R1-Zero, the "learning rate to 3e-6, the KL coefficient to 0.001", and "we sample 16 outputs" per question. Each step uses 32 questions, so a batch of 512 answers. "Every 400 steps, we replace the reference model with the latest policy model." Each rollout of 8,192 outputs is split into 16 mini-batches and trained for "a single inner epoch".
>
> **What it means:**
>
> So $$G = 16$$, and $$\beta = 0.001$$, which is 40 times smaller than DeepSeekMath's 0.04. So the pull is weaker, and the reference moves every 400 steps. The authors say why (Supplementary A.3): they balance how far the model can explore with how stable the training is. Drift from the base model can thus add up. They report no measured distance.
>
> The 16 mini-batches explain why the ratio matters. The answers are sampled once, and each mini-batch holds different answers. The first mini-batch trains with ratio 1. By the sixteenth, the weights have moved fifteen times since its answers were sampled. Its ratios are no longer 1, and the clip can act.

> [!PAPER] DeepSeek-AI, DeepSeek-R1, arXiv v2 (4 January 2026) · §3.2.1 · pages 7 and 8
> [![The first RL stage settings of DeepSeek-R1 in the long version, with GRPO clip ratio epsilon to 10 highlighted](/img/papers/deepseek-r1/p2-long-clip.png)](/img/papers/deepseek-r1/p2-long-clip.png)
> [![A note in the long version, with truncation and instability during training highlighted](/img/papers/deepseek-r1/p2-long-clip-note.png)](/img/papers/deepseek-r1/p2-long-clip-note.png)
>
> **What it says:** for the first RL stage of R1, they set "the GRPO clip ratio $$\varepsilon$$ to 10". They add that "the clip ratio plays a crucial role": a lower value can lead to "truncation of gradients for a significant number of tokens", and a higher value "may cause instability during training".
>
> **What it means:**
>
> With $$\varepsilon = 10$$ the clip interval is $$[-9, 11]$$. A ratio is never negative, so the lower clip never acts. Only a token with a positive advantage and a ratio above 11 gets cut.
>
> That is far from PPO's usual 0.2. The note warns that a lower value can cut the gradient of many tokens. It does not say how often that happened at 0.2. In our own first step below, every ratio is 1, so 0.2 cuts nothing. After that step, 3 of the 2,553 tokens would be cut in a second one.
>
> Here is our own guess at an example. A rare token, such as "Wait" at the start of a self-check, can change its probability a lot in one step. In a good answer, a tight clip stops the push on such a token as soon as its ratio passes $$1 + \varepsilon$$.
>
> For our code and run we use $$\varepsilon = 0.2$$ (PPO's value and TRL's default), so that the clip is visible, and $$\beta = 0.001$$ from the long version.

## GRPO in code, two ways

### Method 1: from scratch

Five short functions, one per idea. Shapes are in the comments: $$B$$ is the number of answers in the batch (questions times $$G$$) and $$T$$ the longest answer in tokens.

```python
def group_advantages(rewards, G, unbiased=True, eps=1e-4):
    r = rewards.view(-1, G)                                   # (n_questions, G): one row per question
    mean = r.mean(dim=1, keepdim=True)                        # (n_questions, 1): the group's average reward
    std = r.std(dim=1, keepdim=True, unbiased=unbiased)       # (n_questions, 1): the group's spread
    return ((r - mean) / (std + eps)).view(-1)                # (B,): better than the group > 0, worse < 0


def ratio(logp_new, logp_old):
    return torch.exp(logp_new - logp_old)                     # (B, T): pi_theta / pi_theta_old per token


def clipped_surrogate(rho, A, epsilon):
    A = A.unsqueeze(1)                                        # (B, 1): broadcast over the tokens of each answer
    unclipped = rho * A                                       # (B, T): the plain policy-gradient term
    clipped = torch.clamp(rho, 1 - epsilon, 1 + epsilon) * A  # (B, T): the ratio held inside [1 - eps, 1 + eps]
    return torch.minimum(unclipped, clipped)                  # (B, T): the smaller, more careful of the two


def k3_kl(logp_theta, logp_ref):
    log_r = logp_ref - logp_theta                             # (B, T): log of pi_ref / pi_theta
    return torch.exp(log_r) - log_r - 1                       # (B, T): x - log x - 1 >= 0 for every x > 0


def grpo_loss(logp, logp_old, logp_ref, A, mask, epsilon=0.2, beta=0.04):
    rho = ratio(logp, logp_old)                               # (B, T)
    per_token = clipped_surrogate(rho, A, epsilon) - beta * k3_kl(logp, logp_ref)   # (B, T): J per token
    per_answer = (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)       # (B,): 1/|o_i| sum over t
    return -per_answer.mean()                                 # scalar: 1/G sum over i, with a minus to minimise
```

The last function is Equation 1 with the per-token practice. The `mask` is 1 on real answer tokens and 0 on padding, because the answers in a batch have different lengths. The minus sign at the end turns "maximise $$\mathcal{J}$$" into "minimise the loss", which is what optimisers do.

Three details of use. The rewards must be floating-point numbers, with the $$G$$ answers of a question next to each other and $$G$$ at least 2. The last mean runs over all $$B$$ answers, so with two questions of four answers it divides by 8. And the default `beta=0.04` is DeepSeekMath's value; our real run passes `beta=0.001`.

### Method 2: TRL's GRPOTrainer

TRL is the Hugging Face library for training language models with reinforcement learning. Its `GRPOTrainer` computes the loss in a method called `_compute_loss`. Here are its core lines, from trl 1.18 (shortened; the other loss types, the logging and the division for gradient accumulation are left out):

```python
log_ratio = per_token_logps - old_per_token_logps
log_importance_weights = log_ratio                  # importance_sampling_level="token", the default
coef_1 = torch.exp(log_importance_weights)          # the ratio, per token
per_token_kl = (
    torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
)                                                   # Equation 2, k3
coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
advantages = advantages.unsqueeze(1)                # (B,) to (B, 1): one value for all tokens of an answer
per_token_loss1 = coef_1 * advantages
per_token_loss2 = coef_2 * advantages
per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
per_token_loss = per_token_loss + self.beta * per_token_kl
loss = ((per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()   # loss_type="grpo"
```

It is the same equation, written by other people.

Three of TRL's defaults differ from the paper, so we set them. `beta` is 0 by default, which switches the KL term off. `loss_type` is "dapo", and `use_bias_correction_kl` is on.

That last option multiplies the KL estimate by the ratio, as V3.2 does, for two reasons. The tokens come from the old policy, and the proof that the average of $$k_3$$ is the KL needs tokens from the current one. And even at ratio 1, [the plain gradient](r1-the-grpo-objective.md#the-gradient-of-equation-2-is-a-different-kl) belongs to the swapped KL. We switch the option off to match Equation 2 as printed.

We do not copy these lines; we call TRL's real method, which normally runs inside a full trainer with a model and a dataset. Our file `r1_part2_trl.py` gives it a small stand-in object with only the settings it reads (`loss_type='grpo'`, `beta`, `epsilon`). A stand-in model call returns our log-probabilities. Every line of the loss then runs as TRL wrote it.

TRL computes the advantages inside the method that also samples text. So we repeat those lines exactly: a group mean, a group standard deviation with $$G - 1$$, and $$+10^{-4}$$.

We feed both methods the same tensors: 2 questions with 4 answers each, 6 tokens per answer with some padding. The numbers are random and stand in the place of log-probabilities. They need not be valid ones: a value can even be above 0. So this tests the algebra of the loss and its gradients, not a model. The three sets of numbers differ, so the ratios are not 1 and some tokens are clipped.

```text
== 4. Method 1 (from scratch) vs Method 2 (TRL GRPOTrainer._compute_loss), same tensors
advantages, ours: [0.866, -0.866, -0.866, 0.866, -0.500, -0.500, -0.500, 1.500]
advantages, TRL:  [0.866, -0.866, -0.866, 0.866, -0.500, -0.500, -0.500, 1.500]
max |difference| of advantages: 0.00e+00
loss, ours: 0.09479159
loss, TRL:  0.09479159
|difference| of the loss: 0.00e+00; max |difference| of the gradients: 0.00e+00
share of tokens in the flat (clipped) region: ours 0.1429, TRL metric 0.1429
agree to 1e-6: True
```

The advantages, the loss and the gradients agree to the last bit. In both, 14.29% of the real tokens sit in the flat part of the clip. The first group is our four-answer example (1, 0, 0, 1), with the $$G - 1$$ standard deviation: $$\pm 0.866$$. The second group has one right answer out of four: +1.5 for it, -0.5 for the others.

[![Terminal output of r1_part2_math.py with the advantages, the clip table, the k3 numbers and the agreement check](/img/papers/deepseek-r1/r1_part2_math-run.png)](/img/papers/deepseek-r1/r1_part2_math-run.png)

## One real GRPO step on a small model

Now the same loss on a real model. The script `r1_part2_run.py` loads Qwen2.5-0.5B-Instruct on a Mac (MPS, float32). It goes through the first 12 GSM8K test questions in order. For each one it samples $$G = 8$$ answers at temperature 1, with at most 512 new tokens. A check takes the whole expression in the last `\boxed{}`, or the last number in the text if there is no box. It gives reward 1 when math-verify says that this matches the reference answer, and 0 otherwise.

So a boxed $$3/2$$ counts as 1.5, not as 3. The check can be wrong: it accepts the false equation `\boxed{19=18}` for the answer 18, because it compares the right-hand side. The script stops at the first question whose group has both right and wrong answers. In our run that was the very first one, question 0. We use $$\varepsilon = 0.2$$ and $$\beta = 0.001$$.

One setting needs care. The model's own configuration file asks for a repetition penalty of 1.1, temperature 0.7, top-p 0.8 and top-k 20 whenever it generates. Each of these changes the probabilities the answers are drawn from. Our loss computes log-probabilities from the plain softmax of the logits. If the two differ, $$\pi_{\theta_{old}}$$ in the ratio is not the policy that really sampled the answers, and the run is no longer on-policy. So the script switches all of them off:

```text
model Qwen/Qwen2.5-0.5B-Instruct on mps, float32; G = 8, temperature 1.0, max_new_tokens 512
checkpoint defaults: repetition_penalty 1.1, temperature 0.7, top_p 0.8, top_k 20
sampling with: temperature 1.0, top_p 1.0, top_k 0, repetition_penalty 1.0 (plain softmax, the same distribution the log-probs use)

== 1. Sample a group of 8 answers per question, reward 1 if the final answer is right
question 0: gold 18; rewards [0, 0, 0, 0, 1, 1, 0, 0]; advantages [-0.54, -0.54, -0.54, -0.54, +1.62, +1.62, -0.54, -0.54]
```

The very first question already has both right and wrong answers: it is the duck-egg question. Janet's ducks lay 16 eggs a day. She eats 3 for breakfast, bakes muffins with 4, and sells the rest at 2 dollars an egg. How much does she make each day? The answer is $$(16 - 3 - 4) \times 2 = 18$$, and two of the eight answers get it right.

```text
answer 0: 177 tokens, final answer       26, reward 0, A -0.540
answer 1: 316 tokens, final answer       14, reward 0, A -0.540
answer 2: 336 tokens, final answer       41, reward 0, A -0.540
answer 3: 296 tokens, final answer       34, reward 0, A -0.540
answer 4: 347 tokens, final answer       18, reward 1, A +1.620
answer 5: 280 tokens, final answer       18, reward 1, A +1.620
answer 6: 371 tokens, final answer       14, reward 0, A -0.540
answer 7: 430 tokens, final answer       16, reward 0, A -0.540
```

Answer 0 is a typical mistake. It subtracts the 3 eggs for breakfast, forgets the 4 for muffins, and sells 13 eggs for 26 dollars.

Check the advantages by hand. The mean reward is $$2/8 = 0.25$$. The standard deviation with $$G - 1$$ is $$\sqrt{(2 \times 0.75^2 + 6 \times 0.25^2)/7} = \sqrt{1.5/7} = 0.463$$. So each right answer gets $$0.75 / 0.463 = +1.620$$ and each wrong one $$-0.25 / 0.463 = -0.540$$. As numbers, the two pushes up balance the six pushes down: $$2 \times 1.620 = 6 \times 0.540$$. The changes to the weights need not cancel, because each answer has its own tokens and its own length.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="A balance. On the left, two right answers with an advantage of plus 1.62 each. On the right, six wrong answers with minus 0.54 each. Two times 1.620 equals six times 0.540, so the beam is level."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">in a group, the advantages balance</text><path class="sk-l0 sk-thick" d="M59 109.4 C156.9 111.7, 252.1 111.5, 539.3 109.4 M59.7 109.9 C227.3 112.5, 395.8 112.5, 540 109.7"/><path class="sk-f0" d="M300 112L272 300L328 300Z"/><path class="sk-l0" d="M300.9 113.9 C294.7 149.1, 291.4 187.6, 271.6 301.3 M299.8 111 C288.1 181.3, 276.8 252.6, 272.4 298.9 M270.1 300 C289.7 299.2, 310.4 300.4, 329.2 298.9 M271.3 300.7 C292.5 299.9, 309.9 298.9, 328.3 299.8 M326.3 300.3 C319.2 239.7, 312.6 178.1, 300.8 110.6 M327.4 299.8 C324.7 260, 317.9 223.1, 300.6 111.3"/><path class="sk-l0" d="M119.7 110.7 C121.7 121.5, 119.3 136.9, 120.9 175.5 M120.2 110.4 C119.9 135.1, 120.8 162, 120.9 176.9"/><path class="sk-l0" d="M460.4 109.6 C461.1 119.8, 462.8 126.8, 459.9 152.1 M462.6 109.6 C461.7 117.6, 462.2 126.5, 461.1 150.6"/><text class="sk-t sk-c3 sk-b" x="120" y="88" font-size="20" text-anchor="middle">2 right</text><text class="sk-t sk-cbad sk-b" x="462" y="88" font-size="20" text-anchor="middle">6 wrong</text><path class="sk-f3" d="M38 180L104 180Q116 180 116 192L116 220Q116 232 104 232L38 232Q26 232 26 220L26 192Q26 180 38 180Z"/><path class="sk-l3" d="M39.6 178.5 C51.7 180.7, 66.4 180.9, 103.2 180.3 M39 181 C54.4 180.4, 70 180.1, 103.6 180.3 M104 180 C113.1 181, 116.8 184.1, 118 194 M105.7 179.7 C110 181.3, 114.6 182.7, 118.5 191.1 M117.2 191.8 C116.4 199.4, 115.4 206.3, 117.9 221.9 M117 192.8 C116.2 199.9, 116.1 208, 115.3 219.2 M116 220 C113.9 230, 113.7 231.8, 103.2 232.9 M116.7 221 C114.3 228.1, 113.1 234.4, 105.4 232 M102.4 230.6 C84.7 234.6, 71.1 233.7, 40.2 230.8 M104.9 233 C78 233, 53.5 232, 37.3 232.3 M38 232 C29.4 230.5, 27.9 229.7, 24 220.9 M39.7 230.6 C32.2 230.9, 23.7 228.3, 23.8 221.8 M25.9 222 C25 209.2, 25 199.3, 28 190.9 M26.2 219.2 C25.4 214.8, 25.6 208, 26.8 191.7 M26 192 C24 183.5, 30.2 181.2, 37.5 181.2 M24.1 190.8 C26.9 183.6, 29.1 181.3, 38.3 177.7 M38 180 C38 180, 38 180, 38 180 M38 180 C38 180, 38 180, 38 180"/><text class="sk-t" x="71" y="212.8" font-size="20" text-anchor="middle">+1.62</text><path class="sk-f3" d="M136 180L202 180Q214 180 214 192L214 220Q214 232 202 232L136 232Q124 232 124 220L124 192Q124 180 136 180Z"/><path class="sk-l3" d="M136.3 181.7 C147.2 180.4, 161.6 181.9, 202.5 178.6 M135.1 180.2 C153.2 180.7, 169.9 179.8, 202 180 M202 180 C209.4 180.5, 215.1 183.1, 212 190.8 M202.8 179.4 C209.5 178, 216 183.8, 211.9 190.3 M215.5 192.4 C212.3 201.7, 212.1 213.9, 214.3 221.9 M213.8 193 C214.5 198.5, 214.5 205.1, 214.2 220.4 M214 220 C213.9 228.4, 211.2 234, 201.3 230.4 M214.6 218.9 C214.6 229.7, 208.3 233.4, 200.5 231.3 M203.2 231.5 C184.8 232.9, 166.7 231.2, 138.2 231.3 M202.3 232.9 C187.1 231.7, 172.8 232, 136.6 232.4 M136 232 C127.9 232.9, 125.9 228.1, 125.2 220.4 M134.5 230.6 C125.6 230.1, 122.6 228.1, 123.2 219.5 M122.9 218.8 C125.3 208.4, 122.1 198.9, 121.9 191.4 M124.9 219.9 C123.2 212.1, 124.4 201.8, 124.4 192.5 M124 192 C122.4 184.1, 129.3 181.9, 137.3 178.7 M122.6 190 C124.8 182.4, 130.5 178.9, 134.7 180.4 M136 180 C136 180, 136 180, 136 180 M136 180 C136 180, 136 180, 136 180"/><text class="sk-t" x="169" y="212.8" font-size="20" text-anchor="middle">+1.62</text><path class="sk-fbad" d="M350 154L404 154Q416 154 416 166L416 186Q416 198 404 198L350 198Q338 198 338 186L338 166Q338 154 350 154Z"/><path class="sk-lbad" d="M349.1 154.6 C360.6 152.6, 372.4 155.2, 405.9 155.2 M349.5 153.4 C364.7 154.9, 379 153.4, 404.5 153.8 M404 154 C414.1 154, 417.4 156.1, 414.4 166 M404 153.2 C412.9 153.7, 416.2 158.8, 414.3 163.6 M417.8 167 C416.7 170.2, 417.2 175.4, 414.7 187.9 M416.8 165 C415.3 173.6, 415.5 181.2, 417 185.4 M416 186 C417.9 192.7, 412.8 197.8, 403.4 198.3 M416.5 187.2 C413.9 192.3, 412.4 198.5, 404.7 196.6 M403.7 198.4 C388.1 197.4, 369.3 199.2, 352.1 197.8 M403.7 198.9 C390.1 198.5, 377.9 198, 349.6 198.6 M350 198 C342.4 197, 339.8 192.5, 338 185.9 M349.6 196.7 C340 200.4, 337.5 193.9, 338.7 188.2 M335.9 186 C337.4 180.5, 339.7 173.7, 336.3 165.9 M337.4 186.5 C337.8 180.6, 337.8 176.4, 337.9 165.2 M338 166 C336.8 158.6, 339.9 152.2, 348.6 154.6 M337 167.7 C338.7 160.3, 342.8 155.6, 352.2 152.2 M350 154 C350 154, 350 154, 350 154 M350 154 C350 154, 350 154, 350 154"/><text class="sk-t" x="377" y="182.8" font-size="20" text-anchor="middle">−0.54</text><path class="sk-fbad" d="M350 206L404 206Q416 206 416 218L416 238Q416 250 404 250L350 250Q338 250 338 238L338 218Q338 206 350 206Z"/><path class="sk-lbad" d="M347.8 205.4 C362.5 204.2, 369.6 208.1, 402.8 205.4 M349.9 206.8 C365.2 207.1, 382.5 207.1, 405 205.5 M404 206 C412.4 205.5, 417.7 211.5, 414.8 219.2 M403.1 205 C414.3 207.5, 414.5 211.8, 414.8 219.9 M418.1 219.6 C414.6 223.9, 415.8 224.9, 417.4 239.9 M415.6 217.1 C415.7 224.6, 416.1 231.1, 415.6 238.7 M416 238 C415.5 247.5, 412.3 252, 403.5 252.2 M416.3 237.1 C416.3 245.9, 409.5 249.6, 401.9 247.9 M402.1 251.2 C386 249.3, 367.4 250.3, 352.1 250.3 M403.1 250.9 C388.4 251.3, 373.6 249.9, 350.9 250.7 M350 250 C343 251.5, 339.8 247.2, 336.9 237.4 M350.8 248.8 C340.5 251.6, 338.5 245.7, 340.1 237.8 M339.3 239.2 C340.3 231.5, 339.5 229.1, 336.7 218.4 M338.1 236.9 C338.3 230.8, 337.1 223.8, 337.5 218.1 M338 218 C337.2 211.2, 340.9 205, 350.4 204.1 M337.4 219 C338.5 211.1, 341.1 205.2, 350.6 206.9 M350 206 C350 206, 350 206, 350 206 M350 206 C350 206, 350 206, 350 206"/><text class="sk-t" x="377" y="234.8" font-size="20" text-anchor="middle">−0.54</text><path class="sk-fbad" d="M434 154L488 154Q500 154 500 166L500 186Q500 198 488 198L434 198Q422 198 422 186L422 166Q422 154 434 154Z"/><path class="sk-lbad" d="M434.9 152.3 C443.9 156.3, 455.2 152.5, 488.1 156.1 M434.3 154 C451.9 153.9, 467.8 153.3, 487.2 153.2 M488 154 C494.7 153, 501.9 158.5, 499.2 164 M486.3 152.7 C494.7 152.1, 501.8 155.8, 499.2 167.1 M498 168.2 C500.9 173.2, 498.4 178.4, 499.8 187.8 M500.6 165.3 C500.6 171.5, 501.2 176.9, 500.5 185.7 M500 186 C501.5 193.9, 495.9 197.7, 487.7 197.7 M500.2 187.4 C497.6 195.5, 495.7 196.6, 488.1 200.2 M489 200.1 C467.9 195.8, 449.6 195.9, 436.1 198.8 M488.7 198.9 C470.8 198, 453.4 197.9, 433.9 198.8 M434 198 C427.5 197.5, 423.8 193.6, 424.1 184.9 M436 196.9 C424.9 198.8, 423.4 193.5, 420.4 188.5 M422.3 184 C422.3 182.8, 422.6 176.1, 421.1 166.9 M422.8 185.5 C422.9 180.9, 422.6 175.3, 421.1 166.9 M422 166 C421.6 159.7, 425.9 153.7, 436.1 154 M421.8 166.3 C422.4 158, 428.5 155.8, 433 152.7 M434 154 C434 154, 434 154, 434 154 M434 154 C434 154, 434 154, 434 154"/><text class="sk-t" x="461" y="182.8" font-size="20" text-anchor="middle">−0.54</text><path class="sk-fbad" d="M434 206L488 206Q500 206 500 218L500 238Q500 250 488 250L434 250Q422 250 422 238L422 218Q422 206 434 206Z"/><path class="sk-lbad" d="M433.7 207.6 C445.8 206.5, 456.7 204, 489.4 206.3 M434.7 205.2 C452.5 206.1, 471.3 207.1, 487.7 204.9 M488 206 C497.4 204.4, 497.8 209.5, 499.6 217.1 M489.9 204.5 C496.1 205.9, 500.1 208.9, 499.7 218.3 M498.3 216.3 C498.8 222.4, 501.5 228, 498.2 239.8 M499.4 217.5 C498.8 222.5, 499.6 226.8, 499.1 238.9 M500 238 C499.1 244.3, 495.4 251.9, 487.8 251.5 M500.1 237.3 C500 244.1, 497.9 247.7, 490.3 251.5 M487.4 248.6 C465.9 252.2, 447.8 251.4, 436.1 251.3 M488.1 250.9 C469.1 250.8, 449.1 249.9, 432.9 251 M434 250 C428.1 252, 423.8 243.9, 422.9 236.4 M432.7 248.9 C425.3 250.1, 424.3 245.3, 421.8 238.2 M421.3 237.2 C420.3 229.8, 421.8 223.5, 421.4 219.4 M421.3 238.2 C421.2 231.1, 422 222.8, 422.9 217.6 M422 218 C422 207.9, 426.9 206.4, 433.5 207.9 M422.3 217.6 C422.2 208.8, 426.8 205.4, 436.5 207.4 M434 206 C434 206, 434 206, 434 206 M434 206 C434 206, 434 206, 434 206"/><text class="sk-t" x="461" y="234.8" font-size="20" text-anchor="middle">−0.54</text><path class="sk-fbad" d="M518 154L572 154Q584 154 584 166L584 186Q584 198 572 198L518 198Q506 198 506 186L506 166Q506 154 518 154Z"/><path class="sk-lbad" d="M516.4 154.4 C527.2 154.1, 537.9 152.8, 570.4 152.5 M519.1 154.5 C537 154.3, 556.6 154.6, 572.1 154.9 M572 154 C579.7 151.9, 582.1 156.5, 583.9 166.3 M573 152.3 C581.5 155.6, 582.4 157.9, 584.1 165.5 M582.6 164.9 C585.1 172.1, 584.1 173.5, 585 187.8 M584.4 165.7 C583.8 173.5, 584.7 182.8, 584 185.9 M584 186 C585.1 195.1, 579 197.7, 571.9 197 M583.9 187.6 C586.4 193.7, 579 199.8, 571.4 198.9 M569.9 197.4 C563 198.7, 551.6 197, 520.1 199.8 M571.4 198.9 C551.5 197.5, 531 197.8, 518.2 199.1 M518 198 C508.2 198, 507.7 194.7, 505.7 183.9 M517.9 197 C509.7 197.3, 504.2 193.1, 507.2 183.8 M504.3 186.3 C506.6 181.1, 505 170.4, 505.8 167.9 M506 186.8 C505.7 181.3, 505.3 174.3, 506.4 166.5 M506 166 C506.5 156.5, 512 155.1, 519.3 153.4 M506.7 164.9 C506.1 155.6, 509.1 156, 518.9 153.2 M518 154 C518 154, 518 154, 518 154 M518 154 C518 154, 518 154, 518 154"/><text class="sk-t" x="545" y="182.8" font-size="20" text-anchor="middle">−0.54</text><path class="sk-fbad" d="M518 206L572 206Q584 206 584 218L584 238Q584 250 572 250L518 250Q506 250 506 238L506 218Q506 206 518 206Z"/><path class="sk-lbad" d="M519.6 205.3 C529.1 204.4, 539.5 204.3, 571.7 207.2 M517.3 205.7 C539.8 205.1, 560.1 204.8, 572.6 206.6 M572 206 C578 207.8, 582.4 212, 584.3 219.5 M572.2 204.1 C577.9 204.3, 585.7 210.9, 584.6 216.8 M582.9 217.5 C583 225.4, 582.7 231, 583.3 239.8 M583.2 217.8 C584.2 224.4, 583.1 232.6, 584.8 237 M584 238 C582.7 245.4, 578.5 251.9, 572 250.9 M583.8 237.5 C583.7 247.3, 581.2 250.9, 573.6 250.2 M572.7 250.3 C560.9 250.6, 549.7 252.5, 520.1 247.9 M573 250.9 C560.6 250.3, 548.4 249.8, 517.2 249 M518 250 C508.7 248.1, 507.7 245, 504.5 239.7 M519 249.1 C510.2 248.5, 505.2 244.9, 503.6 238.5 M507.7 239.5 C504.6 232, 504.2 225.8, 506.2 216 M506.7 237.2 C505.7 231.4, 506.3 221.8, 506 217.1 M506 218 C506.9 209, 508.6 207.8, 516.6 207.4 M507.1 216.2 C505.9 211.5, 512.4 205.6, 517.3 207.9 M518 206 C518 206, 518 206, 518 206 M518 206 C518 206, 518 206, 518 206"/><text class="sk-t" x="545" y="234.8" font-size="20" text-anchor="middle">−0.54</text><path class="sk-f0" d="M122 324L478 324Q490 324 490 336L490 368Q490 380 478 380L122 380Q110 380 110 368L110 336Q110 324 122 324Z"/><path class="sk-l0 sk-hatch" d="M112.8 327.3 C112.8 327.3, 112.8 327.3, 112.8 327.3 M112.8 327.3 C112.8 327.3, 112.8 327.3, 112.8 327.3 M111.6 342.6 C119 336.6, 119.6 331.4, 126 325.6 M112.3 340.5 C116.7 337.1, 118.5 334.5, 124.3 327.7 M114.8 356 C117.9 346.5, 126.4 339.4, 137.5 329 M113 353.8 C118.4 346.2, 124.8 339, 136.8 327.7 M113.9 369.8 C126.7 351.1, 140.9 334.4, 148.8 325.5 M113.3 367.5 C125.7 354.3, 137.5 341.9, 149.6 326.5 M114.1 377.2 C130.8 366.4, 140 350, 161.5 326.5 M114.9 378.1 C126.2 369.6, 134.7 357.6, 160.8 326.2 M129 381.1 C138.4 366.7, 147.5 355.2, 171.8 328.8 M127.3 379.8 C144.4 360.3, 161.4 339.9, 172.9 328 M138.7 377.5 C157.2 359.1, 170.7 339, 183.9 328.4 M139.7 379.5 C154.1 363, 167.1 347.5, 184.9 327.7 M151.2 380.7 C163.4 368.3, 172.2 356.3, 195.3 327.7 M151.5 379.8 C166.8 360.6, 185 340.3, 195.4 326.1 M163.5 379.8 C176.5 363.8, 192.2 346.8, 210.2 327.4 M163.3 379.6 C174.6 364.7, 187 349.6, 208.3 326.9 M175.8 379.4 C186 367.8, 195.6 358.4, 219.8 325.5 M175 377.9 C189.1 360.8, 204.7 343.4, 221.2 325.8 M185.8 379.7 C198.7 363.9, 215.7 345.9, 234.4 325.9 M188.2 379.5 C204.2 360.7, 219.5 341.9, 233 326.3 M197.9 381.3 C216.1 360, 231.1 341.9, 242.2 328 M197.9 379 C212.7 362.8, 227.1 345.9, 243.2 327 M211.9 380 C229.9 358, 243.1 338, 256.6 327.9 M210.1 379.4 C227.1 361, 244.9 341.5, 255.5 327.8 M224.7 380.3 C234.8 365.4, 250.8 348.2, 268.1 325.4 M223.8 379.1 C232.3 368.2, 242.5 357.1, 267.5 327.5 M235.6 381 C252 357.9, 268.4 336.8, 278.1 325.1 M235.8 379.8 C248.1 363.6, 261.8 346.9, 280.8 327.6 M247.7 380.4 C255.8 365.8, 265.6 355, 293.1 326 M247.5 379 C260.4 365.3, 271.4 350.6, 291.5 326.3 M256.8 379.5 C274.4 361.9, 290.8 341.8, 304 326 M258.1 378.9 C273.3 361.8, 286.9 343.5, 304.4 325.7 M268.7 378.2 C286.3 358.3, 303.5 342, 315.1 329.1 M269.6 379.6 C280.3 365.9, 293.3 353.2, 315.1 327.4 M281 378.4 C292.6 368.5, 302.2 354.9, 325.9 329.2 M281.8 378.7 C298.8 359.1, 314.4 340.1, 328.5 327.8 M295.4 380.1 C308.9 362.8, 324.1 345, 339.1 325.4 M294.8 380 C305.8 368, 315.4 355.7, 339.8 326.8 M307.7 380.6 C321.5 361.9, 337.4 342.7, 351.8 327.9 M307.1 378.2 C321.8 359.6, 337.6 342.8, 351.6 327.6 M317.3 378.4 C334.5 359.2, 352.9 340.9, 361.9 325.5 M318.1 379.3 C326.8 368.9, 335.6 358.7, 363.6 325.6 M330.2 380.5 C344 364.2, 360.8 343.3, 373.5 326 M330.3 378.8 C343.8 362.9, 357.2 347.6, 374.1 327.6 M340.8 377.5 C356.6 365.8, 367.9 351.3, 385.1 329.1 M341.3 379.3 C357 362.8, 370.4 345.9, 386.1 328.3 M353.1 381 C363.8 368, 375.2 354, 400 325.9 M353.6 378.8 C367.9 364.5, 381.5 348.6, 398.3 326.5 M367.1 380.9 C379.1 360.4, 394.4 343.8, 410.4 325 M367 379.5 C382.5 359.3, 399.1 339.8, 411.7 326.1 M377.2 378.9 C395.2 357.3, 411.4 335.3, 424.4 326.5 M377.9 378.9 C394 360.2, 410.6 342, 424.1 326.2 M390.5 380 C405.2 360.7, 418.5 345.2, 433.9 328.6 M389.3 377.7 C406.2 358.6, 423.6 339.5, 435.8 327.4 M399.3 377.5 C421.2 360.3, 435.7 339.2, 446 328.2 M401.3 379.1 C412.1 366.1, 424.5 352.9, 446.2 328.4 M415.4 380.8 C427.3 360.5, 443 342.9, 458.4 328.8 M412.5 378.2 C429.8 359.6, 446.1 340.7, 458.5 327.3 M425.4 378.1 C436.7 367.4, 448.5 354.5, 469.6 327.8 M424.6 379.2 C441.3 360.4, 459 342.9, 470.1 326.4 M438.8 377.2 C450.2 370, 458.1 357.6, 480.6 328 M438 379.5 C454.8 358.9, 472.5 340.3, 481.9 326.7 M451 377.6 C459.6 365.5, 471.3 353.7, 492 329.7 M450.4 378.7 C465.8 359.6, 481.2 343.2, 490.7 330.5 M461.2 380.3 C471.2 367.8, 486.7 353.5, 490.7 344.5 M461.9 380.3 C471.1 369.4, 480 356.6, 490.5 344.9 M474.3 377.5 C479 372.7, 480.3 369.2, 491.2 357.3 M473.2 379 C475.4 375.5, 480.3 369.8, 491.1 358.8 M484.9 379.5 C488.1 377.2, 488.9 374.2, 491.1 371.3 M484.9 379.3 C486.8 377.6, 488.6 374.8, 491.1 372.1"/><path class="sk-l0" d="M121.4 324.9 C193 327.7, 263.6 326.4, 476.7 325.3 M122 324.2 C202.7 324.6, 284.2 325, 477.6 324 M478 324 C485 324.8, 488.9 328, 491.1 335.5 M476.5 326 C486.8 325.7, 488.2 325.9, 491.5 338.3 M489.6 336.7 C488.6 346.8, 489.7 361.6, 490.5 369.7 M489 336.2 C490 343.4, 491.4 352.4, 490.3 367.2 M490 368 C488.3 376.6, 488 381.9, 478.3 380.3 M489.5 367.6 C489.4 375.5, 486.5 379, 478.9 378.8 M479.3 381.3 C381 381.4, 284 381.5, 123.4 379.3 M477.9 380.5 C374.7 382.4, 269.6 382.4, 121.7 379.5 M122 380 C113.8 378.6, 111.7 376.2, 110.6 368.7 M120.9 379.2 C115 382, 111 374.5, 110.4 368.8 M109.7 367.5 C109.6 361.5, 111.6 352.5, 111 335 M110 368.5 C110.6 354.8, 108.9 343.3, 109.1 336.9 M110 336 C111.7 328.1, 114.6 322.8, 124.1 324.8 M112 337.1 C109.7 327.1, 113.1 323.9, 123.2 326.4 M122 324 C122 324, 122 324, 122 324 M122 324 C122 324, 122 324, 122 324"/><text class="sk-t sk-b" x="300" y="359.5" font-size="22" text-anchor="middle">2 × 1.620 = 6 × 0.540</text></svg><figcaption>In short: in our real group, two right answers at +1.62 balance six wrong answers at -0.54. The advantages of a group always add up to zero.</figcaption></figure>

### Log-probabilities, ratios and the loss at the first step

```text
== 3. Per-token log-probs, ratios and KL at the first step
shapes: ids (8, 523), per-token log-probs (8, 430), mask (8, 430)
answer 4, first 10 tokens and log pi_theta:
  To:-0.10  _determine:-0.09  _how:-0.00  _much:-0.01  _Janet:-0.64  _makes:-0.03  _in:-2.26  _dollars:-0.04  _every:-0.09  _day:-0.00
log pi_theta(o_i | q) of each whole answer (sum over its tokens): [-50.2, -96.9, -190.4, -162.6, -80.3, -80.3, -72.7, -137.9]
ratios pi_theta / pi_theta_old on real tokens: min 1.0000, max 1.0000
max |log pi_theta - log pi_ref| 7.58e-05; k3 KL mean over real tokens -4.79e-09 (0 up to float rounding)
loss, ours +0.00000004; TRL +0.00000003; |difference| 7.5e-09
mean of the advantages +3.0e-08: at ratio 1 the loss is -(1/G) sum A_i = 0, but its gradient is not 0
```

The batch is 8 rows of 523 tokens: the prompt, then up to 430 answer tokens. The mask marks the real answer tokens. Each token has a log-probability: "To" at the start of answer 4 has $$-0.10$$, so the model gave it probability $$e^{-0.10} = 0.90$$. Summed over the 347 tokens of answer 4, the log-probability of the whole answer is $$-80.3$$.

Where do these numbers come from? The model reads the 523 tokens and gives, at each position, one score for every possible **next** token. So the scores at position $$j-1$$ judge the token at position $$j$$. The prompt has $$523 - 430 = 93$$ tokens, so the first answer token is judged by the scores at the last prompt token:

```python
logits = model(ids).logits[:, P - 1:-1].float()                # (B, T, V): the logits that predict each answer token
torch.log_softmax(logits, -1).gather(-1, ids[:, P:].unsqueeze(-1)).squeeze(-1)   # (B, T)
```

Here $$P = 93$$ and $$T = 430$$. `log_softmax` turns the scores into log-probabilities, and `gather` picks the one of the token that was written. Forget the shift by one, and every shape still fits but the model trains on the wrong tokens.

Every ratio is exactly 1.0000. The old policy is the model that just sampled, and no step has happened yet, so $$\pi_\theta = \pi_{\theta_{old}}$$. So our script passes the current log-probabilities, detached, as the old ones. TRL can do the same by itself when each batch gets one update. (With vLLM as the sampler it computes the old ones separately.)

In this toy run the reference is also a copy of the same weights. A second forward pass on the GPU differs only by $$7.58 \times 10^{-5}$$ of rounding, so the KL term is 0 too. In real training, after many steps, the reference can differ, and then the KL term can be above 0. As predicted, the loss is 0 (up to rounding) in both methods, and they agree to $$7.5 \times 10^{-9}$$.

### One gradient step

The gradient of that zero loss has a norm of 5.020. We take one AdamW step from the same weights twice: once with the later version's learning rate, $$3 \times 10^{-6}$$, and once with $$10^{-7}$$.

```text
-- learning rate 3e-06
right answers: mean change +28.388; wrong answers: mean change -42.036
answer 4 (right): probability of the whole answer x1.5e+11
-- learning rate 1e-07
answer  reward      A     log pi before   log pi after   change
    0       0   -0.540         -50.23         -51.66   -1.436
    1       0   -0.540         -96.85         -97.39   -0.536
    2       0   -0.540        -190.40        -192.30   -1.894
    3       0   -0.540        -162.58        -163.85   -1.271
    4       1   +1.620         -80.34         -78.57   +1.768
    5       1   +1.620         -80.29         -78.32   +1.976
    6       0   -0.540         -72.73         -73.09   -0.367
    7       0   -0.540        -137.88        -138.45   -0.567
right answers: mean change +1.872; wrong answers: mean change -1.012
answer 4 (right): probability of the whole answer x5.861
```

The direction is right at both sizes: both right answers go up and all six wrong ones go down. The size needs care. We set weight decay to 0. Adam's first step then changes a weight by $$-\eta\, g / (|g| + 10^{-8})$$. Here $$\eta$$ is the learning rate and $$g$$ is the gradient of the loss, so the minus sign moves each weight against its slope. A small enough step then lowers the loss; a large one can overshoot.

The size of the change is about $$\eta$$ for any gradient that is not tiny. Many of the 494 million weights move together, and the changes of 347 tokens add up in the exponent.

With $$3 \times 10^{-6}$$ on one tiny batch, right answer 4 became $$1.5 \times 10^{11}$$ times more likely, a huge jump.

In real training a step averages over 512 answers, and Adam's statistics settle over many steps. So for a readable picture we keep $$10^{-7}$$. This exact text of right answer 4 becomes 5.861 times more likely, and the wrong answers lose about 1 in log-probability on average. We did not measure the chance of any text that ends in 18.

<figure class="fig"><svg viewBox="0 0 680 332" role="img" aria-label="After one GRPO step on our group, the log-probability of every right answer went up and every wrong answer went down."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="20.0" y="22.0" text-anchor="start">answer</text><text class="t-tick" x="110.0" y="22.0" text-anchor="start">reward</text><text class="t-tick" x="190.0" y="22.0" text-anchor="start">A</text><text class="t-tick" x="400.0" y="22.0" text-anchor="middle">change of log pi_theta(o_i | q) after one step</text><line class="axis" x1="400.0" y1="30.0" x2="400.0" y2="312.0"/><text class="t-tick" x="20.0" y="52.0" text-anchor="start">0</text><text class="t-tick" x="110.0" y="52.0" text-anchor="start">0</text><text class="t-tick" x="190.0" y="52.0" text-anchor="start">-0.54</text><g class="mark"><title>answer 0: -50.23 to -51.66</title><rect class="s2" x="254.7" y="40" width="145.3" height="20" rx="3"/></g><text class="t-val" x="244.7" y="54.0" text-anchor="end">-1.436</text><text class="t-tick" x="20.0" y="86.0" text-anchor="start">1</text><text class="t-tick" x="110.0" y="86.0" text-anchor="start">0</text><text class="t-tick" x="190.0" y="86.0" text-anchor="start">-0.54</text><g class="mark"><title>answer 1: -96.85 to -97.39</title><rect class="s2" x="345.8" y="74" width="54.2" height="20" rx="3"/></g><text class="t-val" x="335.8" y="88.0" text-anchor="end">-0.536</text><text class="t-tick" x="20.0" y="120.0" text-anchor="start">2</text><text class="t-tick" x="110.0" y="120.0" text-anchor="start">0</text><text class="t-tick" x="190.0" y="120.0" text-anchor="start">-0.54</text><g class="mark"><title>answer 2: -190.40 to -192.30</title><rect class="s2" x="208.4" y="108" width="191.6" height="20" rx="3"/></g><text class="t-val" x="198.4" y="122.0" text-anchor="end">-1.894</text><text class="t-tick" x="20.0" y="154.0" text-anchor="start">3</text><text class="t-tick" x="110.0" y="154.0" text-anchor="start">0</text><text class="t-tick" x="190.0" y="154.0" text-anchor="start">-0.54</text><g class="mark"><title>answer 3: -162.58 to -163.85</title><rect class="s2" x="271.3" y="142" width="128.7" height="20" rx="3"/></g><text class="t-val" x="261.3" y="156.0" text-anchor="end">-1.271</text><text class="t-tick" x="20.0" y="188.0" text-anchor="start">4</text><text class="t-tick" x="110.0" y="188.0" text-anchor="start">1</text><text class="t-tick" x="190.0" y="188.0" text-anchor="start">+1.62</text><g class="mark"><title>answer 4: -80.34 to -78.57</title><rect class="s1" x="400.0" y="176" width="179.0" height="20" rx="3"/></g><text class="t-val" x="587.0" y="190.0" text-anchor="start">+1.768</text><text class="t-tick" x="20.0" y="222.0" text-anchor="start">5</text><text class="t-tick" x="110.0" y="222.0" text-anchor="start">1</text><text class="t-tick" x="190.0" y="222.0" text-anchor="start">+1.62</text><g class="mark"><title>answer 5: -80.29 to -78.32</title><rect class="s1" x="400.0" y="210" width="200.0" height="20" rx="3"/></g><text class="t-val" x="608.0" y="224.0" text-anchor="start">+1.976</text><text class="t-tick" x="20.0" y="256.0" text-anchor="start">6</text><text class="t-tick" x="110.0" y="256.0" text-anchor="start">0</text><text class="t-tick" x="190.0" y="256.0" text-anchor="start">-0.54</text><g class="mark"><title>answer 6: -72.73 to -73.09</title><rect class="s2" x="362.9" y="244" width="37.1" height="20" rx="3"/></g><text class="t-val" x="352.9" y="258.0" text-anchor="end">-0.367</text><text class="t-tick" x="20.0" y="290.0" text-anchor="start">7</text><text class="t-tick" x="110.0" y="290.0" text-anchor="start">0</text><text class="t-tick" x="190.0" y="290.0" text-anchor="start">-0.54</text><g class="mark"><title>answer 7: -137.88 to -138.45</title><rect class="s2" x="342.6" y="278" width="57.4" height="20" rx="3"/></g><text class="t-val" x="332.6" y="292.0" text-anchor="end">-0.567</text></svg><figcaption>The change of each answer's log-probability after one AdamW step with learning rate 1e-7 on our group. The two right answers (A = +1.62) went up by 1.77 and 1.98; the six wrong answers (A = -0.54) went down by between 0.37 and 1.89.</figcaption></figure>

### The second step: the ratios and the clip wake up

```text
== 5. The same batch after the step with learning rate 1e-07: ratios move away from 1
per-token ratios: min 0.6318, max 1.2368, outside [0.8, 1.2]: 0.12% of 2553 tokens
answer 4: whole-answer ratio exp(sum of log ratios) = 5.861
k3 KL to the reference, mean over real tokens: 2.10e-04
loss at the second step, ours -0.00387105; TRL -0.00387105; |difference| 0.0e+00
share of tokens in the flat (clipped) region, TRL metric: 0.12%
(the loss went from +0.000000 to -0.003871)
```

If we trained a second time on the same batch, the ratios would no longer be 1. R1's later mini-batches are in the same position: their answers were sampled before the weights moved. Per token they now run from 0.632 to 1.237, and 0.12% of the 2,553 real tokens are outside $$[0.8, 1.2]$$. The ratio of the whole of answer 4 is 5.861, far outside the interval $$[0.8, 1.2]$$ of this run.

That is the per-token point in practice: each token moved a little, and the whole answer moved a lot. The mean of $$k_3$$ is no longer 0 but small, $$2.10 \times 10^{-4}$$ per token. The tokens come from the old policy, so this estimate can be biased. We did not measure how far it is from the true KL.

The loss went down from 0 to $$-0.003871$$, and our code and TRL print the same value to every digit shown (difference 0.0e+00).

[![Terminal output of r1_part2_run.py: the sampled groups, rewards, advantages, log-probabilities, ratios, the loss and the effect of one step](/img/papers/deepseek-r1/r1_part2_run-run.png)](/img/papers/deepseek-r1/r1_part2_run-run.png)

This is one step on one question. [Part 8](part-8-train-a-reasoner-from-scratch.md) runs the loop for many steps and measures how two small models change their answer format and their maths accuracy. First, [Part 3](part-3-rewards-and-the-template.md) looks at where the rewards come from.

> [!TAKEAWAYS] Key takeaways
> - The advantage $$(r_i - \text{mean}) / \text{std}$$ sums to zero in each group. A rare right answer gets a big push: +1.732 when 1 of 4 is right.
> - With rewards of 0 and 1, a right answer gets $$\sqrt{(1-\hat{p})/\hat{p}}$$, where $$\hat{p}$$ is the pass rate of the group.
> - The group mean contains the answer it judges. With the mean alone, that makes the average push $$(G-1)/G$$ of the true one and does not change its direction. The division by the std does not keep this property.
> - The division by the std takes away the unit of the reward. It also gives very easy and very hard questions more weight. V3.2 subtracts the mean only.
> - When every answer in a group gets the same reward, every advantage is 0. The reward part of the loss then learns nothing from the question; only the KL term can still act. Code adds $$10^{-4}$$ to the standard deviation to avoid $$0/0$$.
> - Version 1 gives no values for $$\varepsilon$$, $$\beta$$ or $$G$$. The later long version gives $$G = 16$$, $$\beta = 0.001$$ and, for R1, a clip ratio of 10.
> - Our from-scratch GRPO loss matches TRL's `GRPOTrainer`, with the same settings, exactly on toy tensors, and to $$7.5 \times 10^{-9}$$ or better on a real model. On Qwen2.5-0.5B, one step made a right answer (2 of 8 were right) 5.861 times more likely.

Next: [Part 3, the rewards](part-3-rewards-and-the-template.md).

## The paper and the code

[Original paper, v1, January 2025](https://arxiv.org/abs/2501.12948v1) (our page numbers) · [Long version, v2, January 2026](https://arxiv.org/abs/2501.12948v2) · [Official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [Our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)
