---
title: "The Maths of the GRPO Objective"
description: "The probability ratio, the clip and the KL term, each derived, then the full GRPO objective by hand, and what Pass@K and a majority vote really measure."
date: 2027-01-01
tags: [deepseek, maths, attention, mixture-of-experts, grpo, reinforcement-learning, llm]
series: "DeepSeek, From the Ground Up"
series_part: 39
motif: grid
accent: "#e0a84f"
---

The first maths page opened with one heavy line, the GRPO objective as the DeepSeekMath paper prints it. R1-Zero was trained with a close relative. This page builds its last three pieces and then computes the whole line for a group of four answers. The result is 0.123.

This is the last of six maths pages. [The one before](deepseek-the-maths-of-learning-to-reason.md) turned a reward into a push. The model should make its good answers more likely, and "good" means better than the rest of the group. In the running example, four answers with the rewards 2, 1, 1 and 0 have the advantages $$+1.414$$, 0, 0 and $$-1.414$$. The slope rules come from [the second page](deepseek-the-maths-of-one-training-step.md).

## Rung 14: the ratio, the clip and the KL term

The policy gradient of [rung 12](deepseek-the-maths-of-learning-to-reason.md#rung-12-the-policy-gradient) has a hidden condition. The answers must come from the model **as it is now**. But long answers are costly to sample, so the method lets one group serve for more than one step. After the first step the model has changed, and the answers come from a slightly older model. Three small tools deal with that: the ratio corrects for it token by token, and the clip and the KL term discourage large changes.

### The ratio

Take one token of a sampled answer. The old model, the one that sampled it, gave it a probability. The model being trained gives it another. Their quotient is the **probability ratio**:

$$
\rho_{i,t} = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}\mid q, o_{i,<t})}
$$

$$\rho$$ is the Greek letter rho. The top is the probability of token $$t$$ of answer $$i$$ under the weights $$\theta$$ that are being trained. The bottom is the same under $$\theta_{old}$$, the weights at sampling time. The conditions after the upright line are those of rung 12.

By hand: the old model gave a token 0.30 and the new one gives it 0.33. The ratio is $$0.33 / 0.30 = 1.1$$. The token is now 10% more likely. A ratio of 1 means "no change yet", and that is where each round of training starts.

Why is a ratio the right correction? Suppose we want the expected reward of the new model, but we hold samples from the old one. Multiply and divide each term by the old probability, which changes nothing:

$$
\sum_{a} \pi_\theta(a)\, r(a) = \sum_{a} \pi_{\theta_{old}}(a) \, \frac{\pi_\theta(a)}{\pi_{\theta_{old}}(a)}\, r(a)
$$

The right side is an average over answers of the old model. Each reward is multiplied by the ratio, and the average is exactly the expected reward of the new model. In the toy of rung 12, the share of the one right answer went from 0.245 to 0.311. The old model writes it in 24.5% of the samples, each counts $$0.311 / 0.245$$ times, and the result is 0.311. This is called **importance sampling**.

Why can a ratio replace the logarithm of rung 12? Because at the start, where $$\rho = 1$$, the two have the same slope. The bottom of $$\rho$$ is fixed, so the slope of $$\rho$$ is the slope of the top divided by the bottom. At $$\rho = 1$$ the bottom equals the top. So this is the slope of $$\pi$$ divided by $$\pi$$, which is the slope of $$\ln \pi$$.

So "make $$\rho \hat{A}$$ large" starts as the policy gradient, with the advantage in the place of the reward. After the first steps it is an approximation. The ratio corrects the probability of one token, but the older model also wrote all the tokens before it.

### The clip

Left alone, that rule would reward every further rise of a good token's ratio, on the word of one old group. A token that had 0.01 could go up to a ratio of 100. The **clip** stops the credit at a fixed distance from 1:

$$
\operatorname{clip}(\rho,\ 1-\varepsilon,\ 1+\varepsilon) = \begin{cases} 1-\varepsilon & \rho < 1-\varepsilon \\ \rho & 1-\varepsilon \le \rho \le 1+\varepsilon \\ 1+\varepsilon & \rho > 1+\varepsilon \end{cases}
$$

$$\varepsilon$$ (epsilon) is a small number such as 0.2. Read the brace line by line: the value on the left counts when the condition on the right holds. So the clip returns $$\rho$$ when it lies between 0.8 and 1.2, and the nearer end when it does not. Then the objective for one token takes the smaller of two products:

$$
\min\big[\rho\,\hat{A},\ \operatorname{clip}(\rho, 1-\varepsilon, 1+\varepsilon)\,\hat{A}\big]
$$

By hand with $$\varepsilon = 0.2$$ and the advantage $$+1.414$$ of rung 13. At $$\rho = 1.1$$ both products are $$1.1 \times 1.414 = 1.556$$. At $$\rho = 1.5$$ the first is 2.121, the clipped one is $$1.2 \times 1.414 = 1.697$$, and the min takes 1.697. More push earns nothing more, so the slope is 0 and the push stops.

Now a bad token, with advantage $$-1.414$$. At $$\rho = 0.5$$ the first product is $$-0.707$$ and the clipped one is $$0.8 \times (-1.414) = -1.131$$. The min takes $$-1.131$$: no more credit for pushing it down past 0.8.

But at $$\rho = 1.5$$ a bad token has become **more** likely. The products are $$-2.121$$ and $$-1.697$$, and the min takes $$-2.121$$. A mistake keeps its full price. That is the job of the min: the result is never better than the plain product, so the clip can only take credit away.

| Ratio $$\rho$$ | $$\hat{A} = +1.414$$ | $$\hat{A} = -1.414$$ |
|---|---|---|
| 0.50 | $$+0.707$$ | $$-1.131$$ |
| 0.80 | $$+1.131$$ | $$-1.131$$ |
| 1.00 | $$+1.414$$ | $$-1.414$$ |
| 1.10 | $$+1.556$$ | $$-1.556$$ |
| 1.20 | $$+1.697$$ | $$-1.697$$ |
| 1.50 | $$+1.697$$ | $$-2.121$$ |
| 2.00 | $$+1.697$$ | $$-2.828$$ |

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p10_clip"></div><figcaption>A surface shows the clipped objective for every ratio and every advantage. For a good token it rises with the ratio and goes flat at 1 plus epsilon: with epsilon 0.2 and advantage +1.414 it stops at 1.697. For a bad token it is flat below 1 minus epsilon, at -1.131, and keeps falling above it.</figcaption></figure>

**The clip is not a wall.** It takes away the reward for going further, and that is all it does. All tokens share the same weights, so a push on one token can carry another one far past 1.2. Nothing in the clip pulls a good token back from there: on the flat part its slope is 0.

DeepSeekMath itself takes one update for each sampled group. Then every ratio is exactly 1, and the clip does not act at all.

### The KL term

The clip compares the model with the one that sampled the group. The last tool looks further back. A frozen copy of the model, the **reference** $$\pi_{ref}$$, stays behind, and the trained model pays for its distance from it. The distance between two lists of shares is the **KL divergence**:

$$
\mathbb{D}_{KL}\big[p\,\|\,q\big] = \sum_{x} p(x)\, \ln\frac{p(x)}{q(x)}
$$

$$p$$ and $$q$$ are two lists of shares over the same items $$x$$. For each item, take the logarithm of the quotient of the two shares, and weight it with $$p$$. The result is 0 when the lists are equal, because $$\ln 1 = 0$$, and positive when they differ. The proof comes below, together with the short form.

> [!DEFINITION] KL divergence
> A measure of how far one list of shares lies from another: the mean, weighted by the first list, of the logarithm of the quotient of the shares. It is 0 only when the two lists are the same. The order counts: the distance from $$p$$ to $$q$$ can differ from the distance from $$q$$ to $$p$$.

By hand, the example of the sparse attention page, with $$p = (0.7, 0.2, 0.1)$$ and $$q = (0.5, 0.3, 0.2)$$:

$$
0.7 \ln\tfrac{0.7}{0.5} + 0.2 \ln\tfrac{0.2}{0.3} + 0.1 \ln\tfrac{0.1}{0.2} = 0.2355 - 0.0811 - 0.0693 = 0.0851
$$

The exact sum runs over all 129,280 tokens of the vocabulary at every position. GRPO uses a form that needs the sampled token only:

$$
\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] \approx \frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - \ln\frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - 1
$$

Call the quotient $$x$$. The form is $$x - \ln x - 1$$. At $$x = 1$$ it is $$1 - 0 - 1 = 0$$. Everywhere else it is positive. The slope of $$x - \ln x - 1$$ is $$1 - 1/x$$. That is below 0 for $$x$$ below 1 and above 0 for $$x$$ above 1. So the curve falls until $$x = 1$$ and rises after it, and its lowest value is the 0 at $$x = 1$$. For $$x = 2$$ the form gives $$2 - 0.693 - 1 = 0.307$$. If the trained model gives a token 0.5 and the reference gave it 0.4, then $$x = 0.8$$ and the term is $$0.8 + 0.223 - 1 = 0.023$$.

One token's value is not the KL. The mean over many sampled tokens is. Check it on the three items above, with $$p$$ as the trained model and $$q$$ as the reference. For item 1, $$x = 0.5 / 0.7 = 0.7143$$, and the value is $$0.7143 + 0.3365 - 1 = 0.0508$$, or 0.051. The other two values are 0.095 and 0.307. A model that samples from $$p$$ meets item 1 in 70% of the cases, item 2 in 20% and item 3 in 10%:

$$
0.7 \times 0.051 + 0.2 \times 0.095 + 0.1 \times 0.307 = 0.085
$$

That is the exact KL again, 0.0851 to three places. And it is no accident. Write $$p(x)$$ and $$q(x)$$ for the two shares of one item, and take the mean of the short form over samples from $$p$$:

$$
\sum_{x} p(x) \Big( \frac{q(x)}{p(x)} - \ln\frac{q(x)}{p(x)} - 1 \Big) = \underbrace{\sum_{x} q(x)}_{1} + \sum_{x} p(x) \ln\frac{p(x)}{q(x)} - \underbrace{\sum_{x} p(x)}_{1} = \mathbb{D}_{KL}\big[p\,\|\,q\big]
$$

In the first piece $$p(x)$$ cancels. In the second, turning the fraction over changes the sign of its logarithm. Both lists add up to 1, so the 1s cancel. The line also proves the claim from above. Every value of the short form is 0 or more, so their mean, the KL, is 0 or more too. It is 0 only if every quotient is 1.

Why not use the logarithm alone, which has the same mean? Its single values jump between plus and minus: here 0.336, $$-0.405$$ and $$-0.693$$. The short form is never negative, and its values vary less when the two models are close.

The match needs samples from the trained model itself, and very many of them. A few samples give an estimate. When the group comes from a slightly older model, even the long-run mean is only close to the KL.

The **slope** does not match, even with the right samples. The reason: a change of the weights also changes which tokens are sampled, and the short form leaves that part out. Take a model with shares $$(0.9, 0.1)$$ and a reference with $$(0.1, 0.9)$$. The slope of the exact KL for the first score is 0.396, and the short form gives 0.800 on average. V3.2 repairs this. It multiplies the term by the ratio $$\rho$$ and takes the slope of the product:

$$
\rho_{i,t}\,\big(x - \ln x - 1\big)
$$

Why does that repair it? Write $$s$$ for the slope of $$\ln \pi_\theta$$ of the sampled token. The reference is fixed, so $$\ln x$$ has the slope $$-s$$, and by the log trick $$x$$ has the slope $$-x\,s$$. The bracket $$x - \ln x - 1$$ then has the slope $$(1 - x)\,s$$. That is all the plain short form gives. With the ratio in front there is a second part, because $$\rho$$ moves too. At $$\rho = 1$$ its slope is $$s$$, and the two parts add up:

$$
\underbrace{(x - \ln x - 1)\,s}_{\text{from the ratio}} + \underbrace{(1 - x)\,s}_{\text{from the bracket}} = -\ln x \; s = \ln\frac{\pi_\theta}{\pi_{ref}}\; s
$$

The last form is the policy gradient of rung 12, with $$\ln (\pi_\theta / \pi_{ref})$$ in the place of the reward. Its average is the exact slope of the KL. (The logarithm itself also moves with the weights, but that part averages to 0, like the baseline of rung 12.) In the example the average slope is then 0.396, as it should be.

The plain form has a short average too: for the score $$j$$ of a softmax it is $$p_j - q_j$$. In the example that is $$0.9 - 0.1 = 0.8$$.

### All of it together

$$
\mathcal{J}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\,\hat{A}_{i,t}\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}
$$

Now every piece has a rung. $$\mathcal{J}(\theta)$$ is the objective, the number that training makes larger. The inner sum with $$1 / |o_i|$$ is a mean over the tokens of answer $$i$$. Rung 12 had a plain sum there; the mean keeps a long answer from counting more than a short one. It has a price: each token of a long answer gets a smaller push. So long wrong answers are punished less for each token (Liu et al. call this a length bias). The outer sum with $$1 / G$$ is a mean over the answers of the group. Inside the braces stand the clipped product and the KL term, and $$\beta$$ (beta) is the weight of the KL term.

By hand, for the group of four of rung 13, with $$\varepsilon = 0.2$$. Start with the clipped products only.

- Answer 1 has the advantage $$+1.414$$ and two tokens, with ratios 1.1 and 1.5. The table gives 1.556 and 1.697, and their mean is 1.626.
- Answers 2 and 3 have the advantage 0. Zero times any ratio is 0.
- Answer 4 has the advantage $$-1.414$$ and one token with ratio 0.5, which gives $$-1.131$$.

$$
\frac{1.626 + 0 + 0 - 1.131}{4} = 0.124
$$

Now the KL term, with $$\beta = 0.04$$. Let every token have the value 0.023 from above. A mean of equal numbers is that number, so the whole group pays $$0.04 \times 0.023$$, about 0.0009:

$$
\mathcal{J} = 0.124 - 0.0009 = 0.123
$$

That is the line from the top of the first maths page, worked to the end.

**Where it comes from.** The whole line is equation 3 of [the DeepSeekMath paper](https://arxiv.org/abs/2402.03300). There the ratio is printed as a fraction inside the min; we write it as $$\rho$$. The ratio and the clip are equations 6 and 7 of [the PPO paper](https://arxiv.org/abs/1707.06347) (2017), which writes $$r_t$$ for the ratio.

The KL divergence is from [Kullback and Leibler (1951)](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence). Its short form is from [a note by John Schulman (2020)](http://joschu.net/blog/kl-approx.html), and DeepSeekMath prints it as equation 4. The corrected form is equation 7 of [the V3.2 report](https://arxiv.org/abs/2512.02556). The steps between these lines are ours.

The R1 paper prints a second form of this rule. It takes one ratio for the whole answer, the product of the token ratios, and clips that once. For answer 1 that ratio is $$1.1 \times 1.5 = 1.65$$, and the clipped product is $$1.2 \times 1.414 = 1.697$$ in place of 1.626. The KL term changes in the same way: its quotient is also one for the whole answer. Two tokens with $$x = 0.8$$ make $$0.8 \times 0.8 = 0.64$$, and the term is $$0.64 + 0.446 - 1 = 0.086$$, not the 0.023 of the mean. The paper does not discuss the difference. In our toy the KL part is tiny because the trained model still lies close to its reference.

**Why DeepSeek needs it.** R1-Zero, R1 and V3.2 were all trained with a form of this line. Its settings decide how far one group of answers may move the model. DeepSeekMath used $$\beta = 0.04$$. R1-Zero used a KL weight of 0.001 and replaced the reference with the newest model every 400 steps ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md)). The Nature version of the R1 paper sets $$\varepsilon$$ to 10 for the first RL stage of R1, far from the usual 0.2. With that value the lower end, $$1 - 10 = -9$$, lies below any ratio. So only the upper end, 11, can act.

## Rung 15: Pass@K and majority voting

The last rung is about measuring. A model that samples can be asked the same question $$K$$ times. Two ways of scoring those $$K$$ answers tell two different stories.

**Pass@K** asks: is at least one of the $$K$$ answers right? Say one answer is right with probability $$p$$, and the answers do not depend on each other.

$$
\text{Pass@}K = 1 - (1 - p)^K
$$

Read it from the inside. $$1 - p$$ is the chance that one answer is wrong. The chance that $$K$$ independent answers are all wrong is that number multiplied by itself $$K$$ times. One minus that is the chance that at least one is right.

By hand, with $$p = 0.3$$ and $$K = 4$$: $$0.7^4 = 0.2401$$, so Pass@4 is $$1 - 0.2401 = 0.7599$$. A model that is right 30% of the time finds the answer in four tries 76% of the time. But somebody else must then know which of the four it is.

This $$p$$ belongs to one question. A test has many questions, so compute Pass@K for each question first and then take the mean. Two questions with $$p = 0$$ and $$p = 1$$ show why. Pass@2 is 0 and 1, with the mean 0.5. The mean $$p$$ of 0.5 in the formula would give 0.75.

One warning for real tests. Nobody knows $$p$$, so it must be measured from samples. Putting the measured value into the formula gives a result that is too low on average. The usual repair counts choices. Take $$n$$ samples with $$c$$ right ones, and ask how many ways of drawing $$K$$ of them hold no right one:

$$
\text{Pass@}K \approx 1 - \frac{\binom{n - c}{K}}{\binom{n}{K}}
$$

$$\binom{n}{K}$$ (say "n choose K") is the number of ways to draw $$K$$ things from $$n$$. With $$n = 4$$ samples, $$c = 2$$ right ones and $$K = 2$$ there are 6 pairs, and only 1 pair has two wrong answers. The result is $$1 - 1/6 = 0.833$$. The plain formula with $$p = 0.5$$ gives 0.75.

**Maj@K** needs no such help. It takes the answer that comes up most often. Take the smallest case: only two answers are possible, right and wrong, and $$K = 3$$. The vote is right when all three are right, or when exactly two are. Two right and one wrong can happen in 3 orders: the wrong one comes first, second or third.

$$
\text{Maj@}3 = p^3 + 3\,p^2\,(1 - p)
$$

$$p^3$$ is the chance of three right answers. $$p^2 (1 - p)$$ is the chance of one given order of two right and one wrong, and the 3 counts the orders.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="A tree of three answers. Each answer is right with probability 0.6 or wrong with 0.4. Of the 8 ends, 4 have at least two right answers: one with 0.216 and three with 0.144. Together 0.648."><path class="sk-l3" d="M297.8 34.6 C273.3 46.7, 242.6 58, 154.3 92.6 M299.4 35.8 C249 54.1, 200.3 74.4, 155.9 93.2"/><path class="sk-lbad" d="M300.9 37.9 C328.5 45.7, 359.6 58.2, 443.6 95.3 M299.8 35 C353.3 56.1, 405.8 79.2, 444.4 92.9"/><path class="sk-l3" d="M155.7 122.7 C143.2 130.2, 126.4 142.3, 84.9 171.5 M156.2 122.4 C127.7 140.8, 100.3 161.3, 84.9 172.9"/><path class="sk-lbad" d="M154.4 121.6 C169.5 134.7, 185.7 143.7, 225.9 174.1 M156.6 121.6 C171.2 132.4, 187.1 143.4, 227.1 172.6"/><path class="sk-l3" d="M445.6 120.5 C430.7 133.1, 417.8 143.3, 371.2 172.3 M445 123 C427.7 135.5, 410.9 147, 371.6 172.3"/><path class="sk-lbad" d="M444.3 123.7 C455.8 132.5, 471.4 143.9, 516.5 170.6 M443.1 122.2 C462.9 135.5, 481.1 147.4, 516 172"/><path class="sk-l3" d="M83.1 200.6 C76.1 208.9, 69.9 221.2, 49.9 249.2 M83.5 199.4 C73.1 213.8, 62.4 225.6, 48.5 247.8"/><path class="sk-lbad" d="M81.8 199.4 C92.5 207.8, 96 221.2, 118.8 247.4 M83.9 200.8 C93.7 215.2, 105.6 229.6, 121 247.5"/><path class="sk-l3" d="M228.9 198.3 C219.6 210.7, 212.9 216.6, 192.1 250.1 M228.3 200 C217.5 215.8, 204.5 230.6, 191.2 247.2"/><path class="sk-lbad" d="M227.7 201.6 C236 210.2, 243.4 217.2, 265.4 248.3 M228.7 199.2 C239.9 216.5, 252.6 233.8, 263.7 246.9"/><path class="sk-l3" d="M370.4 200.4 C363.1 209.1, 355.9 217.4, 334.4 246.5 M373.1 200.5 C358.4 216.9, 345.4 234.7, 336.1 248.9"/><path class="sk-lbad" d="M373.6 199.3 C379.5 208.1, 386.4 217.6, 407.7 249.2 M371.3 199.7 C387.4 217.7, 400.8 235.9, 408.6 248.6"/><path class="sk-l3" d="M516.3 198.1 C511.1 207.4, 503.2 218.2, 481 247.4 M515.6 198.9 C508.8 209.4, 500.6 220.5, 481.1 248.3"/><path class="sk-lbad" d="M515.1 201.4 C523 211.4, 529.3 219, 549.9 250 M516 200.3 C524.2 210.3, 533.4 221.8, 551.3 248.1"/><circle class="sk-f0" cx="300" cy="30" r="7"/><path class="sk-l0" d="M300.6 22.6 C301.7 22.6, 303.3 24, 304.2 24.9 C305.1 25.9, 306 26.8, 306 28.3 C306.1 29.9, 305.2 33.1, 304.5 34.4 C303.7 35.7, 302.7 35.8, 301.4 36.1 C300 36.4, 297.7 36.9, 296.3 36.4 C295 35.9, 293.6 34.2, 293.1 33 C292.6 31.8, 292.8 30.3, 293.4 29 C293.9 27.7, 295.2 26.1, 296.4 25 C297.7 23.9, 300.2 22.6, 300.8 22.4 C301.5 22.2, 300.3 23.7, 300.4 24 M303.2 22.5 C304.3 22.8, 305.8 23.6, 306.1 25 C306.4 26.4, 305.2 29.1, 305 31 C304.9 32.9, 306 35.5, 305.3 36.4 C304.6 37.3, 302.5 36.5, 301 36.2 C299.5 36, 297.4 35.8, 296.3 34.8 C295.3 33.7, 295.2 31, 294.8 29.8 C294.4 28.7, 293.3 28.9, 293.8 27.9 C294.3 26.9, 296.1 24.8, 297.6 23.8 C299 22.8, 301.9 22.1, 302.6 22 C303.3 21.9, 302.1 22.8, 301.7 23.2"/><path class="sk-l3 sk-thick" d="M147.5 107.6 C147.9 109.3, 150.7 110.9, 154 114.5 M147.4 108.4 C149.2 110.4, 151.1 112, 153.9 115"/><path class="sk-l3 sk-thick" d="M153.4 113.2 C156.9 110.5, 157.8 108.8, 168.7 100.1 M152.7 115.3 C157.5 111.3, 161.2 105.4, 167.5 98.2"/><path class="sk-lbad sk-thick" d="M434.4 101.2 C437.2 105.3, 442.8 107, 450.8 115.4 M435.4 99.3 C440.4 105.7, 444.9 111.1, 451 115"/><path class="sk-lbad sk-thick" d="M453.6 100.1 C448.6 104.2, 447.6 107, 436.2 118 M451.8 100.7 C447.8 105.9, 441.6 111, 435.4 116.9"/><path class="sk-l3 sk-thick" d="M75.2 185.5 C77.2 187.5, 77.3 189.4, 82.5 193.3 M75.1 185.9 C77.5 188.6, 79.3 190.7, 81.7 193.5"/><path class="sk-l3 sk-thick" d="M80.8 191 C83.8 189.4, 88 188.2, 93.2 175.5 M82.3 192.3 C86.6 187.1, 92 181.7, 95.2 177.4"/><path class="sk-lbad sk-thick" d="M217.8 179.1 C224.3 179.5, 224.5 186, 235.8 195.1 M220.9 178.4 C225.7 184.3, 232.2 190.7, 236.8 194.1"/><path class="sk-lbad sk-thick" d="M236.9 177.9 C231.4 183.1, 229.3 186.4, 221.1 193.3 M235.1 177.6 C233.2 181.2, 229.4 184.1, 219.1 193.8"/><path class="sk-l3 sk-thick" d="M362.8 185.4 C364.6 188, 366.4 187.9, 368.8 194.2 M362.8 186.5 C364.7 187.4, 366 189.6, 369.5 193"/><path class="sk-l3 sk-thick" d="M368.2 195.3 C370.2 190, 373.4 184.9, 382.1 177.2 M369.6 193.4 C372.6 188.2, 377.1 184.3, 382.8 176.3"/><path class="sk-lbad sk-thick" d="M509.6 178.9 C511 180.5, 514.6 183, 524.7 192.4 M508.3 177.4 C511.4 181.3, 516.7 187.8, 524.5 193"/><path class="sk-lbad sk-thick" d="M524.3 177.8 C522.5 179.6, 519.4 183.3, 510 195 M524.7 178.8 C519.8 183.9, 515.3 187.9, 508.9 194.9"/><text class="sk-t sk-c3 sk-b" x="180" y="60" font-size="20" text-anchor="middle">right 0.6</text><text class="sk-t sk-cbad sk-b" x="426" y="60" font-size="20" text-anchor="middle">wrong 0.4</text><path class="sk-f3" d="M24 250L72 250Q79 250 79 257L79 285Q79 292 72 292L24 292Q17 292 17 285L17 257Q17 250 24 250Z"/><path class="sk-l3" d="M23.1 248.6 C32.6 251.8, 42.1 249.2, 70.9 249.3 M25 250 C39.6 250.9, 55.2 249.4, 71.2 250.7 M72 250 C78.3 248.1, 77.4 251.6, 81.1 255.5 M71.8 248.8 C77.2 250.6, 78.2 254.6, 76.7 258.6 M78.5 257.1 C78.8 264.8, 81.1 269.6, 78.7 286.4 M78.7 257.4 C79.3 268.2, 78.9 279.7, 80 286 M79 285 C79 289.6, 76.8 293.6, 74 292.2 M81 285.9 C81.2 291.6, 77.2 293.1, 73.3 291.2 M69.9 293.1 C63.8 291.9, 52.9 292.9, 26.1 293.4 M72 292.7 C53.7 291.3, 36.7 292, 23.2 293.1 M24 292 C17.9 289.9, 18.3 288.8, 18.6 282.9 M26 292.2 C21.4 293.1, 16 290.3, 17 283.1 M15.8 283.5 C16.4 278.6, 17.5 267.3, 18.8 258.6 M16 285.5 C17.2 275.7, 16.5 265.2, 16.8 256.8 M17 257 C15.7 251.4, 21 250, 24.3 251.1 M16.2 257 C14.6 250, 20 251.6, 23.2 250.8 M24 250 C24 250, 24 250, 24 250 M24 250 C24 250, 24 250, 24 250"/><text class="sk-t sk-b" x="48" y="278" font-size="19.5" text-anchor="middle">3 of 3</text><text class="sk-t sk-c3 sk-b" x="48" y="322" font-size="20" text-anchor="middle">0.216</text><path class="sk-f3" d="M96 250L144 250Q151 250 151 257L151 285Q151 292 144 292L96 292Q89 292 89 285L89 257Q89 250 96 250Z"/><path class="sk-l3" d="M93.8 251.9 C106.5 251.4, 115.7 250, 144.2 251.9 M95.2 249.2 C112 251.1, 128.3 251.2, 143.7 250.4 M144 250 C148.6 252, 149.6 250.6, 149.1 256.6 M143 248.5 C150.7 252.4, 148.5 250.6, 149.2 257.8 M150.8 257.6 C153.1 267.1, 151.7 277.2, 149.1 286.4 M151.7 257.6 C150.1 266.7, 152.1 276.8, 150.7 285 M151 285 C153 288, 148.4 291.4, 146.2 294.1 M152.9 283.8 C150.5 288.1, 146.3 292.2, 142.4 290.5 M144.8 294 C133.9 290.4, 123.4 290.6, 98.1 293.9 M143.4 292.6 C133.9 292.2, 124.1 292, 96.5 291 M96 292 C90.5 292.3, 90.2 291.6, 89.4 286.8 M94.7 292.3 C93.8 292.3, 88.9 290.1, 90.4 285.8 M86.8 284.7 C90.7 277.9, 88.7 271.3, 86.8 259.1 M88.7 283.9 C89.8 278.6, 90 270.1, 88.3 257.7 M89 257 C88.1 252, 89.7 250.7, 98.1 248.6 M88.6 256.3 C86.5 253.9, 90.3 249.2, 93.7 248.6 M96 250 C96 250, 96 250, 96 250 M96 250 C96 250, 96 250, 96 250"/><text class="sk-t sk-b" x="120" y="278" font-size="19.5" text-anchor="middle">2 of 3</text><text class="sk-t sk-c3 sk-b" x="120" y="322" font-size="20" text-anchor="middle">0.144</text><path class="sk-f3" d="M168 250L216 250Q223 250 223 257L223 285Q223 292 216 292L168 292Q161 292 161 285L161 257Q161 250 168 250Z"/><path class="sk-l3" d="M168.9 250.8 C175.9 249.7, 189.2 249.5, 217.6 250.1 M167.6 250.6 C186.6 250, 203.5 249.4, 216.1 250.1 M216 250 C218.9 251.5, 221.9 254, 221.5 257.8 M214.1 248.3 C219 249, 223.8 251.6, 221.6 257.1 M223.1 258.2 C223 263.8, 222.4 273.6, 223.9 286.3 M222.5 257.8 C222.4 265.3, 222.4 273.9, 223.5 284 M223 285 C222.6 290.8, 219.9 293.6, 213.9 291.6 M224.8 286.1 C224.9 289.7, 220.5 291.2, 216.6 289.8 M215.2 290.4 C204 290.3, 193.8 294, 170.1 290 M217 292.6 C204.4 293, 192.2 291.9, 167.5 291.1 M168 292 C163 290.4, 162.2 289.9, 160.3 286.3 M167.9 292.3 C161.2 291.5, 161.9 289.9, 158.7 283.5 M162.2 285.8 C160.6 277.1, 159.8 270.9, 159.2 255.2 M161.4 284.6 C161.6 275.9, 160.7 263.9, 159.9 256.4 M161 257 C160.5 252.6, 162.7 251.4, 167.4 250.5 M161.1 255.5 C163.4 252.7, 165.7 251.8, 169.1 251.3 M168 250 C168 250, 168 250, 168 250 M168 250 C168 250, 168 250, 168 250"/><text class="sk-t sk-b" x="192" y="278" font-size="19.5" text-anchor="middle">2 of 3</text><text class="sk-t sk-c3 sk-b" x="192" y="322" font-size="20" text-anchor="middle">0.144</text><path class="sk-f0" d="M240 250L288 250Q295 250 295 257L295 285Q295 292 288 292L240 292Q233 292 233 285L233 257Q233 250 240 250Z"/><path class="sk-l0" d="M239.7 249.6 C249.8 249.3, 258.4 250.3, 286.5 248.4 M240 249.8 C259 250.1, 276.6 248.9, 288.6 249.8 M288 250 C293.6 250.9, 294.2 253.1, 293.8 259 M289.7 248.1 C292.5 250.8, 294.1 252.7, 294.1 256.3 M295.4 258.8 C293 260.6, 293 270, 294.3 286.3 M295.5 257.9 C295.4 263.9, 295.6 271, 294.2 285.3 M295 285 C296.6 289.1, 291.5 291.4, 286 293.5 M296.6 284 C294.2 291.4, 294.7 290.3, 285.8 294.2 M290.1 291.3 C274 293.3, 259.9 291.7, 242.1 290.5 M288.3 292.6 C275 291.7, 260.4 291.9, 240.8 291.3 M240 292 C235.6 292.9, 234.2 288.3, 231.1 285.8 M241 292.4 C233.6 290.7, 234.8 289.7, 232.1 286.2 M233.2 287 C231.3 275.2, 231.7 263.7, 231.6 255.7 M231.9 285.2 C231.9 276.6, 232 268.8, 233.7 257.2 M233 257 C233 253.1, 235.7 252.1, 241.2 248 M233.5 254.8 C235.3 251.5, 236 249.4, 239.5 249.1 M240 250 C240 250, 240 250, 240 250 M240 250 C240 250, 240 250, 240 250"/><text class="sk-t" x="264" y="278" font-size="19.5" text-anchor="middle">1 of 3</text><path class="sk-f3" d="M312 250L360 250Q367 250 367 257L367 285Q367 292 360 292L312 292Q305 292 305 285L305 257Q305 250 312 250Z"/><path class="sk-l3" d="M310.4 248.5 C323.6 247.6, 332 249.8, 359.8 251 M312.4 249 C321.8 250.3, 332.6 250.7, 361 249.6 M360 250 C363.9 250.4, 366.5 252.1, 366.2 255.8 M360.8 247.8 C365.9 252.5, 369.4 253.7, 366.6 255.5 M367.7 255 C367.3 267.3, 368.1 277.6, 369 286.3 M366.3 255.9 C366.3 262.5, 366.6 268, 367 284.3 M367 285 C366.3 287.5, 363 293.6, 358.1 291 M368.5 286.3 C368.6 287.9, 363.8 294.4, 360 293.5 M360.5 292.2 C344.1 293.1, 330.4 290.7, 314.1 290.9 M359.7 292.6 C345.5 292.5, 330.7 291.8, 311.8 291.4 M312 292 C308.1 290.9, 306.2 291.1, 306.3 285.3 M314.2 292.5 C306 289.9, 302.7 289.5, 305.5 283.8 M304.2 283.8 C305.7 274.4, 307.2 267.7, 304 256.2 M304.6 285.8 C304.5 273.8, 305.6 264.7, 305.3 255.9 M305 257 C305.4 253.7, 308.7 248.4, 310.5 249.9 M305.9 258.5 C307.1 250.4, 306.3 252.1, 310 251.8 M312 250 C312 250, 312 250, 312 250 M312 250 C312 250, 312 250, 312 250"/><text class="sk-t sk-b" x="336" y="278" font-size="19.5" text-anchor="middle">2 of 3</text><text class="sk-t sk-c3 sk-b" x="336" y="322" font-size="20" text-anchor="middle">0.144</text><path class="sk-f0" d="M384 250L432 250Q439 250 439 257L439 285Q439 292 432 292L384 292Q377 292 377 285L377 257Q377 250 384 250Z"/><path class="sk-l0" d="M385.6 251.8 C393.1 251.6, 401.2 250.6, 433.2 249.2 M384.8 250.4 C394.2 249.2, 405.6 248.9, 431.3 249.3 M432 250 C438.6 249.9, 438.7 251.1, 438.6 257 M432 252 C434.3 249.2, 439.7 254.7, 439 254.8 M440 255.6 C437.2 264, 438.7 269.7, 439.4 286.3 M439.3 256.1 C438.5 266.7, 439.1 276.3, 439.8 285.5 M439 285 C440.3 290.3, 434.6 291.3, 430.3 292.9 M440.4 284.2 C437.9 289.5, 438 293.5, 434.2 292.8 M431 293.1 C418.6 291.7, 400.8 292.8, 386 291.4 M431.1 292.6 C416.1 293.4, 398.9 291.8, 385 291.5 M384 292 C380.6 293.4, 378.1 289.4, 377.1 284.7 M382.9 292.5 C378.5 294.2, 375.6 289.3, 379 286.5 M375.2 285 C375.6 278.1, 378.4 267.3, 376.3 256.7 M377.3 284.2 C377 276.7, 376.9 269.6, 376.8 256.8 M377 257 C377.8 254.2, 377.4 249.1, 384.3 251.8 M378.3 257.8 C379 254.2, 381.7 249.6, 385.4 249.6 M384 250 C384 250, 384 250, 384 250 M384 250 C384 250, 384 250, 384 250"/><text class="sk-t" x="408" y="278" font-size="19.5" text-anchor="middle">1 of 3</text><path class="sk-f0" d="M456 250L504 250Q511 250 511 257L511 285Q511 292 504 292L456 292Q449 292 449 285L449 257Q449 250 456 250Z"/><path class="sk-l0" d="M456.3 250.6 C466.9 251.1, 474.8 251.4, 502.1 251.9 M455 249.5 C468.8 249.3, 480.9 250.7, 503.8 249 M504 250 C508.9 249.4, 511 254.5, 511 258.2 M503.1 251.8 C507.7 250.9, 510 250.7, 511.5 259.1 M512.3 256.2 C510.8 266.3, 508.6 277.3, 509.8 286.3 M510.1 256.3 C511.6 265.3, 512.3 273.4, 510.5 284.5 M511 285 C509.9 288.7, 510.5 293.5, 502.4 290.4 M512.2 286.5 C512.3 291.2, 507.1 292.5, 503.3 292.1 M505.8 293.9 C488.6 291.5, 471.3 291.8, 458 291.9 M504.7 292.6 C486.6 292, 467 291.8, 456.1 291.6 M456 292 C453.2 291.4, 450.1 287.8, 447.9 284.2 M456.1 292.6 C450.9 293.4, 448.5 289.1, 447.3 284.1 M450.6 286.2 C450 277.3, 449.5 271.2, 448.7 257.2 M450.1 284.9 C449.6 274, 448.3 263.3, 448.4 257.6 M449 257 C450.2 250.4, 450.4 249.8, 458 249.3 M450.8 257.1 C450.8 253.1, 452 252.3, 455.8 252.3 M456 250 C456 250, 456 250, 456 250 M456 250 C456 250, 456 250, 456 250"/><text class="sk-t" x="480" y="278" font-size="19.5" text-anchor="middle">1 of 3</text><path class="sk-f0" d="M528 250L576 250Q583 250 583 257L583 285Q583 292 576 292L528 292Q521 292 521 285L521 257Q521 250 528 250Z"/><path class="sk-l0" d="M527.1 249.5 C536.4 249.5, 548.4 251, 575.4 250.1 M527.3 250.9 C541.2 249.5, 553.9 250.2, 576.2 251 M576 250 C579.2 248.9, 583.3 253.5, 583.4 255 M574.3 251.5 C581.1 247.6, 585.3 251.8, 583.9 258.3 M584.6 256.8 C580.8 267.5, 583.7 273.7, 584.6 286.2 M583 256.4 C583.9 263.8, 582.6 270.5, 583.3 285.8 M583 285 C583.9 291.5, 582.1 291.3, 574.5 292.2 M584.1 284.4 C581.6 287.7, 581.2 291.6, 577.5 291.4 M576.3 290.4 C558.7 290.1, 541.7 293.9, 530 292.4 M576.1 292.6 C564.6 291.6, 554.4 290.5, 527.1 291.8 M528 292 C521.3 293.9, 522.1 290.5, 523.1 283.7 M529.3 292.7 C523.3 292.6, 521.5 288.9, 520.7 286.8 M521.6 283 C519.9 276.6, 520.6 270.8, 521.1 257.7 M520.6 285.5 C522.1 276.9, 521.9 268.3, 520 256.3 M521 257 C522.6 250.9, 523.4 250.5, 527.4 251.3 M523.2 256.4 C522.7 251.9, 522.3 249.9, 526.3 250 M528 250 C528 250, 528 250, 528 250 M528 250 C528 250, 528 250, 528 250"/><text class="sk-t" x="552" y="278" font-size="19.5" text-anchor="middle">0 of 3</text><text class="sk-t sk-c3 sk-b" x="300" y="372" font-size="22" text-anchor="middle">0.216 + 0.144 + 0.144 + 0.144 = 0.648</text><text class="sk-t sk-cq" x="300" y="408" font-size="20" text-anchor="middle">one answer alone: 0.6</text></svg><figcaption>In short: three answers, each right with probability 0.6, can come out in 8 ways. Four of the ways have at least two right answers. Their chances are 0.216 and three times 0.144, together 0.648.</figcaption></figure>

| $$p$$ | Pass@3 | Maj@3 |
|---|---|---|
| 0.6 | 0.936 | $$0.216 + 0.432 = 0.648$$ |
| 0.4 | 0.784 | $$0.064 + 0.288 = 0.352$$ |

Pass@K only grows with $$K$$. The vote does something else: it makes a favourite stronger. A right answer that is the favourite (0.6) wins more often than one sample would, 0.648. A right answer that is not the favourite (0.4) wins less often, 0.352.

Where does it turn? Take one single try, $$p$$, away from the vote, and factor what is left:

$$
\text{Maj@}3 - p = 3p^2 - 2p^3 - p = p\,(1 - p)\,(2p - 1)
$$

The first two factors are never negative. So the sign is the sign of $$2p - 1$$: the vote helps when $$p$$ is above one half and hurts when it is below. For $$p = 0.6$$ the gain is $$0.6 \times 0.4 \times 0.2 = 0.048$$. With more than two possible answers the limit can be lower, because the right answer only has to beat each wrong one.

**Where it comes from.** Condorcet studied the vote [in 1785](https://plato.stanford.edu/entries/jury-theorems/), for juries. Wang et al. used it to pick a model's answer [in 2022](https://arxiv.org/abs/2203.11171). Pass@K and its repaired form are equation 1 of [Chen et al. (2021)](https://arxiv.org/abs/2107.03374), the paper on OpenAI's Codex model.

**Why DeepSeek needs it.** The two numbers answer different questions, and a report that mixes them up misleads. This is the difference behind a much quoted line of the DeepSeekMath paper: "RL enhances Maj@K but not Pass@K" ([the specialised models](deepseek-8-the-specialised-models.md)). The authors' reading is that rewards made right answers the model already had come up more reliably, and did not give it new skill. The two averages support that reading but do not prove it, because gains on some questions can hide losses on others. R1-Zero's 77.9% on AIME 2024 is the mean of single tries, called pass@1. With a majority vote the paper reports 86.7% ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md)).

## The other equations of the series

A few equations of the series were not rungs. Each one stands on a rung of these six pages.

| Equation | Page | What it says, with a check by hand | Rung |
|---|---|---|---|
| $$C \approx 6\,N\,D$$ | training V3 | Training compute: about 6 operations for each parameter $$N$$ and each token $$D$$. Reading a token uses each weight once, 2 operations, and the way back costs about twice that ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361)). A toy of 10 parameters and 100 tokens: 6,000. For V3, $$6 \times 37 \times 10^{9} \times 14.8 \times 10^{12} \approx 3.3 \times 10^{24}$$. | 2 |
| $$(PP - 1)(F + B)$$ | training V3 | Idle time of a plain pipeline with $$PP$$ stages ($$PP$$ is one name, not a product), forward time $$F$$ and backward time $$B$$. For 4 stages, $$F = 1$$, $$B = 2$$: $$3 \times 3 = 9$$. | 1 |
| $$N_t \approx t/d + n\,l' + w$$ | sparse attention | Tokens that a query at position $$t$$ reads in NSA: one summary for every $$d$$ tokens, $$n$$ chosen blocks of $$l'$$ tokens, and a window of the last $$w$$. $$65{,}536 / 16 + 16 \times 64 + 512 = 5{,}632$$. | 11 |
| $$X_{l+1} = B_l X_l + C_l\,F_l(A_l X_l)$$ | V4 | The residual streams $$X_l$$ of V4 at layer $$l$$. $$A_l$$ mixes them into the input of the layer $$F_l$$, $$C_l$$ spreads its output over them, and $$B_l$$ mixes the streams that pass by. Rung 2 has a 2 by 2 example of $$B_l$$. | 2 |
| $$\alpha_t = \sigma\big(\mathrm{sign}(z)\sqrt{\lvert z \rvert}\big)$$ | V4 | The gate of V4.1's lookup memory, as in the released code. $$z$$ is a scaled dot product, and $$\sigma$$ is the sigmoid. For $$z = 4$$: the root is 2, and the gate is 0.881. The paper's form has no root. | 3 |
| $$R_{\text{score}} = 1 - \lvert s' - s \rvert$$ | the specialised models | One factor of the reward for a model that grades proofs: 1 minus the distance between its grade $$s'$$ and the true grade $$s$$. Grades 0.5 and 1 give 0.5. It is multiplied by a format check (0 or 1) and by a score for the grader's reasons. | 13 |

## What you have now

> [!TAKEAWAYS]
> - The **ratio** compares the new probability of a token with the old one. The **clip** stops the credit outside $$1 \pm \varepsilon$$, but a mistake keeps its full price. It does not bound how far a probability moves.
> - The **KL term** is $$x - \ln x - 1$$ for each sampled token, and its long-run mean is exactly the distance from the reference model, if the samples come from the trained model itself. Its slope needs a correction, which V3.2 added.
> - **Pass@K** is $$1 - (1 - p)^K$$. A majority vote makes the favourite answer stronger, whether it is right or wrong. With two possible answers it helps when $$p$$ is above one half.

Every displayed equation on the six maths pages has a test in `code/deepseek/eqs/p10.py`. The derivations are tested as identities, at many random inputs, and the slopes against small moves. The script `code/deepseek/part10_check.py` compares the shared numbers with the saved results of the other pages.

**Next:** this is the last page of the series. To see these rungs at work on a real model, go back to [the page on R1](deepseek-4-r1-and-reasoning-by-rl.md) and [the page on its objective](deepseek-the-grpo-objective-r1-zero-and-r1.md). To start again from the top, open [the first page](deepseek-1-every-model-and-what-is-open.md).

## References

1. Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. GRPO, the advantage, Maj@K and Pass@K.
2. DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). 2025. The R1 settings and the AIME figures.
3. J. Schulman et al. [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347). 2017. The ratio and the clip.
4. S. Kullback, R. Leibler. [*On Information and Sufficiency*](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence). 1951. The link opens an overview.
5. J. Schulman. [*Approximating KL Divergence*](http://joschu.net/blog/kl-approx.html). 2020. The short form of the KL term.
6. Z. Liu et al. [*Understanding R1-Zero-Like Training: A Critical Perspective*](https://arxiv.org/abs/2503.20783). 2025. The length bias of GRPO.
7. DeepSeek-AI. [*DeepSeek-V3.2*](https://arxiv.org/abs/2512.02556). 2025. Equation 7, the corrected KL term.
8. M. Chen et al. [*Evaluating Large Language Models Trained on Code*](https://arxiv.org/abs/2107.03374). 2021. Equation 1, Pass@K.
9. X. Wang et al. [*Self-Consistency Improves Chain of Thought Reasoning in Language Models*](https://arxiv.org/abs/2203.11171). 2022. The majority vote.
