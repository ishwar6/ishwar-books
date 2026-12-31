---
title: "The Maths of Learning to Reason"
description: "From a reward to the GRPO objective in four rungs: the policy gradient, the advantage, the ratio with its clip and KL term, then Pass@K and voting."
date: 2027-01-01
tags: [deepseek, maths, attention, mixture-of-experts, grpo, reinforcement-learning, llm]
series: "DeepSeek, From the Ground Up"
series_part: 32
motif: grid
accent: "#e0a84f"
---

A model writes 16 answers to one maths question. A program marks each one right or wrong. From those 16 marks alone, training must decide how to change billions of weights. This page shows the arithmetic that does it, down to the last sign.

This is the third of three maths pages. [The first](deepseek-10-the-maths-from-zero.md) built the tools, and [the second](deepseek-the-maths-of-the-model.md) used them inside the model. Five tools come back here, so here they are in one place:

| Tool | In one line | Example |
|---|---|---|
| Softmax | scores become shares that add up to 1 | $$(2, 1, 0)$$ gives $$(0.665, 0.245, 0.090)$$ |
| Logarithm | $$\ln$$ undoes $$e$$ to a power; the log of a product is a sum of logs | $$\ln 0.5 = -0.693$$, $$\ln 0.2 = -1.609$$, $$\ln 0.1 = -2.303$$ |
| Slope | the change of the output for a small change of the input; the slope of $$\ln x$$ is $$1 / x$$ | at $$x = 2$$: 0.5 |
| Three slope rules | a sum: add the slopes; a fixed factor stays in front; one function inside another: multiply the two slopes | $$5x^2$$ has the slope $$5 \times 2x$$ |
| Training step | move each weight a little against the slope of the loss | $$w \leftarrow w - \eta \times \text{slope}$$ |

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="A stair of three steps. Step one, the tools, rungs 1 to 5. Step two, the model, rungs 6 to 11. Step three, reasoning, rungs 12 to 15. You are on step 3: policy gradient, advantage, ratio, clip and KL, voting."><path class="sk-f0" d="M26 232L182 232Q194 232 194 244L194 302Q194 314 182 314L26 314Q14 314 14 302L14 244Q14 232 26 232Z"/><path class="sk-l0" d="M23.8 230.6 C59.1 233.4, 88.5 233.1, 180.3 230.6 M25.4 231.8 C79.5 233.7, 135.7 233.7, 181.9 231.2 M182 232 C189.1 230.6, 193.7 235.7, 194.5 245.7 M182.7 232.6 C192.4 231.5, 194.5 235.7, 194.7 246.2 M194 245.9 C194.7 263.8, 195.3 280, 193.6 304 M193.3 244.1 C192.8 260, 194.1 274.4, 194.4 302.9 M194 302 C192.6 309.7, 189.1 313.9, 180.7 316.2 M195.3 302.6 C192.9 308.7, 187.5 315, 179.7 311.7 M182.2 313.5 C126.1 316, 66.5 314.3, 28.2 315.3 M181 315 C144.6 313.3, 106 313.7, 27 313.8 M26 314 C19.6 315.8, 16 309.5, 12.3 300.6 M27.5 312.3 C18.5 316.1, 13 311.1, 16.3 303.2 M13.6 303.7 C16.1 281, 15.7 265.4, 14.4 245.3 M13.5 300.9 C13.2 279.8, 13.7 259.3, 14.3 244.6 M14 244 C14.7 237.7, 18.5 230.4, 27.3 230 M14.8 245.6 C15.5 235.3, 18.8 232.8, 27.6 233.7 M26 232 C26 232, 26 232, 26 232 M26 232 C26 232, 26 232, 26 232"/><text class="sk-t sk-b" x="104" y="267" font-size="20" text-anchor="middle">the tools</text><text class="sk-t sk-cq" x="104" y="292.6" font-size="19.5" text-anchor="middle">rungs 1 to 5</text><path class="sk-l0" d="M134.6 224.4 C139.5 219.5, 151.5 199.6, 162.7 194.9 C173.9 190.3, 195.1 196.6, 201.7 196.7 M133.8 223.8 C138.7 219, 151.2 200.8, 162.4 196 C173.6 191.2, 194.3 195.2, 200.9 195.3"/><path class="sk-l0" d="M201.9 196.3 C199.9 196.1, 196.6 197.5, 189.8 199.3 M202.1 196.1 C197.1 197.1, 192.5 198.8, 189.8 199.8"/><path class="sk-l0" d="M201.4 195.9 C199.7 194.7, 198.5 192.4, 192.3 187.3 M202.2 195.9 C199.8 193.6, 198.1 191.7, 192.7 186.8"/><path class="sk-f0" d="M222 156L378 156Q390 156 390 168L390 226Q390 238 378 238L222 238Q210 238 210 226L210 168Q210 156 222 156Z"/><path class="sk-l0" d="M223.6 154.5 C253.7 156.4, 286.4 156.6, 377.2 156.3 M223 157 C259.6 155.5, 296.3 155.2, 377.6 156.3 M378 156 C387.1 157, 390.8 160.1, 392 170 M379.7 155.7 C384 157.3, 388.6 158.7, 392.5 167.1 M391.2 167.8 C390.1 182.2, 389.1 196, 391.9 227.9 M391 168.8 C390.6 184.3, 390.4 200.8, 389.3 225.2 M390 226 C387.9 236, 387.7 237.8, 377.2 238.9 M390.7 227 C388.3 234.1, 387.1 240.4, 379.4 238 M376.4 236.6 C335.4 241.7, 298.4 240.9, 224.2 236.8 M378.9 239 C317.7 239.1, 259 238.2, 221.3 238.3 M222 238 C213.4 236.5, 211.9 235.7, 208 226.9 M223.7 236.6 C216.2 236.9, 207.7 234.3, 207.8 227.8 M209.9 228 C209.1 203.8, 209.1 182.6, 212 166.9 M210.2 225.2 C209.7 214.5, 209.8 201.4, 210.8 167.7 M210 168 C208 159.5, 214.2 157.2, 221.5 157.2 M208.1 166.8 C210.9 159.6, 213.1 157.3, 222.3 153.7 M222 156 C222 156, 222 156, 222 156 M222 156 C222 156, 222 156, 222 156"/><text class="sk-t sk-b" x="300" y="191" font-size="20" text-anchor="middle">the model</text><text class="sk-t sk-cq" x="300" y="216.6" font-size="19.5" text-anchor="middle">rungs 6 to 11</text><path class="sk-l0" d="M329.5 148.1 C334.4 143.3, 347.2 123.1, 358.6 118.4 C370.1 113.6, 391.3 119.4, 398 119.7 M330.9 147.4 C335.8 142.8, 347.2 123.6, 358.3 119.1 C369.4 114.6, 390.6 120.2, 397.4 120.5"/><path class="sk-l0" d="M397.7 120.2 C395.4 120.4, 393.2 122, 386.1 123.9 M397.8 119.8 C394.4 121.2, 390.7 121.6, 385.7 123.4"/><path class="sk-l0" d="M397.2 119.8 C396.8 117.4, 393.7 116.9, 388.6 110.4 M398 120.3 C395 117.3, 392.7 114.5, 389.4 110.4"/><path class="sk-f3" d="M418 80L574 80Q586 80 586 92L586 150Q586 162 574 162L418 162Q406 162 406 150L406 92Q406 80 418 80Z"/><path class="sk-l3 sk-hatch" d="M409.2 82.8 C409.2 82.8, 409.2 82.8, 409.2 82.8 M409.2 82.8 C409.2 82.8, 409.2 82.8, 409.2 82.8 M410 97.5 C412 91.6, 417.7 86.9, 421.2 81.6 M408.7 97.6 C412.9 90.6, 419 87.2, 421.3 82.5 M408.9 110.7 C417.1 99, 427.3 89.8, 434.8 84.8 M408.6 109.7 C414.8 103.6, 421.6 96.2, 431.9 83.7 M410.8 123.1 C418.9 111.8, 431.6 99, 444.1 84.6 M409.3 124.3 C417.7 113.2, 428.2 103.6, 444.4 82 M410.9 136.6 C424.7 117.6, 441.8 99.9, 458.3 84.9 M409.3 137.3 C426.7 118, 447.2 96.1, 455.8 82.9 M410.6 152.2 C424.7 132.7, 445.4 109.3, 470.7 82.1 M409.3 151 C432.1 125.1, 453.1 100.5, 469.2 82.8 M415.9 160.6 C429.6 141.9, 443 127.5, 478.8 81.6 M414.2 157.9 C432.1 137, 451.4 114.3, 480.1 82 M428.3 157 C440.4 142.1, 458.2 126.6, 492.4 81.5 M427.3 159.7 C452.6 129.8, 479.1 100.6, 493.1 83.7 M440.1 161.2 C455.3 144, 468.3 123.7, 504 81.7 M437.9 158.9 C456.5 136.8, 477.6 112.4, 504.4 83.1 M449.8 161.1 C467.9 142.4, 479.6 124.6, 515.3 84.6 M449.3 159.8 C469.7 136.4, 491 113, 515.6 83.2 M460.4 161.1 C486.7 130.5, 510 103.1, 529.8 81.9 M461.4 158.9 C485.1 132.9, 506.5 106.5, 529.1 82.3 M476 159.6 C487.9 141.8, 504.1 123, 539.2 82.4 M473.4 158.6 C487.9 142.6, 502.4 125.3, 541.3 83.4 M488.3 159.7 C508.8 135.9, 528.7 108.3, 552 84.4 M486.9 159.2 C506.3 134.6, 526 112.6, 552.7 82.4 M496.4 158.8 C523.1 131.1, 547.4 99.8, 562.7 81.3 M497.7 158 C522.5 132.6, 544 105, 563.3 82.3 M511.6 158.6 C534.7 130.5, 560.8 99.8, 574.5 83.8 M509.5 159.1 C524.5 140.7, 539.9 123.5, 576.9 82.4 M522 161.4 C542.8 133.6, 565.4 105.9, 582.2 86.3 M521.7 158.3 C539.7 139.3, 557.7 118.4, 583.6 88.8 M533.9 157.1 C552.2 141.2, 568.5 118.8, 584.1 103.3 M533.4 159.1 C552.3 136.4, 570 114.6, 584.6 102.2 M545.4 158.4 C558.5 141.6, 572.1 129.7, 585 113.7 M546.6 159.7 C557.3 145.5, 569.3 130.6, 583.1 114.8 M559.7 158.7 C564.3 151, 569.1 148.6, 581.3 127.6 M558 158.1 C566.6 148.2, 575.3 138.6, 582.6 129.5 M569.9 156.8 C572.6 154.9, 576.8 152.7, 583.9 141.1 M570.6 158.6 C573.6 155.3, 577 150.8, 583 141.8 M581.1 159.2 C581.7 158.9, 582.1 157.6, 583.4 156.4 M581.1 159.2 C581.9 158.4, 582.8 157.3, 583.6 156.5"/><path class="sk-l3" d="M417.7 81.6 C450.2 80.2, 481.6 77.6, 575.4 80.3 M418.7 79.2 C471.3 80.2, 525 81.2, 573.7 78.9 M574 80 C583.4 78.4, 583.8 83.5, 585.6 91.1 M575.9 78.5 C582.1 79.9, 586.1 82.9, 585.7 92.3 M584.3 90.3 C584.9 106.9, 587.6 123, 584.2 151.8 M585.4 91.5 C584.5 105.7, 585.2 119.2, 585.1 150.9 M586 150 C585.1 156.3, 581.4 163.9, 573.8 163.5 M586.1 149.3 C586 156.1, 583.9 159.7, 576.3 163.5 M573.4 160.6 C513.4 164.8, 456.8 164, 420.1 163.3 M574.1 162.9 C519 163.6, 462.9 162.7, 416.9 163 M418 162 C412.1 164, 407.8 155.9, 406.9 148.4 M416.7 160.9 C409.3 162.1, 408.3 157.3, 405.8 150.2 M405.3 149.2 C404.3 127, 405.8 106, 405.4 93.4 M405.3 150.2 C405.4 129.4, 406.2 107.4, 406.9 91.6 M406 92 C406 81.9, 410.9 80.4, 417.5 81.9 M406.3 91.6 C406.2 82.8, 410.8 79.4, 420.5 81.4 M418 80 C418 80, 418 80, 418 80 M418 80 C418 80, 418 80, 418 80"/><text class="sk-t sk-b" x="496" y="115" font-size="20" text-anchor="middle">reasoning</text><text class="sk-t sk-cq" x="496" y="140.6" font-size="19.5" text-anchor="middle">rungs 12 to 15</text><text class="sk-t sk-c2 sk-b" x="496" y="36" font-size="21" text-anchor="middle">you are here</text><path class="sk-l2" d="M494.4 44.4 C494.4 49.8, 494.3 54.5, 494.4 72.5 M497.1 44.5 C495.5 54.7, 495.5 65.9, 496.1 74.9"/><path class="sk-l2" d="M496.6 73.7 C494.7 71.4, 493.3 69.1, 489.2 63.3 M495.7 73.9 C493.7 69.6, 491 65.2, 489.5 63.1"/><path class="sk-l2" d="M496.1 73.3 C498.1 71, 499.2 69.2, 503.1 62.6 M495.9 73.6 C497.5 71.5, 498.6 69.7, 503.1 63"/><path class="sk-l0 sk-dash" d="M13.6 338.6 C128.3 341.4, 242.4 340.6, 585.2 338.8 M14 338.1 C143.8 338.8, 274.1 339.1, 585.7 338"/><text class="sk-t" x="300" y="374" font-size="20" text-anchor="middle">policy gradient, advantage,</text><text class="sk-t" x="300" y="402" font-size="20" text-anchor="middle">ratio, clip and KL, voting</text></svg><figcaption>The path of the three maths pages. You are on the third: rungs 12 to 15, from a reward to the full GRPO objective.</figcaption></figure>

## Rung 12: the policy gradient

Pre-training has the right next token at every position. Reasoning has no such thing. The model writes a long answer, and at the end a program says "right" or "wrong". The training rule must work with that one number, the **reward**. In the words of reinforcement learning, the model is the **policy**, written $$\pi_\theta$$. The letter $$\pi$$ (pi) is only a name here, and $$\theta$$ (theta) stands for all the weights.

The idea is short: raise the probability of what was rewarded. The maths has to say by how much, and for which weights.

Start with what we want to be large, the **expected reward**. It is a weighted sum: each possible answer's reward, weighted by the probability that the model writes it.

$$
J(\theta) = \sum_{a} \pi_\theta(a)\, r(a)
$$

$$a$$ runs over all possible answers. $$\pi_\theta(a)$$ is the probability of answer $$a$$, and $$r(a)$$ is its reward. Papers also write this sum as $$\mathbb{E}[r]$$, "the expected value of $$r$$".

By hand, with three possible answers that have the scores $$(2, 1, 0)$$ and so the shares $$(0.665, 0.245, 0.090)$$. Only answer 2 is right, so the rewards are $$(0, 1, 0)$$:

$$
J = 0.665 \times 0 + 0.245 \times 1 + 0.090 \times 0 = 0.245
$$

The model is right about one time in four. We want the slope of $$J$$ for each weight, so that a step can raise it. The step has a plus sign this time, because here larger is better.

The rewards do not depend on the weights; only the probabilities do. So each $$r(a)$$ is a fixed factor, and the slope of $$J$$ needs only the slope of each $$\pi_\theta(a)$$. One rule does the work. The slope of $$\ln x$$ is $$1 / x$$. So, by the chain rule, the slope of $$\ln \pi$$ is the slope of $$\pi$$ divided by $$\pi$$. Multiply both sides by $$\pi$$:

$$
\nabla_\theta\, \pi_\theta(a) = \pi_\theta(a)\; \nabla_\theta \ln \pi_\theta(a)
$$

The sign $$\nabla_\theta$$ (nabla) means "the slope for each weight", the gradient. Put the line into the sum:

$$
\nabla_\theta J = \sum_{a} \pi_\theta(a)\; r(a)\; \nabla_\theta \ln \pi_\theta(a)
$$

Look at its shape. It is again a weighted sum over answers with the probabilities as weights. A sum of that shape can be estimated without a list of all answers: let the model write some answers, and average. Answers with a high probability then come up more often, with no extra work. In 1,000 samples of the toy, answer 2 comes up about 245 times. With $$G$$ sampled answers $$o_1$$ to $$o_G$$:

$$
\nabla_\theta J \approx \frac{1}{G} \sum_{i=1}^{G} r_i \; \nabla_\theta \ln \pi_\theta(o_i)
$$

This is the **policy gradient**. $$o_i$$ is sampled answer $$i$$ and $$r_i$$ is its reward. The sign $$\approx$$ means "about equal": the average of a sample, not the exact sum.

Read it next to the cross-entropy loss. Cross-entropy training raises $$\ln$$ of the share of the right token. This rule raises $$\ln$$ of the probability of the model's own answer, and multiplies the push by the reward. A reward of 0 means no push. A large reward means a strong one.

### An answer is many tokens

The probability of an answer is the product of the probabilities of its tokens. The log of a product is a sum of logs:

$$
\ln \pi_\theta(o_i) = \sum_{t=1}^{|o_i|} \ln \pi_\theta(o_{i,t} \mid q, o_{i,<t})
$$

$$|o_i|$$ is the number of tokens in the answer, and $$o_{i,t}$$ is token $$t$$ of it. The upright line reads "given". So each term is the probability of one token, given the question $$q$$ and the tokens before it, $$o_{i,<t}$$.

Two tokens with probabilities 0.5 and 0.2 give an answer of probability 0.1. And $$-0.693 - 1.609 = -2.302$$, which is $$\ln 0.1$$ up to rounding. So one reward at the end pushes on every token of the answer.

### Check the toy

The first page found the slope of $$\ln p_a$$ for score $$j$$ of a softmax. It is $$y_j - p_j$$, where $$y_j$$ is 1 for $$j = a$$ and 0 for the others. Put that into the exact sum over answers:

$$
\frac{\partial J}{\partial z_j} = \sum_{a} p_a\, r_a\, (y_j - p_j) = p_j\, r_j - p_j \sum_{a} p_a\, r_a = p_j\,(r_j - J)
$$

The middle step splits the bracket. The part with $$y_j$$ is 0 for every answer but $$a = j$$, so it leaves one term, $$p_j r_j$$. The part with $$p_j$$ holds the sum that defines $$J$$. With the numbers of the toy:

$$
\big(0.665 \times (0 - 0.245),\ \ 0.245 \times (1 - 0.245),\ \ 0.090 \times (0 - 0.245)\big) = (-0.163,\ +0.185,\ -0.022)
$$

Our script measures the same three slopes with small moves. One step up with $$\eta = 1$$ changes the scores to $$(1.837, 1.185, -0.022)$$. The shares become $$(0.596, 0.311, 0.093)$$ and the expected reward rises from 0.245 to 0.311.

### The baseline

One fact makes the next rung possible. Take any fixed number $$b$$ away from every reward, and the average push stays the same.

The reason is that the shares always add up to 1. If they add up to 1 before and after a small move, their changes add up to 0. A push up on one answer is a push down on the others. In the toy, the sum over answers of $$p_a\,(y_j - p_j)$$ is $$p_j - p_j = 0$$ for every score. So

$$
\nabla_\theta J \approx \frac{1}{G} \sum_{i=1}^{G} (r_i - b) \; \nabla_\theta \ln \pi_\theta(o_i)
$$

has the same average as before. What changes is the noise. With rewards of 0 and 1, a sampled wrong answer gives no push of its own under the plain rule. It goes down only when a right answer is sampled and takes share from it. With $$b$$ between the two rewards, a wrong answer gets a negative number and is pushed down directly, and a right one is pushed up. The number $$b$$ is the **baseline**.

**In DeepSeek.** The older method, PPO, gets its baseline from a second network that predicts the reward. GRPO uses the mean reward of a group of answers to the same question ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md)). That is the next rung.

## Rung 13: the advantage

A reward says how good an answer was. It does not say how good it was **for this question**. One right answer among fifteen wrong ones is a find. If all sixteen are right, none of them stands out, and the reward says nothing about which to prefer. GRPO compares each answer with its group:

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \ldots, r_G)}{\operatorname{std}(r_1, \ldots, r_G)}
$$

$$\hat{A}_i$$ is the **advantage** of answer $$i$$. $$r_i$$ is its reward, and $$G$$ is the size of the group: the number of answers sampled for one question. The top of the fraction is the reward minus the baseline of rung 12, with the group's mean as the baseline. The bottom is the **standard deviation**, which needs its own small ladder.

> [!DEFINITION] Mean and standard deviation
> The **mean** is the sum of the numbers divided by how many there are. The **standard deviation** (std) is the typical distance of the numbers from their mean. To get it: take each number's distance from the mean, square it, take the mean of the squares, and take the square root.

$$
\operatorname{mean} = \frac{1}{G}\sum_{i=1}^{G} r_i, \qquad \operatorname{std} = \sqrt{\frac{1}{G}\sum_{i=1}^{G} \big(r_i - \operatorname{mean}\big)^2}
$$

By hand, with the group of the R1 page: four answers to "What is 7 × 8?" with rewards 2, 1, 1 and 0. An answer gets 1 point if the right result stands in the box it was told to use, and 1 point for the right format. Answer 4 says 56 with no box and no format, so it gets 0.

| Answer | Reward $$r_i$$ | $$r_i - \text{mean}$$ | squared | Advantage |
|---|---|---|---|---|
| 1 | 2 | $$+1$$ | 1 | $$+1.414$$ |
| 2 | 1 | 0 | 0 | 0 |
| 3 | 1 | 0 | 0 | 0 |
| 4 | 0 | $$-1$$ | 1 | $$-1.414$$ |

The mean is $$(2 + 1 + 1 + 0) / 4 = 1$$. The squares add up to 2, and their mean is 0.5. The standard deviation is $$\sqrt{0.5} = 0.7071$$, because $$0.7071 \times 0.7071 = 0.5$$. So answer 1 gets $$(2 - 1) / 0.7071 = +1.414$$ and answer 4 gets $$-1.414$$. The two in the middle get 0: they are exactly as good as the group, so the reward gives them no push.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="A beam with four answers on it, placed by reward. Answer 4 sits at reward 0, answers 2 and 3 at reward 1, answer 1 at reward 2. The beam balances at the mean, 1. Answer 1 has the advantage +1.414, answer 4 has -1.414, and the two in the middle have 0."><path class="sk-l0 sk-thick" d="M39.1 235.4 C144.8 237.7, 248.1 237.5, 559.3 235.4 M39.8 235.9 C221.3 238.6, 403.7 238.6, 560 235.7"/><path class="sk-f2" d="M300 240L264 296L336 296Z"/><path class="sk-l2" d="M300.9 241.9 C292.5 250.7, 287.5 262.9, 263.6 297.3 M299.8 239 C286.6 260.4, 272.4 282.8, 264.4 294.9 M262.1 296 C287.2 295, 313.3 296.2, 337.2 294.9 M263.3 296.7 C290 295.9, 313 294.9, 336.3 295.8 M334.3 296.3 C323 278.7, 313.8 260.1, 300.8 238.6 M335.4 295.8 C329.5 283.4, 321 273.8, 300.6 239.3"/><text class="sk-t sk-c2 sk-b" x="300" y="326" font-size="21" text-anchor="middle">mean = 1</text><path class="sk-fbad" d="M50 184L150 184Q162 184 162 196L162 220Q162 232 150 232L50 232Q38 232 38 220L38 196Q38 184 50 184Z"/><path class="sk-lbad" d="M49.7 184.7 C71.2 182.5, 88.9 184.7, 150.9 183.5 M50.2 184.4 C89.2 183.4, 129.3 184.4, 150.9 184.9 M150 184 C158.1 186, 162.3 190.1, 163.3 195.7 M149 184.1 C158.2 181.9, 164.1 189.7, 163.6 196.7 M162.6 194.7 C162.8 204.1, 160.4 214.6, 162.8 222 M161 196.5 C162.4 205.3, 161.9 214.9, 161.9 218.9 M162 220 C160.3 228.8, 156.2 231.8, 148.9 233.6 M163 220.8 C160.6 229.9, 159.9 231.2, 152.1 233.3 M151.5 233.3 C128.2 232.1, 107.4 233, 52.2 229.8 M150 233 C119.7 231.2, 88.5 232, 49.1 232.1 M50 232 C40.3 230, 40 228.6, 38.4 222 M49.4 230.4 C43.4 232.5, 38.8 228.7, 38.1 221.5 M39.9 219.7 C36 212.9, 38 209, 39.2 193.9 M38.9 220.2 C38.5 210.6, 38.8 201.3, 37.5 196.1 M38 196 C39.5 186.4, 40.2 183.8, 50.4 185.8 M39.7 196.2 C39.2 190, 44.5 185.1, 48.4 186.2 M50 184 C50 184, 50 184, 50 184 M50 184 C50 184, 50 184, 50 184"/><text class="sk-t" x="100" y="214.8" font-size="20" text-anchor="middle">answer 4</text><path class="sk-f3" d="M450 184L550 184Q562 184 562 196L562 220Q562 232 550 232L450 232Q438 232 438 220L438 196Q438 184 450 184Z"/><path class="sk-l3" d="M448.4 183.6 C468.7 187.1, 490.4 186.1, 547.9 186.1 M450.6 183.6 C470.7 184, 492.6 184.3, 549.1 184.6 M550 184 C556.4 185.5, 562.6 189.1, 563.7 196.8 M548.1 183.9 C559.7 183.6, 562.4 185.7, 564 195.9 M562.9 195.2 C560.1 201.1, 562.8 211.5, 561.1 222 M562 196.6 C561.2 204, 563.1 212.3, 562.7 220.2 M562 220 C562.3 227.2, 560.1 234, 549 231 M562.9 218.7 C562.9 226.5, 557 230.2, 549.2 232.7 M549.9 234.1 C525 230, 503.4 230.1, 452.2 230.3 M549.3 233 C516.5 232.1, 481 232.1, 450.3 232.2 M450 232 C440.8 232.4, 439.9 227, 437.2 221.5 M450.6 230.5 C443.8 231.7, 439.8 228.5, 439.5 219.2 M438.9 220.8 C439 216.4, 437.8 208.3, 439.6 194.4 M437.4 220.8 C439 213.1, 438.2 205.5, 437 197 M438 196 C440 187, 441.2 184.5, 452.2 183.3 M440.1 195.5 C439.1 188.8, 442.8 182.7, 451.9 183.9 M450 184 C450 184, 450 184, 450 184 M450 184 C450 184, 450 184, 450 184"/><text class="sk-t" x="500" y="214.8" font-size="20" text-anchor="middle">answer 1</text><path class="sk-f0" d="M250 184L350 184Q362 184 362 196L362 220Q362 232 350 232L250 232Q238 232 238 220L238 196Q238 184 250 184Z"/><path class="sk-l0" d="M251.6 182.5 C270.5 184.6, 292 184.8, 349.2 184.3 M251 185 C274.4 184.1, 298 183.8, 349.6 184.3 M350 184 C359.1 185, 362.8 188.1, 364 198 M351.7 183.7 C356 185.3, 360.6 186.7, 364.5 195.1 M363.2 195.8 C362.4 202.5, 361.5 208.5, 363.9 221.9 M363 196.8 C362.2 202.8, 362 209.8, 361.3 219.2 M362 220 C359.9 230, 359.7 231.8, 349.2 232.9 M362.7 221 C360.3 228.1, 359.1 234.4, 351.4 232 M348.4 230.6 C321.9 235, 299.4 234.2, 252.2 230.8 M350.9 233 C311.1 233, 273.6 232.1, 249.3 232.3 M250 232 C241.4 230.5, 239.9 229.7, 236 220.9 M251.7 230.6 C244.2 230.9, 235.7 228.3, 235.8 221.8 M237.9 222 C237 210.7, 237 202.3, 240 194.9 M238.2 219.2 C237.4 215.7, 237.5 209.7, 238.8 195.7 M238 196 C236 187.5, 242.2 185.2, 249.5 185.2 M236.1 194.8 C238.9 187.6, 241.1 185.3, 250.3 181.7 M250 184 C250 184, 250 184, 250 184 M250 184 C250 184, 250 184, 250 184"/><text class="sk-t" x="300" y="214.8" font-size="20" text-anchor="middle">answer 3</text><path class="sk-f0" d="M250 130L350 130Q362 130 362 142L362 166Q362 178 350 178L250 178Q238 178 238 166L238 142Q238 130 250 130Z"/><path class="sk-l0" d="M250.3 131.7 C268 130.7, 289.2 132.1, 350.5 128.6 M249.1 130.2 C275.9 130.6, 301.3 129.7, 350 130 M350 130 C357.4 130.5, 363.1 133.1, 360 140.8 M350.8 129.4 C357.5 128, 364 133.8, 359.9 140.3 M363.5 142.4 C360.3 150.3, 360.1 161.1, 362.3 167.9 M361.8 143 C362.5 147.6, 362.5 153.2, 362.2 166.4 M362 166 C361.9 174.4, 359.2 180, 349.3 176.4 M362.6 164.9 C362.6 175.7, 356.3 179.4, 348.5 177.3 M351.2 177.5 C323.1 178.9, 295.5 177.3, 252.2 177.3 M350.3 178.9 C327.8 177.7, 306.1 178.1, 250.6 178.4 M250 178 C241.9 178.9, 239.9 174.1, 239.2 166.4 M248.5 176.6 C239.6 176.1, 236.6 174.1, 237.2 165.5 M236.9 164.8 C239.4 155.8, 236.1 147.6, 235.9 141.4 M238.9 165.9 C237.3 159.4, 238.4 150.3, 238.4 142.5 M238 142 C236.4 134.1, 243.3 131.9, 251.3 128.7 M236.6 140 C238.8 132.4, 244.5 128.9, 248.7 130.4 M250 130 C250 130, 250 130, 250 130 M250 130 C250 130, 250 130, 250 130"/><text class="sk-t" x="300" y="160.8" font-size="20" text-anchor="middle">answer 2</text><text class="sk-t" x="100" y="268" font-size="20" text-anchor="middle">reward 0</text><text class="sk-t" x="500" y="268" font-size="20" text-anchor="middle">reward 2</text><text class="sk-t sk-cbad sk-b" x="100" y="126" font-size="24" text-anchor="middle">−1.414</text><text class="sk-t sk-c3 sk-b" x="500" y="126" font-size="24" text-anchor="middle">+1.414</text><text class="sk-t sk-b" x="300" y="106" font-size="24" text-anchor="middle">0</text><text class="sk-t sk-b" x="300" y="40" font-size="21" text-anchor="middle">advantage</text><path class="sk-l0" d="M244.6 51.6 C234.7 54, 202.7 57.9, 183.5 65.7 C164.3 73.4, 138.4 92.8, 129.6 98.3 M243.8 50.6 C233.8 53.2, 202.1 59.1, 182.9 66.8 C163.7 74.5, 137.4 91.6, 128.8 96.7"/><path class="sk-l0" d="M129.2 97.8 C131.3 94.8, 130.5 93.6, 132.6 85.2 M130 98.3 C130.6 94.4, 131.9 90.6, 133.4 85.2"/><path class="sk-l0" d="M130.3 97.4 C132.2 98, 134.9 96, 142.6 95.5 M130.1 98 C134.2 97, 137.8 95.7, 142.3 94.5"/><path class="sk-l0" d="M356.2 51.9 C366.6 54.3, 398.4 58.4, 417.4 66.1 C436.4 73.9, 461.6 93.1, 470.3 98.5 M355.2 51 C365.6 53.1, 397.9 57.1, 417 64.7 C436.1 72.4, 461.2 91.6, 469.8 96.9"/><path class="sk-l0" d="M469.4 98.2 C466.9 97.2, 464.4 96.1, 456.8 94.2 M470.4 98.2 C465.2 96.7, 460.7 95.6, 457.5 95.1"/><path class="sk-l0" d="M470.6 97.7 C469.5 95.1, 468.8 92.5, 466.9 85.8 M469.7 97.9 C469.1 93, 467.8 88.1, 467.2 85.6"/><text class="sk-t sk-cq" x="300" y="370" font-size="19.5" text-anchor="middle">distance from the mean, divided by the spread 0.707</text></svg><figcaption>In short: put the four rewards 2, 1, 1 and 0 on a beam. It balances at the mean, 1. The advantage is the distance from that point, measured in units of the spread, 0.707.</figcaption></figure>

Two things always hold, and both are worth a check. First, the advantages of a group add up to 0, because the distances above the mean equal the distances below it. Second, the division by the std removes the unit of the reward. Multiply every reward by 10, to 20, 10, 10 and 0. The mean is 10, the std is 7.071, and the advantages are again $$+1.414$$, 0, 0 and $$-1.414$$.

The group of [the R1 paper pages](/papers/deepseek-r1/part-2-grpo) is even shorter. Rewards 1, 0, 0 and 1 have the mean 0.5 and the std 0.5, so the advantages are $$+1$$, $$-1$$, $$-1$$ and $$+1$$.

One case needs care. If all answers get the same reward, the mean equals each reward and the std is 0. The fraction would be 0 divided by 0. Real code adds a tiny number to the bottom, and all advantages come out as 0. A question that the model always gets right, or always gets wrong, gives no push from the reward. The KL term of rung 14 can still act.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p10_advantage"></div><figcaption>Four bars are the rewards of four answers, and a flat sheet marks their mean. Change one reward and the sheet moves: with rewards 2, 1, 1 and 0 it lies at 1 and the advantages are +1.414, 0, 0 and -1.414. With 2, 0, 0 and 0 it drops to 0.5 and the one good answer gets +1.732.</figcaption></figure>

### The mean contains the answer itself

Rung 12 allowed any **fixed** number as a baseline. The group mean is not quite fixed for answer $$i$$, because $$r_i$$ is one of the numbers in it. Split the mean into that part and the rest:

$$
r_i - \operatorname{mean} = \Big(1 - \frac{1}{G}\Big)\, r_i \;-\; \frac{1}{G}\sum_{k \ne i} r_k
$$

The sign $$k \ne i$$ means "all answers but $$i$$". Check it for answer 1 of the group 2, 1, 1, 0: $$\frac{3}{4} \times 2 - \frac{1}{4} \times (1 + 1 + 0) = 1.5 - 0.5 = 1$$. That is the $$+1$$ of the table.

The other answers were sampled on their own. So for answer $$i$$ their rewards act like a fixed number, and by rung 12 they change nothing on average. What stays is $$r_i$$ times this factor:

$$
1 - \frac{1}{G} = \frac{G - 1}{G}
$$

So the average push has the right direction, but only $$(G-1)/G$$ of the exact size. For $$G = 4$$ that is three quarters. Our script goes through all 81 groups of four that the toy of rung 12 can give, each weighted by its probability. The push on the score of answer 2 comes out as 0.139, which is three quarters of 0.185. For 16 answers the factor is $$15/16$$, close to 1. This counts the subtraction only.

The division by the std changes the push once more. A group where nearly all answers are right, or nearly all are wrong, has a small std, so its pushes grow. Very easy and very hard questions then weigh more than the rest. Liu et al. (2025) call this a difficulty bias.

**In DeepSeek.** DeepSeekMath used groups of $$G = 64$$ answers, and R1-Zero used 16 ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md), [the specialised models](deepseek-8-the-specialised-models.md)). Every token of answer $$i$$ gets the same $$\hat{A}_i$$. That is why the full equation writes $$\hat{A}_{i,t}$$ with a token label. The R1 page also tells how V3.2 later dropped the division by the std.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.2 · page 14
> [![DeepSeekMath page 14: equation 4, the estimator of the KL divergence, then outcome supervision, where the rewards of the group are normalized by subtracting the group average and dividing by the group standard deviation, and the advantage of every token is set to the normalized reward](/img/deepseek/papers/p10-grpo-adv.png)](/img/deepseek/papers/p10-grpo-adv.png)
>
> **What it says:** the rewards "are normalized by subtracting the group average and dividing by the group standard deviation". Outcome supervision then "sets the advantages" of all tokens in the output "as the normalized reward".
>
> **What it means:**
>
> This is the equation of this rung, in words. "Normalized" names the two steps: move the mean to 0, then make the spread 1. "Outcome supervision" means the reward comes once, at the end of the answer, and every token of that answer receives the same number.
>
> The top of the excerpt is equation 4, the short form of the KL term that rung 14 works by hand.
>
> The paper does not say whether the std divides by $$G$$ or by $$G - 1$$. We divide by $$G$$, as the R1 page does. With $$G - 1$$ the group above would get $$\pm 1.225$$ in place of $$\pm 1.414$$. The signs and the order do not change.

## Rung 14: the ratio, the clip and the KL term

The policy gradient of rung 12 has a hidden condition. The answers must come from the model **as it is now**. But long answers are costly to sample, so the method lets one group serve for more than one step. After the first step the model has changed, and the answers come from a slightly older model. Three small tools deal with that: the ratio corrects for it token by token, and the clip and the KL term discourage large changes.

### The ratio

Take one token of a sampled answer. The old model, the one that sampled it, gave it a probability. The model being trained gives it another. Their quotient is the **probability ratio**:

$$
\rho_{i,t} = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}\mid q, o_{i,<t})}
$$

$$\rho$$ is the Greek letter rho. The top is the probability of token $$t$$ of answer $$i$$ under the weights $$\theta$$ that are being trained. The bottom is the same under $$\theta_{old}$$, the weights at sampling time. The conditions after the upright line are those of rung 12.

By hand: the old model gave a token 0.30 and the new one gives it 0.33. The ratio is $$0.33 / 0.30 = 1.1$$. The token is now 10% more likely. A ratio of 1 means "no change yet", and that is where each round of training starts.

Why can a ratio replace the logarithm of rung 12? Because at the start, where $$\rho = 1$$, the two have the same slope. The bottom of $$\rho$$ is fixed, so the slope of $$\rho$$ is the slope of the top divided by the bottom. At $$\rho = 1$$ the bottom equals the top. So this is the slope of $$\pi$$ divided by $$\pi$$, which is the slope of $$\ln \pi$$.

So "make $$\rho \hat{A}$$ large" starts as the policy gradient, with the advantage in the place of the reward. After the first steps it is an approximation. The ratio corrects the probability of one token, but the older model also wrote all the tokens before it.

### The clip

Left alone, that rule would push a good token's ratio up without limit, on the word of one old group. The **clip** stops the credit at a fixed distance from 1:

$$
\operatorname{clip}(\rho,\ 1-\varepsilon,\ 1+\varepsilon) = \begin{cases} 1-\varepsilon & \rho < 1-\varepsilon \\ \rho & 1-\varepsilon \le \rho \le 1+\varepsilon \\ 1+\varepsilon & \rho > 1+\varepsilon \end{cases}
$$

$$\varepsilon$$ (epsilon) is a small number such as 0.2. Read the brace line by line: the value on the left counts when the condition on the right holds. So the clip returns $$\rho$$ when it lies between 0.8 and 1.2, and the nearer end when it does not. Then the objective for one token takes the smaller of two products:

$$
\min\big[\rho\,\hat{A},\ \operatorname{clip}(\rho, 1-\varepsilon, 1+\varepsilon)\,\hat{A}\big]
$$

By hand with $$\varepsilon = 0.2$$ and the advantage $$+1.414$$ of rung 13. At $$\rho = 1.1$$ both products are $$1.1 \times 1.414 = 1.556$$. At $$\rho = 1.5$$ the first is 2.121, the clipped one is $$1.2 \times 1.414 = 1.697$$, and the min takes 1.697. More push earns nothing more, so the slope is 0 and the push stops.

Now a bad token, with advantage $$-1.414$$. At $$\rho = 0.5$$ the first product is $$-0.707$$ and the clipped one is $$0.8 \times (-1.414) = -1.131$$. The min takes $$-1.131$$: no more credit for pushing it down past 0.8.

But at $$\rho = 1.5$$ a bad token has become **more** likely. The products are $$-2.121$$ and $$-1.697$$, and the min takes $$-2.121$$. A mistake keeps its full price.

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

$$p$$ and $$q$$ are two lists of shares over the same items $$x$$. For each item, take the logarithm of the quotient of the two shares, and weight it with $$p$$. The result is 0 when the lists are equal, because $$\ln 1 = 0$$, and positive when they differ.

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

Call the quotient $$x$$. The form is $$x - \ln x - 1$$. At $$x = 1$$ it is $$1 - 0 - 1 = 0$$. Everywhere else it is positive, because there $$\ln x$$ lies below $$x - 1$$. For $$x = 2$$: 0.693 against 1. If the trained model gives a token 0.5 and the reference gave it 0.4, then $$x = 0.8$$ and the term is $$0.8 + 0.223 - 1 = 0.023$$.

One token's value is not the KL. The mean over many sampled tokens is. Check it on the three items above, with $$p$$ as the trained model and $$q$$ as the reference. For item 1, $$x = 0.5 / 0.7 = 0.7143$$, and the value is $$0.7143 + 0.3365 - 1 = 0.0508$$, or 0.051. The other two values are 0.095 and 0.307. A model that samples from $$p$$ meets item 1 in 70% of the cases, item 2 in 20% and item 3 in 10%:

$$
0.7 \times 0.051 + 0.2 \times 0.095 + 0.1 \times 0.307 = 0.085
$$

That is the exact KL again, 0.0851 to three places. The match needs samples from the trained model itself. When the group comes from a slightly older model, the match is only approximate.

The **slope** does not match, even with the right samples. The reason: a change of the weights also changes which tokens are sampled, and the short form leaves that part out. Take a model with shares $$(0.9, 0.1)$$ and a reference with $$(0.1, 0.9)$$. The slope of the exact KL for the first score is 0.396, and the short form gives 0.800 on average. V3.2 repairs this. It multiplies the term by the ratio $$\rho$$ and takes the slope of the product:

$$
\rho_{i,t}\,\big(x - \ln x - 1\big)
$$

The ratio brings back the missing part. In the same example the average slope is then 0.396, as it should be.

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

The R1 paper prints a second form of this rule. It takes one ratio for the whole answer, the product of the token ratios, and clips that once. For answer 1 that ratio is $$1.1 \times 1.5 = 1.65$$, and the clipped product is $$1.2 \times 1.414 = 1.697$$ in place of 1.626. The paper does not discuss the difference. In our toy the KL part is tiny because the trained model still lies close to its reference.

**In DeepSeek.** DeepSeekMath used $$\beta = 0.04$$. R1-Zero used a KL weight of 0.001 and replaced the reference with the newest model every 400 steps ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md)). The Nature version of the R1 paper sets $$\varepsilon$$ to 10 for the first RL stage of R1, far from the usual 0.2. With that value the lower end, $$1 - 10 = -9$$, lies below any ratio. So only the upper end, 11, can act.

## Rung 15: Pass@K and majority voting

The last rung is about measuring. A model that samples can be asked the same question $$K$$ times. Two ways of scoring those $$K$$ answers tell two different stories.

**Pass@K** asks: is at least one of the $$K$$ answers right? Say one answer is right with probability $$p$$, and the answers do not depend on each other.

$$
\text{Pass@}K = 1 - (1 - p)^K
$$

Read it from the inside. $$1 - p$$ is the chance that one answer is wrong. The chance that $$K$$ independent answers are all wrong is that number multiplied by itself $$K$$ times. One minus that is the chance that at least one is right.

By hand, with $$p = 0.3$$ and $$K = 4$$: $$0.7^4 = 0.2401$$, so Pass@4 is $$1 - 0.2401 = 0.7599$$. A model that is right 30% of the time finds the answer in four tries 76% of the time. But somebody else must then know which of the four it is.

**Maj@K** needs no such help. It takes the answer that comes up most often. Take the smallest case: only two answers are possible, right and wrong, and $$K = 3$$. The vote is right when all three are right, or when exactly two are. Two right and one wrong can happen in 3 orders: the wrong one comes first, second or third.

$$
\text{Maj@}3 = p^3 + 3\,p^2\,(1 - p)
$$

$$p^3$$ is the chance of three right answers. $$p^2 (1 - p)$$ is the chance of one given order of two right and one wrong, and the 3 counts the orders.

| $$p$$ | Pass@3 | Maj@3 |
|---|---|---|
| 0.6 | 0.936 | $$0.216 + 0.432 = 0.648$$ |
| 0.4 | 0.784 | $$0.064 + 0.288 = 0.352$$ |

Pass@K only grows with $$K$$. The vote does something else: it makes a favourite stronger. A right answer that is the favourite (0.6) wins more often than one sample would, 0.648. A right answer that is not the favourite (0.4) wins less often, 0.352.

**In DeepSeek.** This is the difference behind a much quoted line of the DeepSeekMath paper: "RL enhances Maj@K but not Pass@K" ([the specialised models](deepseek-8-the-specialised-models.md)). The authors' reading is that rewards made right answers the model already had come up more reliably, and did not give it new skill. The two averages support that reading but do not prove it, because gains on some questions can hide losses on others. R1-Zero's 77.9% on AIME 2024 is the mean of single tries, called pass@1. With a majority vote the paper reports 86.7% ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md)).

## The other equations of the series

A few equations of the series were not rungs. Each one stands on a rung of these three pages.

| Equation | Page | What it says, with a check by hand | Rung |
|---|---|---|---|
| $$C \approx 6\,N\,D$$ | training V3 | Training compute: about 6 operations for each parameter $$N$$ and each token $$D$$. A toy of 10 parameters and 100 tokens: 6,000. For V3, $$6 \times 37 \times 10^{9} \times 14.8 \times 10^{12} \approx 3.3 \times 10^{24}$$. | 2 |
| $$(PP - 1)(F + B)$$ | training V3 | Idle time of a plain pipeline with $$PP$$ stages ($$PP$$ is one name, not a product), forward time $$F$$ and backward time $$B$$. For 4 stages, $$F = 1$$, $$B = 2$$: $$3 \times 3 = 9$$. | 1 |
| $$N_t \approx t/d + n\,l' + w$$ | sparse attention | Tokens that a query at position $$t$$ reads in NSA: one summary for every $$d$$ tokens, $$n$$ chosen blocks of $$l'$$ tokens, and a window of the last $$w$$. $$65{,}536 / 16 + 16 \times 64 + 512 = 5{,}632$$. | 11 |
| $$X_{l+1} = B_l X_l + C_l\,F_l(A_l X_l)$$ | V4 | The residual streams $$X_l$$ of V4 at layer $$l$$. $$A_l$$ mixes them into the input of the layer $$F_l$$, $$C_l$$ spreads its output over them, and $$B_l$$ mixes the streams that pass by. Rung 2 has a 2 by 2 example of $$B_l$$. | 2 |
| $$\alpha_t = \sigma\big(\mathrm{sign}(z)\sqrt{\lvert z \rvert}\big)$$ | V4 | The gate of V4.1's lookup memory, as in the released code. $$z$$ is a scaled dot product, and $$\sigma$$ is the sigmoid. For $$z = 4$$: the root is 2, and the gate is 0.881. The paper's form has no root. | 3 |
| $$R_{\text{score}} = 1 - \lvert s' - s \rvert$$ | the specialised models | One factor of the reward for a model that grades proofs: 1 minus the distance between its grade $$s'$$ and the true grade $$s$$. Grades 0.5 and 1 give 0.5. It is multiplied by a format check (0 or 1) and by a score for the grader's reasons. | 13 |

## What you have now

> [!TAKEAWAYS]
> - The **expected reward** is a weighted sum of rewards. Its slope is the reward times the slope of $$\ln$$ of the answer's probability, averaged over sampled answers.
> - So the **policy gradient** is cross-entropy training on the model's own answers, with each push multiplied by a reward.
> - A **baseline** can be taken from every reward without a change in the average push. It makes wrong answers go down.
> - The **advantage** is the reward minus the group mean, divided by the group std. Rewards 2, 1, 1, 0 give $$+1.414$$, 0, 0, $$-1.414$$.
> - The group mean contains the answer's own reward, so the average push is $$(G-1)/G$$ of the exact one, before the division by the std.
> - The **ratio** compares the new probability of a token with the old one. The **clip** stops the credit outside $$1 \pm \varepsilon$$, but a mistake keeps its full price. It does not bound how far a probability moves.
> - The **KL term** is $$x - \ln x - 1$$ for each sampled token, and its mean is the distance from the reference model. Its slope needs a correction, which V3.2 added.
> - **Pass@K** is $$1 - (1 - p)^K$$. A majority vote makes the favourite answer stronger, whether it is right or wrong.

Every number on the three maths pages comes from `code/deepseek/part10_check.py`, which uses only the standard library of Python. Where a number repeats one of another page, the script reads that page's saved result and stops if the two differ.

**Next:** this is the last page of the series. To see these four rungs at work on a real model, go back to [the page on R1](deepseek-4-r1-and-reasoning-by-rl.md) and [the page on its objective](deepseek-the-grpo-objective-r1-zero-and-r1.md). To start again from the top, open [the first page](deepseek-1-every-model-and-what-is-open.md).

## References

1. Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. GRPO, the advantage, Maj@K and Pass@K.
2. DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). 2025. The R1 settings and the AIME figures.
3. J. Schulman et al. [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347). 2017. The ratio and the clip.
4. R. J. Williams. [*Simple statistical gradient-following algorithms for connectionist reinforcement learning*](https://link.springer.com/article/10.1007/BF00992696). Machine Learning, 1992. The policy gradient.
5. Z. Liu et al. [*Understanding R1-Zero-Like Training: A Critical Perspective*](https://arxiv.org/abs/2503.20783). 2025. The length bias and the difficulty bias of GRPO.
6. DeepSeek-AI. [*DeepSeek-V3.2*](https://arxiv.org/abs/2512.02556). 2025. The corrected KL term.
