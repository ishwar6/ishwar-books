---
title: "The Maths of Learning to Reason"
description: "Why a single reward can train a model: the expected reward, the policy gradient, the baseline and the advantage of GRPO, each derived and worked by hand."
date: 2027-01-01
tags: [deepseek, maths, attention, mixture-of-experts, grpo, reinforcement-learning, llm]
series: "DeepSeek, From the Ground Up"
series_part: 38
motif: grid
accent: "#e0a84f"
---

A model writes 16 answers to one maths question. A program marks each one right or wrong. From those 16 marks alone, training must decide how to change billions of weights. This page shows the arithmetic that does it, down to the last sign.

This is the fifth of six maths pages. [The first](deepseek-10-the-maths-from-zero.md) and [the second](deepseek-the-maths-of-one-training-step.md) built the tools. [The third](deepseek-the-maths-of-the-model.md) and [the fourth](deepseek-the-maths-of-saving-work.md) used them inside the model. Five tools come back here, so here they are in one place:

| Tool | In one line | Example |
|---|---|---|
| Softmax | scores become shares that add up to 1 | $$(2, 1, 0)$$ gives $$(0.665, 0.245, 0.090)$$ |
| Logarithm | $$\ln$$ undoes $$e$$ to a power; the log of a product is a sum of logs | $$\ln 0.5 = -0.693$$, $$\ln 0.2 = -1.609$$, $$\ln 0.1 = -2.303$$ |
| Slope | the change of the output for a small change of the input; the slope of $$\ln x$$ is $$1 / x$$ | at $$x = 2$$: 0.5 |
| Three slope rules | a sum: add the slopes; a fixed factor stays in front; one function inside another: multiply the two slopes | $$5x^2$$ has the slope $$5 \times 2x$$ |
| Training step | move each weight a little against the slope of the loss | $$w \leftarrow w - \eta \times \text{slope}$$ |

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="A cycle of four steps. Write a group of answers, score each one, compare each with the group, take one step. Then again."><path class="sk-f1" d="M202 14L398 14Q410 14 410 26L410 74Q410 86 398 86L202 86Q190 86 190 74L190 26Q190 14 202 14Z"/><path class="sk-l1" d="M199.8 12.6 C243.1 15.7, 280.5 15.4, 396.3 12.6 M201.4 13.8 C269.5 16.2, 339.7 16.2, 397.9 13.2 M398 14 C405.1 12.6, 409.7 17.7, 410.5 27.7 M398.7 14.6 C408.4 13.5, 410.5 17.7, 410.7 28.2 M410 27.9 C410.7 42.7, 411.3 55.8, 409.6 76 M409.3 26.1 C408.9 39.4, 410.2 51, 410.4 74.9 M410 74 C408.6 81.7, 405.1 85.9, 396.7 88.2 M411.3 74.6 C408.9 80.7, 403.5 87, 395.7 83.7 M398.2 85.5 C327.5 88.3, 253.3 86.6, 204.2 87.3 M397 87 C351 85.2, 302.7 85.6, 203 85.8 M202 86 C195.6 87.8, 192 81.5, 188.3 72.6 M203.5 84.3 C194.5 88.1, 189 83.1, 192.3 75.2 M189.6 75.7 C192.1 56.3, 191.7 44.1, 190.4 27.3 M189.5 72.9 C189.2 55.5, 189.7 38.7, 190.3 26.6 M190 26 C190.7 19.7, 194.5 12.4, 203.3 12 M190.8 27.6 C191.5 17.3, 194.8 14.8, 203.6 15.7 M202 14 C202 14, 202 14, 202 14 M202 14 C202 14, 202 14, 202 14"/><text class="sk-t sk-b" x="300" y="44" font-size="20" text-anchor="middle">write</text><text class="sk-t" x="300" y="69.6" font-size="20" text-anchor="middle">16 answers</text><path class="sk-f2" d="M404 176L574 176Q586 176 586 188L586 236Q586 248 574 248L404 248Q392 248 392 236L392 188Q392 176 404 176Z"/><path class="sk-l2" d="M404.9 177.9 C437.4 173.8, 473.7 174.8, 573.6 177.3 M403.8 175 C467.6 174.4, 529.7 176, 574.4 174.9 M574 176 C583.8 174.1, 586 178.7, 586.9 186.5 M573.8 176.4 C580.8 177.2, 584.8 180.7, 587.1 189.4 M586.3 186.1 C584.7 200, 586 211.4, 584 238 M586.3 188.3 C586.2 199, 585.4 208.2, 585 235.9 M586 236 C586.7 242, 580.6 250.1, 572.8 247.7 M587.1 234.5 C587.3 244.3, 581.7 248.1, 573.9 250 M572.6 248.4 C508.2 247.2, 441 249, 406.2 249.7 M574.6 249 C527.6 248.3, 479 247.8, 404 247.9 M404 248 C398.1 247.9, 394 241.9, 393.5 234.1 M402.3 246.4 C396.9 249.3, 391.9 244.9, 390.6 234.8 M390.6 234.5 C391.9 222.7, 392.7 207.2, 392.8 189.8 M392.2 235.5 C391.9 222.2, 391.2 209.3, 391.9 187.2 M392 188 C393.1 177.8, 397.6 175.1, 402.6 175.9 M393.2 188.9 C393.4 178.1, 395.1 174.4, 404 175.5 M404 176 C404 176, 404 176, 404 176 M404 176 C404 176, 404 176, 404 176"/><text class="sk-t sk-b" x="489" y="206" font-size="20" text-anchor="middle">score</text><text class="sk-t" x="489" y="231.6" font-size="20" text-anchor="middle">right or wrong</text><path class="sk-f4" d="M192 338L408 338Q420 338 420 350L420 398Q420 410 408 410L192 410Q180 410 180 398L180 350Q180 338 192 338Z"/><path class="sk-l4" d="M191.7 338.6 C236.3 337, 277.4 338.9, 408.8 337.5 M192.2 338.4 C276.7 337.6, 362.2 338.5, 408.7 338.7 M408 338 C416.1 340, 420.3 344.1, 421.3 349.7 M407 338.1 C416.2 335.9, 422.1 343.7, 421.6 350.7 M420.6 348.7 C421.1 366.9, 418.7 386.2, 420.8 400 M419 350.5 C420.1 368.2, 419.6 386.8, 419.9 396.9 M420 398 C418.3 406.8, 414.2 409.8, 406.9 411.6 M421 398.8 C418.6 407.9, 417.9 409.2, 410.1 411.3 M409.3 411.1 C361.7 411.1, 316.2 411.9, 193.9 408.1 M408 410.9 C341.5 409.2, 274.1 409.9, 191.2 410.1 M192 410 C182.3 408, 182 406.6, 180.4 400 M191.4 408.4 C185.4 410.5, 180.8 406.7, 180.1 399.5 M181.9 397.7 C177.7 384.8, 179.7 374.7, 181.2 347.9 M180.9 398.2 C180.5 379.2, 180.8 360.6, 179.5 350.1 M180 350 C181.5 340.4, 182.2 337.8, 192.4 339.8 M181.7 350.2 C181.2 344, 186.5 339.1, 190.4 340.2 M192 338 C192 338, 192 338, 192 338 M192 338 C192 338, 192 338, 192 338"/><text class="sk-t sk-b" x="300" y="368" font-size="20" text-anchor="middle">compare</text><text class="sk-t" x="300" y="393.6" font-size="20" text-anchor="middle">with the group</text><path class="sk-f3" d="M26 176L196 176Q208 176 208 188L208 236Q208 248 196 248L26 248Q14 248 14 236L14 188Q14 176 26 176Z"/><path class="sk-l3 sk-hatch" d="M17 179 C17 179, 17 179, 17 179 M17 179 C17 179, 17 179, 17 179 M18.7 192.2 C20 189.2, 23.8 183.1, 28.3 177.6 M17.5 192.5 C19.9 188.1, 23.8 186.6, 28.7 179.8 M18.9 206.2 C24.7 199.5, 30.1 193.2, 41.7 177.6 M16.1 206.6 C25.3 196, 36.3 185.3, 41.6 179.4 M15.9 218.9 C30.8 206.7, 39.8 191, 52 180.3 M15.9 219.3 C28.1 207.9, 40 195.1, 53.3 178.3 M19.3 233.4 C31.8 217.5, 46.2 203.6, 66.2 178.3 M17.2 232.7 C31.5 217.4, 47.4 197.8, 64.2 180.3 M16.9 244.5 C40.2 219.6, 65.4 190.9, 77.1 177.9 M17.9 246.3 C31.9 229.7, 46.3 212.9, 75.7 178.7 M30.3 246.5 C44.4 229.1, 61.4 207.4, 87.9 180.5 M30.3 245.1 C45.1 228.9, 58.9 211, 89.2 179.6 M42.6 245.6 C54.6 231.2, 66.4 217.6, 101.5 178.4 M42.3 245.5 C62.1 223.2, 81.7 200.8, 100.1 178.7 M56.4 247.8 C75.2 221.6, 94.4 199, 113.2 177 M54.6 246.6 C74.3 223.8, 94.5 200.4, 111.7 179 M68.3 244.8 C81.1 229.1, 91.4 217.2, 122.6 181.1 M66.2 246.5 C89.4 219.9, 112.7 192.2, 123.2 179.8 M75.8 248.4 C94.4 226.1, 111.9 205.5, 134.9 177.8 M78.3 246.6 C91.9 229.8, 104.4 214.3, 136.3 179.9 M91.7 247.4 C104.1 233.1, 116.1 216, 146.6 179.6 M89.6 246.4 C104.9 227, 122.7 207.8, 148.3 179.1 M103.9 246 C114.1 233.8, 128.6 215.8, 160.6 180.8 M102.6 246.7 C118 226.7, 134.2 210.1, 159.3 179.1 M111.9 246.7 C137.7 221.7, 159.8 195.4, 170.7 179.7 M113.1 246.6 C135.4 220.1, 155.8 195.5, 172.2 179.2 M125 246.1 C147.2 221.1, 173.3 192.5, 182.6 176.9 M126.2 245.3 C141 225.7, 157.9 208.1, 184.6 177.8 M138.2 247.2 C151 231.3, 166.7 212.3, 194.2 180.2 M137.7 247 C152 229.3, 168 212.4, 195.5 179.3 M147.2 247.2 C162.4 233, 177.9 214.6, 204.5 179.5 M149.5 246 C171 219.7, 193 195.1, 206.7 180.6 M160.4 245.1 C176.2 228.6, 190 213.8, 206.7 193.8 M160.8 246.3 C177.1 227.2, 191.2 210.1, 207.2 194.3 M173.9 246.7 C179.1 238.9, 185.5 229, 207.7 208.6 M172.4 246.7 C184.5 231.3, 196.5 217.7, 207.5 208 M183.3 246.9 C189.1 239.9, 195.9 234, 204.4 219.9 M185.6 245.5 C192.2 237.6, 201.2 228.4, 207.1 220.7 M198.8 245.9 C198.7 242.6, 200.3 241.8, 205.3 236 M197.2 246.2 C200 242.8, 202.1 238.9, 206.1 235.5"/><path class="sk-l3" d="M27.6 174.5 C60.5 176.4, 96 176.6, 195.2 176.3 M27 177 C66.8 175.4, 106.9 175.1, 195.6 176.3 M196 176 C205.1 177, 208.8 180.1, 210 190 M197.7 175.7 C202 177.3, 206.6 178.7, 210.5 187.1 M209.2 187.8 C208.2 200, 207.2 211.4, 209.9 237.9 M209 188.8 C208.5 201.5, 208.3 215.2, 207.3 235.2 M208 236 C205.9 246, 205.7 247.8, 195.2 248.9 M208.7 237 C206.3 244.1, 205.1 250.4, 197.4 248 M194.4 246.6 C149.7 251.9, 109.1 251.1, 28.2 246.8 M196.9 249 C130.4 249.1, 66.3 248.2, 25.3 248.3 M26 248 C17.4 246.5, 15.9 245.7, 12 236.9 M27.7 246.6 C20.2 246.9, 11.7 244.3, 11.8 237.8 M13.9 238 C13.1 217.6, 13 200.1, 16 186.9 M14.2 235.2 C13.6 226.6, 13.7 215.6, 14.8 187.7 M14 188 C12 179.5, 18.2 177.2, 25.5 177.2 M12.1 186.8 C14.9 179.6, 17.1 177.3, 26.3 173.7 M26 176 C26 176, 26 176, 26 176 M26 176 C26 176, 26 176, 26 176"/><text class="sk-t sk-b" x="111" y="206" font-size="20" text-anchor="middle">step</text><text class="sk-t" x="111" y="231.6" font-size="20" text-anchor="middle">change the weights</text><path class="sk-l0 sk-thick" d="M415.5 52.1 C427 58.6, 470.9 70.9, 483.9 90.2 C497 109.4, 492.2 154.7, 494 167.7 M416.9 51.4 C428.4 58.1, 470.8 71.4, 483.6 90.9 C496.3 110.4, 491.5 155.5, 493.4 168.5"/><path class="sk-l0" d="M493.7 168.2 C492.9 165.3, 492.2 163.9, 489.2 156.6 M493.8 167.8 C492.5 164.9, 490.7 161.1, 488.7 156.1"/><path class="sk-l0" d="M493.2 167.8 C496.2 165.3, 496.5 164.6, 501.5 157.5 M494 168.3 C496 165.1, 498.8 162, 502.2 157.5"/><path class="sk-l0 sk-thick" d="M493.1 256.4 C492.6 269, 500.7 311.7, 490 331.2 C479.2 350.8, 439.1 366.7, 428.7 373.8 M494.3 255.8 C494.2 268.6, 502.7 312.4, 491.7 332.2 C480.7 352, 439.2 367.6, 428.4 374.7"/><path class="sk-l0" d="M427.9 374.6 C430 372.2, 431.7 369.3, 436.7 364 M428.2 373.7 C430.9 370.6, 433.8 367.5, 436.1 363.6"/><path class="sk-l0" d="M427.4 374.2 C430 374.5, 432.5 374.5, 440.2 376 M428.4 374.2 C432.4 374.9, 437.1 376, 440.8 376.9"/><path class="sk-l0 sk-thick" d="M172.6 374.7 C162.3 367.6, 120.2 351.5, 109 331.7 C97.8 311.9, 106.1 268.6, 105.5 256 M171.8 374.2 C161.4 367.3, 119.3 352.5, 108.1 333 C96.9 313.4, 105.1 269.7, 104.7 257"/><path class="sk-l0" d="M106.1 255.3 C107.6 257.7, 108.3 260.6, 110.6 268.1 M105.9 255.6 C107 258.3, 107.6 261.3, 110.7 268.4"/><path class="sk-l0" d="M105.7 256.5 C104.1 258.3, 102 259.5, 96.4 266.3 M106 256.1 C103.9 257.9, 102.3 260.3, 96.9 265.6"/><path class="sk-l0 sk-thick" d="M106.2 167.1 C108 154.3, 103 111.1, 115.7 92 C128.3 72.8, 171.2 58.8, 182.2 52.1 M105.2 168.6 C107 155.5, 102.3 109.9, 115 90.6 C127.7 71.4, 170.6 59.6, 181.7 53.2"/><path class="sk-l0" d="M182.3 51.7 C179.9 53.7, 179.2 55.8, 173.4 61 M182.3 52.3 C179.9 55, 177.6 57.3, 173.3 61.4"/><path class="sk-l0" d="M181.9 51.3 C179.7 50.9, 176.6 50.8, 170.1 49.1 M181.6 52 C178.4 51.3, 174.7 49.9, 169.7 48.4"/><text class="sk-t sk-b" x="300" y="206" font-size="22" text-anchor="middle">one round</text><text class="sk-t sk-b" x="300" y="234" font-size="22" text-anchor="middle">of learning</text></svg><figcaption>In short: one round of learning from rewards. The model writes a group of answers, a program scores them, each answer is compared with its group, and the weights take one step. Then the round starts again.</figcaption></figure>

## Rung 12: the policy gradient

Pre-training has the right next token at every position. Reasoning has no such thing. The model writes a long answer, and at the end a program says "right" or "wrong". The training rule must work with that one number, the **reward**. In the words of reinforcement learning, the model is the **policy**, written $$\pi_\theta$$. The letter $$\pi$$ (pi) is only a name here, and $$\theta$$ (theta) stands for all the weights.

The idea is short: raise the probability of what was rewarded. The maths has to say by how much, and for which weights.

Start with what we want to be large, the **expected reward**. It is a weighted sum: each possible answer's reward, weighted by the probability that the model writes it.

$$
J(\theta) = \sum_{a} \pi_\theta(a)\, r(a)
$$

$$a$$ runs over all possible answers. $$\pi_\theta(a)$$ is the probability of answer $$a$$, and $$r(a)$$ is its reward. Papers also write this sum as $$\mathbb{E}[r]$$, "the expected value of $$r$$".

> [!DEFINITION] Expected value
> The mean of a random number in the long run: each possible value, times its probability, all added up. A fair die shows 1 to 6 with a probability of $$1/6$$ each, so its expected value is $$21 / 6 = 3.5$$. No single throw shows 3.5, but the mean of many throws comes close to it.

By hand, with three possible answers that have the scores $$(2, 1, 0)$$ and so the shares $$(0.665, 0.245, 0.090)$$. Only answer 2 is right, so the rewards are $$(0, 1, 0)$$:

$$
J = 0.665 \times 0 + 0.245 \times 1 + 0.090 \times 0 = 0.245
$$

The model is right about one time in four. We want the slope of $$J$$ for each weight, so that a step can raise it. The step has a plus sign this time, because here larger is better.

The rewards do not depend on the weights; only the probabilities do. So each $$r(a)$$ is a fixed factor, and the slope of $$J$$ needs only the slope of each $$\pi_\theta(a)$$. One rule does the work. The slope of $$\ln x$$ is $$1 / x$$. So, by the chain rule, the slope of $$\ln \pi$$ is the slope of $$\pi$$ divided by $$\pi$$. Multiply both sides by $$\pi$$:

$$
\nabla_\theta\, \pi_\theta(a) = \pi_\theta(a)\; \nabla_\theta \ln \pi_\theta(a)
$$

The sign $$\nabla_\theta$$ (nabla) means "the slope for each weight", the gradient. This step is often called the log trick. Now take the slope of $$J$$ term by term. Each reward stays in front, and the line above replaces each slope of $$\pi$$:

$$
\nabla_\theta J = \sum_{a} \pi_\theta(a)\; r(a)\; \nabla_\theta \ln \pi_\theta(a)
$$

Look at its shape. It is again a weighted sum over answers with the probabilities as weights. That is why the trick is worth it. A sum of that shape can be estimated without a list of all answers: let the model write some answers, and average. An answer with the probability 0.245 comes up in 24.5% of the samples, so the average gives it the right weight with no extra work. In 1,000 samples of the toy, answer 2 comes up about 245 times. With $$G$$ sampled answers $$o_1$$ to $$o_G$$:

$$
\nabla_\theta J \approx \frac{1}{G} \sum_{i=1}^{G} r_i \; \nabla_\theta \ln \pi_\theta(o_i)
$$

This is the **policy gradient**. $$o_i$$ is sampled answer $$i$$ and $$r_i$$ is its reward. The sign $$\approx$$ means "about equal": the average of a sample, not the exact sum.

Read it next to the cross-entropy loss. Cross-entropy training raises $$\ln$$ of the share of the right token. This rule raises $$\ln$$ of the probability of the model's own answer, and multiplies the push by the reward. A reward of 0 means no push. A large reward means a strong one.

One special case is worth a look. Let every reward be 0 or 1. Then the rule keeps the right answers, drops the wrong ones, and trains on the right ones as if they were a textbook. So the plain policy gradient with such rewards is ordinary training on the model's own good answers. What it lacks is a way to say "not like this". The baseline below adds that.

### An answer is many tokens

The probability of an answer is the product of the probabilities of its tokens. The log of a product is a sum of logs:

$$
\ln \pi_\theta(o_i) = \sum_{t=1}^{|o_i|} \ln \pi_\theta(o_{i,t} \mid q, o_{i,<t})
$$

$$|o_i|$$ is the number of tokens in the answer, and $$o_{i,t}$$ is token $$t$$ of it. The upright line reads "given". So each term is the probability of one token, given the question $$q$$ and the tokens before it, $$o_{i,<t}$$.

Why do the probabilities multiply? Take two tokens with probabilities 0.5 and 0.2. Of 100 tries, 50 begin with the first token. One fifth of those 50 go on with the second, which leaves 10. So the answer has the probability $$0.5 \times 0.2 = 0.1$$. And $$-0.693 - 1.609 = -2.302$$, which is $$\ln 0.1$$ up to rounding.

The slope of a sum is the sum of the slopes. So the slope for the whole answer splits into one slope for each token, and each of them is multiplied by the same reward. One reward at the end pushes on every token of the answer: on the good steps and on the lucky ones alike. With many answers the luck averages out.

### Check the toy

[Rung 5](deepseek-the-maths-of-one-training-step.md#the-slope-of-the-loss) found the slope of $$\ln p_a$$ for score $$j$$ of a softmax. It is $$y_j - p_j$$, where $$y_j$$ is 1 for $$j = a$$ and 0 for the others. Put that into the exact sum over answers:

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

The reason is that the shares always add up to 1. A sum that never changes has the slope 0. Use the log trick backwards on the part with $$b$$:

$$
\sum_{a} \pi_\theta(a)\; b\; \nabla_\theta \ln \pi_\theta(a) = b \sum_{a} \nabla_\theta\, \pi_\theta(a) = b\; \nabla_\theta \sum_{a} \pi_\theta(a) = b\; \nabla_\theta\, 1 = 0
$$

So the part with $$b$$ adds nothing on average, whatever $$b$$ is. In the toy, the sum over answers of $$p_a\,(y_j - p_j)$$ is $$p_j - p_j = 0$$ for every score. Therefore

$$
\nabla_\theta J \approx \frac{1}{G} \sum_{i=1}^{G} (r_i - b) \; \nabla_\theta \ln \pi_\theta(o_i)
$$

has the same average as before. What changes is the noise. With rewards of 0 and 1, a sampled wrong answer gives no push of its own under the plain rule. It goes down only when a right answer is sampled and takes share from it. With $$b$$ between the two rewards, a wrong answer gets a negative number and is pushed down directly, and a right one is pushed up. The number $$b$$ is the **baseline**.

The toy shows how much noise goes away. Look at the push on the score of answer 2 from one sample. Without a baseline it is 0.755 when answer 2 is sampled, and 0 when it is not. With $$b = 0.245$$ it is 0.570 or 0.060. The mean is 0.185 both times. But the two values now lie closer together: the mean squared distance from 0.185 falls from 0.105 to 0.048. Less noise means fewer samples for the same step.

That is not true for every baseline. If the model is already right 90% of the time, the same choice makes this one push noisier: 0.0576 in place of 0.0009. Only the average is safe with any $$b$$.

**Where it comes from.** The rule is from [Williams (1992)](https://link.springer.com/article/10.1007/BF00992696), who called it REINFORCE. Theorem 1 there already has the baseline, and equation 11 already has one reward at the end of many steps. The derivation here is the standard one, written for a list of answers. The numbers of the toy are ours.

**Why DeepSeek needs it.** A checker that says "right" or "wrong" is a program. It has no slope, so the chain rule cannot pass through it. The policy gradient never needs the slope of the reward. That is what lets R1 learn from a plain answer check. The older method, PPO, gets its baseline from a learned predictor of the reward, often a second network. GRPO uses the mean reward of a group of answers to the same question ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md)). That is the next rung.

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

Two things always hold, and both are worth a check. First, the advantages of a group add up to 0. The distances add up to the sum of the rewards minus $$G$$ times the mean, and those two are equal. Second, the division by the std removes the unit of the reward. Multiply every reward by 10, to 20, 10, 10 and 0. The mean is 10, the std is 7.071, and the advantages are again $$+1.414$$, 0, 0 and $$-1.414$$. The factor 10 stands above and below the line, and it cancels.

**Why divide at all?** The mean is needed, but the division is a choice. It keeps the size of a training step the same for every kind of reward: a score from 0 to 1, or a score from 0 to 100. Without it, the learning rate would have to be set again for each kind. The price is that the step no longer sees how large the difference was. The groups 2, 1, 1, 0 and 20, 10, 10, 0 push equally hard, and so do 1, 0 and 0.51, 0.49. A reader could make the other choice, and later work did, as the end of this rung tells.

### When every reward is 0 or 1

With rewards of 0 and 1 the formula gets very short. Let $$p$$ be the part of the group that is right. The mean is then $$p$$. A right answer lies $$1 - p$$ above it, and a wrong one lies $$p$$ below it. The mean of the squares weighs the two cases by how often they occur:

$$
\operatorname{std}^2 = p\,(1 - p)^2 + (1 - p)\,p^2 = p\,(1 - p)\,\big[(1 - p) + p\big] = p\,(1 - p)
$$

Now divide the two distances by the std, $$\sqrt{p\,(1 - p)}$$:

$$
\hat{A}_{\text{right}} = \frac{1 - p}{\sqrt{p\,(1 - p)}} = \sqrt{\frac{1 - p}{p}}, \qquad \hat{A}_{\text{wrong}} = -\sqrt{\frac{p}{1 - p}}
$$

One right answer among 16 gets $$\sqrt{15} = +3.873$$, and each of the 15 wrong ones gets $$-0.258$$. With 8 right and 8 wrong, everyone gets $$+1$$ or $$-1$$. With 15 right, each gets only $$+0.258$$, and the one wrong answer gets $$-3.873$$. So the rare case always gets the strong push.

The group of [the R1 paper pages](/papers/deepseek-r1/part-2-grpo) is even shorter. Rewards 1, 0, 0 and 1 have the mean 0.5 and the std 0.5, so the advantages are $$+1$$, $$-1$$, $$-1$$ and $$+1$$.

One case needs care. If all answers get the same reward, the mean equals each reward and the std is 0. The fraction would be 0 divided by 0. Real code adds a tiny number to the bottom, and all advantages come out as 0. A question that the model always gets right, or always gets wrong, gives no push from the reward. The KL term of [rung 14](deepseek-the-maths-of-the-grpo-objective.md#the-kl-term) can still act.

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

### One full round by hand

Now put rungs 12 and 13 together on the toy. The scores are $$(2, 1, 0)$$, the shares are $$(0.665, 0.245, 0.090)$$, and only answer 2 is right. The model writes a group of four, and the draws are answer 1, answer 2, answer 1 and answer 3.

The rewards are 0, 1, 0 and 0. Their mean is 0.25 and their std is $$\sqrt{0.25 \times 0.75} = 0.433$$. So the one right draw has the advantage $$0.75 / 0.433 = +1.732$$. The three wrong ones have $$-0.25 / 0.433 = -0.577$$ each.

The push on score $$j$$ is the policy gradient with the advantage in the place of the reward. Write $$y_{i,j}$$ for 1 if draw $$i$$ is answer $$j$$, and 0 if not:

$$
\frac{1}{G} \sum_{i=1}^{G} \hat{A}_i\,(y_{i,j} - p_j) = \frac{1}{G} \sum_{i=1}^{G} \hat{A}_i\, y_{i,j} - \frac{p_j}{G} \sum_{i=1}^{G} \hat{A}_i = \frac{1}{G} \sum_{i=1}^{G} \hat{A}_i\, y_{i,j}
$$

The part with $$p_j$$ disappears, because the advantages of a group add up to 0. So the rule is short: the push on an answer is the sum of the advantages of its draws, divided by $$G$$.

| Answer | Drawn | Sum of its advantages | Push | New score |
|---|---|---|---|---|
| 1 | twice | $$-1.155$$ | $$-0.289$$ | 1.711 |
| 2 | once | $$+1.732$$ | $$+0.433$$ | 1.433 |
| 3 | once | $$-0.577$$ | $$-0.144$$ | $$-0.144$$ |

The new scores use a learning rate of 1. They give the shares 0.523, 0.396 and 0.082. The model is now right in 39.6% of its tries, up from 24.5%. The signs of the three pushes are those of the exact slopes in rung 12, $$-0.163$$, $$+0.185$$ and $$-0.022$$. The sizes differ, because four draws are a small sample and the std changed the scale.

In a real model nobody sets the scores by hand. Each push goes back through the matrices to the weights, by the chain rule of [rung 5](deepseek-the-maths-of-one-training-step.md#from-the-scores-back-to-the-weights). There one step changes the scores of many other questions too. That is a risk, and it is also the hope: what helps on one problem may help on the next.

### When a group teaches nothing

Suppose all four draws had been wrong. Then every reward is 0, every advantage is 0, and the round is wasted. How often does that happen? Let $$p$$ be the chance that one answer is right. The draws do not depend on each other, so the chances multiply. The group is silent if all $$G$$ are right or all $$G$$ are wrong:

$$
\text{chance of a silent group} = p^{G} + (1 - p)^{G}
$$

In the toy, with $$p = 0.245$$ and $$G = 4$$, that is $$0.004 + 0.325 = 0.329$$. One group in three teaches nothing. With $$G = 16$$ it is only 0.011.

For a hard question the picture changes. Let the model be right once in 100 tries, $$p = 0.01$$. Then 85% of the groups of 16 are silent, and 53% of the groups of 64. So groups must be large, and questions must not be far too hard for the model. The same holds at the other end: a question that the model always gets right teaches nothing more. The most useful questions are the ones it gets right some of the time.

**Where it comes from.** The formula stands in §4.1.2 of [the DeepSeekMath paper](https://arxiv.org/abs/2402.03300), which introduced GRPO in 2024; the box below shows it. The standard deviation got its name from Karl Pearson [in 1893](https://mathshistory.st-andrews.ac.uk/Biographies/Pearson/). The two short formulas for 0 and 1, the factor $$(G - 1) / G$$ and the silent group are our own steps.

**Why DeepSeek needs it.** The group mean costs nothing extra, because the answers are there already. PPO must also learn to predict the reward, to get its baseline. For language models that is often a second network, as large as the model. DeepSeekMath used groups of $$G = 64$$ answers, and R1-Zero used 16 ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md), [the specialised models](deepseek-8-the-specialised-models.md)). Every token of answer $$i$$ gets the same $$\hat{A}_i$$. That is why the full equation writes $$\hat{A}_{i,t}$$ with a token label. The R1 page also tells how V3.2 later dropped the division by the std.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.2 · page 14
> [![DeepSeekMath page 14: equation 4, the estimator of the KL divergence, then outcome supervision, where the rewards of the group are normalized by subtracting the group average and dividing by the group standard deviation, and the advantage of every token is set to the normalized reward](/img/deepseek/papers/p10-grpo-adv.png)](/img/deepseek/papers/p10-grpo-adv.png)
>
> **What it says:** the rewards "are normalized by subtracting the group average and dividing by the group standard deviation". Outcome supervision then "sets the advantages" of all tokens in the output "as the normalized reward".
>
> **What it means:**
>
> This is the equation of this rung, in words. "Normalized" names the two steps: move the mean to 0, then make the spread 1. "Outcome supervision" means the reward comes once, at the end of the answer, and every token of that answer receives the same number.
>
> The top of the excerpt is equation 4, the short form of the KL term that [rung 14](deepseek-the-maths-of-the-grpo-objective.md#the-kl-term) works by hand.
>
> The paper does not say whether the std divides by $$G$$ or by $$G - 1$$. We divide by $$G$$, as the R1 page does. With $$G - 1$$ the group above would get $$\pm 1.225$$ in place of $$\pm 1.414$$. The signs and the order do not change.

## What you have now

> [!TAKEAWAYS]
> - The **expected reward** is a weighted sum of rewards. Its slope is the reward times the slope of $$\ln$$ of the answer's probability, averaged over sampled answers.
> - So the **policy gradient** is cross-entropy training on the model's own answers, with each push multiplied by a reward.
> - A **baseline** can be taken from every reward without a change in the average push. A good one lowers the noise, and wrong answers are then pushed down directly.
> - The **advantage** is the reward minus the group mean, divided by the group std. Rewards 2, 1, 1, 0 give $$+1.414$$, 0, 0, $$-1.414$$.
> - With rewards of 0 and 1, the rare case gets the strong push: one right answer among 16 gets $$+3.873$$.
> - The push on an answer is the sum of the advantages of its draws, divided by $$G$$. A group with equal rewards gives no push at all.
> - The group mean contains the answer's own reward, so the average push is $$(G-1)/G$$ of the exact one, before the division by the std.

**Next:** [the maths of the GRPO objective](deepseek-the-maths-of-the-grpo-objective.md) adds the ratio, the clip and the KL term, and computes the whole line.

## References

1. R. J. Williams. [*Simple statistical gradient-following algorithms for connectionist reinforcement learning*](https://link.springer.com/article/10.1007/BF00992696). Machine Learning, 1992. The policy gradient.
2. Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. §4.1, GRPO and its advantage.
3. DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). 2025. The group size of R1-Zero.
4. Z. Liu et al. [*Understanding R1-Zero-Like Training: A Critical Perspective*](https://arxiv.org/abs/2503.20783). 2025. The difficulty bias of GRPO.

