---
title: "DeepSeek-R1 and Reasoning by Reinforcement Learning"
description: "How DeepSeek taught models to reason with rewards a program can check: the policy gradient and GRPO by hand, R1-Zero, the R1 recipe, distillation, cost, and what came after."
date: 2026-11-10
tags: [deepseek, reinforcement-learning, grpo, reasoning, llm]
series: "DeepSeek, From the Ground Up"
series_part: 12
motif: graph
accent: "#7fd4a8"
---

DeepSeek-R1-Zero started at 15.6% on AIME 2024, a hard maths competition for school students. In this training, nobody showed it a worked solution. A program checked two things: the final answer and the format. After 10,400 training steps it scored 77.9% (the Nature version of the paper).

Its answers grew much longer on the way. It started to check its own work, and to write "Wait" when it found a mistake. Nobody asked for either.

[The page on training V3](deepseek-3-training-v3.md) showed how DeepSeek pre-trained the base model under all of this. The four pages that start here show what happened after pre-training. The method is called GRPO, and you can work it by hand on a group of four answers. This page builds its core: how a score becomes learning, and how a group of answers supplies the point of comparison.

The next page adds the two safety devices of GRPO and puts the whole method into code. The third follows the first experiment, R1-Zero, and builds R1 from it. The fourth covers the small copies of R1, the cost, and the path of the method through V3.2, V4 and V4.1.

The site also has a [series that reads the R1 paper line by line](/papers/deepseek-r1), with a [demo you can play](/papers/deepseek-r1/demo). This page is the shorter route through the same ideas, and it links to that series where you may want more.

> [!TIP] The whole idea in one minute
> Reinforcement learning lets a model learn from a score instead of from examples. For maths and code, a program can give the score: is the boxed answer right, do the tests pass? **GRPO** makes this cheap. For each question it samples a group of answers and compares each one with the group's average. No second large network has to predict scores.
>
> DeepSeek used it on V3-Base with no other help and got **R1-Zero**, which grew long, self-checking reasoning from rewards alone. Its text was hard to read, so a four-stage recipe made **R1**. A small model reached higher scores by copying R1's answers than by its own RL. Later models spent much more compute on RL, then moved to distilling many specialist teachers into one student.

<figure class="fig sketch"><svg viewBox="0 0 600 516" role="img" aria-label="The path of the page. One: learn from a score, with no worked examples. Two: the group is the baseline, which is GRPO. Three: a reward that a program checks. Then the next pages: the clip and the leash; then R1-Zero and R1; then the small copies, the cost and what came after R1."><circle class="sk-f0" cx="34" cy="40" r="20"/><path class="sk-l0" d="M27.7 20.9 C30.9 19.2, 35.8 18.8, 39.7 20.4 C43.6 21.9, 49 26.6, 51 30.4 C52.9 34.2, 52.4 39, 51.5 43 C50.7 47, 48.9 51.5, 45.9 54.5 C42.9 57.5, 37.7 60.7, 33.6 60.9 C29.5 61, 24.6 58.2, 21.5 55.4 C18.3 52.5, 15.1 48, 14.6 43.7 C14.1 39.3, 16.3 33.2, 18.5 29.4 C20.7 25.5, 25.9 22, 27.6 20.6 C29.4 19.2, 28.7 20.8, 28.9 21.2 M43 21.8 C46.3 23.6, 50.2 28.8, 51.6 32.9 C53 36.9, 52.5 41.9, 51.5 46 C50.5 50.1, 48.7 54.9, 45.6 57.3 C42.5 59.8, 37.2 61.5, 33 60.8 C28.8 60.2, 23 56.8, 20.3 53.4 C17.5 50, 17.1 44.8, 16.6 40.4 C16.2 36, 15.7 30.4, 17.7 27.1 C19.8 23.8, 24.7 21.2, 28.7 20.5 C32.7 19.7, 39.3 22.6, 41.7 22.8 C44.2 22.9, 43.4 20.9, 43.5 21.3"/><text class="sk-t sk-b" x="34" y="46.8" font-size="20" text-anchor="middle">1</text><text class="sk-t sk-b" x="72" y="35" font-size="22" text-anchor="start">Learn from a score</text><text class="sk-t sk-cq" x="72" y="62" font-size="19.5" text-anchor="start">no worked examples</text><path class="sk-l0" d="M34.9 65.9 C33.5 69.2, 35.8 76.2, 33.6 95.3 M33.8 63 C34.2 74.6, 33.3 87.3, 34.4 92.9"/><path class="sk-l0" d="M33.9 94.3 C33.1 91.2, 30.9 89.7, 27.6 82.7 M34.1 94.1 C31.4 89.4, 29.1 85.3, 27.6 83.2"/><path class="sk-l0" d="M33.4 93.9 C34.8 92.5, 36.8 89.9, 39.9 83.6 M34.2 93.9 C35.1 91.3, 36.8 89.1, 40.4 83.1"/><circle class="sk-f3" cx="34" cy="116" r="20"/><path class="sk-l3" d="M27.9 97.1 C31.3 95.2, 35.9 95, 39.4 96.2 C43 97.4, 47 100.4, 49.3 104.3 C51.7 108.3, 53.8 115.2, 53.5 119.9 C53.3 124.6, 50.6 129.5, 47.7 132.5 C44.7 135.5, 39.8 138.1, 35.7 138 C31.6 137.9, 26.4 134.9, 23.1 132.1 C19.8 129.3, 16.6 125.6, 15.8 121.4 C15 117.2, 15.5 111, 18.3 106.7 C21.1 102.4, 29.4 97.2, 32.6 95.6 C35.8 93.9, 37.5 96.2, 37.4 96.6 M29.5 94.6 C33.2 93.2, 38.1 93.9, 41.9 96.3 C45.8 98.8, 51.1 104.9, 52.7 109.3 C54.4 113.8, 53.1 119.2, 51.8 123.3 C50.4 127.4, 47.8 131.3, 44.5 133.7 C41.3 136.2, 36.2 138.9, 32.3 138.1 C28.4 137.4, 23.8 133.1, 21.2 129.4 C18.6 125.7, 16.5 120.1, 16.5 115.9 C16.4 111.6, 18.5 107.4, 20.8 104.1 C23.1 100.7, 28.7 96.9, 30.3 95.6 C31.8 94.3, 30.2 96.3, 30.1 96.4"/><text class="sk-t sk-b" x="34" y="122.8" font-size="20" text-anchor="middle">2</text><text class="sk-t sk-c3 sk-b" x="72" y="111" font-size="22" text-anchor="start">The group is the baseline</text><text class="sk-t sk-cq" x="72" y="138" font-size="19.5" text-anchor="start">this is GRPO</text><path class="sk-l0" d="M34.3 141.7 C31.6 146, 32.8 153.4, 34.5 168.6 M33.1 140.2 C34.4 148.5, 34.1 155.3, 34 170"/><path class="sk-l0" d="M33.7 170.2 C32.7 167.5, 31.7 166.2, 28 159.3 M33.8 169.8 C32.1 167.1, 30 163.5, 27.5 158.8"/><path class="sk-l0" d="M33.2 169.8 C36 167.1, 36 166.2, 40.3 158.7 M34 170.3 C35.7 166.9, 38.1 163.5, 41 158.7"/><circle class="sk-f0" cx="34" cy="192" r="20"/><path class="sk-l0" d="M26 173.1 C29.5 171.3, 35.2 172.8, 39.2 174.3 C43.1 175.7, 47.5 178.3, 49.8 181.6 C52.2 185, 53.8 190.1, 53.3 194.2 C52.9 198.4, 50.1 203.9, 47.2 206.6 C44.2 209.4, 39.7 210.6, 35.6 210.7 C31.5 210.8, 26.1 209.4, 22.6 207.1 C19.1 204.7, 16 200.4, 14.9 196.4 C13.8 192.4, 13.8 186.6, 16 182.9 C18.2 179.2, 25.5 176, 28.1 174.3 C30.7 172.5, 31.4 172.2, 31.4 172.3 M39.6 171.6 C43.7 172.5, 47.9 177.1, 50 180.4 C52.1 183.8, 52.4 187.4, 52.3 191.7 C52.1 196, 52 203, 49.3 206.1 C46.7 209.2, 40.8 209.9, 36.3 210.2 C31.8 210.5, 25.7 210.3, 22.5 208.1 C19.3 206, 18.1 201.4, 17.3 197.4 C16.4 193.3, 15.8 187.7, 17.3 183.8 C18.9 179.8, 22.8 175.4, 26.5 173.5 C30.1 171.7, 37 172.8, 39.2 172.7 C41.4 172.5, 40 172.1, 39.9 172.4"/><text class="sk-t sk-b" x="34" y="198.8" font-size="20" text-anchor="middle">3</text><text class="sk-t sk-b" x="72" y="187" font-size="22" text-anchor="start">A reward a program checks</text><text class="sk-t sk-cq" x="72" y="214" font-size="19.5" text-anchor="start">right answer + right format</text><path class="sk-l0 sk-dash" d="M9.9 246.6 C126.4 245.5, 242.5 244.5, 590.6 246.1 M10.3 245.7 C208.2 246.3, 406.5 246.7, 589.9 245.6"/><text class="sk-t sk-b" x="10" y="280" font-size="21" text-anchor="start">the next pages</text><path class="sk-f1" d="M22 296L578 296Q590 296 590 308L590 344Q590 356 578 356L22 356Q10 356 10 344L10 308Q10 296 22 296Z"/><path class="sk-l1" d="M21.4 296.2 C132.6 297.5, 243.8 297, 577.3 295.4 M22.4 296.2 C223.6 297.9, 425.4 298, 578.1 296.4 M578 296 C585.7 293.9, 588.1 298.5, 589.9 308.3 M579 294.3 C587.5 297.6, 588.4 299.9, 590.1 307.5 M588.6 306.9 C591.2 317.4, 590.2 322.1, 591 345.8 M590.4 307.7 C589.8 321.8, 590.7 337.4, 590 343.9 M590 344 C591.1 353.1, 585 355.7, 577.9 355 M589.9 345.6 C592.4 351.7, 585 357.8, 577.4 356.9 M577.1 355.8 C467.1 355, 355.1 354.4, 22.9 356.7 M577.8 356.4 C362.3 357.6, 146.6 357.8, 22.1 356.4 M22 356 C12.2 356, 11.7 352.7, 9.7 341.9 M21.9 355 C13.7 355.3, 8.2 351.1, 11.2 341.8 M8.3 344.3 C10.6 333.5, 8.9 317.3, 9.8 309.9 M10 344.8 C9.8 334.9, 9.4 323.6, 10.4 308.5 M10 308 C10.5 298.5, 16 297.1, 23.3 295.4 M10.7 306.9 C10.1 297.6, 13.1 298, 22.9 295.2 M22 296 C22 296, 22 296, 22 296 M22 296 C22 296, 22 296, 22 296"/><text class="sk-t sk-b" x="300" y="320" font-size="20" text-anchor="middle">a clip and a leash</text><text class="sk-t sk-cq" x="300" y="345.6" font-size="19.5" text-anchor="middle">the whole loss, by hand and in code</text><path class="sk-f1" d="M22 366L578 366Q590 366 590 378L590 414Q590 426 578 426L22 426Q10 426 10 414L10 378Q10 366 22 366Z"/><path class="sk-l1" d="M22.6 365.7 C133.4 363.6, 244.5 363.6, 577.9 366.5 M21.7 365.9 C236.1 363.6, 449.6 363.5, 578.2 366.2 M578 366 C584 367.8, 588.4 372, 590.3 379.5 M578.2 364.1 C583.9 364.3, 591.7 370.9, 590.6 376.8 M588.9 377.5 C589.2 390.8, 588.8 401.8, 589.3 415.8 M589.2 377.8 C590 390, 588.9 403.8, 590.8 413 M590 414 C588.7 421.4, 584.5 427.9, 578 426.9 M589.8 413.5 C589.7 423.3, 587.2 426.9, 579.6 426.2 M578.3 426.1 C453.6 427.9, 329.2 428.6, 22.9 425.2 M578.4 426.3 C454.3 428.2, 330.3 428, 21.7 425.6 M22 426 C12.7 424.1, 11.7 421, 8.5 415.7 M23 425.1 C14.2 424.5, 9.2 420.9, 7.6 414.5 M11.7 415.5 C8.4 403.1, 8 391.9, 10.2 376 M10.7 413.2 C9.5 401.4, 10.1 385.6, 10 377.1 M10 378 C10.9 369, 12.6 367.8, 20.6 367.4 M11.1 376.2 C9.9 371.5, 16.4 365.6, 21.3 367.9 M22 366 C22 366, 22 366, 22 366 M22 366 C22 366, 22 366, 22 366"/><text class="sk-t sk-b" x="300" y="390" font-size="20" text-anchor="middle">R1-Zero and R1</text><text class="sk-t sk-cq" x="300" y="415.6" font-size="19.5" text-anchor="middle">15.6% to 77.9% on AIME 2024</text><path class="sk-f1" d="M22 436L578 436Q590 436 590 448L590 484Q590 496 578 496L22 496Q10 496 10 484L10 448Q10 436 22 436Z"/><path class="sk-l1" d="M22.1 435.3 C134.1 435.6, 245.1 436.1, 578.4 435.8 M21.9 435.6 C136.5 435.2, 250.6 435.7, 578.4 436.1 M578 436 C586.7 437.3, 588.6 441, 590.7 446.3 M577.3 433.8 C585.3 436, 590 442, 591 446 M589.2 448.1 C591.5 457, 591.9 467.1, 592.1 485.8 M590.2 448 C588.9 458.2, 590.2 470.1, 589.4 484.2 M590 484 C590.7 489.8, 584.1 495.7, 578.2 494.4 M589.6 485.7 C592.1 489.9, 584.3 495.9, 576.7 495.5 M577.7 496.5 C440.2 494.9, 301.5 495.3, 22.9 495.3 M578.2 496.3 C435.2 498.8, 291.6 498.3, 22.2 495.7 M22 496 C13.3 496.6, 11.7 493.8, 11.7 485.2 M24.2 495.1 C14.6 493.7, 10.1 490.7, 9 482.1 M10.7 482.3 C11.7 472.6, 12.5 466.5, 10.6 446.5 M9.3 483.9 C10 472.8, 9.5 464.2, 9.6 448 M10 448 C11.3 439.6, 13.6 434.1, 22.4 434.9 M11.6 449.9 C9.8 440.3, 14.7 438.3, 19.7 435.7 M22 436 C22 436, 22 436, 22 436 M22 436 C22 436, 22 436, 22 436"/><text class="sk-t sk-b" x="300" y="460" font-size="20" text-anchor="middle">small copies, the cost, after R1</text><text class="sk-t sk-cq" x="300" y="485.6" font-size="19.5" text-anchor="middle">distillation, V3.2, V4 and V4.1</text></svg><figcaption>The path of this page, and the pages that follow it.</figcaption></figure>

## Learn from a score, not from examples

A pre-trained model has one skill. It continues text. Give it the start of a maths solution and it writes a likely next line, because it saw billions of similar lines. Nothing in that training rewards a right answer over a fluent wrong one.

The usual next step is **supervised fine-tuning (SFT)**. People write good answers, and the model learns to copy them. SFT teaches what the examples show: a format, a style, a method. It gives no signal about the model's own attempts. Nothing in it says which of the model's own paths reach a right answer.

Reinforcement learning works the other way round. The model writes its own answers. A **reward** scores each answer. Training then makes high-scoring answers more likely and low-scoring answers less likely. Nobody has to write the right path. The model has to find it, and the reward tells it when it did.

> [!DEFINITION] Policy, rollout and reward
> In reinforcement learning (RL) the model being trained is the **policy**: it maps a prompt to a probability for each next token. A **rollout** is one full answer that the policy samples. The **reward** is one number for that answer, for example 1 if it is right and 0 if not.

### The policy gradient: one rule that turns a score into learning

How does one number at the end change billions of weights? With one rule, the **policy gradient**.

Think of a coach who cannot play the game. The coach watches each attempt and gives it one number at the end. After a good attempt, the player repeats what they did a little more often. After a bad one, a little less often. "Good" needs a point of comparison: better than what? That point is called the **baseline**.

$$
\nabla_\theta J(\theta) = \mathbb{E}_{o \sim \pi_\theta}\Big[\big(r(o) - b\big)\,\nabla_\theta \log \pi_\theta(o \mid q)\Big]
$$

Read it left to right. $$\theta$$ (theta) are the weights of the model. $$J(\theta)$$ is the average reward that the model gets with those weights. $$\nabla_\theta J$$ is the direction in which to change the weights so that this average goes up.

$$\mathbb{E}_{o \sim \pi_\theta}$$ means "the average over answers $$o$$ that the model samples itself". $$r(o)$$ is the reward of answer $$o$$. $$b$$ is the baseline, a number that does not depend on which answer was sampled.

$$\pi_\theta(o \mid q)$$ is the probability that the model gives to the whole answer $$o$$ for question $$q$$. $$\nabla_\theta \log \pi_\theta(o \mid q)$$ is the direction that makes this answer more likely. So the rule says: for each sampled answer, move the weights to make it more likely, in proportion to its reward minus the baseline. If that difference is negative, the move goes the other way.

Now a small example to check by hand. A tiny policy has only two possible answers to "What is 7 x 8?". It gives "56" a probability of 0.25 and "54" a probability of 0.75. Inside, it keeps one score for each answer, and a softmax turns the two scores into the two probabilities.

For a softmax, the direction that makes a sampled answer more likely is short to write. Raise its own score by 1 minus its probability. Lower each other score by that other answer's probability. [The maths page](deepseek-the-maths-of-one-training-step.md#the-slope-of-the-loss) derives this from the slope of a logarithm.

We sample four answers and get one "56" and three "54". The right answer gets a reward of 2 and the wrong one a reward of 1 (one point for the format, as in R1-Zero). The baseline is the mean reward, $$(2 + 1 + 1 + 1) / 4 = 1.25$$.

The sample "56" has reward minus baseline $$2 - 1.25 = +0.75$$. Its push on the score of "56" is $$0.75 \times (1 - 0.25) = +0.5625$$. Each sample "54" has $$1 - 1.25 = -0.25$$. Making "54" more likely would lower the score of "56" by 0.25, so its push on that score is $$-0.25 \times -0.25 = +0.0625$$.

The average push on the score of "56" is $$(0.5625 + 3 \times 0.0625) / 4 = +0.1875$$. The score of "54" gets the opposite, $$-0.1875$$. Our script `part4_pg.py` does the same sum and checks it against PyTorch's automatic gradient:

```text
== baseline = mean reward (b = 1.25) ==
  sampled 56: reward 2, weight +0.75, push on (56, 54) = (+0.5625, -0.5625)
  sampled 54: reward 1, weight -0.25, push on (56, 54) = (+0.0625, -0.0625)
  sampled 54: reward 1, weight -0.25, push on (56, 54) = (+0.0625, -0.0625)
  sampled 54: reward 1, weight -0.25, push on (56, 54) = (+0.0625, -0.0625)
  average push = (+0.1875, -0.1875)
PyTorch: minus the gradient of the loss = (+0.1875, -0.1875)
one step of size 1: p(56) goes from 0.2500 to 0.3266
```

The last line adds each push to its score and takes the softmax again: $$0.25\,e^{0.1875} / (0.25\,e^{0.1875} + 0.75\,e^{-0.1875}) = 0.3266$$.

One step moved the right answer from 25% to about 33%. Nobody told the model that 56 was right. It only heard that one of its own answers scored higher than the others.

### Where the rule comes from

The rule is older than language models. R. J. Williams published it in 1992 under the name REINFORCE. It takes three moves, and the toy can check each one.

**Move 1: write down what should grow.** The average reward is a sum over all possible answers. Each reward counts with the probability of its answer.

$$
J(\theta) = \sum_{o} \pi_\theta(o \mid q)\; r(o)
$$

In the toy, $$J = 0.25 \times 2 + 0.75 \times 1 = 1.25$$.

**Move 2: take the slope.** The rewards do not depend on the weights, so only the probabilities change. But a real model has far too many possible answers to list, so the sum must become an average over samples. One rule does it. The slope of $$\log x$$ is $$1/x$$, so by the chain rule $$\nabla_\theta \log \pi_\theta = \nabla_\theta \pi_\theta / \pi_\theta$$. Multiply both sides by $$\pi_\theta$$ and put the result into the sum:

$$
\nabla_\theta J = \sum_{o} r(o)\,\nabla_\theta \pi_\theta(o \mid q) = \sum_{o} \pi_\theta(o \mid q)\; r(o)\,\nabla_\theta \log \pi_\theta(o \mid q)
$$

The right side again weights each answer by its probability. That is what $$\mathbb{E}_{o \sim \pi_\theta}$$ means, so we can sample answers and average. In the toy, the slope for the score of "56" is $$0.25 \times 2 \times 0.75 + 0.75 \times 1 \times (-0.25) = 0.1875$$, the number from above.

**Move 3: subtract the baseline.** The probabilities of all answers always add up to 1. So their slopes add up to 0, and a fixed number $$b$$ adds nothing on average:

$$
\mathbb{E}_{o \sim \pi_\theta}\big[b\,\nabla_\theta \log \pi_\theta(o \mid q)\big] = b \sum_{o} \nabla_\theta \pi_\theta(o \mid q) = b\,\nabla_\theta 1 = 0
$$

Check it for the score of "56": $$0.25 \times 0.75 + 0.75 \times (-0.25) = 0$$. Subtract this line from move 2, and the rule at the top of this section is complete.

Look at what the rule never asks for: the slope of the reward. A program that says "right" or "wrong" has no slope. That is why a program can be the teacher. [The maths page](deepseek-the-maths-of-learning-to-reason.md#rung-12-the-policy-gradient) takes the same moves more slowly, and extends them to an answer of many tokens.

### Why the baseline matters

Run the same four samples with no baseline, $$b = 0$$:

```text
== no baseline (b = 0.00) ==
  sampled 56: reward 2, weight +2.00, push on (56, 54) = (+1.5000, -1.5000)
  sampled 54: reward 1, weight +1.00, push on (56, 54) = (-0.2500, +0.2500)
  sampled 54: reward 1, weight +1.00, push on (56, 54) = (-0.2500, +0.2500)
  sampled 54: reward 1, weight +1.00, push on (56, 54) = (-0.2500, +0.2500)
  average push = (+0.1875, -0.1875)
```

The average is the same, +0.1875. The single samples are not. Without a baseline, every reward above zero says "do this again", so each wrong answer pushes the wrong way, by −0.25. Only the rare right answer, with +1.5, pulls the average back.

With the baseline, every sample pushes the right way, between +0.0625 and +0.5625. The direction is the same on average, and the noise is much smaller. Over all samples of the toy, the standard deviation of one push falls from 0.758 to 0.217, with the baseline fixed at 1.25. That is 3.5 times less. The noise of an average falls with the square root of the number of samples. For equal noise, the run without a baseline needs about 12 times as many.

In a real model the samples never match the true probabilities this neatly, so less noise means faster and safer learning.

One detail is easy to miss. The equation asks for a baseline that does not depend on the sampled answer, and our mean of 1.25 includes each answer's own reward. Here the four samples match the true probabilities exactly, so nothing shows. The script also goes through all 16 possible groups of four, each weighted by its probability:

```text
== all 16 possible groups of four, weighted by their probability ==
  exact gradient of the expected reward, score of 56: +0.187500
  baseline = mean of the whole group:                 +0.140625  (3/4 of the exact value)
  baseline = mean of the other three answers:         +0.187500
```

With the mean of the whole group, the average push has the right direction and three quarters of the exact size. The reason: a share $$1/G$$ of the mean is the answer's own reward, so the subtraction takes that share of the signal away. The other rewards act like a fixed number and take nothing. For a group of $$G$$ answers the factor is $$(G - 1) / G$$ ([worked out on the maths page](deepseek-the-maths-of-learning-to-reason.md#the-mean-contains-the-answer-itself)).

A baseline from the other answers alone, called leave-one-out, gives the exact value. GRPO uses the mean of the whole group. It also divides by the group's spread, which changes the size again: in this toy the average push becomes 0.308, more than the exact 0.1875. So GRPO keeps the direction here, not the size. A badly chosen baseline can also add noise where a good one removes it.

> [!DEFINITION] Advantage
> How much better an action turned out than expected. A positive advantage means "do this more often". A negative one means "do this less often". The expectation that it is compared against is called the **baseline**.

The real numbers are small. R1-Zero samples 16 answers for each question and takes steps with a learning rate of 3e-6 (Nature version, §2.1). The R1 series builds the same rule more slowly, with a run on a small model, in [its background page](/papers/deepseek-r1/background-the-road-to-r1#why-a-baseline-helps).

Language-model assistants of 2022 to 2024 were trained with this rule too. Their reward came from a model that had learned people's preferences, and their algorithm was PPO. The page [How models are trained today](how-models-are-trained-today.md) tells that history. This part starts where DeepSeek changed it.

### Where the baseline came from before: PPO's value model

In our example the baseline was the mean of four rewards. Before GRPO, the standard baseline was a prediction made by a second network.

Picture one answer of 600 tokens that gets a reward of 1 at the end. Which of the 600 tokens deserve the credit? Maybe token 212 was the clever step. Maybe token 540 fixed an error. RL needs some way to give each token its share.

**PPO**, the standard algorithm, answers this with a second network, the **value model**. At every token it predicts the reward that the answer will get in the end. If the prediction jumps up after token 212, token 212 was a good move. The difference between what happened and what the value model expected is the advantage.

The smallest form of this credit is one subtraction:

$$
\delta_t = r_t + V(s_{t+1}) - V(s_t)
$$

This is equation 12 of the PPO paper, with its discount factor $$\gamma$$ set to 1. $$s_t$$ is the unfinished answer just before token $$t$$ is written, and $$s_{t+1}$$ is the answer just after it. $$V(s_t)$$ is the value model's prediction at that point. $$r_t$$ is the reward given at token $$t$$, which is zero everywhere except at the end. $$\delta_t$$ (delta) is the credit of token $$t$$. If the prediction was 0.3 before token 212 and 0.5 after it, that token gets $$0 + 0.5 - 0.3 = +0.2$$.

PPO blends these differences over the tokens that follow, a method called generalised advantage estimation (GAE, Schulman et al., 2015):

$$
\hat{A}_t = \delta_t + \lambda\,\delta_{t+1} + \lambda^2\,\delta_{t+2} + \cdots
$$

$$\hat{A}_t$$ is the advantage of token $$t$$, and $$\lambda$$ (lambda) is a number between 0 and 1 that says how far ahead to look. Take an answer of three tokens with a reward of 1 at the end. The predictions before the tokens are 0.4, 0.3 and 0.5, and after the last token there is nothing left to predict, so $$V = 0$$. The credits are $$0.3 - 0.4 = -0.1$$, then $$0.5 - 0.3 = +0.2$$, then $$1 + 0 - 0.5 = +0.5$$.

With $$\lambda = 1$$, token 1 gets $$-0.1 + 0.2 + 0.5 = 0.6$$. Every prediction in the middle was added once and subtracted once, so they cancel. What stays is the reward minus the first prediction, $$1 - 0.4$$: a reward minus a baseline, as in our toy. With $$\lambda = 0.95$$, the sum is $$-0.1 + 0.19 + 0.451 = 0.541$$, and errors in the middle predictions no longer cancel. So $$\lambda$$ sets how much PPO trusts its value model. The R1 series tells more in [PPO and its critic](/papers/deepseek-r1/part-2-grpo#ppo-and-its-critic).

> [!DEFINITION] PPO and the value model
> Proximal Policy Optimization (Schulman et al., 2017) is the RL algorithm that InstructGPT made standard for language models. It uses a **value model** (also called a critic): a network that predicts, from each unfinished answer, the reward to expect at the end. Its estimates turn one end-of-answer reward into an advantage for every token.

That design works, but for a large language model it is expensive in two ways. DeepSeek said so plainly when they proposed the alternative.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1 · page 13
> [![The DeepSeekMath paragraph explaining that PPO's value function is another model of comparable size and that usually only the last token gets a reward, with those phrases highlighted](/img/deepseek/papers/p4-math-value.png)](/img/deepseek/papers/p4-math-value.png)
>
> **What it says:** the value function is "another model of comparable size as the policy model", which brings "a substantial memory and computational burden". And "usually only the last token is assigned a reward score", which makes a per-token value function hard to train. GRPO instead "uses the average reward of multiple sampled outputs, produced in response to the same question, as the baseline."
>
> **What it means:**
>
> The first cost is memory. A value model for a 7B policy is about another 7B network, with its own gradients and optimizer state. For a 671B model like V3, a value model of the same size is a second 671B network in training. PPO can also use a smaller value model, or share layers with the policy, and then it costs less.
>
> The second cost is quality. The value model must look at half an answer and guess its final score. For a long chain of thought this is close to hopeless. The model may write a wrong line at token 300, notice it at token 900 and fix it. A value model that judged token 300 as "bad" gave a poor guide to the outcome. The Nature version of the R1 paper makes this exact point about long reasoning: early content "may later be revised or contradicted".

<figure class="fig"><svg viewBox="0 0 680 250" role="img" aria-label="PPO keeps a policy, a reference, a reward model and a trained value model. GRPO drops the value model and uses the group of answers as the baseline."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="170.0" y="24.0" text-anchor="middle">PPO: four models</text><text class="t-title" x="510.0" y="24.0" text-anchor="middle">GRPO: three, or two plus rules</text><rect class="box-on" x="30.0" y="44.0" width="135.0" height="52.0" rx="8"/><text class="t-note" x="97.5" y="67.0" text-anchor="middle">policy</text><text class="t-muted" x="97.5" y="84.0" text-anchor="middle">trained</text><rect class="box" x="180.0" y="44.0" width="135.0" height="52.0" rx="8"/><text class="t-note" x="247.5" y="67.0" text-anchor="middle">reference</text><text class="t-muted" x="247.5" y="84.0" text-anchor="middle">frozen</text><rect class="box" x="30.0" y="110.0" width="135.0" height="52.0" rx="8"/><text class="t-note" x="97.5" y="133.0" text-anchor="middle">reward model</text><text class="t-muted" x="97.5" y="150.0" text-anchor="middle">frozen</text><rect class="box-on" x="180.0" y="110.0" width="135.0" height="52.0" rx="8"/><text class="t-note" x="247.5" y="133.0" text-anchor="middle">value model</text><text class="t-muted" x="247.5" y="150.0" text-anchor="middle">trained, same size</text><rect class="box-on" x="365.0" y="44.0" width="135.0" height="52.0" rx="8"/><text class="t-note" x="432.5" y="67.0" text-anchor="middle">policy</text><text class="t-muted" x="432.5" y="84.0" text-anchor="middle">trained</text><rect class="box" x="515.0" y="44.0" width="135.0" height="52.0" rx="8"/><text class="t-note" x="582.5" y="67.0" text-anchor="middle">reference</text><text class="t-muted" x="582.5" y="84.0" text-anchor="middle">frozen</text><rect class="box" x="365.0" y="110.0" width="285.0" height="52.0" rx="8"/><text class="t-note" x="507.5" y="133.0" text-anchor="middle">reward: model or rules</text><text class="t-muted" x="507.5" y="150.0" text-anchor="middle">R1: answer checker + format check</text><line class="edge-dim" x1="340.0" y1="12" x2="340.0" y2="250"/><text class="t-muted" x="30.0" y="190.0" text-anchor="start">Advantage of each token comes from the</text><text class="t-muted" x="30.0" y="207.0" text-anchor="start">value model (GAE). The value model must</text><text class="t-muted" x="30.0" y="224.0" text-anchor="start">guess the final reward from a half answer.</text><text class="t-muted" x="365.0" y="190.0" text-anchor="start">Advantage of each answer comes from its</text><text class="t-muted" x="365.0" y="207.0" text-anchor="start">group: sample G answers to one question,</text><text class="t-muted" x="365.0" y="224.0" text-anchor="start">compare each reward with the group mean.</text></svg><figcaption>PPO trains two large networks, the policy and a value model of about the same size. GRPO keeps only the trained policy, a frozen reference copy, and a reward, which can be a set of rules.</figcaption></figure>

## GRPO: let the group be the baseline

Think of a golf course. A score of 5 on a hole means nothing by itself. On a short, flat hole it is a bad score. On a long hole into the wind, where most players took 6, it is a good one. You do not need a model of the hole to judge the 5. You need the scores of the other players on the same hole, on the same day.

GRPO uses the same idea. For one question, it samples a group of answers from the current model. It scores all of them. Each answer is then judged against the others: better than the group's average is good, worse is bad. The group's average replaces the value model.

> [!DEFINITION] GRPO
> Group Relative Policy Optimization, from the DeepSeekMath paper (February 2024). For each question it samples $$G$$ answers and scores them. Each answer's distance from the group mean, divided by the group's standard deviation, becomes the advantage of every token in that answer. It has no value model.

The R1 series reads this section of the paper term by term in [Part 2, GRPO](/papers/deepseek-r1/part-2-grpo#group-relative-policy-optimization).

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1 · page 13
> [![Figure 4 of DeepSeekMath: PPO passes the policy's output through a reference model, a reward model and a trained value model into GAE; GRPO samples outputs o1 to oG, scores them with a reward model, and a group computation gives advantages A1 to AG](/img/deepseek/papers/p4-math-figure.png)](/img/deepseek/papers/p4-math-figure.png)
>
> **What it says:** "GRPO foregoes the value model, instead estimating the baseline from group scores, significantly reducing training resources."
>
> **What it means:**
>
> Compare the two rows. In the top row, one output $$o$$ goes to three models. The value model's output $$v$$ joins the reward inside **GAE** (generalised advantage estimation, PPO's way of spreading credit over tokens). The value model is yellow, so it is trained alongside the policy.
>
> In the bottom row, the policy writes $$G$$ outputs for the same question $$q$$. The reward model gives $$G$$ numbers. A small "Group Computation" box turns them into $$G$$ advantages. Only one yellow box is left.
>
> The price is more sampling: $$G$$ answers per question instead of one. DeepSeekMath used 64 per question. R1-Zero used 16.

### The advantage, by hand

The idea in one sentence: ask how far each answer sits from the group's average, measured in units of the group's typical spread.

As an equation, the advantage of answer $$i$$ is its reward, minus the group's mean reward, divided by the group's standard deviation:

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \ldots, r_G)}{\operatorname{std}(r_1, \ldots, r_G)}
$$

Read it left to right. $$\hat{A}_i$$ is the advantage of answer $$i$$. $$r_i$$ is its reward. The mean is the group's average reward, so the top of the fraction says "how much better than the group". The standard deviation is the typical spread of rewards in the group.

DeepSeekMath gives this formula in its §4.1.2, and the Nature version of R1 repeats it as equation 3. The subtraction is the baseline from above, so it has a derivation. The division is a design choice. It puts every group on the same scale, whether its rewards spread over 0 to 1 or 0 to 10. V3.2 later [dropped it](deepseek-distilling-r1-its-cost-and-what-came-after.md#four-changes-that-keep-big-rl-stable).

In outcome-only RL, every token of answer $$i$$ gets the same $$\hat{A}_i$$.

Now a group of four. The question is "What is 7 x 8?". The reward follows R1-Zero. The exact rules are ours: the paper does not print its checker.

An answer gets 1 point if the boxed answer is right. It gets 1 more point if the reasoning sits inside think tags and the answer inside answer tags. Here are four sampled answers and their scores.

<figure class="fig"><svg viewBox="0 0 680 300" role="img" aria-label="Four answers to 7 x 8 get rewards 2, 1, 1, 0 and advantages +1.414, 0, 0, -1.414."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Question: What is 7 x 8? Four sampled answers, scored by rules</text><text class="t-tick" x="250.0" y="52.0" text-anchor="middle">accuracy</text><text class="t-tick" x="330.0" y="52.0" text-anchor="middle">format</text><text class="t-tick" x="410.0" y="52.0" text-anchor="middle">reward</text><text class="t-tick" x="560.0" y="52.0" text-anchor="middle">advantage</text><rect class="box-1" x="20.0" y="64.0" width="190.0" height="36.0" rx="6"/><text class="t-note" x="32.0" y="87.0" text-anchor="start">o1</text><text class="t-muted" x="62.0" y="87.0" text-anchor="start">think tags, boxed 56</text><text class="t-val" x="250.0" y="87.0" text-anchor="middle">1</text><text class="t-muted" x="290.0" y="87.0" text-anchor="middle">+</text><text class="t-val" x="330.0" y="87.0" text-anchor="middle">1</text><text class="t-muted" x="370.0" y="87.0" text-anchor="middle">=</text><text class="t-val" x="410.0" y="87.0" text-anchor="middle">2</text><path class="s1" d="M560,72H612.5684624950369Q616.5684624950369,72 616.5684624950369,76V88Q616.5684624950369,92 612.5684624950369,92H560Z"/><text class="t-s1" x="622.6" y="87.0" text-anchor="start">+1.414</text><rect class="box" x="20.0" y="110.0" width="190.0" height="36.0" rx="6"/><text class="t-note" x="32.0" y="133.0" text-anchor="start">o2</text><text class="t-muted" x="62.0" y="133.0" text-anchor="start">think tags, boxed 54</text><text class="t-val" x="250.0" y="133.0" text-anchor="middle">0</text><text class="t-muted" x="290.0" y="133.0" text-anchor="middle">+</text><text class="t-val" x="330.0" y="133.0" text-anchor="middle">1</text><text class="t-muted" x="370.0" y="133.0" text-anchor="middle">=</text><text class="t-val" x="410.0" y="133.0" text-anchor="middle">1</text><text class="t-muted" x="566.0" y="133.0" text-anchor="start">0.000</text><rect class="box" x="20.0" y="156.0" width="190.0" height="36.0" rx="6"/><text class="t-note" x="32.0" y="179.0" text-anchor="start">o3</text><text class="t-muted" x="62.0" y="179.0" text-anchor="start">think tags, boxed 63</text><text class="t-val" x="250.0" y="179.0" text-anchor="middle">0</text><text class="t-muted" x="290.0" y="179.0" text-anchor="middle">+</text><text class="t-val" x="330.0" y="179.0" text-anchor="middle">1</text><text class="t-muted" x="370.0" y="179.0" text-anchor="middle">=</text><text class="t-val" x="410.0" y="179.0" text-anchor="middle">1</text><text class="t-muted" x="566.0" y="179.0" text-anchor="start">0.000</text><rect class="box-2" x="20.0" y="202.0" width="190.0" height="36.0" rx="6"/><text class="t-note" x="32.0" y="225.0" text-anchor="start">o4</text><text class="t-muted" x="62.0" y="225.0" text-anchor="start">"The answer is 56."</text><text class="t-val" x="250.0" y="225.0" text-anchor="middle">0</text><text class="t-muted" x="290.0" y="225.0" text-anchor="middle">+</text><text class="t-val" x="330.0" y="225.0" text-anchor="middle">0</text><text class="t-muted" x="370.0" y="225.0" text-anchor="middle">=</text><text class="t-val" x="410.0" y="225.0" text-anchor="middle">0</text><path class="s2" d="M503.43153750496305,210H556.0Q560.0,210 560.0,214V226Q560.0,230 556.0,230H503.43153750496305Z" transform="rotate(180 531.7157687524815 220)"/><text class="t-bad" x="497.4" y="225.0" text-anchor="end">-1.414</text><line class="axis" x1="560" y1="60" x2="560" y2="244"/><text class="t-note" x="20.0" y="270.0" text-anchor="start">mean = 1, std = 0.707 (divide by G = 4).  A = (reward - mean) / std</text><text class="t-muted" x="20.0" y="290.0" text-anchor="start">o4 holds the right number but gets the lowest score: no box, no tags, nothing a rule can check.</text></svg><figcaption>Our group of four. The rewards are 2, 1, 1 and 0, so the mean is 1. The right, well-formatted answer gets a positive advantage, the two wrong ones get zero, and the unformatted one gets a negative advantage.</figcaption></figure>

Check it with a pencil. The mean is $$(2 + 1 + 1 + 0) / 4 = 1$$. The squared distances from the mean are 1, 0, 0 and 1, which average to 0.5. The standard deviation is $$\sqrt{0.5} = 0.707$$. So answer 1 gets $$(2 - 1) / 0.707 = +1.414$$ and answer 4 gets $$-1.414$$. Answers 2 and 3 sit exactly at the mean and get 0.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p10_advantage"></div><figcaption>The same group as a landscape: four rewards, and a flat sheet at their mean. Bars above the sheet get a positive advantage, bars below it a negative one. Press “1, 1, 1, 1” and every push is gone. Or change one reward and watch the sheet move, and all four advantages with it.</figcaption></figure>

<figure class="fig sketch"><svg viewBox="0 0 600 426" role="img" aria-label="A number line of rewards from 0 to 2. Answer 4 is at 0, answers 2 and 3 are at 1, answer 1 is at 2. The mean is 1 and the spread is 0.707. Answer 1 is one point above the mean, so its advantage is plus 1.414. Answer 4 is one point below, so its advantage is minus 1.414."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">four rewards on one line</text><path class="sk-l0 sk-thick" d="M59 189.4 C156.9 191.7, 252.1 191.5, 539.3 189.4 M59.7 189.9 C227.3 192.5, 395.8 192.5, 540 189.7"/><path class="sk-l0" d="M90.9 181.9 C89.5 183.2, 91.8 188.2, 89.6 201.3 M89.8 179 C90.3 186.9, 89.4 195.9, 90.4 198.9"/><text class="sk-t sk-b" x="90" y="228" font-size="21" text-anchor="middle">0</text><path class="sk-l0" d="M299.7 180.7 C301.4 182.3, 299 188.5, 300.9 199.5 M300.2 180.4 C299.9 187.1, 300.8 195.9, 300.9 200.9"/><text class="sk-t sk-b" x="300" y="228" font-size="21" text-anchor="middle">1</text><path class="sk-l0" d="M508.4 179.6 C508.9 185.8, 510.6 188.8, 507.9 202.1 M510.6 179.6 C509.5 183.3, 510 187.9, 509.1 200.6"/><text class="sk-t sk-b" x="510" y="228" font-size="21" text-anchor="middle">2</text><text class="sk-t sk-cq" x="60" y="254" font-size="19.5" text-anchor="start">reward</text><circle class="sk-fbad" cx="90" cy="160" r="22"/><path class="sk-lbad" d="M83.2 139.2 C86.9 137.1, 92.1 136.9, 96 138.2 C100 139.6, 104.3 142.9, 106.9 147.2 C109.5 151.5, 111.7 159, 111.4 164.2 C111.1 169.3, 108.2 174.7, 104.9 178 C101.6 181.4, 96.3 184.1, 91.8 184.1 C87.3 184, 81.6 180.8, 78 177.7 C74.3 174.7, 70.9 170.5, 70 165.8 C69.1 161.1, 69.6 154.5, 72.7 149.7 C75.7 145, 84.9 139.3, 88.4 137.5 C91.9 135.6, 93.8 138.1, 93.8 138.6 M85.1 136.6 C89.2 135, 94.6 135.8, 98.9 138.5 C103.1 141.2, 108.7 147.7, 110.5 152.6 C112.3 157.5, 111 163.5, 109.5 168 C108 172.5, 105.1 176.8, 101.5 179.5 C97.9 182.2, 92.3 185, 88 184.2 C83.7 183.4, 78.7 178.9, 75.8 174.8 C72.9 170.8, 70.6 164.6, 70.6 159.9 C70.5 155.2, 72.8 150.5, 75.4 146.7 C77.9 143, 84.2 138.9, 85.9 137.5 C87.6 136.2, 85.8 138.3, 85.7 138.4"/><text class="sk-t sk-b" x="90" y="166.8" font-size="20" text-anchor="middle">o4</text><circle class="sk-f0" cx="300" cy="160" r="22"/><path class="sk-l0" d="M308.3 141.7 C312.5 143.2, 317.2 146.4, 319.1 150.4 C320.9 154.3, 320.8 161.3, 319.6 165.6 C318.5 169.9, 315.7 173.6, 312.2 176.1 C308.7 178.7, 302.8 181.3, 298.5 181.1 C294.2 180.9, 289.4 178, 286.2 174.9 C283 171.7, 279.8 166.6, 279.2 162 C278.7 157.4, 280.5 150.9, 282.9 147.2 C285.4 143.4, 289.1 140.3, 293.9 139.6 C298.7 138.9, 308.4 142.2, 311.6 143.1 C314.7 144, 313.3 145, 313 145.1 M293.9 140.4 C298 138.7, 303.9 137.7, 307.8 139.4 C311.8 141, 315.6 146.7, 317.7 150.5 C319.9 154.3, 321.6 158.3, 320.8 162.3 C320.1 166.3, 316.5 171.4, 313.4 174.5 C310.2 177.7, 305.9 181, 301.7 181.1 C297.5 181.1, 292 178.1, 288.3 175 C284.5 171.9, 280.2 166.5, 279.1 162.5 C278 158.6, 279.2 154.9, 281.6 151.3 C284 147.6, 291.6 142.2, 293.6 140.5 C295.6 138.8, 293.7 140.7, 293.8 141.1"/><text class="sk-t sk-b" x="300" y="166.8" font-size="20" text-anchor="middle">o2</text><circle class="sk-f0" cx="300" cy="110" r="22"/><path class="sk-l0" d="M303.4 90 C307.8 90.5, 313.6 93.6, 316.5 96.6 C319.3 99.7, 320.6 104, 320.5 108.3 C320.4 112.7, 318.7 118.9, 315.9 122.6 C313.1 126.2, 307.8 129.5, 303.6 130.3 C299.4 131.1, 294.7 129.6, 290.8 127.6 C286.8 125.5, 281.6 122.4, 279.8 118.3 C278 114.1, 278.5 106.8, 280 102.6 C281.6 98.4, 284.8 95.2, 289.1 93.1 C293.4 91.1, 302.7 90.8, 305.8 90.5 C308.8 90.1, 307.4 91, 307.3 91.1 M289.7 92.4 C293.1 89.9, 299.2 87.7, 303.3 88.6 C307.4 89.5, 311.4 94.1, 314.4 97.7 C317.5 101.4, 321.5 106, 321.5 110.5 C321.6 114.9, 318.1 121.2, 314.8 124.4 C311.6 127.6, 306.1 128.8, 302.1 129.7 C298.2 130.6, 294.6 131.5, 291.1 129.7 C287.7 127.8, 283.1 123.2, 281.5 118.5 C279.9 113.7, 280.5 105.8, 281.7 101.3 C282.8 96.9, 287 93.3, 288.2 91.7 C289.4 90.2, 288 91.8, 288.7 92"/><text class="sk-t sk-b" x="300" y="116.8" font-size="20" text-anchor="middle">o3</text><circle class="sk-f3" cx="510" cy="160" r="22"/><path class="sk-l3" d="M506.1 139.9 C510 139.2, 516.5 139.5, 520.4 141.7 C524.4 143.9, 528.5 148.9, 529.8 153.2 C531.1 157.6, 529.8 163.8, 528.2 167.9 C526.7 172, 524.2 175.6, 520.5 177.8 C516.8 180, 510.5 181.6, 506.1 181 C501.7 180.4, 497 177.8, 494.1 174 C491.2 170.3, 488.5 163.3, 488.7 158.6 C488.9 154, 492 149.1, 495.1 146 C498.3 142.8, 505.3 140.9, 507.6 139.7 C510 138.5, 509.5 138.7, 509.5 138.8 M517.2 141.7 C520.7 142.9, 524.9 146, 527.2 150.1 C529.5 154.2, 531.5 162.1, 530.9 166.4 C530.3 170.7, 527.1 173.5, 523.7 176 C520.2 178.4, 514.9 181, 510 181.1 C505.1 181.2, 497.7 179.6, 494.5 176.6 C491.2 173.6, 491.2 167.8, 490.8 163.2 C490.3 158.5, 489.7 152.9, 491.8 148.7 C493.9 144.6, 499 139.8, 503.4 138.4 C507.7 136.9, 515.4 139.9, 517.9 140.2 C520.4 140.5, 518.5 139.7, 518.3 140.2"/><text class="sk-t sk-b" x="510" y="166.8" font-size="20" text-anchor="middle">o1</text><path class="sk-l2 sk-thick" d="M300.9 60.3 C299 68, 299.4 68.7, 300.1 86.1 M300.3 62 C300.8 69.3, 299.4 75.7, 299.2 83.2"/><text class="sk-t sk-c2 sk-b" x="300" y="56" font-size="20" text-anchor="middle">mean = 1</text><path class="sk-l3" d="M330.2 91.9 C345 92.7, 389.6 90.6, 417.6 96.7 C445.6 102.8, 485 123.2, 498.3 128.5 M329.2 91 C344 91.6, 389.1 89.3, 417.2 95.3 C445.3 101.3, 484.5 121.7, 497.8 126.9"/><path class="sk-l3" d="M497.4 128.2 C494.8 127.6, 492.2 127, 484.5 126.4 M498.4 128.2 C493.1 127.5, 488.4 127.2, 485.1 127.3"/><path class="sk-l3" d="M498.6 127.7 C497.1 125.2, 495.9 122.8, 492.7 116.5 M497.7 127.9 C496.3 123.3, 494.2 118.6, 493.1 116.3"/><text class="sk-t sk-c3" x="418" y="88" font-size="19.5" text-anchor="middle">1 above</text><path class="sk-lbad" d="M269.9 92.1 C255.4 93, 210.4 91.1, 182.3 97.2 C154.2 103.3, 114.6 123.4, 101.1 128.6 M268.7 91.4 C254.6 92, 211.6 90.1, 184 96 C156.3 102, 116.6 122, 102.9 127.2"/><path class="sk-lbad" d="M101.7 128.5 C102.8 126.1, 103.6 123, 106.4 116.8 M102 128.1 C103 125, 104.6 122.5, 106.9 116.1"/><path class="sk-lbad" d="M101.2 128.1 C105.1 127.9, 107.3 127.4, 114.7 127 M102.1 127.8 C104.9 127.5, 108.4 127.2, 114.9 126.9"/><text class="sk-t sk-cbad" x="182" y="88" font-size="19.5" text-anchor="middle">1 below</text><text class="sk-t" x="300" y="272" font-size="20" text-anchor="middle">divide by the spread, 0.707</text><path class="sk-fbad" d="M52 296L258 296Q270 296 270 308L270 368Q270 380 258 380L52 380Q40 380 40 368L40 308Q40 296 52 296Z"/><path class="sk-lbad sk-hatch" d="M43.3 298.7 C43.3 298.7, 43.3 298.7, 43.3 298.7 M43.3 298.7 C43.3 298.7, 43.3 298.7, 43.3 298.7 M44.5 312.9 C46.4 309, 52 300.6, 53.9 300.3 M43.1 312.6 C46.2 310.3, 48.7 307.3, 54.8 298.4 M41.5 326 C50.1 314.8, 59.6 308.5, 67.4 299.3 M43 327.3 C50.4 315.7, 60 306, 67.2 298.4 M44.6 341.4 C50.9 330.6, 58.1 324.8, 79 301 M42.9 340.4 C56.2 326, 68.7 311.5, 79.6 298.7 M43.1 353.4 C58.4 333.6, 78.8 314.6, 89.4 300.4 M43.3 353.3 C60 335.5, 76.9 314.9, 90.7 298.6 M43.2 368.8 C65.1 341.6, 86.2 319, 104.9 299.6 M42.7 368 C60.1 346.5, 77.3 327.1, 102.4 298.3 M45.5 376.9 C70.1 353.4, 91 328.7, 113.8 299.1 M46.8 378.6 C69.1 351.9, 90.3 325.9, 113.9 299 M58 378.4 C72 360.5, 90.5 338.8, 127.4 297.3 M57 378.8 C74.8 358.8, 90.7 338, 126.5 299.4 M71.3 376.5 C87.4 355.6, 107.9 336.9, 140.4 298.8 M70.8 377.4 C88.6 355.7, 106 336.1, 138.4 299.7 M82.3 377.1 C106 351.5, 125.5 327.7, 149.9 301 M81.1 378.1 C105.1 351.1, 125.7 327.6, 149.4 298.2 M92.8 376.5 C115 356.6, 131.1 333.2, 162.4 298.3 M95.2 378.2 C113.2 356.3, 129.7 335.2, 161.5 298.1 M104.5 377.9 C122.6 362.2, 133.9 344.6, 175.5 298 M106 377.4 C120.4 360.9, 134.3 344.9, 174.1 298.3 M117.1 377.4 C139.9 349.2, 164.7 319.9, 185.1 298.2 M118.7 377.8 C137.3 355.9, 154.2 334.7, 184.8 300.2 M129.9 377.5 C152.6 352.4, 171.5 324.1, 200 301.2 M129 378.1 C153 349.5, 178 320.2, 197.9 299.6 M141.6 377.2 C169.4 347.3, 194.7 315, 210.7 298.7 M140.7 378.1 C163.7 354.2, 183.9 330.5, 209.4 298 M151.6 376.4 C170.9 358.8, 186.4 342.2, 222.3 299.1 M153.8 376.7 C168.7 361.8, 181.9 345.1, 221.2 298.4 M167.5 375.6 C185.4 357, 204.5 332.2, 234.4 299.8 M166.2 377.4 C182 359.4, 199.7 338.8, 234.3 299.1 M176.9 379.8 C196.3 350.9, 220.5 327.5, 245.5 299.7 M176.5 379 C199.5 350.1, 225 323.2, 245.3 298 M188.7 376.5 C210.9 352.1, 234.2 329, 259.3 298.8 M188.1 376.9 C204.3 360.4, 219.7 341.2, 258.4 299.3 M201.9 378.8 C222.1 353, 241.7 327.8, 267.6 299.9 M200.3 378.4 C220.9 352.1, 243.5 328.2, 268.3 300.8 M211.5 376.8 C232.9 351.8, 256 328, 267.1 312.9 M212.9 378.6 C229.2 359.3, 245.7 342.1, 268.6 314.3 M224.4 377.2 C235 366.5, 240.7 358.1, 267.9 327.2 M226.3 377 C235.8 364.5, 246.8 354, 267.1 327.7 M236.8 375.3 C249.5 365.6, 258.6 352.9, 267.2 343.9 M237.4 376.3 C246 366.2, 253.6 357.1, 266.6 342.3 M250 376.6 C254.2 370.5, 256.5 365.5, 266 355.7 M248.6 378.7 C252.8 372.5, 256.9 368.9, 266.7 355.9 M259.6 378.6 C261.5 376.3, 263.3 373.2, 267.9 368.6 M261.2 377.7 C262.9 374.8, 265.7 371.7, 267.5 369.1"/><path class="sk-lbad" d="M51.7 294.2 C93.9 293.2, 133.6 294.6, 259.7 297 M51.1 296.1 C112.1 296.9, 171.9 295.8, 258.6 295.3 M258 296 C264.3 295.3, 269.7 301.4, 267.9 306.6 M258.3 297.3 C266 297.8, 268.1 301, 267.8 308 M270.5 306 C271.1 329.7, 269.9 355.5, 270 369.7 M269.8 308.7 C269.1 325.7, 268.9 344.7, 270.6 368.7 M270 368 C270 376.1, 266.7 379.6, 258.7 381.5 M269.1 370.1 C271.4 375.3, 267.9 381.3, 260.4 381.8 M259.6 380.3 C188.8 380.5, 118 378.2, 53.9 380.3 M258.1 380.7 C176 377.6, 94.9 379.1, 52.9 379.7 M52 380 C45.4 381.6, 41.6 375.6, 41.4 367.2 M50 379.4 C46.3 379.6, 38.8 373.8, 39.6 366.8 M41.1 366.6 C38.9 348.8, 40.1 330.3, 42.1 308.5 M39.9 368.2 C40.4 348.8, 39.5 329, 40.1 307.1 M40 308 C38.5 301.8, 43.3 296.9, 50.6 298.1 M38.9 307 C39.2 300.6, 43 293.7, 53.5 296.6 M52 296 C52 296, 52 296, 52 296 M52 296 C52 296, 52 296, 52 296"/><text class="sk-t sk-b" x="155" y="331.4" font-size="22" text-anchor="middle">o4: −1.414</text><text class="sk-t sk-cq" x="155" y="359.6" font-size="19.5" text-anchor="middle">make it less likely</text><path class="sk-f3" d="M342 296L548 296Q560 296 560 308L560 368Q560 380 548 380L342 380Q330 380 330 368L330 308Q330 296 342 296Z"/><path class="sk-l3 sk-hatch" d="M333.1 298.9 C333.1 298.9, 333.1 298.9, 333.1 298.9 M333.1 298.9 C333.1 298.9, 333.1 298.9, 333.1 298.9 M331 311.8 C334.8 306.8, 341.2 303.1, 347.1 297.4 M333.7 313.4 C337.4 307.6, 341.4 302.9, 345 298.2 M332.2 324.8 C337.7 319.2, 341.8 314.5, 358.6 299.7 M333 325.5 C340.2 316.7, 349.7 307.1, 357.3 299.8 M332.6 341.9 C347.4 324.1, 356.3 310.4, 369.1 297.5 M332.5 340.4 C343.4 329.7, 353.7 316.1, 368.8 298.1 M331.1 355.8 C349.7 336.8, 362.2 315.9, 380.9 297.3 M332.5 353.5 C347.2 340.8, 358.3 326, 379.9 299.6 M333.2 367.4 C354.3 346.1, 373.4 323.3, 393.6 300.9 M333.6 367.5 C352.8 346.3, 369.6 325.8, 392.3 299.9 M337.3 376.8 C357 354.4, 377.3 330.2, 402.8 297.5 M336.6 377.6 C359.4 350.4, 383 324.3, 403.9 297.9 M349.9 377.3 C364.2 360.2, 378.3 342.1, 415 297.9 M349.5 377 C362.8 359.3, 378.2 340.8, 417.1 298.2 M360.2 378.4 C374.1 361.9, 388.3 346.4, 429.1 299.9 M359.6 377.1 C377.6 358.6, 394.6 338.1, 429.2 298.9 M370.3 376.6 C388.5 363.2, 402.3 344.6, 439.9 297.6 M371.1 378.6 C388.5 359.3, 404.2 341.4, 441 300 M382.7 378.4 C406 349.3, 433.2 323.7, 452.4 298.6 M383.6 377.8 C402.8 358, 419.9 336.5, 451.2 299.6 M395.2 378.8 C424.2 350.6, 445.7 318.9, 462.9 298.7 M396.9 376.5 C413.8 358, 432.3 337.1, 464.2 299.2 M409.3 379 C424.9 352.7, 445.7 330.5, 476.1 299.3 M407.4 377.1 C423 362.6, 437.2 346, 477.1 299 M421.6 378.3 C441 356.2, 458.8 333.6, 488.8 298.6 M418.5 378.7 C447.6 345.7, 472.7 315.3, 487.3 297.6 M430.8 378.7 C458.1 347.5, 484.8 317.6, 498.1 299.9 M432.1 378.8 C448.9 360.1, 465.7 340.7, 499 300 M443.8 376.3 C469.6 348, 491.6 322.5, 513.1 299.9 M443.9 378.6 C464.3 354.9, 485.2 329.7, 511.7 299.2 M456.5 379 C475.8 357.2, 495.8 330.3, 521.7 301.1 M455 377.3 C477 352.1, 500.8 327.3, 524.9 298.6 M466.8 376.8 C483.3 359.7, 498.7 343.7, 536.6 299.4 M468.4 378.2 C482.6 361, 496.4 344.5, 536.3 298.5 M479.8 375.6 C493.6 356.5, 513.2 337.5, 547.8 298 M480.4 377.6 C503.5 349.6, 528.3 322.5, 547.5 299 M490 376 C514.8 348.9, 537.3 323.4, 559.8 299.4 M490 376.9 C510.7 353.9, 531.5 329.4, 557 300.7 M502.1 378.3 C523.4 354.8, 542.7 330.3, 557.9 315.5 M504.2 377.8 C523.8 353.4, 546 330.6, 557.6 314.4 M514.3 377.6 C527.7 362.7, 541.4 350.4, 555.9 327.5 M515.5 378 C530.5 360.5, 544.1 344.7, 558.5 328.9 M526 377.9 C539.2 363.2, 551.3 353.3, 557.1 343.7 M526.9 377.7 C536.6 367.1, 545 357.9, 557.2 341.4 M537.6 379.3 C546.2 368.9, 554.1 363.4, 557.5 354.5 M539.4 377.9 C541.9 372, 547.1 368.2, 558 356.8 M551.2 377.1 C553.1 374.3, 553.8 374.3, 557.5 369.5 M551.6 376.9 C553.3 374.8, 556.3 371.6, 558.1 370"/><path class="sk-l3" d="M343.4 296.1 C383.2 299.3, 426.4 299, 548.2 297.8 M341.8 296.6 C411.7 294.4, 479.7 294.2, 547.5 296.8 M548 296 C555.3 294.3, 560.3 299.4, 558.6 309 M546.6 296.8 C553.8 296.3, 559.7 298, 558.7 306.4 M561.1 307.2 C561.5 323, 561.8 339.3, 561.2 369.6 M559.5 309.1 C560.3 322, 560.5 335, 560.1 368.9 M560 368 C559.6 377.3, 555.8 379.6, 548.9 380.9 M558.8 365.9 C561.1 378.5, 557.2 379.4, 549.8 380.4 M546.8 381.8 C467.6 379.4, 385.9 379.5, 343.9 381.2 M547 380.7 C493.4 379.5, 437.8 379.4, 341.2 379.9 M342 380 C332.1 382.1, 331.5 376.7, 329.1 366.1 M342.3 379.6 C332.1 378, 330.7 378.5, 332.4 367.1 M329.1 369 C328.8 354.1, 328 338.8, 328.4 309.5 M329.1 367.2 C330.2 346.2, 329.1 326.3, 329.2 308.8 M330 308 C329.4 298.5, 335.3 294, 344.1 297.5 M329.7 310 C328.9 298.2, 334.7 294, 340.3 297.1 M342 296 C342 296, 342 296, 342 296 M342 296 C342 296, 342 296, 342 296"/><text class="sk-t sk-b" x="445" y="331.4" font-size="22" text-anchor="middle">o1: +1.414</text><text class="sk-t sk-cq" x="445" y="359.6" font-size="19.5" text-anchor="middle">make it more likely</text><text class="sk-t sk-cq" x="300" y="410" font-size="19.5" text-anchor="middle">o2 and o3 sit on the mean: 0</text></svg><figcaption>In short: the best answer sits one point above the group mean and the worst one point below. Divide by the spread, 0.707, and the advantages are +1.414 and −1.414.</figcaption></figure>

Answer 4 holds the right number, 56, and still gets the worst score. It wrote no box and no tags, so no rule can check it. This is not a bug in the toy. A rule-based reward pays only for answers it can verify, and the model learns that format quickly.

Here is the same computation in code, two ways. Method 1 is plain Python for one group. Method 2 is PyTorch for a whole batch of groups at once, which is how a real trainer does it.

```python
def advantages_scratch(r, eps=1e-6):
    """Method 1: plain Python. Population std (divide by G), as in the formula's usual reading."""
    G = len(r)
    mean = sum(r) / G
    std = math.sqrt(sum((x - mean) ** 2 for x in r) / G)
    return mean, std, [(x - mean) / (std + eps) for x in r]

def advantages_torch(R, eps=1e-6, unbiased=False):
    """Method 2: a whole batch of groups at once. R has shape (B, G): B questions, G answers each."""
    mean = R.mean(dim=1, keepdim=True)                       # (B, 1)
    std = R.std(dim=1, keepdim=True, unbiased=unbiased)      # (B, 1)
    return (R - mean) / (std + eps)                          # (B, G)
```

The output of `part4_grpo.py` (CPU, PyTorch, a few seconds):

```text
Method 1 (from scratch): rewards [2.0, 1.0, 1.0, 0.0]  mean 1.0000  std 0.7071
  advantages: +1.4142, +0.0000, +0.0000, -1.4142
Method 2 (torch, batch of 4 groups), first row: +1.4142, +0.0000, +0.0000, -1.4142
max |Method 1 - Method 2| = 5.08e-08
```

The small `eps` stops a division by zero. When does that happen? When every answer in the group gets the same reward. The script runs three more groups to show what the advantage does in each case:

```text
our group [2,1,1,0]      -> +1.414, +0.000, +0.000, -1.414
one right [1,0,0,0]      -> +1.732, -0.577, -0.577, -0.577
three right [1,1,1,0]    -> +0.577, +0.577, +0.577, -1.732
all right [1,1,1,1]      -> +0.000, +0.000, +0.000, +0.000
```

Look at the second and third rows. When one answer in four is right, that rare success gets a big push, +1.732. When three are right, the one failure gets a big push down. The method spends its effort on the surprise.

The last row is the important limit: a group where every answer gets the same reward has zero advantage everywhere. The reward then gives no push in this step. Only the small KL term, which the next page adds, still acts. Questions must be hard enough that the model sometimes fails, and within reach often enough that it sometimes succeeds.

> [!WARNING] Which standard deviation?
> The formula says "std" but does not say whether it divides by $$G$$ or by $$G - 1$$. PyTorch's default divides by $$G - 1$$. With it, our group gets ±1.2247 instead of ±1.4142. The direction is the same, but the step size changes. Check this when you compare two GRPO implementations.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.2 · page 14
> [![The KL estimator equation (4) with which is guaranteed to be positive highlighted, then section 4.1.2 Outcome Supervision RL with GRPO with normalized by subtracting the group average and dividing by the group standard deviation highlighted](/img/deepseek/papers/p4-math-adv.png)](/img/deepseek/papers/p4-math-adv.png)
>
> **What it says:** the rewards "are normalized by subtracting the group average and dividing by the group standard deviation", and outcome supervision "sets the advantages" of all tokens in the output to that normalised reward. Above it, the KL term uses an "unbiased estimator", "which is guaranteed to be positive."
>
> **What it means:**
>
> The second paragraph is our pencil computation, in the paper's notation. Note the words "of all tokens". With an outcome reward, GRPO gives up on judging individual tokens. Every token of a good answer gets the same positive weight, even the useless ones. Over thousands of questions, tokens that often appear in good answers rise, and tokens that often appear in bad ones fall. Credit gets sorted out by averaging, not by a value model.
>
> The paper also tried process supervision, with a reward at the end of each reasoning step. R1 later dropped that idea. The reasons are in the section [What did not work](deepseek-r1-zero-and-the-four-stages-of-r1.md#what-did-not-work).

The real numbers: DeepSeekMath sampled 64 answers for each question (its §4.2), and R1-Zero sampled 16 (Nature version, §2.1).

## Rewards a program can check

Every RL method depends on its reward. For a chat assistant, the reward is usually a **reward model**: a network trained on people's choices between two answers. It can judge anything, but it can also be fooled.

> [!DEFINITION] Reward hacking
> When a policy finds answers that score high with the reward but are not what the reward was meant to measure. A reward model that likes confident, long answers can be "hacked" by answers that are confident and long, but wrong.

For maths and code there is a better judge: a program. A maths answer can be compared with the known answer. Code can be run against tests. Such a reward is much harder to talk into a high score. This approach is now often called RL with verifiable rewards.

> [!DEFINITION] Rule-based (verifiable) reward
> A reward computed by fixed code instead of a learned network: an answer matcher, a compiler with test cases, a format checker. It gives the same verdict every time, and a confident style does not move it. It is only as good as its rule or its test cases.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, arXiv v1 · §2.2.2 · page 6
> [![The Reward Modeling section of R1 v1: a rule-based reward system with accuracy rewards and format rewards, and the sentence explaining that neural reward models may suffer from reward hacking](/img/deepseek/papers/p4-r1-rewards.png)](/img/deepseek/papers/p4-r1-rewards.png)
>
> **What it says:** R1-Zero uses "a rule-based reward system" with two parts. "Accuracy rewards" check the final answer, given "within a box" for maths, or run test cases for code. "Format rewards" require the thinking to sit between think tags. DeepSeek did not use a neural reward model "because we find that the neural reward model may suffer from reward hacking", and "retraining the reward model needs additional training resources".
>
> **What it means:**
>
> This is a choice to train only on questions that a program can grade. That rules out essays and open questions, but it buys an honest signal. Over thousands of RL steps, a learned judge would face millions of attempts to find its weak spots. A string comparison has far fewer weak spots to find.
>
> The format reward is small but important. It makes the model separate its scratch work from its answer, so the accuracy check knows where to look. In the Nature version, the two rewards are added "with the same weight". Our toy group used exactly that rule.

Here are our two reward functions, and what they gave the four answers:

```python
def accuracy_reward(text, truth):
    """1 if the last \\boxed{...} holds the right answer, else 0. No box = no checkable answer = 0."""
    boxes = re.findall(r'\\boxed\{([^}]*)\}', text)
    return 1.0 if boxes and boxes[-1].strip() == truth else 0.0

def format_reward(text):
    """1 if the reasoning sits inside <think>...</think> and the answer inside <answer>...</answer>."""
    return 1.0 if re.fullmatch(r'\s*<think>.+?</think>\s*<answer>.+?</answer>\s*', text, flags=re.S) else 0.0
```

```text
o1: accuracy 1 + format 1 = reward 2   | <think>7 x 8 = 7 x 4 x 2 = 28 x 2 = 56</think> <answer>\boxed{56}</answer>
o2: accuracy 0 + format 1 = reward 1   | <think>7 x 8 = 54, I think</think> <answer>\boxed{54}</answer>
o3: accuracy 0 + format 1 = reward 1   | <think>7 x 9 = 63</think> <answer>\boxed{63}</answer>
o4: accuracy 0 + format 0 = reward 0   | The answer is 56.
```

The R1 paper's checkers are more careful than our regular expressions. Its RL infrastructure runs a code executor, an answer matcher and a format checker as separate services (Nature version, Supplementary B.1). The idea is the same.

> [!WARNING] A rule can have holes too
> Our toy checker has two. It looks for the box anywhere in the text. So an answer with 56 in a box inside the thinking, and 54 as the final answer, gets both points. It also stops reading at the first closing brace, so it fails a correct `\boxed{\frac{1}{2}}`. The script `part4_pg.py` shows both:
>
> ```text
> accuracy 1 + format 1   | truth 56 | <think>\boxed{56}</think><answer>54</answer>
> accuracy 0 + format 1   | truth \frac{1}{2} | <think>half</think><answer>\boxed{\frac{1}{2}}</answer>
> ```
>
> A real checker reads only the answer part and parses the expression. A policy under RL finds holes like these, so a rule reward needs tests of its own.

**That is the core of the method.** A score replaces worked examples. The policy gradient turns the score into a push on the weights. The group of answers gives the baseline, and a program gives the score. Two parts of GRPO are still missing: a limit on the size of each step, and a tie to a reference model.

> [!TAKEAWAYS]
> - Reinforcement learning trains on the model's own answers and a score for each. Nobody writes the right path.
> - The policy gradient makes each sampled answer more likely in proportion to its reward minus a baseline. In our example one step moved the right answer from 25% to about 33%.
> - The baseline does not change the average direction. It removes noise: with it, every one of our four samples pushed the right way.
> - PPO gets its baseline from a value model, typically a second network of about the size of the policy. For long reasoning it is also hard to train.
> - GRPO (DeepSeekMath, 2024) removes the value model. The advantage of each answer is its reward minus the group mean, divided by the group's standard deviation.
> - A group where every answer scores the same gives zero advantage, so the reward teaches nothing in that step. Training needs questions that the model sometimes solves.
> - R1-Zero's reward is two rules: one point for the right boxed answer, one for the right format. A program that compares strings is hard to talk into a high score, if its rules have no holes.

**Next:** [The GRPO objective](deepseek-the-grpo-objective-r1-zero-and-r1.md): the clip, the KL leash and the whole loss in code, with every step worked by hand.

## References

- Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. GRPO, §4.1.
- DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). arXiv v1 (January 2025) and v2 (January 2026, the Nature text with supplement).
- D. Guo et al. [*DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*](https://www.nature.com/articles/s41586-025-09422-z). Nature 645, 633-638 (2025).
- J. Schulman et al. [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347). 2017.
- R. J. Williams. [*Simple statistical gradient-following algorithms for connectionist reinforcement learning*](https://doi.org/10.1007/BF00992696). Machine Learning 8, 1992. The policy gradient rule.
- J. Schulman et al. [*High-Dimensional Continuous Control Using Generalized Advantage Estimation*](https://arxiv.org/abs/1506.02438). 2015. GAE.
- On this site: [the DeepSeek-R1 paper series](/papers/deepseek-r1) and [its demo](/papers/deepseek-r1/demo).
- Our scripts: `code/deepseek/part4_pg.py` (the policy gradient by hand), `part4_grpo.py` (GRPO by hand and in PyTorch), `figs_part4.py`, `shots_part4.py`.

