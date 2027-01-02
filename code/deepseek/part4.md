---
title: "DeepSeek-R1 and Reasoning by Reinforcement Learning"
description: "How DeepSeek taught models to reason with rewards a program can check: the policy gradient and GRPO by hand, R1-Zero, the R1 recipe, distillation, cost, and what came after."
date: 2026-11-10
tags: [deepseek, reinforcement-learning, grpo, reasoning, llm]
series: "DeepSeek, From the Ground Up"
series_part: 4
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

{{SK:d4_map|The path of this page, and the pages that follow it.}}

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

For a softmax, the direction that makes a sampled answer more likely is short to write. Raise its own score by 1 minus its probability. Lower each other score by that other answer's probability. [The maths page](deepseek-10-the-maths-from-zero.md#the-slope-of-the-loss) derives this from the slope of a logarithm.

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

Look at what the rule never asks for: the slope of the reward. A program that says "right" or "wrong" has no slope. That is why a program can be the teacher. [The maths page](deepseek-10-the-maths-from-zero.md#rung-12-the-policy-gradient) takes the same moves more slowly, and extends them to an answer of many tokens.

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

With the mean of the whole group, the average push has the right direction and three quarters of the exact size. The reason: a share $$1/G$$ of the mean is the answer's own reward, so the subtraction takes that share of the signal away. The other rewards act like a fixed number and take nothing. For a group of $$G$$ answers the factor is $$(G - 1) / G$$ ([worked out on the maths page](deepseek-10-the-maths-from-zero.md#the-mean-contains-the-answer-itself)).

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

{{FIG:ppo_grpo|PPO trains two large networks, the policy and a value model of about the same size. GRPO keeps only the trained policy, a frozen reference copy, and a reward, which can be a set of rules.}}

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

DeepSeekMath gives this formula in its §4.1.2, and the Nature version of R1 repeats it as equation 3. The subtraction is the baseline from above, so it has a derivation. The division is a design choice. It puts every group on the same scale, whether its rewards spread over 0 to 1 or 0 to 10. V3.2 later [dropped it](#four-changes-that-keep-big-rl-stable).

In outcome-only RL, every token of answer $$i$$ gets the same $$\hat{A}_i$$.

Now a group of four. The question is "What is 7 x 8?". The reward follows R1-Zero. The exact rules are ours: the paper does not print its checker.

An answer gets 1 point if the boxed answer is right. It gets 1 more point if the reasoning sits inside think tags and the answer inside answer tags. Here are four sampled answers and their scores.

{{FIG:group4|Our group of four. The rewards are 2, 1, 1 and 0, so the mean is 1. The right, well-formatted answer gets a positive advantage, the two wrong ones get zero, and the unformatted one gets a negative advantage.}}

Check it with a pencil. The mean is $$(2 + 1 + 1 + 0) / 4 = 1$$. The squared distances from the mean are 1, 0, 0 and 1, which average to 0.5. The standard deviation is $$\sqrt{0.5} = 0.707$$. So answer 1 gets $$(2 - 1) / 0.707 = +1.414$$ and answer 4 gets $$-1.414$$. Answers 2 and 3 sit exactly at the mean and get 0.

{{SCENE:ds_p10_advantage|The same group as a landscape: four rewards, and a flat sheet at their mean. Bars above the sheet get a positive advantage, bars below it a negative one. Press “1, 1, 1, 1” and every push is gone. Or change one reward and watch the sheet move, and all four advantages with it.}}

{{SK:d4_line|In short: the best answer sits one point above the group mean and the worst one point below. Divide by the spread, 0.707, and the advantages are +1.414 and −1.414.}}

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
> The paper also tried process supervision, with a reward at the end of each reasoning step. R1 later dropped that idea. The reasons are in the section [What did not work](#what-did-not-work).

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

<!--PAGE
slug: deepseek-the-grpo-objective-r1-zero-and-r1
title: "The GRPO Objective: a Ratio, a Clip and a Leash"
description: "The GRPO loss by hand and in code: where the probability ratio comes from, what the clip stops, why the KL estimate is right, and a toy that learns."
-->

[The page before this one](deepseek-4-r1-and-reasoning-by-rl.md) showed how a score becomes learning. The policy gradient pushes each sampled answer up or down, and GRPO compares each answer with its own group to decide the direction. This page adds the two devices that keep each push small, puts the whole loss into code, and trains a toy with it. The page after this one follows the same method on a real model, R1-Zero.

## The full objective: a clip and a leash

The running example is one question, "What is 7 x 8?", and a group of four sampled answers. Their rewards are 2, 1, 1 and 0: one point for the right boxed answer and one for the right format. GRPO turns these rewards into the advantages +1.414, 0, 0 and −1.414.

The advantage says which answers to make more likely. The objective says how far to move in one update. GRPO uses two safety devices, and both have roots in PPO. A **clip** stops paying for a change in a token's probability once the change is large enough. A **KL penalty** keeps the model near a reference copy of itself.

The maths of this section, from logarithms to the KL divergence, is built from zero on [the maths page](deepseek-10-the-maths-from-zero.md).

> [!DEFINITION] Probability ratio
> For a sampled token: its probability under the model being trained, divided by its probability under the model that sampled it (the "old" policy). A ratio of 1.3 means the update made that token 30% more likely.

> [!DEFINITION] KL divergence
> Kullback-Leibler divergence, a measure of how different two probability distributions are. It is 0 when they are the same and grows as they move apart. Here it measures how far the trained model has drifted from a frozen **reference model**.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1 · page 13
> [![Equation 3 of DeepSeekMath, the GRPO objective, with by maximizing the following objective highlighted](/img/deepseek/papers/p4-math-eq.png)](/img/deepseek/papers/p4-math-eq.png)
>
> **What it says:** GRPO samples a group of outputs "from the old policy" and optimizes the policy model "by maximizing the following objective", equation (3). $$\varepsilon$$ and $$\beta$$ are hyper-parameters.
>
> **What it means:**
>
> It looks heavy, but it has only three parts, and you have met two. The fraction inside min is the probability ratio of one token. $$\hat{A}_{i,t}$$ is the group advantage from the pencil example. The new piece is the min with a clip, and the KL term at the end.
>
> The two sums are bookkeeping. The inner sum runs over the tokens of answer $$i$$ and divides by its length $$|o_i|$$, so it is an average per token. The outer sum averages over the $$G$$ answers of the group.

Here is the objective, written out:

$$
\mathcal{J}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\,\hat{A}_{i,t}\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}
$$

$$
\rho_{i,t} = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})}{\pi_{\theta_{old}}(o_{i,t}\mid q, o_{i,\lt t})}
$$

Read the symbols. $$\theta$$ are the weights being trained, and $$\pi_\theta$$ is the model with those weights. $$q$$ is the question and $$o_i$$ the $$i$$-th answer; $$o_{i,t}$$ is its token number $$t$$, and $$o_{i,\lt t}$$ the tokens before it.

$$\pi_{\theta_{old}}$$ is the model that sampled the group, and $$\pi_{ref}$$ the frozen reference. $$\rho_{i,t}$$ (rho) is the probability ratio. $$\varepsilon$$ (epsilon) sets the clip range, and $$\beta$$ (beta) the strength of the KL penalty. Training changes $$\theta$$ to make $$\mathcal{J}$$ larger.

Two notes on the form. This is the objective for one question and its group; the paper averages it over all questions. It is also the per-token form of DeepSeekMath. The Nature version of R1 writes one ratio for a whole answer, which is the product of the ratios of its tokens, and does not discuss the difference. Its KL estimate is written per answer too. The examples here use the per-token form.

### Where the ratio comes from

The policy gradient has a condition: the answers must come from the model as it is now. But long answers are costly to sample, so one group should serve for more than one update. After the first update, the answers come from a slightly older model.

A known trick repairs this. It is called importance sampling. Multiply and divide each term by the old probability, and an average over the new model becomes an average over the old one:

$$
\mathbb{E}_{o \sim \pi_\theta}\big[f(o)\big] = \sum_{o} \pi_{\theta_{old}}(o)\,\frac{\pi_\theta(o)}{\pi_{\theta_{old}}(o)}\,f(o) = \mathbb{E}_{o \sim \pi_{\theta_{old}}}\big[\rho(o)\,f(o)\big]
$$

$$f(o)$$ is any number that belongs to an answer, for example its reward. The ratio $$\rho(o)$$ counts an answer more if the new model writes it more often. One condition: the old model must be able to write every answer that the new one can. An answer with old probability 0 is never sampled, so no ratio can bring it back.

By hand: the old model wrote "56" with probability 0.25 and "54" with 0.75. The new one gives them 0.4 and 0.6. With rewards 2 and 1, the new model earns $$0.4 \times 2 + 0.6 \times 1 = 1.4$$ on average. From old samples, the ratios are $$0.4 / 0.25 = 1.6$$ and $$0.6 / 0.75 = 0.8$$. The weighted average is $$0.25 \times 1.6 \times 2 + 0.75 \times 0.8 \times 1 = 0.8 + 0.6 = 1.4$$. It is the same number, with no new answers.

{{SK:d4_ratio|In short: multiply each old probability by its ratio and you get the new one. So answers of the old model can stand in for answers of the new one.}}

So training can make $$\rho \hat{A}$$ large. At the start of a round, $$\rho = 1$$. There the slope of $$\rho$$ is $$\nabla_\theta \pi_\theta / \pi_\theta$$, which is $$\nabla_\theta \log \pi_\theta$$. So with plain rewards the first step is exactly the policy gradient: the log of a whole answer is the sum of the logs of its tokens, and so are their slopes. GRPO then changes the size of the push. It divides by the answer's length and by the group's spread, and it adds the KL term.

Later steps are an approximation, for two reasons. The ratio of one token does not correct for the older tokens before it. And a large ratio makes the average noisy. That is why the ratio needs a limit.

### The clip

The idea in one sentence: pay a token for moving in the right direction, but stop paying once it has moved far enough.

The clip is equation 7 of the PPO paper, and GRPO took it over unchanged. It is a design choice, not a result of a derivation. PPO also tested a KL penalty in its place, and the clip scored better.

Think of a speed limit for learning. The samples came from the old model. They are a fair guide to the new model only while the new model stays close to the old one. So the objective refuses to pay for large moves.

$$
\min\big[\rho\,\hat{A},\ \operatorname{clip}(\rho,\,1-\varepsilon,\,1+\varepsilon)\,\hat{A}\big]
$$

$$\rho$$ is the probability ratio of the token and $$\hat{A}$$ the advantage of its answer. $$\operatorname{clip}(\rho, 1-\varepsilon, 1+\varepsilon)$$ returns $$\rho$$ when it lies between $$1-\varepsilon$$ and $$1+\varepsilon$$, and the nearer of those two limits when it does not. With $$\varepsilon = 0.2$$ the limits are 0.8 and 1.2. The min takes the smaller of the plain term and the clipped term.

Take one token of answer 1, with advantage +1.414. If the update makes it 10% more likely (ratio 1.1), it adds $$1.1 \times 1.4142 = 1.556$$. At ratio 1.2 it adds 1.697. At 1.5 the clip holds the ratio at 1.2, so it still adds only 1.697. Pushing that token further earns nothing, so the gradient stops pushing it. Our script prints the full table:

```text
ratio   A=+1.414   A=-1.414
 0.50     +0.707     -1.131
 0.80     +1.131     -1.131
 1.00     +1.414     -1.414
 1.10     +1.556     -1.556
 1.20     +1.697     -1.697
 1.50     +1.697     -2.121
 2.00     +1.697     -2.828
```

{{FIG:clip|The clipped term for one token. With a positive advantage the gain stops at ratio 1.2. With a negative advantage the gain stops at 0.8, but the penalty keeps growing if a bad token became more likely.}}

The min makes the clip one-sided in a careful way. A good token gets no extra credit for moving more than 20%. A bad token gets no extra credit for being pushed down more than 20%. But if an update made a bad token *more* likely (ratio 1.5 with a negative advantage), the min keeps the full penalty, −2.121. The objective is always the more pessimistic of the two readings: it is never larger than the plain $$\rho \hat{A}$$.

The clip does not forbid a large change. Tokens share the same weights, so an update for one token can carry another past the limit, to a ratio of 1.5 as in the table. The clip only removes the reward for going there.

The figure shows two advantages. The scene below shows all of them at once, as a surface.

{{SCENE:ds_p4_clip|The clipped term as a surface. Left to right is the probability ratio of one token, front to back is the advantage of its answer, and the height is what the objective counts. For a good answer the surface goes flat past ratio 1.2, at +1.697. For a bad answer it goes flat below ratio 0.8, at −1.131. On a flat part there is no slope, so nothing pushes the token further. A bad token that became more likely finds no flat part: at ratio 1.5 it counts −2.121.}}

The value 0.2 is the one that the PPO paper found best in its own tests, and we use it for the examples. DeepSeekMath does not print its $$\varepsilon$$. It takes a single update after each round of sampling (its §4.2). Then every ratio is exactly 1, and the clip cannot act. The Nature version of R1 prints one value, for the first RL stage of R1, and it is far larger. The page on R1 [returns to it](#from-r1-zero-to-r1-four-stages).

### The KL leash

The second device is the KL term. The idea in one sentence: charge the model a small fee for every token on which it disagrees with a frozen reference copy.

The clip compares the model with the copy that sampled the answers, which can be several updates old. The leash compares it with a reference that stays fixed for many updates, so small steps cannot add up to a long walk away. GRPO estimates the KL per token with a formula that needs only the probabilities of the sampled token:

$$
\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] \approx \frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - \log\frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - 1
$$

This is equation 4 of DeepSeekMath. The paper prints an equals sign; we write $$\approx$$, because one token gives an estimate and not the KL itself. We also leave out the condition "given $$q$$ and the tokens before". The estimator is often called **k3**, from John Schulman's note on KL approximations (2020).

Call the ratio $$x = \pi_{ref}/\pi_\theta$$. The formula is $$x - \log x - 1$$. A pencil check: if the trained model gives a token 0.5 and the reference gave it 0.4, then $$x = 0.8$$ and the term is $$0.8 + 0.223 - 1 = 0.023$$.

Why this formula? Start from the true KL, a sum over every token $$j$$ of the vocabulary:

$$
\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] = \sum_j \pi_\theta(j)\,\log\frac{\pi_\theta(j)}{\pi_{ref}(j)}
$$

The sum weights each token by $$\pi_\theta(j)$$, so it is an average over tokens that the trained model samples. The simplest estimate is then the logarithm alone, $$\log(\pi_\theta/\pi_{ref}) = -\log x$$. It is right on average, but one sample can be negative, and the values jump around. Schulman adds something that is zero on average:

$$
\mathbb{E}_{o \sim \pi_\theta}[x - 1] = \sum_j \pi_\theta(j)\,\frac{\pi_{ref}(j)}{\pi_\theta(j)} - 1 = \sum_j \pi_{ref}(j) - 1 = 0
$$

So $$-\log x + (x - 1)$$ has the same average, and that is k3. It is also never negative. The straight line $$x - 1$$ touches the curve $$\log x$$ at $$x = 1$$, and the curve bends down everywhere else. So $$\log x \le x - 1$$, and k3 is 0 only where the two models agree.

Our test uses a vocabulary of four tokens. The model gives them 0.50, 0.30, 0.15 and 0.05, and the reference 0.40, 0.40, 0.10 and 0.10. The first term of the sum is $$0.5 \times \log(0.5 / 0.4) = 0.1116$$, and the four terms add up to 0.0514. For these four tokens, the plain estimate has a standard deviation of 0.309 and k3 has 0.061. That is five times less noise here, though not for every pair of models.

```text
pi_theta 0.5  pi_ref 0.4  ->  k3 = 0.0231
pi_theta 0.9  pi_ref 0.1  ->  k3 = 1.3083
pi_theta 0.1  pi_ref 0.9  ->  k3 = 5.8028
exact KL(pi_theta || pi_ref) = 0.05143; mean of k3 over 200,000 samples = 0.05156
```

The last line is the point. One token's k3 can be large or small, but the average over 200,000 samples lands within 0.0002 of the exact value. That check is about the value of the KL, with tokens sampled from the trained model itself. The slope that training follows is a different matter.

Take two tokens, a model at 0.9 and 0.1, and a reference at 0.1 and 0.9. The slope of the exact KL for the model's score is +0.3955. The average slope of k3 on sampled tokens is +0.8000 (our script `part4_pg.py`). In training, the tokens also come from the old model and not from the current one. Then the value is off too. If the old model gave both tokens 0.5, k3 averages to $$(1.308 + 5.803)/2 = 3.556$$, and the true KL is 1.758. V3.2 [repairs this with the ratio](#four-changes-that-keep-big-rl-stable).

With the slope of k3 we can write the whole push on one sampled token. The slope of $$x$$ is $$-x\,\nabla_\theta \log \pi_\theta$$, because $$\pi_\theta$$ stands in the bottom of the fraction. The slope of $$-\log x$$ is $$+\nabla_\theta \log \pi_\theta$$. So the slope of k3 is $$(1 - x)\,\nabla_\theta \log \pi_\theta$$. At the first update of a round, where $$\rho = 1$$, the two parts of the objective add up to:

$$
\nabla_\theta\Big(\rho\,\hat{A} - \beta\,(x - \log x - 1)\Big) = \Big[\hat{A} + \beta\,(x - 1)\Big]\,\nabla_\theta \log \pi_\theta
$$

This is equation 20 of DeepSeekMath, for one token. The bracket is the weight of the push: the advantage, plus a pull toward the reference. Take $$\beta = 0.04$$. For our token with $$x = 0.8$$ in answer 1, the weight is $$1.414 + 0.04 \times (-0.2) = 1.406$$. The leash hardly shows. A token with advantage 0 that the reference liked, $$x = 0.9 / 0.1 = 9$$, gets $$0.04 \times 8 = +0.32$$, from the leash alone.

Note the third line of the output too: a token the trained model almost never picks (0.1) but the reference liked (0.9) gives a large penalty. V3.2 later found that this case caused trouble, as [the next page](#four-changes-that-keep-big-rl-stable) shows.

In the objective, the fee is multiplied by $$\beta$$. DeepSeekMath set $$\beta$$ to 0.04 (its §4.2). R1-Zero set it to 0.001, forty times weaker (Nature version, §2.1). The V3.2 paper later reports that for mathematics a weak leash, or none, can work better (its §3.1).

{{SK:d4_leash|In short: the KL term ties the model to a reference copy, and β sets how strong the tie is. DeepSeek's own values went down over time: 0.04, then 0.001, then sometimes none.}}

One more design choice. PPO for language models usually subtracts the KL from the reward at every token (DeepSeekMath, equation 2):

$$
r_t = r_\varphi(q, o_{\le t}) - \beta \log\frac{\pi_\theta(o_t \mid q, o_{\lt t})}{\pi_{ref}(o_t \mid q, o_{\lt t})}
$$

$$r_\varphi$$ is the score of the reward model, zero before the last token. The rest is the fee: the plain estimate $$-\log x$$, times $$\beta$$. For probabilities 0.5 and 0.4, the fee is $$0.04 \times 0.223 = 0.009$$. GRPO puts the KL straight into the loss instead, so the advantage stays a clean group comparison. The Nature version of the R1 paper adds a reason that matters for long reasoning.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, Nature version (arXiv v2) · Supplementary A.3 · page 16
> [![The R1 paper explaining that PPO's per-token KL penalty may implicitly penalize the length of the response, that the reference policy is periodically updated, and that PPO with lambda 0.95 performs considerably worse than GRPO](/img/deepseek/papers/p4-r1-kl-length.png)](/img/deepseek/papers/p4-r1-kl-length.png)
>
> **What it says:** PPO's per-token KL penalty "may implicitly penalize the length of the response". DeepSeek therefore "periodically update the reference policy". In their test on DeepSeek-Coder-V2-Lite, "When λ is set to 0.95" (the common default), "PPO performs considerably worse than GRPO"; with λ = 1.0 it comes close.
>
> **What it means:**
>
> If every token pays a small KL fee inside the reward, a 10,000-token answer pays 20 times the fee of a 500-token answer. The model learns that thinking longer is expensive. That is exactly the wrong lesson for a reasoning model. GRPO's average per token does not add up the fee that way.
>
> The second point is a leash that moves. R1-Zero ran for thousands of steps. A reference frozen at step 0 would pull the model back toward the base model forever. Resetting the reference to the current policy (every 400 steps in R1-Zero) lets the model travel far, while each stretch stays controlled.

## The whole loss in code

Here is the full objective on a toy group: four answers of 5, 3, 4 and 2 tokens, padded to 5. In the code, `EPS` is the clip range $$\varepsilon = 0.2$$ and `BETA` is $$\beta = 0.04$$. Only `logp_new` carries a gradient: `logp_old` was saved when the answers were sampled, and `logp_ref` comes from the frozen reference. Method 1 follows equation (3) with loops. Method 2 is the vectorised form, with a mask for padding.

```python
def grpo_loss_torch(logp_new, logp_old, logp_ref, A, mask, eps=EPS, beta=BETA):
    """Method 2: the same, vectorised. Shapes: logp_* and mask (G, T), A (G,)."""
    ratio = (logp_new - logp_old).exp()                                  # (G, T)
    surr = torch.minimum(ratio * A[:, None], ratio.clamp(1 - eps, 1 + eps) * A[:, None])
    x = (logp_ref - logp_new).exp()                                      # pi_ref / pi_theta
    kl = x - (logp_ref - logp_new) - 1                                   # k3, >= 0 up to rounding
    per_token = (surr - beta * kl) * mask
    per_answer = per_token.sum(dim=1) / mask.sum(dim=1)                  # 1/|o_i| sum_t
    return -per_answer.mean()                                            # 1/G sum_i, negated
```

```text
Method 1 (loops) loss = -0.054389
Method 2 (torch) loss = -0.054389   difference 2.2e-09
gradient of the loss summed over each answer (negative = that answer is pushed up): -0.199, +0.003, -0.004, +0.171
```

The two methods agree to eight decimal places. The last line shows the direction of learning. The optimizer moves against the gradient, so the signal pushes answer 1 (advantage +1.414) up, and answer 4 (−1.414) down. In a real model all tokens share the same weights, so the pushes also mix.

Single tokens inside an answer can differ, because their ratios and KL terms differ. Answers 2 and 3 have zero advantage. Their tiny gradients come only from the KL term.

## Watching a toy learn

The same rules can train a toy from start to finish. Our "policy" here is not a language model. It is a choice between the four answers of our group, with a probability for each. At the start, it prefers the unformatted answer, as a base model with no training might. Each step samples 8 answers, scores them with the rules, computes group advantages and takes two clipped updates.

```text
step  0: p(o1..o4) = 0.126, 0.229, 0.229, 0.417   expected reward 0.709
step  5: p(o1..o4) = 0.373, 0.270, 0.270, 0.087   expected reward 1.286
step 10: p(o1..o4) = 0.757, 0.117, 0.090, 0.036   expected reward 1.721
step 20: p(o1..o4) = 0.952, 0.023, 0.017, 0.008   expected reward 1.944
step 30: p(o1..o4) = 0.970, 0.014, 0.010, 0.006   expected reward 1.964
step 40: p(o1..o4) = 0.970, 0.014, 0.010, 0.006   expected reward 1.964
```

{{FIG:toy_run|Our toy GRPO run. The unformatted answer falls first, the right and formatted answer rises, and after step 30 nothing changes.}}

Two things to notice. First, the unformatted answer o4 falls fastest, even though its number was right. The format lesson comes first, just as in real runs.

Second, the curve stops at 0.970. From step 30, every group of 8 samples was eight copies of o1. All rewards equal, all advantages zero, no update. (The toy has no KL term.) A group where all rewards are equal teaches nothing, and here you see it happen. Real training keeps a stream of harder questions for exactly this reason.

**That is GRPO, complete.** The advantage picks the direction, the clip stops paying for large steps, and the leash limits the drift.

> [!TAKEAWAYS]
> - The probability ratio lets answers of the old model stand in for answers of the new one. At ratio 1, its slope is the policy gradient.
> - GRPO keeps PPO's clip. With ε = 0.2, a good token earns nothing more once its probability ratio passes 1.2, and a bad token nothing more below 0.8.
> - The min keeps the full penalty when a bad token became more likely: at ratio 1.5 our example counts −2.121.
> - The KL term ties the model to a reference copy. GRPO estimates it with k3, which is never negative. It averages to the true KL if the tokens come from the current model. Its slope is not the slope of the KL.
> - The push on one token has the weight $$\hat{A} + \beta(x - 1)$$: the advantage, plus a pull toward the reference.
> - DeepSeek's KL coefficient went down over time: 0.04 in DeepSeekMath, 0.001 in R1-Zero.

**Next:** [R1-Zero and the four stages of R1](deepseek-r1-zero-and-the-four-stages-of-r1.md): the experiment that took a base model from 15.6% to 77.9%, and what it took to turn it into a product.

## References

- Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. GRPO, §4.1; the gradients, Appendix A.1.
- DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). arXiv v2 (January 2026, the Nature text with supplement).
- J. Schulman et al. [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347). 2017. The clip, equation 7.
- J. Schulman. [*Approximating KL Divergence*](http://joschu.net/blog/kl-approx.html). 2020. The k3 estimator.
- On this site: [the DeepSeek-R1 paper series](/papers/deepseek-r1) and [its demo](/papers/deepseek-r1/demo).
- Our scripts: `code/deepseek/part4_pg.py` and `part4_grpo.py`.

<!--PAGE
slug: deepseek-r1-zero-and-the-four-stages-of-r1
title: "R1-Zero and the Four Stages of R1"
description: "How RL alone took V3-Base from 15.6% to 77.9% on AIME 2024, why the answers grew long, and the four stages that turned R1-Zero into R1."
-->

[The page before this one](deepseek-the-grpo-objective-r1-zero-and-r1.md) finished GRPO on a toy. In short: sample a group of answers, score each one with a program, and push the model toward the answers that beat their group's average. A clip keeps each step small, and a KL term with the weight $$\beta$$ ties the model to a reference copy. This page follows the method on a real model: first R1-Zero, then the four stages that made R1, then the ideas that failed.

## R1-Zero: RL straight from the base model

Now the real experiment. DeepSeek took V3-Base, the 671B model of [the page on training V3](deepseek-3-training-v3.md), and applied GRPO with rule-based rewards. There was no SFT first. The only instruction was a template: think inside think tags, then answer inside answer tags.

{{FIG:r1zero_loop|One step of R1-Zero training: 32 questions, 16 sampled answers each, checks by rules, group advantages, and a GRPO update of the policy.}}

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, Nature version (arXiv v2) · §2.1 · page 3
> [![The R1-Zero training settings: 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 afterward, a significant jump at the 8.2k step, 10,400 steps, batch size 512, reference model replaced every 400 steps](/img/deepseek/papers/p4-r1-hparams.png)](/img/deepseek/papers/p4-r1-hparams.png)
>
> **What it says:** learning rate 3e-6, KL coefficient 0.001, temperature 1. For each question, "16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward". Performance and length "exhibit a significant jump at the 8.2k step". Training ran "10,400 steps", with a "batch size of 512", and "Every 400 steps, we replace the reference model with the latest policy model."
>
> **What it means:**
>
> Turn the numbers into a picture. Each step takes 32 questions and samples 16 answers to each, so 512 answers, some of them 30,000 tokens long. The Nature version adds that each rollout produces 8,192 answers (16 steps' worth), split into 16 mini-batches for updates. That sampling is where most of the compute goes.
>
> The KL coefficient of 0.001 is tiny next to DeepSeekMath's 0.04. With the reference reset every 400 steps, the leash is long and keeps moving. The length cap matters too: when DeepSeek doubled it at step 8,200, scores jumped. The model had been cut off mid-thought.

### The score, and which number to quote

The headline result has two versions, and many reports mixed them up.

{{FIG:aime_versions|R1-Zero on AIME 2024. Both versions start at 15.6%. arXiv v1 reports 71.0% pass@1, the Nature version reports 77.9%, and majority voting gives 86.7% in both.}}

**Pass@1** here is the average accuracy of single attempts. DeepSeek samples many answers for each question and averages their accuracy. The Nature version's evaluation uses 64 for AIME (Supplementary D.1). The preprint of January 2025 (arXiv v1, §2.2.4) reports that this score went from 15.6% to 71.0%. The peer-reviewed version reports 77.9%.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, Nature version (arXiv v2) · §2.3 · page 4
> [![Nature version text: the average pass@1 score on AIME 2024 jumping from an initial 15.6% to 77.9%](/img/deepseek/papers/p4-r1-aime-v2.png)](/img/deepseek/papers/p4-r1-aime-v2.png)
>
> **What it says:** the peer-reviewed version, published in Nature on 17 September 2025, reports "jumping from an initial 15.6% to 77.9%". With self-consistency decoding (majority voting) it reaches 86.7%.
>
> **What it means:**
>
> So a single R1-Zero answer was right about 8 times in 10, from rewards alone. The two versions report different final numbers for the same named model. The Nature text also describes the length cap rising from 32,768 to 65,536 tokens at step 8,200, with a jump in performance. It is our reading, not DeepSeek's statement, that this longer run explains 77.9% versus 71.0%. When you quote R1-Zero, name the version: 71.0% (arXiv v1) or 77.9% (Nature, arXiv v2).

{{SK:d4_grow|In short: the only signal was a reward for the right answer in the right format. The score went from 15.6% to 77.9%, and the answers grew long and started to check themselves.}}

### Longer answers, and the word "wait"

Nobody told R1-Zero to think longer. The reward did not pay for length. Yet the length of its answers grew almost steadily through training.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, arXiv v1 · §2.2.4 · page 8
> [![Figure 3 of R1 v1: the average response length of DeepSeek-R1-Zero on the training set grows from a few hundred tokens to nearly 10,000 over about 8,000 RL steps](/img/deepseek/papers/p4-r1-length.png)](/img/deepseek/papers/p4-r1-length.png)
>
> **What it says:** Figure 3 shows "The average response length of DeepSeek-R1-Zero on the training set during the RL process". The model "naturally learns to solve reasoning tasks with more thinking time."
>
> **What it means:**
>
> Read the axes. Over about 8,000 steps, the average answer grows from a few hundred tokens to nearly 10,000. The pale band is the noise from step to step; the dark line is the trend. Its slope does not flatten.
>
> Why would rewards for right answers make answers longer? A likely reason: on hard problems, answers that tried a second method or checked a result won their groups more often. GRPO then raised every token of those winners, including the extra checking. The paper shows the curve and not this cause, so take it as an explanation and not as a measurement.
>
> Researchers outside DeepSeek point to a second possible cause. The loss divides the sum of each answer by its length. So each token of a long wrong answer gets a smaller push down than each token of a short wrong one. Liu et al. (2025) argue that this alone favours long wrong answers.

The checking turned into a recognisable habit. DeepSeek called it the "aha moment".

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, arXiv v1 · §2.2.4 · page 9
> [![Table 3 of R1 v1: R1-Zero squares both sides of an equation, then writes Wait, wait. Wait. That's an aha moment I can flag here, and re-evaluates step by step](/img/deepseek/papers/p4-r1-aha.png)](/img/deepseek/papers/p4-r1-aha.png)
>
> **What it says:** an intermediate R1-Zero, solving an equation with nested square roots, stops and writes "Wait, wait. Wait. That’s an aha moment I can flag here." The caption says the model learns "to rethink using an anthropomorphic tone".
>
> **What it means:**
>
> Look at what happens around the line. The model squares both sides, rearranges, reaches a quartic equation, and then stops itself. It goes back to the start and redoes the steps more carefully. No reward asked for it.
>
> Be careful with the word "aha". It is a human word for a pattern of tokens. It is not evidence of a feeling. The habit is also not new: [Liu et al.](https://arxiv.org/abs/2503.20783) (§2.3) found "wait" and "aha" in the answers of V3-Base itself, before any RL. They saw it more often in R1-Zero, but answers with it were not right more often. So RL made the habit more common; it did not invent it.

The Nature version made the moment measurable. It counts reflective words such as "wait", "mistake", "verify" and "check" over training (Supplementary C.2). Together they rise 5 to 7 times from the start. "Wait" alone was almost absent early on, appeared now and then between steps 4,000 and 7,000, and then spiked after step 8,000. The habit did not grow smoothly. It switched on, which is why it looked like a moment.

<details>
<summary>Research notes: the two paper passages behind these numbers</summary>

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, arXiv v1 · §2.2.4 · page 6
> [![R1 v1 text: the average pass@1 score on AIME 2024 jumping from an initial 15.6% to an impressive 71.0%](/img/deepseek/papers/p4-r1-aime-v1.png)](/img/deepseek/papers/p4-r1-aime-v1.png)
>
> **What it says:** the January 2025 preprint reports AIME 2024 pass@1 "jumping from an initial 15.6% to an impressive 71.0%", comparable to OpenAI-o1-0912.
>
> **What it means:**
>
> So 71.0% means a single R1-Zero answer was right about 7 times in 10. Starting from 15.6%, that is more than four times better, from rewards alone.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, Nature version (arXiv v2) · §2.3 · page 5
> [![Nature version text: the aha moment characterized by a sudden increase in the use of the word wait during reflections](/img/deepseek/papers/p4-r1-wait.png)](/img/deepseek/papers/p4-r1-wait.png)
>
> **What it says:** the aha moment is "characterized by a sudden increase in the use of the word “wait” during reflections", with details in Supplementary C.2.
>
> **What it means:**
>
> The counts behind this sentence are in the paragraph above this note.

</details>

There was a price. R1-Zero's thinking was often hard to read. It mixed languages, "occasionally combining English and Chinese within a single chain-of-thought response" (Nature version). The supplement suggests why: V3-Base was trained mostly on Chinese and English, and nothing in the reward asked for one language. The reward paid only for the final box, so the scratch work drifted into whatever helped.

The R1 series follows the curve, the length and the "wait" in [Part 4, R1-Zero and the aha moment](/papers/deepseek-r1/part-4-r1-zero-and-the-aha-moment).

## From R1-Zero to R1: four stages

R1-Zero proved a point. It was not a product. Its thinking mixed languages and lacked structure, and it trained only on questions with checkable answers. DeepSeek built R1 in four stages to keep the reasoning and fix the rest.

> [!DEFINITION] Rejection sampling
> Sample many answers per prompt, keep only the good ones (checked by rules or a judge), and throw the rest away. The kept answers become SFT data.

{{SCENE:ds_r5_sieve|Rejection sampling on a small scale. In our own run, a small model wrote 80 answers to 10 problems, and they fall through five sieves: finished, right, one language, no long paragraph, no code block. 39 reach the floor. Four of the problems lose all their answers, so they teach nothing.}}

{{FIG:pipeline|The four stages of DeepSeek-R1, and the checkpoint each one produces. Stage 3 starts again from V3-Base, with data written by the Dev2 checkpoint.}}

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, Nature version (arXiv v2) · §3 · page 6
> [![Figure 2 of the Nature version: R1-Zero samples reasoning data that is filtered and refined; SFT on cold-start long CoT gives Dev-1; RL with rule-based reward and language consistency gives Dev-2; SFT on reasoning and non-reasoning data from V3-Base gives Dev-3; RL with rule-based and preference rewards gives R1](/img/deepseek/papers/p4-r1-pipeline.png)](/img/deepseek/papers/p4-r1-pipeline.png)
>
> **What it says:** "The multi-stage pipeline of DeepSeek-R1". Dev1, Dev2 and Dev3 "represent intermediate checkpoints within this pipeline."
>
> **What it means:**
>
> Follow the arrows from the left. R1-Zero writes reasoning, which is filtered and cleaned with help from V3 and people. That becomes the cold-start data, and SFT on it gives Dev1.
>
> RL on reasoning prompts gives Dev2. Dev2 then writes a large set of reasoning answers, which join non-reasoning data from V3. A fresh V3-Base is fine-tuned on all of it, giving Dev3. A last RL stage gives R1.
>
> The pattern is "RL to find good answers, SFT to teach them cleanly". RL is good at discovering; SFT is good at installing. The pipeline uses each where it is strong.

The four stages, with their numbers (arXiv v1 unless noted):

1. **Cold start.** "Thousands" of long, readable chains of thought fine-tune V3-Base. The format ends each answer with a summary. The Nature version's supplement says the motivation "is primarily product-driven".
2. **Reasoning RL.** The R1-Zero recipe, plus a language consistency reward. In the Nature version this stage uses a GRPO clip ratio $$\varepsilon$$ of 10, very large next to the usual 0.2. The paper says why. A lower value can cut off the gradients of many tokens, and a higher one "may cause instability during training" (§3.2.1).
3. **Rejection sampling and SFT.** Dev2 writes answers; only correct ones are kept, and mixed-language or messy ones are filtered out. That gives about 600K reasoning samples. With about 200K non-reasoning samples (writing, factual questions, translation), V3-Base is fine-tuned for two epochs on about 800K samples.
4. **RL for all scenarios.** Rule rewards for reasoning, reward models for helpfulness and harmlessness. The helpfulness model judges only the final summary; the harmlessness model judges the whole response, thinking included.

{{SK:d4_funnel|In short: stage 3 is a filter. Only correct, readable answers pass. About 600K reasoning samples and about 200K others make the 800K that a fresh V3-Base learns from.}}

The R1 series takes the stages one at a time, with a small run of each, in [Part 5, the R1 pipeline](/papers/deepseek-r1/part-5-the-r1-pipeline#the-pipeline-in-one-paragraph).

### What each stage buys

The Nature version measured every checkpoint. This is the clearest picture of the recipe.

{{FIG:stages|Benchmark scores at each checkpoint (Nature version, Table 3). Dev1, after the cold start, follows instructions better than R1-Zero but is lower on AIME. Reasoning RL lifts AIME again. The final RL stage mostly lifts the general chat benchmark.}}

| Benchmark | R1-Zero | Dev1 | Dev2 | Dev3 | R1 |
|---|---|---|---|---|---|
| AIME 2024 (pass@1) | 77.9 | 59.0 | 74.0 | 78.1 | 79.8 |
| MATH-500 | 95.9 | 94.2 | 95.9 | 95.4 | 97.3 |
| GPQA Diamond | 75.8 | 66.1 | 70.7 | 71.2 | 71.5 |
| LiveCodeBench | 50.0 | 57.5 | 63.5 | 64.6 | 65.9 |
| IF-Eval (prompt strict) | 46.6 | 71.7 | 72.0 | 78.1 | 83.3 |
| AlpacaEval 2.0 (LC win rate) | 24.7 | 50.1 | 55.8 | 62.1 | 87.6 |
| ArenaHard | 53.6 | 77.0 | 73.2 | 75.6 | 92.3 |

Source: DeepSeek-R1, Nature version (arXiv v2), Table 3, page 9.

Read along the AIME row. Dev1 scores 59.0, far below R1-Zero's 77.9. Dev1 is not R1-Zero with more training: it starts again from V3-Base and has seen only the cold-start examples. Reasoning RL then lifts the score to 74.0. Note GPQA too: R1-Zero's 75.8 is never reached again. R1 is not better than R1-Zero at everything. It is a model people can use.

## Two rewards of R1 that had a price

The four stages of R1 added two rewards that R1-Zero did not have. Each one cost something, and the paper says so.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, arXiv v1 · §2.3.2 · page 10
> [![R1 v1 text: a language consistency reward calculated as the proportion of target language words in the CoT, which results in a slight degradation in the model's performance](/img/deepseek/papers/p4-r1-langmix.png)](/img/deepseek/papers/p4-r1-langmix.png)
>
> **What it says:** "we introduce a language consistency reward during RL training, which is calculated as the proportion of target language words in the CoT." CoT is short for chain of thought, the model's written thinking. The ablation shows "a slight degradation in the model’s performance", but the result is more readable.
>
> **What it means:**
>
> Our script scores two versions of one thought. "First square both sides 然后 we get a quartic 方程 so check each root" has 12 English words and 2 Chinese ones, so it scores 12 / 14 = 0.857. The clean English version scores 1.000.
>
> The interesting part is the cost. A reward for readability lowered scores a little, and DeepSeek chose readers over a few points. The Nature supplement tests this on a small distilled model, R1-Distill-Qwen-7B (Supplementary B.6). Maths stayed about the same, and coding dropped slightly. The test does not show why.

The last stage shows where reward models still cause trouble.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, Nature version (arXiv v2) · §3.2 · page 8
> [![Nature version text: the clip ratio plays a crucial role in training; the second RL stage has 1,700 training steps, with general instruction data and preference rewards only in the final 400 steps, because more steps may lead to reward hacking](/img/deepseek/papers/p4-r1-stage2.png)](/img/deepseek/papers/p4-r1-stage2.png)
>
> **What it says:** the second RL stage "comprises a total of 1,700 training steps", and preference-based rewards are used "exclusively in the final 400 steps". "More training steps with the model based preference reward signal may lead to reward hacking". The reward is the sum of a reasoning reward, a general reward and a language reward.
>
> **What it means:**
>
> Here DeepSeek meets the problem that R1-Zero avoided. The helpfulness reward model is a network, and a network can be gamed. Their supplement shows a run where the reward score climbs while real Codeforces performance falls. Their fix is plain: use the learned reward for only the last 400 steps. That is what worked in their run, not a proven safe number.
>
> So the line between the two kinds of reward is also a line in time. Rule rewards can run for 10,000 steps. Learned rewards get a short, final pass.

## What did not work

The R1 paper has a short section that many papers leave out: two ideas that failed.

> [!DEFINITION] Process reward model (PRM)
> A reward model that scores each step of a solution instead of only the final answer. It promises finer credit for each step, the same goal as PPO's value model.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, arXiv v1 · §4.2 · page 15
> [![R1 v1 text on the Process Reward Model: three main limitations, the difficulty of defining a fine-grain step, and that a model-based PRM inevitably leads to reward hacking](/img/deepseek/papers/p4-r1-prm.png)](/img/deepseek/papers/p4-r1-prm.png)
>
> **What it says:** a PRM has "three main limitations": it is "challenging to explicitly define a fine-grain step"; it is hard to judge whether a step is correct; and once a model-based PRM is used, "it inevitably leads to reward hacking".
>
> **What it means:**
>
> What is one step in a 10,000-token thought? A line, a paragraph, an equation? R1-Zero's thinking has no clean steps. It wanders, backtracks and says "wait". A step judge trained on tidy textbook solutions would punish exactly the messy checking that made R1-Zero good.
>
> The third point is the deeper one. A PRM is a learned network judging every step, so the policy gets thousands of chances per answer to fool it. The paper adds that PRMs still help to rerank the best of N answers at inference time. They failed as the training signal, not as a tool.

> [!DEFINITION] Monte Carlo tree search (MCTS)
> A search that explores a tree of possible moves, guided by a value model that rates positions. It powered AlphaGo and AlphaZero.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, arXiv v1 · §4.2 · page 16
> [![R1 v1 text on MCTS: an exponentially larger search space, getting stuck in local optima, a fine-grained value model is inherently difficult to train, and iteratively boosting performance through self-search remains a significant challenge](/img/deepseek/papers/p4-r1-mcts.png)](/img/deepseek/papers/p4-r1-mcts.png)
>
> **What it says:** token generation has an "exponentially larger search space" than chess. Limits on the search lead to getting "stuck in local optima". "Training a fine-grained value model is inherently difficult". So "iteratively boosting model performance through self-search remains a significant challenge."
>
> **What it means:**
>
> A Go board has at most a few hundred legal moves. A language model chooses among about 129,000 tokens at every position, for thousands of positions. Even with steps grouped into larger moves, the tree is too wide to search well.
>
> Both failures come back to one thing: judging a half-finished answer. PPO's value model, the PRM and MCTS all need it. GRPO with outcome rewards never judges partial work. It waits for the end, checks the answer, and lets averaging over many groups do the rest.

**That is R1-Zero, and the model it became.** On a strong base model, GRPO with a reward that a program can check grew long reasoning that checks itself. Four stages then made that reasoning readable and useful.

> [!TAKEAWAYS]
> - R1-Zero applied GRPO with rule rewards directly to V3-Base, with no SFT. AIME 2024 rose from 15.6% to 71.0% in arXiv v1 and to 77.9% in the Nature version.
> - Long answers and self-checking ("wait") grew without a reward for them. V3-Base already did some self-checking. Mixed languages and hard-to-read thinking were the price.
> - R1 used four stages: cold-start SFT, reasoning RL, rejection sampling with SFT on about 800K samples, and RL for all scenarios.
> - Learned preference rewards ran only in the last 400 steps, because longer use led to reward hacking. Process reward models and tree search did not work as training signals.

**Next:** [Distilling R1, its cost, and what came after](deepseek-distilling-r1-its-cost-and-what-came-after.md): why small models learn more by copying R1, what the $294K figure counts, and how V3.2 and V4 changed the method.

## References

- Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. GRPO, §4.1.
- DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). arXiv v1 (January 2025) and v2 (January 2026, the Nature text with supplement).
- D. Guo et al. [*DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*](https://www.nature.com/articles/s41586-025-09422-z). Nature 645, 633-638 (2025).
- Z. Liu et al. [*Understanding R1-Zero-Like Training: A Critical Perspective*](https://arxiv.org/abs/2503.20783). 2025. The length bias of the per-token average.
- On this site: [the DeepSeek-R1 paper series](/papers/deepseek-r1) and [its demo](/papers/deepseek-r1/demo).
- Our scripts: `code/deepseek/part4_grpo.py` (the language score), `figs_part4.py`, `shots_part4.py`.

<!--PAGE
slug: deepseek-distilling-r1-its-cost-and-what-came-after
title: "Distilling R1, Its Cost, and What Came After"
description: "Why small models learn more by copying R1 than by their own RL, what the $294K figure counts, and how V3.2, V4 and V4.1 changed post-training."
-->

[The three pages before this one](deepseek-4-r1-and-reasoning-by-rl.md) built GRPO and followed it to R1. In short: sample a group of answers, score each one with a program, and push the model toward the answers that beat their group's average. [R1](deepseek-r1-zero-and-the-four-stages-of-r1.md) came out of four stages of SFT and RL. This page shows how its skill moved into small models, what the work cost, and what DeepSeek did with the method up to December 2026.

The running example of these pages is one question, "What is 7 x 8?", and a group of four sampled answers. Their rewards are 2, 1, 1 and 0: one point for the right boxed answer and one for the right format. GRPO turns these rewards into the advantages +1.414, 0, 0 and −1.414.

## What RL adds, and what it does not

Is the model learning new skills, or getting more reliable at skills it had? DeepSeekMath had already asked this in 2024.

> [!DEFINITION] Pass@k and Maj@k
> **Pass@k**: a question counts as solved if any of $$k$$ sampled answers is right. It shows what the model can find in $$k$$ tries: with a chance of 0.2 per try, $$1 - 0.8^4 = 59\%$$ for four. **Maj@k** (also cons@k): the most common answer among $$k$$ samples is taken as the answer. It measures what the model does *reliably*.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §5.2.2 · page 21
> [![DeepSeekMath text: RL enhances Maj@K's performance but not Pass@K, rendering the output distribution more robust, boosting the correct response from TopK rather than the enhancement of fundamental capabilities](/img/deepseek/papers/p4-math-majk.png)](/img/deepseek/papers/p4-math-majk.png)
>
> **What it says:** "RL enhances Maj@K’s performance but not Pass@K." The improvement seems to come from "boosting the correct response from TopK rather than the enhancement of fundamental capabilities."
>
> **What it means:**
>
> Picture a student who can solve a problem one time in five. In this reading, RL does not make the student smarter. It makes the one-in-five path the habit. Our [toy run](#watching-a-toy-learn) did the same: the right answer was always possible, and GRPO made it the default.
>
> This was a 7B model with short answers, so it does not settle the question for R1-Zero. But it explains why the base model matters so much. In this reading, RL can make a good path common only if the model sometimes finds it. It is one experiment on one small model, not a law. R1's own supplement says the same from the other side: RL on a 7B dense and a 16B MoE base "consistently failed to yield meaningful improvements".

## Distillation: small models learn more by copying

> [!DEFINITION] Distillation
> Training a small model (the student) on the outputs of a large one (the teacher). Here the student is fine-tuned on the full text of R1's answers, thinking included.

The 800K samples from stage 3 had a second use. DeepSeek fine-tuned six open models on them, with SFT only and no RL: Qwen2.5-Math-1.5B and 7B, Qwen2.5-14B and 32B, Llama-3.1-8B and Llama-3.3-70B-Instruct.

| Model | AIME 2024 pass@1 | MATH-500 | GPQA Diamond | LiveCodeBench | Codeforces rating |
|---|---|---|---|---|---|
| R1-Distill-Qwen-1.5B | 28.9 | 83.9 | 33.8 | 16.9 | 954 |
| R1-Distill-Qwen-7B | 55.5 | 92.8 | 49.1 | 37.6 | 1189 |
| R1-Distill-Llama-8B | 50.4 | 89.1 | 49.0 | 39.6 | 1205 |
| R1-Distill-Qwen-14B | 69.7 | 93.9 | 59.1 | 53.1 | 1481 |
| R1-Distill-Qwen-32B | 72.6 | 94.3 | 62.1 | 57.2 | 1691 |
| R1-Distill-Llama-70B | 70.0 | 94.5 | 65.2 | 57.5 | 1633 |
| GPT-4o-0513 (for scale) | 9.3 | 74.6 | 49.9 | 32.9 | 759 |

Source: R1 arXiv v1, Table 5 (identical in the Nature version, Table 15).

The loss of this copying is the ordinary one of SFT (DeepSeekMath's equation 6, with a minus sign):

$$
\mathcal{L}_{SFT} = -\frac{1}{|o|}\sum_{t=1}^{|o|} \log \pi_\theta(o_t \mid q, o_{\lt t})
$$

$$o$$ is now an answer of the teacher, and $$\pi_\theta$$ is the student. If the student gives two teacher tokens the probabilities 0.5 and 0.8, the loss is $$(0.693 + 0.223) / 2 = 0.458$$. Compare the weight of the push on each token. In GRPO it is the advantage, and it is 0 when a whole group fails. Here it is 1 for every token. So a small model learns even from questions that it never solves itself.

{{SCENE:ds_r6_samples|Why copying written answers works. A made-up teacher gives three tokens the chances 0.7, 0.2 and 0.1, but the student only sees sampled tokens. With 10 samples the piles miss the frames. Press 1,000 and they fill them: enough text carries the teacher’s chances.}}

A 1.5B model at 28.9% on AIME, three times GPT-4o's 9.3%, from SFT on a teacher's answers. But the more important experiment asked a sharper question. Could a 32B model reach the same level with its own large-scale RL, like R1-Zero did?

{{FIG:distill|The same Qwen2.5-32B base, trained two ways. Distillation from R1 wins on all four benchmarks.}}

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, arXiv v1 · §4.1 · page 15
> [![Table 6 of R1 v1: QwQ-32B-Preview, DeepSeek-R1-Zero-Qwen-32B and DeepSeek-R1-Distill-Qwen-32B on AIME, MATH-500, GPQA and LiveCodeBench, followed by the two conclusions about distillation](/img/deepseek/papers/p4-r1-distill.png)](/img/deepseek/papers/p4-r1-distill.png)
>
> **What it says:** RL on Qwen2.5-32B for over 10K steps reaches about QwQ-32B-Preview (AIME 47.0), while the distilled model gets 72.6. So "distilling more powerful models into smaller ones yields excellent results", while small models doing RL "may not even achieve the performance of distillation". But going further "may still require more powerful base models and larger-scale reinforcement learning."
>
> **What it means:**
>
> One reading of DeepSeekMath's result: RL mostly makes good paths more common, among the paths that the model already finds sometimes. A 32B model finds fewer of R1's paths on its own. Distillation hands it the paths directly, written out token by token.
>
> The two conclusions fit together. To *move the frontier*, you need a big base and big RL. To *spread* the result, copying is cheaper and better. This is the logic that V4 later builds its whole post-training around.

{{SK:d4_scale|In short: the same 32B model reached 47.0 on AIME 2024 with its own RL and 72.6 by copying R1's answers.}}

The Nature version adds one more test. DeepSeek ran RL on Qwen2-Math-7B, a base released in August 2024, before OpenAI's o1 and its long reasoning outputs were public. After about 10,000 steps it reached 22.3% on AIME 2024, against 7.9% for its instruct version. The point is that RL alone can grow reasoning in a base released before o1's outputs existed. It does not show that the base never saw text written by another model.

The R1 series explains what distillation is and repeats it on a small model in [Part 6, distillation](/papers/deepseek-r1/part-6-distillation#background-what-distillation-is-and-where-it-came-from).

## The Nature version: cost, data and safety

The arXiv preprint of January 2025 said nothing about cost. The Nature paper of September 2025, with its supplement, did. They are a good exercise in what a cost claim covers.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, Nature version (arXiv v2) · Supplementary B.4.4 · page 35
> [![The Training Cost section: A100 GPUs for experiments with a smaller 30B model, 64*8 H800 GPUs for R1-Zero over about 198 hours, the same GPUs for R1 over about 80 hours, and 5K GPU hours for the SFT datasets](/img/deepseek/papers/p4-r1-cost-text.png)](/img/deepseek/papers/p4-r1-cost-text.png)
>
> **What it says:** preparation used "A100 GPUs" with a "smaller model (30B parameters)". R1-Zero used "64*8 H800 GPUs" for "approximately 198 hours". R1 used the same GPUs for "about 4 days, or roughly 80 hours". Creating the SFT data took "5K GPU hours".
>
> **What it means:**
>
> 64 x 8 is 512 GPUs, not the 648 that some news reports printed. 512 GPUs for 198 hours is 101,376 GPU hours, which the table rounds to 101K. R1's 80 hours give 40,960, rounded to 41K. Our script does this arithmetic so you can check it.
>
> Notice the first sentence too. The 30B experiments on A100s came first, and their cost is not in the total. Neither are the failed PRM and MCTS attempts.

The supplement adds these hours up: 101K for R1-Zero, 5K for the SFT data and 41K for R1, so 147K in total. At an assumed rental price of $2 per GPU hour, that is $294K (Supplementary Table 7, page 37). Like [V3's $5.576M](deepseek-3-training-v3.md), it is a rental value, not money that left a bank account.

{{FIG:cost|R1's reinforcement learning and SFT data cost 147K GPU hours. All of the training of V3 cost 2,788K. Neither figure counts research runs.}}

```text
R1-Zero: 512 H800 x 198 h = 101,376 GPU hours (table: 101K)
R1:      512 H800 x  80 h = 40,960 GPU hours (table: 41K)
SFT data creation: 5,000 GPU hours (table: 5K)
total as printed: 147,000 GPU hours x $2 = $294,000
V3, all of its training (V3 report, Table 1): 2,788,000 GPU hours = $5,576,000
R1 on top of V3, as a share of the V3 figure: 5.3%  (our arithmetic)
```

> [!WARNING] "R1 cost $294K"
> This number sits *on top of* V3-Base, and without the base model there is nothing to run RL on. It leaves out the training of V3, the 30B preparation runs and all failed experiments.

The Nature version also disclosed things the preprint did not. V3-Base was trained on "plain web pages and e-books, without incorporating any synthetic data", though DeepSeek notes that some web pages hold OpenAI-generated answers. The RL data is described by domain. It holds 26K maths questions, 17K programming problems plus 8K bug fixes, 22K STEM multiple-choice questions and 15K logic problems. General helpfulness and harmlessness prompts complete it.

Maths decontamination removed about six million pre-training texts. A safety section compares R1 with other models and describes the extra risk-control system that DeepSeek runs in its service.

## After R1: thinking modes, bigger RL, and distillation again

R1 was one model with one intended mode: think first. The models that followed changed three things. They merged thinking and non-thinking into one model. They spent far more compute on RL. And then, in V4, they replaced the final RL stage with distillation.

{{FIG:timeline|Two and a half years of DeepSeek post-training, from GRPO in a 7B maths model to V4.1-Flash.}}
### R1-0528 and V3.1: one model, two modes

In May 2025, **R1-0528** updated R1 with "increased computational resources" and "algorithmic optimization mechanisms" during post-training, by its model card. AIME 2025 rose from 70.0% to 87.5%. There was no paper.

In August 2025, **V3.1** put both behaviours into one set of weights. Its card says: "One model supports both thinking mode and non-thinking mode by changing the chat template." The thinking mode reached answer quality "comparable" to R1-0528 "while responding more quickly". The card gives no RL details, so the recipe behind hybrid thinking is not public.

> [!DEFINITION] Hybrid thinking
> One model that can answer directly or first write a chain of thought, chosen by the chat template. It replaces a separate chat model and reasoning model.

### V3.2: RL at more than 10% of pre-training

The V3.2 paper (December 2025) is mostly about sparse attention, which [the page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md) covers. Its RL sections are just as important.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §1 · page 2
> [![V3.2 introduction: a stable and scalable RL protocol that allocates a post-training computational budget exceeding 10% of the pre-training cost, and agentic task synthesis with over 1,800 environments and 85,000 prompts](/img/deepseek/papers/p4-v32-budget.png)](/img/deepseek/papers/p4-v32-budget.png)
>
> **What it says:** the RL framework "allocates a post-training computational budget exceeding 10% of the pre-training cost, unlocking advanced capabilities." Later the paper adds that performance kept improving "with extended RL training budget".
>
> **What it means:**
>
> Compare with V3, whose post-training was 5K GPU hours, under 0.2% of its 2,788K total. Even R1's 147K hours were about 5% of the V3 figure. V3.2 put more than 10% of pre-training into post-training. RL went from a finishing step to a major phase.
>
> The paper gives no GPU hours and does not say which pre-training it measures against. If it were V3's 2,664K pre-training hours, 10% would be about 266K GPU hours. That is our arithmetic on an assumption, not a DeepSeek number.

{{SK:d4_budget|In short: post-training as a share of the pre-training cost. V3: under 0.2%. R1 on top of V3: about 5.5% (147K of 2,664K GPU hours, our arithmetic). V3.2: more than 10%.}}

V3.2 also changed the shape of the pipeline. First, specialist models for maths, programming, logic, agents, agentic coding and agentic search are each trained with RL. Their outputs become training data for one model. Then a single RL stage trains reasoning, agents and human alignment together.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §2.2 · page 6
> [![V3.2 text: merge reasoning, agent and human alignment training into one RL stage; V3.2-Speciale trained exclusively on reasoning data with a reduced length penalty, with the dataset and reward method from DeepSeekMath-V2](/img/deepseek/papers/p4-v32-speciale.png)](/img/deepseek/papers/p4-v32-speciale.png)
>
> **What it says:** "we merge reasoning, agent, and human alignment training into one RL stage", to avoid forgetting between stages. Rewards are rule-based outcomes, a length penalty and language consistency, plus a generative reward model with per-prompt rubrics for general tasks. **V3.2-Speciale** "was trained exclusively on reasoning data with a reduced length penalty during RL", using the "dataset and reward method from DeepSeekMath-V2".
>
> **What it means:**
>
> R1 had four stages because each fixed a problem of the one before. V3.2 folds the RL into one stage, so learning to be helpful cannot erase what reasoning RL taught. A **length penalty** now appears: once models learned to think long, they had to be taught to stop.
>
> Speciale is the experiment of loosening that penalty. The paper's Table 3 shows the cost: about 23K output tokens per AIME 2025 answer for 96.0%. It also reached gold-level scores at IMO 2025 (35 of 42) and IOI 2025 (492 of 600), by the paper's Table 4.

DeepSeekMath-V2 (November 2025) supplied that proof reward. It trains a verifier that grades whole proofs, and a second check on the verifier itself. The prover writes a proof and then its own analysis of that proof. Its reward is 0.76 times the verifier's score for the proof, plus 0.24 times a score for an accurate self-analysis. A wrong format sets the reward to zero (the paper's equations 5 and 6). [The page on the specialised models](deepseek-8-the-specialised-models.md) covers it with the others.

### Four changes that keep big RL stable

Scaling RL up broke things that small runs never showed. V3.2 changes the advantage and adds four fixes, all built on GRPO: an unbiased KL estimate, off-policy sequence masking, Keep Routing and Keep Sampling Mask.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §3.1 · page 7
> [![V3.2 section 3.1: the advantage calculated by subtracting the average reward of the group; the Unbiased KL Estimate with the importance-sampling ratio; weak KL penalty or omitting it entirely can improve performance for mathematics](/img/deepseek/papers/p4-v32-grpo.png)](/img/deepseek/papers/p4-v32-grpo.png)
>
> **What it says:** the advantage is now "subtracting the average reward of the group", with no division by the standard deviation. The "Unbiased KL Estimate" multiplies the k3 term by the ratio $$\pi_\theta / \pi_{old}$$. For some domains, "such as mathematics, applying a relatively weak KL penalty or even omitting it entirely can yield improved performance."
>
> **What it means:**
>
> Run our groups through the new advantage. Our group [2, 1, 1, 0] becomes +1, 0, 0, −1 instead of ±1.414. The "one right" group becomes +0.75 and −0.25, instead of +1.732 and −0.577. Without the division, a group with a small spread no longer gets its advantages blown up. Rare surprises still win, but less dramatically.
>
> The KL fix targets a case that [our k3 table](#the-kl-leash) showed: a token the trained model rarely picks but the reference liked. The paper says k3's gradient gives such tokens "disproportionately large, unbounded weights". And for maths, the best leash may be no leash.

```text
V3.2 mean-only advantage (no division by std), our group: +1.000, +0.000, +0.000, -1.000
V3.2 mean-only, one right of four:                         +0.750, -0.250, -0.250, -0.250
```

The corrected KL term is equation 7 of the paper. In our letters:

$$
\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] \approx \rho_{i,t}\,\big(x - \log x - 1\big), \qquad x = \frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})}
$$

The ratio $$\rho$$ makes tokens of the old model count as tokens of the current one. It also repairs the slope, because $$\rho$$ changes with the weights too. Its slope is $$\rho\,\nabla_\theta \log \pi_\theta$$. Multiply out, and the terms $$x$$ and $$1$$ cancel: the slope of the whole term is $$-\rho \log x\,\nabla_\theta \log \pi_\theta$$.

So the pull on a sampled token is $$\rho \log x$$, where k3 alone gave $$x - 1$$. For $$x = 9$$ and $$\rho = 1$$ it is 2.2 in place of 8. If the token becomes rarer still, $$x - 1$$ grows without limit, while $$\rho \log x$$ goes to 0. In the two-token example of [the KL section](#the-kl-leash), the average slope is now 0.3955, the exact one.

The other three fixes deal with a quieter problem. The samples come from a fast inference engine, while the updates run in a training framework. The two never compute exactly the same numbers.

> [!DEFINITION] Off-policy data
> Samples produced by a model that is not exactly the one being trained. In large RL runs this happens for two reasons. One big batch of rollouts feeds several updates. And the inference engine and the trainer differ in small numeric details.

The first of them, **Off-Policy Sequence Masking**, removes the clipped term of an answer when two things are true. Its advantage is negative, and it has drifted far from the current model:

$$
M_i = 0 \quad \text{if} \quad \hat{A}_i < 0 \ \text{ and } \ \frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\log\frac{\pi_{old}(o_{i,t})}{\pi_\theta(o_{i,t})} > \delta, \qquad M_i = 1 \ \text{otherwise}
$$

This is equation 9 of the paper, which writes the mask with a token label, $$M_{i,t}$$. $$M_i$$ is the mask of answer $$i$$, and it multiplies the clipped term of every token of that answer. The sum is the mean, over the tokens of the answer, of the log of old probability over new probability. That is the plain KL estimate again, now between the old and the current model. $$\delta$$ is a threshold, and the paper prints no value for it. If the current model gives every token of an answer half its old probability, the mean is $$\log 2 = 0.693$$. The KL term of a masked answer stays in the loss.

The paper's reasoning: a model "benefits the most by learning from its own mistakes", but mistakes made by a noticeably different model can mislead it. Answers with positive advantage are never masked.

{{FIG:keep_routing|Keep Routing. The router in the sampling engine picked experts 2 and 5. Recomputing the route in training can pick a different expert. Keep Routing replays the route that was used.}}

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §3.1 · page 8
> [![V3.2 text on Keep Routing: preserve the expert routing paths used during sampling, found crucial for RL training stability of MoE models, adopted since DeepSeek-V3-0324; and Keep Sampling Mask: preserve the truncation masks](/img/deepseek/papers/p4-v32-routing.png)](/img/deepseek/papers/p4-v32-routing.png)
>
> **What it says:** DeepSeek "preserve the expert routing paths used during sampling" and enforce them in training. This was "crucial for RL training stability of MoE models", and has been used "since DeepSeek-V3-0324". **Keep Sampling Mask** does the same for top-p and top-k: they "preserve the truncation masks" from sampling and apply them in training.
>
> **What it means:**
>
> Recall from [the page on the V3 architecture](deepseek-2-the-v3-architecture.md) that each token in V3 visits 8 of 256 routed experts, picked by a router score. Two scores that differ in the fifth decimal can pick different experts. Then the trainer computes gradients for an expert that never produced the token. The probability ratio compares two different networks, and the clip can no longer keep updates small.
>
> Sampling masks have the same problem. If sampling removed rare tokens with top-p, the trainer must use the same reduced set of choices, or old and new probabilities mean different things. Both fixes make the trainer see exactly what the sampler did. Note the date: Keep Routing goes back to V3-0324, so it was in use months before the paper described it.

### Agentic tasks: building the exam

R1 trained on maths, code and logic, where answers can be checked. V3.2 wanted agents that use tools. That needs tasks with tools, environments, and a way to check the result. There were not enough of them, so DeepSeek made them.

> [!DEFINITION] Environment
> In agent RL, the world the model acts in. It has tools the model can call (search, a code sandbox, a database) and the state those tools change. It also has a check that says whether the task was done.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §3.2.3 · page 11
> [![V3.2 text on General Agent: an environment-synthesis agent that synthesizes 1,827 task-oriented environments, hard to solve but quick to verify; tasks keep only instances with non-zero pass@100, 4,417 in total](/img/deepseek/papers/p4-v32-agent.png)](/img/deepseek/papers/p4-v32-agent.png)
>
> **What it says:** an agent "synthesizes 1,827 task-oriented environments". The tasks are hard to solve and quick to verify. The agent builds a database, writes task-specific tools, proposes a task with a solution and a Python verifier, then makes the task harder step by step. Only tasks with "non-zero pass@100" were kept: "4,417 in total".
>
> **What it means:**
>
> This is the R1 idea, turned into a factory. R1 needed answers a program could check. Here a model writes the program that checks. The paper's example is trip planning. Finding a plan that meets every constraint is hard. Testing one candidate plan against the constraints is a few lines of code.
>
> The filter "non-zero pass@100" is the "all the same" case of GRPO, applied to whole tasks. If 100 attempts never solve a task, every answer gets the same score for success. So that reward has nothing to compare. The paper first runs RL on the generated tasks and then keeps those with at least one success. So the filter is a measurement, not a proof that a task cannot be solved.

| Task type | Tasks | Environment | Prompts |
|---|---|---|---|
| Code agent | 24,667 | real | extracted |
| Search agent | 50,275 | real | synthesized |
| General agent | 4,417 | synthesized | synthesized |
| Code interpreter | 5,908 | real | extracted |

Source: DeepSeek-V3.2, Table 1, page 10. The four rows add up to 85,267, the paper's "85,000 complex prompts".

### V4: on-policy distillation from many teachers

V4 (April 2026) kept most of V3.2's pipeline and changed its last step.

> [!DEFINITION] On-policy distillation (OPD)
> Distillation where the student writes its own answers and the teacher scores every token of them with its full probability distribution. Ordinary distillation trains on the teacher's answers. OPD trains on the student's, so the student learns to recover from its own typical mistakes.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §5.1 · page 28
> [![V4 text: the mixed RL stage was entirely replaced by On-Policy Distillation; each specialist uses fine-tuning then GRPO, maintaining hyper-parameters closely aligned with prior research](/img/deepseek/papers/p4-v4-opd.png)](/img/deepseek/papers/p4-v4-opd.png)
>
> **What it says:** "the mixed Reinforcement Learning (RL) stage was entirely replaced by On-Policy Distillation". Each domain specialist still gets fine-tuning and then RL with "Group Relative Policy Optimization (GRPO)", "maintaining hyper-parameters closely aligned with our prior research".
>
> **What it means:**
>
> GRPO did not disappear. It moved. It now trains the specialists, one per domain, where a clear reward exists. Merging them into one model is no longer RL with a mixed reward. It is the student learning to match the right teacher on each kind of task.
>
> This is the R1 distillation result, scaled up. R1 showed that copying a strong teacher beats a student's own RL. V4 makes the final model a student of its own specialists.

{{SK:d4_fan|In short: GRPO trains more than ten specialists, one for each domain. Then one student learns from all of them on its own answers.}}

{{FIG:opd|V4's post-training: specialists trained with SFT and GRPO become teachers. The student writes its own answers, and the loss pulls its token distribution toward each teacher's.}}

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §5.1.2 · page 33
> [![V4 text: more than ten teacher models distill a single student; prior works use a token-level KL estimate, which leads to high variance in gradient estimation, so V4 adopts full-vocabulary logit distillation](/img/deepseek/papers/p4-v4-teachers.png)](/img/deepseek/papers/p4-v4-teachers.png)
>
> **What it says:** "more than ten teacher models covering various domains are employed to distill a single student model." Earlier work used a per-token KL estimate as an RL-style advantage, which leads to "high variance in gradient estimation". V4 uses "full-vocabulary logit distillation" instead.
>
> **What it means:**
>
> "Full vocabulary" means that at each position of the student's answer, the student compares its whole distribution over about 129,000 tokens with the teacher's. It does not compare only the probability of the one token it sampled.
>
> Compare this with GRPO. A group of 16 answers gives one number per answer. A teacher's full distribution gives about 129,000 numbers per token. That is a far richer signal, which is why the estimate is so much less noisy. The price is running more than ten teachers. Storing all their logits would be too much, so V4 saves only each teacher's last hidden states and rebuilds the logits during training (§5.2.2).

The objective is a weighted sum of KL terms, one for each teacher (equation 29 of the V4 paper):

$$
\mathcal{L}_{OPD}(\theta) = \sum_{i=1}^{N} w_i\,\mathbb{D}_{KL}\big(\pi_\theta \,\|\, \pi_{E_i}\big)
$$

$$\pi_{E_i}$$ is teacher $$i$$ of $$N$$, and $$w_i$$ says how much it counts; the paper prints no values. Say the student gives two tokens 0.6 and 0.4. Teacher 1 gives 0.8 and 0.2, and teacher 2 agrees with the student. The two KL terms are $$0.6 \log(0.6/0.8) + 0.4 \log(0.4/0.2) = 0.105$$ and 0. With weights of 0.5 the loss is 0.052.

The student stands first in the KL. So the average runs over what the student writes, and tokens that the teacher finds unlikely cost the most. SFT on a teacher's own answers does the opposite: on average its loss is the KL with the teacher first, plus the teacher's entropy, which the student cannot change.

### V4.1: the algorithm is not the point

The V4.1-Flash paper (September 2026) makes a statement that sums up the whole arc.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash · §5.1 · page 25
> [![V4.1 text: we refrain from introducing novel post-training algorithms; under a fixed and unremarkable optimization procedure, improvements in synthesized data and environments account for essentially all of the observed gains](/img/deepseek/papers/p4-v41-data.png)](/img/deepseek/papers/p4-v41-data.png)
>
> **What it says:** "we refrain from introducing novel post-training algorithms." The recipe is SFT, then RL, then OPD. "Under a fixed and unremarkable optimization procedure", better scale, diversity and verifiability of synthesized data and environments "account for essentially all of the observed gains".
>
> **What it means:**
>
> In 2024, DeepSeek's contribution to post-training was an algorithm. By late 2026, their own view is that the algorithm is settled, and the work is in the exams: tasks, environments and checkers. The paper even trains the model to build its own tasks, scored for difficulty and correctness.
>
> It is the same lesson as R1-Zero, one level up. R1-Zero showed that a checkable reward is enough to grow reasoning. V4.1 says that making more, and better, checkable tasks is where the progress now comes from.

Two updates came after that paper. V4.1-Flash-1017 came on 17 October 2026, and its card calls it a minor update. V4.1-Flash-1214 came on 14 December 2026. For the December update, the change log and the model card report benchmark scores, parallel tool calls and computer use. They say nothing new about the post-training recipe, and there is no new paper. [The page on the late-2026 models](deepseek-late-2026-releases.md) explains the ideas behind that update.

## Benchmarks across the line

Scores from different papers use different settings, so compare within a row only with care. Every number below comes from the source named in its column.

| Benchmark | V3 (V3 report) | R1-Zero (R1 Nature, Table 3) | R1 (R1 v1, Table 4) | R1-0528 (card) | V3.1 Thinking (card) | V3.2 Thinking (V3.2, Table 2) | V3.2-Speciale (V3.2, Table 3) |
|---|---|---|---|---|---|---|---|
| AIME 2024 | 39.2 | 77.9 | 79.8 | 91.4 | 93.1 | - | - |
| AIME 2025 | - | - | - | 87.5 | 88.4 | 93.1 | 96.0 |
| GPQA Diamond | 59.1 | 75.8 | 71.5 | 81.0 | 80.1 | 82.4 | 85.7 |
| LiveCodeBench | 40.5 | 50.0 | 65.9 | 73.3 | 74.8 | 83.3 | 88.7 |
| Codeforces rating | - | 1444 | 2029 | 1930 | 2091 | 2386 | 2701 |
| SWE Verified | 42.0 | 43.2 | 49.2 | 57.6 | - | 73.1 | - |

LiveCodeBench uses different date windows in different reports, and the R1-0528 and V3.1 Codeforces numbers are for Div1. V3's report limits output to 8K tokens; R1 allowed 32K and R1-0528 64K. Most rows rise from left to right, but not all: GPQA falls from 81.0 to 80.1 between R1-0528 and V3.1.

<details>
<summary>Research notes: the clip ratio of 10, reward models and other details</summary>

- **Clip ratio 10.** The Nature version sets "the GRPO clip ratio ε to 10" for R1's first RL stage. With ε = 10 the clip range is from −9 to 11. A probability ratio is never negative, so the lower limit can never act, and the upper limit acts only when a ratio passes 11. In the per-answer form of the Nature version the ratio is a product over tokens. By our arithmetic, 26 tokens at a ratio of 1.1 each already give 11.9. The paper gives no ε for R1-Zero.
- **Reward models in R1.** The helpfulness reward model was trained on 66,000 preference pairs, each judged by DeepSeek-V3 four times with the order swapped. The safety model was trained point-wise on answers to 106,000 prompts, each answer labelled safe or unsafe. Both were trained for one epoch at learning rate 6e-6, batch 256.
- **RL infrastructure.** The Nature supplement describes four modules: rollout on vLLM workers with expert parallelism and MTP for self-speculative decoding, an inference module for the reward and reference models, rule-based reward services run asynchronously, and training.
- **R1-Zero's AIME curve.** The 86.7% majority-vote figure is cons@64 in arXiv v1 (Table 2) and is described as self-consistency in the Nature text; the Nature Figure 1 legend says cons@16.
- **Not public.** The RL recipes of R1-0528 and V3.1, and the GPU hours of any post-training after R1.

</details>

> [!TAKEAWAYS]
> - DeepSeekMath found that RL raised Maj@K but not Pass@K. RL makes good paths common; it needs a base model that sometimes finds them.
> - Distilling R1 into a 32B model beat RL on the same base: 72.6 against 47.0 on AIME 2024.
> - The Nature version priced R1-Zero, the SFT data and R1 together at 147K H800 GPU hours, or $294K at $2 per hour. That is on top of the V3 base and excludes research runs.
> - V3.1 put thinking and non-thinking into one set of weights, chosen by the chat template. Its RL recipe is not public.
> - V3.2 spent more than 10% of the pre-training cost on post-training. It drops the division by the standard deviation, corrects the KL estimate, masks some off-policy answers, and replays the sampler's expert routes and sampling masks.
> - For agents, a model builds the exam: 1,827 synthetic environments and 4,417 tasks, kept only if 100 attempts solve them at least once.
> - V4 keeps GRPO for the specialists and replaces the final mixed RL stage with on-policy distillation from more than ten teachers.
> - V4.1 adds no new post-training algorithm. The update of 14 December 2026, V4.1-Flash-1214, reports no new post-training details.

**Next:** [Sparse attention and V3.2](deepseek-5-sparse-attention-and-v3-2.md): how DeepSeek made long contexts cheap enough for this much reasoning. A lightning indexer picks 2,048 tokens out of 128K for each query.

## References

- Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. GRPO, §4.1.
- DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). arXiv v1 (January 2025) and v2 (January 2026, the Nature text with supplement).
- D. Guo et al. [*DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*](https://www.nature.com/articles/s41586-025-09422-z). Nature 645, 633-638 (2025).
- DeepSeek-AI. [*DeepSeek-V3.2*](https://arxiv.org/abs/2512.02556). 2025. §3 on scaling GRPO and agentic tasks.
- DeepSeek-AI. [*DeepSeek-V4*](https://arxiv.org/abs/2606.19348). 2026. §5 on specialists and on-policy distillation.
- DeepSeek-AI. [*DeepSeek-V4.1-Flash*](https://arxiv.org/abs/2609.19969). 2026. §5.1.
- Z. Shao et al. [*DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning*](https://arxiv.org/abs/2511.22570). 2025.
- Model cards: [DeepSeek-R1-0528](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528), [DeepSeek-V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1), [DeepSeek-V3.2-Speciale](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Speciale).
- DeepSeek API Docs. [*Change Log*](https://api-docs.deepseek.com/updates). The entry of 14 December 2026, and the card of [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
- On this site: [the DeepSeek-R1 paper series](/papers/deepseek-r1) and [its demo](/papers/deepseek-r1/demo).
- Our scripts: `code/deepseek/part4_pg.py` (the policy gradient by hand), `part4_grpo.py` (GRPO by hand and in PyTorch), `figs_part4.py`, `shots_part4.py`.
