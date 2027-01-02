---
title: "GRPO: Learning from a Group of Answers"
description: "How a score becomes a change of the weights: the policy gradient from zero, the baseline, PPO's critic, and the group that replaces it in GRPO."
part: 2
covers: "§2.1, §2.2, §2.2.1"
date: 2026-11-21
tags: [deepseek, grpo, reinforcement-learning, ppo, reasoning]
---

DeepSeek-R1-Zero learned to reason from one short rule: try a question many times, then make the better tries more likely. This page derives that rule from zero and shows where GRPO came from. [The next page](#equation-1-term-by-term) reads the objective, and [the third](#equation-3-the-group-is-the-baseline) the group baseline, with code that runs.

{{FIG:p2_here|You are here. GRPO is the reinforcement learning step of the paper. It turns DeepSeek-V3-Base into R1-Zero, and it runs again in two of the four stages that make DeepSeek-R1.}}

## Three things the paper does {§2.1}

> [!PAPER] · §2.1 · page 5
> [![Section 2.1 of the paper, with heavily relied on large amounts of supervised data, even without using supervised, small amount of cold-start data, applies RL directly to the base model without any SFT data and Distill the reasoning capability highlighted](/img/papers/deepseek-r1/p2-overview.png)](/img/papers/deepseek-r1/p2-overview.png)
>
> **What it says:** earlier work "heavily relied on large amounts of supervised data". This paper improves reasoning with reinforcement learning "even without using supervised fine-tuning (SFT) as a cold start". Then it lists three results: R1-Zero, which "applies RL directly to the base model without any SFT data"; R1, which starts from "a small amount of cold-start data"; and models that "distill the reasoning capability" of R1.
>
> **What it means:**
>
> The usual way to teach a model a skill is to show it many worked examples. People write a good answer for each question, and the model learns to copy them. That is supervised fine-tuning. For long reasoning, such examples are slow and costly to write, and a person's solution is not always the best path for a model.
>
> This section says the authors tried something else first. They gave the base model only questions, a way to check the final answer, and a check that the reasoning sits inside its tags. No worked solutions at all. The result is R1-Zero. For R1 they first fine-tuned the base model on thousands of example answers, then ran RL.
>
> That RL model wrote about 600,000 reasoning examples, and about 200,000 other examples joined them. With this set they fine-tuned DeepSeek-V3-Base again, from the start, and then ran a last RL stage. The small models get supervised training on the same 800,000 examples.
>
> Every RL stage of R1-Zero and R1 uses one learning rule, and the small models use no RL at all. That rule is the subject of this page. [Part 4](part-4-r1-zero-and-the-aha-moment.md) shows what R1-Zero learned with it, [Part 5](part-5-the-r1-pipeline.md) the R1 recipe, and [Part 6](part-6-distillation.md) the small models.

## Learning without worked examples {§2.2}

> [!PAPER] · §2.2 · page 5
> [![The first paragraph of Section 2.2, with heavily depended on supervised data, which are time-intensive to gather, without any supervised data and pure reinforcement learning process highlighted](/img/papers/deepseek-r1/p2-pure-rl.png)](/img/papers/deepseek-r1/p2-pure-rl.png)
>
> **What it says:** their earlier reinforcement learning work "heavily depended on supervised data, which are time-intensive to gather". Here they test what a model can learn "without any supervised data", through "a pure reinforcement learning process".
>
> **What it means:**
>
> The "previous works" are DeepSeek's own. DeepSeekMath (Shao et al., 2024) first fine-tuned its model on 776,000 worked maths examples (its §3.1), and only then ran reinforcement learning on top.
>
> The new test removes the supervised step. The model gets no supervised fine-tuning on worked reasoning before RL. It has read a great deal of text in pretraining, maths included, but nobody tunes it to copy step-by-step solutions.
>
> It must find good reasoning by itself, guided only by a score at the end. Think of a student who has read many textbooks, but on the homework gets only "right" or "wrong" for each answer, never a model solution. If the student keeps trying, and keeps what worked, the student can still improve. The question is whether a language model can do the same at scale.

To learn from scores, the model needs a rule that turns a score into a change of its weights. Reinforcement learning has a name for the model in this role.

> [!DEFINITION] Policy
> In reinforcement learning, the **policy** is the thing that chooses actions. Here it is the language model itself. At each step it gives a probability to every possible next token, and sampling from them writes the answer. We write it $$\pi_\theta$$, where $$\theta$$ are the weights. $$\pi_\theta(o \mid q)$$ is the probability that the model writes the whole answer $$o$$ to the question $$q$$.

## Group Relative Policy Optimization {§2.2.1}

> [!PAPER] · §2.2.1 · page 5
> [![The start of Section 2.2.1, with save the training costs of RL, foregoes the critic model, typically the same size as the policy model, estimates the baseline from group scores instead and samples a group of outputs highlighted](/img/papers/deepseek-r1/p2-grpo-intro.png)](/img/papers/deepseek-r1/p2-grpo-intro.png)
>
> **What it says:** "to save the training costs of RL", they use GRPO, which "foregoes the critic model that is typically the same size as the policy model, and estimates the baseline from group scores instead". For each question, GRPO "samples a group of outputs".
>
> **What it means:**
>
> This one sentence carries three words that need background: critic, baseline and group. The rest of this section gives that background, one piece at a time. The short version is a cost argument. The usual algorithm, PPO (proximal policy optimization), trains a second large network next to the language model. GRPO removes that second network and uses a group of answers to the same question in its place.
>
> The authors chose GRPO because it is cheap, not because it is the only rule that works. The later long version of the paper compares the two on a maths task with a smaller model, and a well-tuned PPO comes close. GRPO is simpler and needs less memory.

### Background: the problem every policy-gradient method solves

Start with the simplest rule. The model writes an answer. Push the weights so that this answer becomes more likely, and push harder when the reward is larger. A negative reward turns the push round. This is the **policy gradient**, and its basic form is "reward times the gradient of the log-probability of the answer".

R. J. Williams published that form in 1992 under the name REINFORCE ([his paper](https://link.springer.com/article/10.1007/BF00992696), Theorem 1). It looks odd at first: why the logarithm? The next section derives it in two moves.

### From a score to a gradient

Start with the number that training should raise. It is the average reward of the model on one question:

$$
J(\theta) = \sum_{o} \pi_\theta(o \mid q)\, r(o)
$$

Here $$o$$ runs over every answer that the model could write to the question $$q$$. $$\pi_\theta(o \mid q)$$ is the chance that it writes this one, and $$r(o)$$ is the reward of that answer. We want the gradient $$\nabla_\theta J$$: the direction in which to move every weight so that $$J$$ goes up.

Nobody can list all possible answers. We can only let the model write some of them and take an average. So the gradient must also have the shape "chance times something", summed over the answers. Two moves bring it there.

**Move 1: only the chance depends on the weights.** A program computes the reward from the text, so $$r(o)$$ is a fixed number for each answer. The gradient passes it by and acts on the chance: $$\nabla_\theta J = \sum_o r(o)\, \nabla_\theta \pi_\theta(o \mid q)$$. But now the chance in front is gone, and this is no longer an average over sampled answers.

**Move 2: bring the chance back.** The slope of $$\log x$$ is $$1/x$$. By the chain rule, the gradient of $$\log \pi_\theta$$ is the gradient of $$\pi_\theta$$ divided by $$\pi_\theta$$. Multiply both sides by $$\pi_\theta$$:

$$
\nabla_\theta\, \pi_\theta(o \mid q) = \pi_\theta(o \mid q)\, \nabla_\theta \log \pi_\theta(o \mid q)
$$

Put this into the sum of Move 1. Every term has its chance in front again. So the sum is an average over answers that the model itself writes, and $$N$$ sampled answers $$o_1, \dots, o_N$$ estimate it:

$$
\nabla_\theta J = \sum_{o} \pi_\theta(o \mid q)\, r(o)\, \nabla_\theta \log \pi_\theta(o \mid q) \;\approx\; \frac{1}{N}\sum_{i=1}^{N} r(o_i)\, \nabla_\theta \log \pi_\theta(o_i \mid q)
$$

That is REINFORCE, and it explains the logarithm: it is the price of putting the chance back in front. Note what the formula never asks for: a gradient of the reward. The reward can be a program, a compiler or a person. So a rule that only says "right" or "wrong" can train a network, although it has no slope of its own.

{{FIG:rk2_moves|In short: the reward is a fixed number, so the gradient acts on the chance of each answer. The log puts the chance back in front, and then a few sampled answers can stand for all of them.}}

**Check it by hand.** Take the smallest possible model. It writes a right answer with chance $$p = 0.2$$ and a wrong one with chance 0.8. One weight $$z$$ sets the chance through a sigmoid, $$p = \sigma(z) = 1/(1+e^{-z})$$, which turns any number into one between 0 and 1. The reward is 1 or 0, so $$J = p$$.

The slope of the sigmoid is $$e^{-z}/(1+e^{-z})^2$$. The first factor $$1/(1+e^{-z})$$ is $$p$$, and the rest, $$e^{-z}/(1+e^{-z})$$, is $$1-p$$. So the slope is $$p(1-p) = 0.2 \times 0.8 = 0.16$$. That is the true gradient.

Now the REINFORCE way. The slope of $$\log p$$ is $$p(1-p)/p = 1 - p = 0.8$$. The slope of $$\log(1-p)$$ is $$-p(1-p)/(1-p) = -p = -0.2$$. Weight each by its chance and its reward:

$$
0.2 \times 1 \times 0.8 \;+\; 0.8 \times 0 \times (-0.2) = 0.16
$$

The two agree. [The maths of learning to reason](/writings/deepseek-the-maths-of-learning-to-reason/#rung-12-the-policy-gradient) in the DeepSeek section works the same rule on three answers.

### The baseline: why it is allowed, and why it helps

A small example shows the weakness. Say rewards are 1 for a right answer and 0 for a wrong one. Then wrong answers get a push of 0: the model learns nothing from its mistakes. Now say a different task gives rewards between 8 and 10. Every answer gets a large positive push, even the worst one. The model learns slowly, because the useful signal (9.8 is better than 8.1) hides in a large shared number.

The fix is to subtract a **baseline**: a guess of the usual reward for this question. Then only "better than usual" gets a positive push and "worse than usual" gets a negative one.

But every push has now changed. Is the average still the true gradient? Look at what the baseline $$b$$ takes away, averaged over all answers:

$$
\sum_{o} \pi_\theta(o \mid q)\, b\, \nabla_\theta \log \pi_\theta(o \mid q) = b \sum_{o} \nabla_\theta\, \pi_\theta(o \mid q) = b\, \nabla_\theta \sum_{o} \pi_\theta(o \mid q) = b\, \nabla_\theta 1 = 0
$$

The first step is Move 2 read backwards. The second takes the gradient after the sum, which gives the same result. The third uses one fact: the chances of all answers add up to 1, whatever the weights are. A number that never changes has gradient 0. So on average the baseline takes away nothing.

The proof has one condition. $$b$$ left the sum because it was the same number for every answer. It may depend on the question, but not on the answer that it judges. Williams states the same condition. Keep it in mind: GRPO's baseline breaks it a little, and [the third page](#what-the-group-mean-does-to-the-average-push) measures by how much.

What we can gain is less noise. In the small model, take $$b = 0.2$$, the average reward. A right answer now has weight $$+0.8$$ and a wrong one $$-0.2$$. The average push is $$0.2 \times 0.8 \times 0.8 + 0.8 \times (-0.2) \times (-0.2) = 0.128 + 0.032 = 0.16$$, as before.

The spread is smaller, though. The variance is the average of the squared push minus the square of the average push. Without the baseline it is $$0.2 \times 0.8^2 - 0.16^2 = 0.1024$$. With it, the two pushes are 0.64 and 0.04, and the variance is $$0.2 \times 0.64^2 + 0.8 \times 0.04^2 - 0.16^2 = 0.0576$$. That is 44% less, so about 44% fewer samples give the same accuracy.

This gain is usual, not certain. Give the small model $$p = 0.8$$. Without a baseline the variance is 0.0064. With the average reward 0.8 as the baseline it is 0.0576, nine times larger. Here the rare wrong answer, which had a push of 0, now gets a large one. The proof promises only that the average stays right.

The difference "reward minus baseline" has its own name.

> [!DEFINITION] Advantage
> The **advantage** of an answer is how much better it did than expected: its reward minus a baseline. A positive advantage means "do this more", a negative one means "do this less". In GRPO the advantage of answer $$i$$ is written $$A_i$$, and the baseline is the average reward of the group (Equation 3).

The hard part is the baseline. A question that the model nearly always solves should have a high baseline, and a hard question a low one. Something must estimate it for each question. PPO trains a network for that.

[The Road to R1](background-the-road-to-r1.md) tells how PPO came to language models through human feedback. Here we need only its structure.

### PPO and its critic

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1 · page 11
> [![Section 4.1.1 of DeepSeekMath with the PPO objective, Equation 1, and actor-critic RL algorithm and Generalized Advantage Estimation (GAE) highlighted](/img/papers/deepseek-r1/p2-dsm-ppo.png)](/img/papers/deepseek-r1/p2-dsm-ppo.png)
>
> **What it says:** PPO "is an actor-critic RL algorithm", widely used to fine-tune language models. It maximises an objective with a ratio of new to old probabilities, a clip with $$\varepsilon$$, and an advantage $$A_t$$ "computed by applying Generalized Advantage Estimation (GAE)".
>
> **What it means:**
>
> "Actor-critic" means two roles, and here two networks. (They can also share one network; the PPO paper allows both.) The actor is the policy: the language model that writes. The critic is a second network that watches each partial answer and predicts the reward still to come. Its prediction is the baseline. GAE is a recipe that combines those predictions, token by token, into an advantage for every token.
>
> Look at the shape of PPO's objective. It already has the ratio, the clip and the min. GRPO keeps all of that. GRPO changes where $$A$$ comes from. It also moves the KL penalty, a fee for drifting away from a reference model ([the next page](#the-kl-penalty-stay-near-the-reference) defines it).

> [!DEFINITION] Value model (critic)
> A network that reads the question and the first $$t$$ tokens of an answer and predicts the reward still to come. It is trained next to the policy. In language-model training it is usually a language model of the same size with a one-number output head.

GAE comes from [Schulman et al. (2015)](https://arxiv.org/abs/1506.02438), Equation 16. Write $$V_t$$ for the critic's guess just before token $$t$$, and $$r_t$$ for the reward that arrives at token $$t$$. An answer has $$T$$ tokens, and after the last one there is nothing left to guess, so $$V_{T+1} = 0$$. Then:

$$
\delta_t = r_t + \gamma V_{t+1} - V_t, \qquad A_t = \sum_{l=0}^{T-t} (\gamma\lambda)^l\, \delta_{t+l}
$$

$$\delta_t$$ is the surprise at token $$t$$: how much the outlook changed when this token was written. $$A_t$$ adds up the surprises from token $$t$$ to the end. $$\gamma$$ would make a late reward count less; we take $$\gamma = 1$$, because only the end of an answer is scored. $$\lambda$$ is a number from 0 to 1 that makes later surprises count less.

Set $$\lambda = 1$$ too, with one reward $$r$$ after the last token. Every guess in the middle then appears twice, once with a plus and once with a minus, and cancels:

$$
A_t = (V_{t+1} - V_t) + (V_{t+2} - V_{t+1}) + \dots + (r - V_T) = r - V_t
$$

So it is "reward minus baseline" again, and the baseline is the critic's guess at that token. Try it on three tokens with the guesses 0.5, 0.6 and 0.3 and a final reward of 1. The surprises are $$+0.1$$, $$-0.3$$ and $$+0.7$$. They add up to 0.5, which is $$1 - 0.5$$.

When each token has its own reward, $$r$$ becomes the sum of all rewards from token $$t$$ on, $$\sum_{j=t}^{T} r_j$$. PPO for language models is such a case, because it charges [a KL fee at every token](#why-the-kl-goes-into-the-loss-not-into-the-reward).

With $$\lambda = 0.95$$ the first token gets $$0.1 - 0.95 \times 0.3 + 0.95^2 \times 0.7 = 0.447$$. The final reward counts less, and the critic's own guesses count more. That is good only if the critic is good.

{{SCENE:ds_r2_critic|The critic guesses 0.5, 0.6 and 0.3 before the three tokens, and then the reward 1 arrives. Each change of the outlook is a block. The blocks move to the right and stack up to the advantage of token 1. With lambda 1 they add up to 0.5. With 0.95, the later blocks shrink and the sum is 0.447.}}

The later long version of the R1 paper (its Supplementary A.3) tests $$\lambda$$ on another model, DeepSeek-Coder-V2-Lite, with the MATH task. PPO did "considerably worse" than GRPO at $$\lambda = 0.95$$, and came close to it at 1.0. So PPO is sensitive to $$\lambda$$. The test does not show that poor guesses of the critic were the cause.

{{FIG:rk2_critic|In short: the critic guesses the final reward before each token. Its guesses move by +0.1, -0.3 and +0.7, and the moves add up to the reward minus the first guess: 1 - 0.5 = 0.5.}}

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1 · page 13
> [![A paragraph of DeepSeekMath with another model of comparable size as, substantial memory and computational burden, only the last token is assigned a reward score and uses the average reward of multiple sampled outputs highlighted](/img/papers/deepseek-r1/p2-dsm-burden.png)](/img/papers/deepseek-r1/p2-dsm-burden.png)
>
> **What it says:** the value function in PPO is "another model of comparable size as the policy model", which "brings a substantial memory and computational burden". Also, "only the last token is assigned a reward score", which makes a per-token value function hard to train. GRPO instead "uses the average reward of multiple sampled outputs" to the same question as the baseline.
>
> **What it means:**
>
> The first problem is size: a 7-billion-parameter policy gets a critic of about 7 billion parameters when the two are separate and equal in size. The critic is trained, so it also needs gradients and optimizer state.
>
> The second problem is the signal. The reward arrives once, after the last token. The critic must still guess it after token 5, token 50 and token 500. With only this one reward, it learns to make the squared distance between each guess and the final reward small. If each token also pays a KL fee, the critic must guess the reward minus the fees still to come. But early in an answer the end is hard to see, so its targets are noisy.
>
> The fix avoids the guessing. To know the usual reward for a question, just answer it several times and average. That average is a real measurement, not a prediction, and it costs no extra network.

The later long version of the R1 paper adds a reason that matters for long reasoning.

> [!PAPER] DeepSeek-AI, DeepSeek-R1, arXiv v2 (4 January 2026) · Supplementary A.3 · page 15
> [![A paragraph of the long version of the R1 paper, with inherently difficult, especially when only the final outcome reward is available and reflection and revision highlighted](/img/papers/deepseek-r1/p2-long-value.png)](/img/papers/deepseek-r1/p2-long-value.png)
>
> **What it says:** predicting the final reward from a partial answer is "inherently difficult, especially when only the final outcome reward is available". With long chains of thought, the model does "reflection and revision", so early content "may later be revised or contradicted".
>
> **What it means:**
>
> Picture a critic reading a reasoning model halfway through, just after a wrong intermediate result. Is the answer doomed? Not if the model later writes "Wait, let me check" and fixes it. R1-Zero does stop and go over its steps again, though the paper's example ends before any repair ([Part 4](r1-zero-aha-moment.md)). A critic that judges partial answers would often be wrong about such answers. GRPO judges only complete answers, so this problem does not occur.

How big is the saving? Our script counts the memory for the weights, their gradients and the optimizer state only, with all models on the GPUs at once. A trained model with mixed-precision Adam keeps about 16 bytes per parameter (bf16 weights and gradients, fp32 master weights and two fp32 Adam moments). A frozen model that only runs forward needs 2 bytes per parameter. We assume the critic and the reward model have the same size as the policy.

```text
== 7B policy: 7B parameters per model
PPO                  policy 112 + reference 14 + reward model 14 + value model 112 = 252 GB
GRPO, reward model   policy 112 + reference 14 + reward model 14 = 140 GB
GRPO, rule rewards   policy 112 + reference 14 = 126 GB
GRPO with rule rewards needs 50% of the memory of PPO; it saves 126 GB
80 GB GPUs just to hold these (rounded up): PPO 4, GRPO with rule rewards 2
the value model alone: 112 GB, 2 GPUs of 80 GB (rounded up)

== DeepSeek-V3 size: 671B parameters per model
PPO                  policy 10,736 + reference 1,342 + reward model 1,342 + value model 10,736 = 24,156 GB
GRPO, reward model   policy 10,736 + reference 1,342 + reward model 1,342 = 13,420 GB
GRPO, rule rewards   policy 10,736 + reference 1,342 = 12,078 GB
GRPO with rule rewards needs 50% of the memory of PPO; it saves 12,078 GB
80 GB GPUs just to hold these (rounded up): PPO 302, GRPO with rule rewards 151
the value model alone: 10,736 GB, 135 GPUs of 80 GB (rounded up)
```

For a model the size of DeepSeek-V3 (671 billion parameters, see [the V3 architecture](/writings/deepseek-2-the-v3-architecture/)), the critic alone would take 10,736 GB in this count. That is 135 GPUs of 80 GB only to hold one network. R1-Zero also needs no neural reward model: its rewards for accuracy and format are rules in a program ([Part 3](part-3-rewards-and-the-template.md)). So GRPO in R1-Zero trains one large network and keeps one frozen copy.

These numbers are a rough count. Real training adds activations and the memory for sampling. A lab can also move a model off the GPUs while it is not in use.

{{FIG:p2_ppo_grpo|PPO and GRPO side by side. PPO keeps four models and trains two of them, the policy and the value model. GRPO as used for R1-Zero trains only the policy, keeps a frozen reference, scores answers with a program, and has no critic. The memory figures come from our script.}}

### Where GRPO came from

GRPO was not new in R1. DeepSeek introduced it a year earlier, in the DeepSeekMath paper, to train a 7B maths model.

> [!PAPER] Shao et al. (2024), DeepSeekMath · Figure 4 · page 13
> [![Figure 4 of DeepSeekMath. Top: PPO, where the policy's output goes to a reference model, a reward model and a value model; the reward and the value feed GAE, which gives A. Bottom: GRPO, where the policy writes outputs o1 to oG, a reward model gives r1 to rG, and a group computation gives A1 to AG. Trained models are yellow, frozen models blue. GRPO foregoes the value model and estimating the baseline from group scores are highlighted](/img/papers/deepseek-r1/p2-dsm-figure4.png)](/img/papers/deepseek-r1/p2-dsm-figure4.png)
>
> **What it says:** "GRPO foregoes the value model, instead estimating the baseline from group scores, significantly reducing training resources."
>
> **What it means:**
>
> Read the two rows from left to right. In the PPO row, one output $$o$$ goes to three models, and the yellow value model is trained. In the GRPO row, the policy writes $$G$$ outputs to the same question $$q$$. Each gets a reward. The box "Group Computation" turns the $$G$$ rewards into $$G$$ advantages. The yellow value model is gone.
>
> Notice where the KL arrow points. In PPO it joins the reward, before GAE. In GRPO it goes straight back to the policy. The next box explains that difference.

> [!PAPER] Shao et al. (2024), DeepSeekMath · Equation 3 · page 13
> [![Equation 3 of DeepSeekMath, the GRPO objective with a sum over the G outputs, 1 over the length of output i, a sum over its tokens t, and the min of the ratio times A hat i t and the clipped ratio times A hat i t, minus beta times the KL; with instead of adding KL and directly adding the KL divergence highlighted](/img/papers/deepseek-r1/p2-dsm-eq3.png)](/img/papers/deepseek-r1/p2-dsm-eq3.png)
>
> **What it says:** the GRPO objective averages over the $$G$$ outputs, and inside each output it averages over its tokens: $$\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}$$. The ratio is per token, $$\frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,<t})}$$. And "instead of adding KL penalty in the reward, GRPO regularizes by directly adding the KL divergence" to the loss.
>
> **What it means:**
>
> This is GRPO in its original, more detailed form. R1's Equation 1 is the same idea written in a shorter way. Two details matter here and below. First, everything is per token: each token has its own ratio, and an answer's score is the average over its tokens. Second, the KL term sits in the loss, outside the advantage, so it does not mix into the group comparison.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.2 · page 14
> [![Section 4.1.2 of DeepSeekMath, with subtracting the group average and dividing by the group standard deviation and sets the advantages highlighted](/img/papers/deepseek-r1/p2-dsm-outcome.png)](/img/papers/deepseek-r1/p2-dsm-outcome.png)
>
> **What it says:** the $$G$$ rewards are normalised "by subtracting the group average and dividing by the group standard deviation". With a single reward at the end, this "sets the advantages" of all tokens of an output to the same normalised reward.
>
> **What it means:**
>
> This is the "group relative" in the name. Each answer is graded on a curve, against the other answers to the same question. And each token of an answer gets the grade of the whole answer. The method does not try to say which token was the good one.
>
> A positive advantage encourages the sampled tokens in their context, and a negative one discourages them. To be in every good answer is not enough. A first token that all answers share, good and bad, gets pushes that cancel at ratio 1 when the lengths are equal.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.2 · page 15
> [![The training settings of DeepSeekMath-RL, with The KL coefficient is 0.04, we sample 64 outputs and single update following each exploration stage highlighted](/img/papers/deepseek-r1/p2-dsm-settings.png)](/img/papers/deepseek-r1/p2-dsm-settings.png)
>
> **What it says:** "The KL coefficient is 0.04. For each question, we sample 64 outputs." The policy has "a single update following each exploration stage".
>
> **What it means:**
>
> These are the first published GRPO settings: $$\beta = 0.04$$ and a group of $$G = 64$$. Keep them in mind. R1 v1 does not give its own values; the later version does, and they differ (below).

Here is the whole loop on a real group from our run. The model is Qwen2.5-0.5B-Instruct, the question comes from GSM8K, and the details are [on the third page](#one-real-grpo-step-on-a-small-model).

{{FIG:p2_loop|The GRPO loop on our real group. One GSM8K question, eight answers sampled from the model, a reward of 1 for a right final answer and 0 for a wrong one, the group-normalised advantages of Equation 3, and an update that raises the answers with a positive advantage.}}

> [!TAKEAWAYS] Key takeaways
> - Every RL stage of R1-Zero and R1 uses one learning rule, GRPO. R1 also has supervised stages. The distilled models get only SFT, on the set of 800,000 examples that also trained R1.
> - The policy gradient (REINFORCE, 1992) averages "reward times the gradient of the log-probability" over sampled answers. The log is what turns the gradient into an average that sampling can estimate.
> - The reward needs no gradient, so a program that says "right" or "wrong" is enough.
> - A baseline that does not depend on the judged answer leaves the average push the same. A good one also makes it less noisy: in our two-answer model the variance falls from 0.1024 to 0.0576.
> - PPO gets its baseline from a critic. With $$\gamma = \lambda = 1$$ and one reward at the end, GAE is that reward minus the critic's guess.
> - PPO with a separate critic trains a second network about as large as the policy. For a 7B policy our count gives 252 GB for PPO with a reward model and 126 GB for GRPO with rule rewards, half. The critic alone is 112 GB of the difference.
> - GRPO replaces the critic with a measurement: sample $$G$$ answers to the same question and use the mean reward of the group as the baseline.

Next: [the GRPO objective, term by term](#equation-1-term-by-term).

<!--PAGE
slug: r1-the-grpo-objective
title: "The GRPO Objective, Term by Term"
description: "Equations 1 and 2 of DeepSeek-R1, derived step by step: the ratio, the clip, and a KL estimate that is never negative."
covers: "§2.2.1, Equations 1 and 2"
-->

[The page before](#group-relative-policy-optimization) derived the policy gradient and replaced PPO's critic with a group of answers. This page reads the objective that R1 is trained with. Its three devices, the ratio, the clip and the KL term, each get a derivation and a sum you can check by hand.

## Equation 1, term by term {§2.2.1}

> [!PAPER] · Equation 1 · page 5
> [![Equation 1 of the paper, highlighted: J GRPO of theta equals the expectation over a question q and a group of G outputs from pi theta old, of 1 over G times the sum over i of the min of the ratio times A i and the clipped ratio times A i, minus beta times the KL divergence between pi theta and pi ref](/img/papers/deepseek-r1/p2-eq1.png)](/img/papers/deepseek-r1/p2-eq1.png)
>
> **What it says:** the policy is trained by maximising $$\mathcal{J}_{GRPO}(\theta)$$, an average over a group of $$G$$ outputs of a clipped, ratio-weighted advantage, minus $$\beta$$ times a KL divergence to a reference policy.
>
> **What it means:**
>
> In words: sample a group, then make the good answers more likely and the bad ones less likely. Take away the reward for large changes, and pull toward a reference model. Each part of the equation does one of these jobs. We read them one at a time below.

If logs, averages or gradients are rusty, [the maths page of the DeepSeek section](/writings/deepseek-10-the-maths-from-zero/) builds each of them from zero.

Here is Equation 1 again, the same as the paper. It writes the chance of a whole answer. DeepSeekMath and real code use the chance of each token, and we read the short form in that way. [A section below](#the-papers-ratio-is-for-a-whole-answer-code-uses-tokens) shows that the two are not the same.

$$
\mathcal{J}_{GRPO}(\theta) = \mathbb{E}\Big[q \sim P(Q),\ \{o_i\}_{i=1}^{G} \sim \pi_{\theta_{old}}(O \mid q)\Big]
\frac{1}{G}\sum_{i=1}^{G}\left( \min\!\left( \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)} A_i,\ \text{clip}\!\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)}, 1-\varepsilon, 1+\varepsilon\right) A_i \right) - \beta\, \mathbb{D}_{KL}\!\left(\pi_\theta \,\|\, \pi_{ref}\right) \right)
$$

{{FIG:sk2_parts|In short: Equation 1 has four pieces. One samples a group, one raises good answers and lowers bad ones, one takes away the reward for large changes, and one pulls the model toward a reference. None of them is a hard limit.}}

### The expectation: where the data comes from

$$\mathbb{E}[\dots]$$ means "on average over". The bracket says what we average over. $$q \sim P(Q)$$ picks a question from the training set. $$\{o_i\}_{i=1}^{G} \sim \pi_{\theta_{old}}(O \mid q)$$ samples $$G$$ answers to that question from $$\pi_{\theta_{old}}$$. In code, the expectation is just a batch: many questions, $$G$$ answers each.

Why $$\pi_{\theta_{old}}$$ and not $$\pi_\theta$$? Sampling long answers is the slow part of training. So the trainer samples a big batch once, with a frozen copy of the weights. Then it makes several gradient steps on that batch. During those steps the weights $$\theta$$ move, but the answers were written by the old weights $$\theta_{old}$$. The equation must correct for that, and the ratio does it.

Without the correction, the update would describe a model that no longer exists.

> [!DEFINITION] Old policy
> $$\pi_{\theta_{old}}$$ is the model as it was when the current batch of answers was sampled. It is the same network as $$\pi_\theta$$, frozen at an earlier moment. It needs no second copy of the weights: its log-probabilities are computed once and stored.

### The ratio: how much more likely is this answer now

We want the average reward of the **new** model, but the answers came from the **old** one. Take the sum for $$J$$ and multiply and divide every term by the old probability:

$$
J(\theta) = \sum_{o} \pi_\theta(o \mid q)\, r(o) = \sum_{o} \pi_{\theta_{old}}(o \mid q)\, \frac{\pi_\theta(o \mid q)}{\pi_{\theta_{old}}(o \mid q)}\, r(o)
$$

The value has not changed, because the old probability cancels. The reading has. The old probability now stands in front, so this is an average over answers of the old model, each with a correction factor.

The trick is called **importance sampling**. It needs one condition: an answer that the new model can write must have some chance under the old one. A plain softmax gives every token some chance. Sampling tricks such as top-k and top-p do not, because they set some chances to 0. The correction factor of answer $$i$$ is the ratio:

$$
\rho_i = \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)}
$$

PPO writes it $$r_t(\theta)$$ (its §3); we use $$\rho$$, because $$r$$ is the reward here. Check it on a model that has only two answers. The old weights give the right answer 0.20 and the wrong one 0.80. After an update they are 0.25 and 0.75. The ratios are $$0.25/0.20 = 1.25$$ and $$0.75/0.80 = 0.9375$$. Weigh the old model's answers with them, with reward 1 for right and 0 for wrong:

$$
0.20 \times 1.25 \times 1 \;+\; 0.80 \times 0.9375 \times 0 = 0.25
$$

That is the average reward of the new model, and the new model never wrote an answer.

{{SCENE:ds_r2_weigh|Ten answers of the old model stand in a row, two right and eight wrong. The depth of each block is its ratio. When the new model gives the right answer 0.25 in place of 0.20, the two right blocks grow to 1.25 and the eight wrong ones shrink to 0.9375, and the floor they cover stays the same. At 0.60, the two right blocks are 3 deep: two answers of ten carry six tenths of the weight.}}

The scene also shows the danger. If the new model moves far, to 0.60 for the right answer, the ratios are 3 and 0.5. The average is still correct.

But two of the ten answers now carry 60% of all the weight, so one lucky or unlucky sample moves the result a lot. Large ratios mean noisy updates. This is why the objective also needs the clip below.

The ratio has the same meaning for one token. Say the old model gave it probability 0.20 and the new one gives it 0.25. The ratio is 1.25, so the token is now 25% more likely. A ratio of 1 means no change.

Only the ratio of the whole answer makes the average exact. Say an answer needs two right tokens, and the chance of each rises from 0.5 to 0.6. The true success rate is now $$0.6^2 = 0.36$$. One token's ratio gives $$0.25 \times 1.2 = 0.30$$; the product of both gives $$0.25 \times 1.44 = 0.36$$.

The per-token objective of real code is thus not this exact average. It avoids a product of many ratios, but it also divides each answer by its length. That can turn the gradient of a batch round even when every ratio is 1, as [a section below](#the-papers-ratio-is-for-a-whole-answer-code-uses-tokens) shows.

In code we never divide two small probabilities. We store log-probabilities and use $$\rho = \exp(\log \pi_\theta - \log \pi_{\theta_{old}})$$. The two forms are equal, and the second one is far more stable with very small probabilities.

At the first step on a new batch, $$\theta = \theta_{old}$$, so every ratio is exactly 1. The reward part of the objective (the clipped term, or surrogate) is then $$\frac{1}{G}\sum_i A_i$$. That is 0, because the advantages of a group sum to zero.

The full objective also subtracts $$\beta$$ times the KL to the reference. The exact KL is 0 only when the current model equals the reference. The estimate of Equation 2 is also 0 when the two agree on every sampled token, even if they differ elsewhere. The two models are equal at the very start of training. They are also equal in our real run below, where the reference is a copy of the current weights.

Later in training the two can differ, so the KL term can be above 0 even at the first step on a batch. It is 0 again each time the policy is copied into the reference.

Either way, a reward part with the value 0 can still have a gradient that is not 0. Our mixed group below is such a case. When all rewards are equal, every advantage is 0, and then this gradient is 0 too.

The bottom of the ratio is a fixed number, so the gradient acts on the top only. Then Move 2 of [the first page](#from-a-score-to-a-gradient) applies:

$$
\nabla_\theta\, \rho_i = \frac{\nabla_\theta\, \pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)} = \rho_i\, \nabla_\theta \log \pi_\theta(o_i \mid q)
$$

At $$\rho_i = 1$$ the gradient of $$\rho_i A_i$$ is thus $$A_i \nabla_\theta \log \pi_\theta(o_i \mid q)$$. For whole answers, that has the form of REINFORCE, with $$A_i$$ as the weight. The average is not the same as with a fixed baseline, because $$A_i$$ depends on the whole group ([the next page](#what-the-group-mean-does-to-the-average-push) measures it). (In code, the old log-probabilities must be a detached copy, `logp.detach()`. If not, the ratio is a constant 1 and has no gradient.) Our real run shows both facts.

### The clip and the min: no reward for a large step

A step can be too large. One lucky batch could push the probability of some answer from 0.2 to 0.9, and the model would forget other useful behaviour. PPO's clip removes the reward for moving each probability too far from the old model in one batch.

> [!PAPER] Schulman et al. (2017), PPO · §3 · page 3
> [![Section 3 of the PPO paper, with the clipped objective L CLIP, Equation 7, and removes the incentive for moving r t outside of the interval and pessimistic bound highlighted](/img/papers/deepseek-r1/p2-ppo-clip.png)](/img/papers/deepseek-r1/p2-ppo-clip.png)
>
> **What it says:** clipping the ratio "removes the incentive for moving $$r_t$$ outside of the interval $$[1-\epsilon, 1+\epsilon]$$". Taking the minimum of the clipped and unclipped terms makes the objective "a lower bound (i.e., a pessimistic bound)". The suggested value is $$\epsilon = 0.2$$.
>
> **What it means:**
>
> $$\text{clip}(\rho, 0.8, 1.2)$$ holds the ratio inside $$[0.8, 1.2]$$: a ratio of 1.5 becomes 1.2, and 0.5 becomes 0.8. Once a good token is more than 20% more likely than in the old model, the objective stops paying for more. The gradient of that token's term becomes zero, so this term stops pushing it. This is a missing incentive, not a hard limit. Every token shares the same weights. So the push from other tokens, the KL term or Adam's momentum can still move it past 1.2.
>
> The min makes the clip one-sided, in the careful direction. Say a step went the wrong way and a good answer became less likely. Then the min keeps the unclipped term, so the error is still fully penalised. Only "too much of a good thing" is cut off. That is why the authors call it pessimistic.

**From the min to two simple cases.** The formula looks complicated, but it says only this:

$$
\min\!\big(\rho A,\ \text{clip}(\rho, 1-\varepsilon, 1+\varepsilon)\, A\big) = \begin{cases} A \cdot \min(\rho,\ 1+\varepsilon) & \text{if } A > 0 \\ A \cdot \max(\rho,\ 1-\varepsilon) & \text{if } A < 0 \\ 0 & \text{if } A = 0 \end{cases}
$$

Take $$A > 0$$. The smaller product is the one with the smaller factor, $$\rho$$ or its clipped value. The clip makes $$\rho$$ smaller only above $$1+\varepsilon$$. Below $$1-\varepsilon$$ it makes $$\rho$$ larger, so there the min keeps the plain $$\rho$$.

For $$A < 0$$ everything turns round, because a negative factor reverses the order. The smaller product now has the *larger* factor, and the clip makes $$\rho$$ larger only below $$1-\varepsilon$$. With $$\varepsilon = 0.2$$ and $$A = -1$$, a ratio of 0.5 gives $$-1 \times \max(0.5, 0.8) = -0.8$$, and a ratio of 1.3 gives $$-1.3$$.

The clip and the min are a design choice of PPO, not a result that follows from the policy gradient. The PPO paper also tried a KL penalty with a fixed or a changing weight, and the clip did best in its tests (its §6.1). Two facts can be checked. The result is never above $$\rho A$$, because a min is never above either of its two parts. And at $$\rho = 1$$ the slope is still $$A$$, so for whole answers the first step has the form of REINFORCE, with $$A$$ as the weight.

The picture shows one token's term as a function of the ratio. The dashed line is $$\rho A$$ without the clip; the solid line is what Equation 1 uses.

{{FIG:p2_clip|One token of Equation 1 as a function of the ratio, with epsilon 0.2. Left, a good answer (A = +1): the term rises with the ratio and goes flat above 1.2. Right, a bad answer (A = -1): the term falls with the ratio and goes flat below 0.8. The dot is the start, ratio 1. The shaded band is the interval from 0.8 to 1.2.}}

Our script computes the term and its slope (the gradient with respect to $$\rho$$) for a few ratios. A slope of 0 means that this term gives the token no push. Other tokens and the KL term can still move it. Exactly at 1.2 or 0.8 the line has a corner.

```text
== 2. One token of Equation 1: min(rho*A, clip(rho, 0.8, 1.2)*A), epsilon = 0.2
  rho  |  A=+1: term   d/d(rho) |  A=-1: term   d/d(rho)
  0.5  |  +0.50       +1.0     |  -0.80       +0.0
  0.7  |  +0.70       +1.0     |  -0.80       +0.0
  0.9  |  +0.90       +1.0     |  -0.90       -1.0
  1.0  |  +1.00       +1.0     |  -1.00       -1.0
  1.1  |  +1.10       +1.0     |  -1.10       -1.0
  1.3  |  +1.20       +0.0     |  -1.30       -1.0
  1.5  |  +1.20       +0.0     |  -1.50       -1.0
```

Read the left half. For a good answer, ratios below 1.2 keep a slope of +1: keep raising it. At 1.3 and 1.5 the slope is 0: it has risen enough for this batch. Now the right half. For a bad answer at ratio 0.5 or 0.7 the slope is 0: it has already dropped enough. At 1.3 the bad answer became *more* likely by mistake, and the slope stays at -1, so the error is corrected.

### The average over the group: 1/G

$$\frac{1}{G}\sum_{i=1}^{G}$$ averages the $$G$$ answers of one question, so a question counts the same whether $$G$$ is 8 or 64. Inside each answer, DeepSeekMath's version has a second average, over tokens. We come to it in the per-token section.

### The KL penalty: stay near the reference

$$-\beta\, \mathbb{D}_{KL}(\pi_\theta \,\|\, \pi_{ref})$$ subtracts a cost for moving away from a reference model. The clip acts inside one batch. The KL term acts over many batches: it discourages drift from the current reference. It is a pull, not a wall. And when the reference itself is refreshed during the run, drift from the first model can add up. $$\beta$$ sets how strong that pull is.

> [!DEFINITION] Reference policy
> $$\pi_{ref}$$ is a frozen copy of the model, usually the model before reinforcement learning started. It only runs forward passes. The later long version of the paper replaces it with the latest policy every 400 steps. The pull is then toward a recent model, not the first one.

> [!DEFINITION] KL divergence
> A measure of how different two probability distributions are: $$\mathbb{D}_{KL}(p \,\|\, r) = \sum_x p(x) \log \frac{p(x)}{r(x)}$$. It is 0 when $$p = r$$ and positive otherwise. It is not symmetric: here the sum is weighted by the policy's own probabilities $$p = \pi_\theta$$.

### The paper's ratio is for a whole answer; code uses tokens

R1's Equation 1 writes $$\pi_\theta(o_i \mid q)$$, the probability of the whole answer. A language model writes the answer token by token, so this is a product: $$\pi_\theta(o_i \mid q) = \prod_t \pi_\theta(o_{i,t} \mid q, o_{i,<t})$$. The ratio of the whole answer is then the product of the ratios of its tokens.

A product of many numbers near 1 can be far from 1, when they lean the same way. Our script shows it:

```text
== 5. One ratio for a whole answer, or one per token
each of 300 tokens has ratio 1.01: ratio of the whole answer = 1.01^300 = 19.79
each of 300 tokens has ratio 0.99: ratio of the whole answer = 0.99^300 = 0.04904
each of 1000 tokens has ratio 1.01: ratio of the whole answer = 1.01^1000 = 2.096e+04
```

If each of 300 tokens becomes 1% more likely, the whole-answer ratio is 19.79. If each becomes 1% less likely, it is 0.049. Changes in both directions can cancel. For a good answer, a clip at 1.2 would then stop the push on most long answers whose tokens all became a little more likely. R1's answers run to thousands of tokens.

So in practice the ratio and the clip apply to each token, and an answer's score is the mean over its tokens. The order matters. For each token, take the smaller of $$\rho A$$ and $$\text{clip}(\rho)\, A$$, and only then average. With $$A = 1$$ and the ratios 1.5 and 0.9, that gives $$(1.2 + 0.9)/2 = 1.05$$. Clipping the mean ratio would give 1.2.

This is DeepSeekMath's Equation 3. Our code computes it. TRL's `GRPOTrainer` gives the same loss with `loss_type='grpo'`, the same `beta` and `epsilon`, and `use_bias_correction_kl=False`. (TRL's defaults differ, as [the next page](#method-2-trls-grpotrainer) shows.)

$$
\mathcal{J}_{GRPO}(\theta) = \mathbb{E}\left[ \frac{1}{G}\sum_{i=1}^{G} \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \Big( \min\!\big(\rho_{i,t} A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\, A_i\big) - \beta\, \mathbb{D}_{KL}\!\left(\pi_\theta \,\|\, \pi_{ref}\right) \Big) \right], \qquad \rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,<t})}
$$

$$|o_i|$$ is the number of tokens of answer $$i$$, and $$o_{i,<t}$$ are the tokens before token $$t$$. The paper gives the advantage a token label too, $$\hat{A}_{i,t}$$. We write $$A_i$$, because every token of an answer gets the same value.

{{FIG:rk2_zoom|In short: 300 tokens that each become 1% more likely make the whole answer 19.79 times more likely. A clip on the whole answer would stop it. A clip on each token lets it pass.}}

The two forms are different objectives, not two spellings of one. With two tokens at ratio 1.1 each, the whole-answer ratio is 1.21. For a good answer it is clipped, but each token alone is not. R1 prints only the short form. That it stands for the per-token version is our reading.

At the first step on a batch, where every ratio is 1, the two are close relatives. The log of a product is a sum of logs, so the gradient for a whole answer is the sum over its tokens:

$$
\nabla_\theta \log \pi_\theta(o_i \mid q) = \sum_{t=1}^{|o_i|} \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})
$$

The per-token form has the same sum, divided by $$|o_i|$$. So the reward term pushes each answer alone in the same direction. (A KL term that is not 0 can still turn the whole step.) The batch may not be pushed the same way. Say a good answer of 4 tokens pushes one weight by $$+2$$, and a bad answer of 1 token by $$-1$$. Whole answers give $$(2 - 1)/2 = 0.5$$. Token means give $$(2/4 - 1/1)/2 = -0.25$$, the other way.

So, with all else equal, a token in an answer of 400 tokens counts a quarter as much as one in an answer of 100. This has a side effect. With all else equal, a long wrong answer is pushed down less at each token than a short wrong one. [Liu et al. (2025)](https://arxiv.org/abs/2503.20783) call it a length bias, and argue that it explains a part of the growing answers in R1-Zero-like training.

## Equation 2: a KL that is never negative {§2.2.1}

> [!PAPER] · Equation 2 · page 5
> [![Equation 2 of the paper, highlighted: D KL of pi theta and pi ref equals pi ref of o i given q over pi theta of o i given q, minus the log of the same ratio, minus 1](/img/papers/deepseek-r1/p2-eq2.png)](/img/papers/deepseek-r1/p2-eq2.png)
>
> **What it says:** $$\mathbb{D}_{KL}(\pi_\theta \,\|\, \pi_{ref}) = \frac{\pi_{ref}(o_i \mid q)}{\pi_\theta(o_i \mid q)} - \log\frac{\pi_{ref}(o_i \mid q)}{\pi_\theta(o_i \mid q)} - 1$$.
>
> **What it means:**
>
> The true KL is a sum over every possible answer, and there are far too many answers to sum. So the paper uses an estimate from the answers it already sampled. This particular formula is known as the "k3" estimator, from a 2020 note by John Schulman. Its two useful properties are shown below with numbers.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1 · page 14
> [![The KL estimator in DeepSeekMath, Equation 4, with unbiased estimator (Schulman, 2020) and guaranteed to be positive highlighted](/img/papers/deepseek-r1/p2-dsm-kl.png)](/img/papers/deepseek-r1/p2-dsm-kl.png)
>
> **What it says:** they estimate the KL "with the following unbiased estimator (Schulman, 2020)", per token, "which is guaranteed to be positive".
>
> **What it means:**
>
> "Unbiased" means that on average the estimate equals the true KL, when the tokens come from the current policy. "Guaranteed to be positive" means that each single estimate is at least 0 (it is 0 exactly when the two models give that token the same probability). The simple estimate $$\log \frac{\pi_\theta}{\pi_{ref}}$$ is also unbiased, but a single value can be negative. That is not an error. Single values of a fair estimate land on both sides of the truth, and only their average has to equal the KL. The cost is noise: the positive and negative values cancel only over many samples.

Take one sampled token $$o$$ and call the ratio of the two models $$x$$. Equation 2 is then:

$$
k_3(x) = x - \log x - 1, \qquad x = \frac{\pi_{ref}(o)}{\pi_\theta(o)}
$$

**Where it comes from.** The definition of the KL already gives an estimate: sample tokens from the policy and average $$k_1 = -\log x$$. That is fair but noisy. [Schulman's note](http://joschu.net/blog/kl-approx.html) adds a second term, $$x - 1$$, whose average is exactly 0. Adding zero on average cannot change the answer, but it can cancel noise: when $$-\log x$$ is below zero, $$x - 1$$ is above it. The sum of the two is $$k_3$$.

**Why its average is the true KL.** Weigh each token by its chance under the policy and split the bracket into its three parts:

$$
\sum_{o} \pi_\theta(o)\left(\frac{\pi_{ref}(o)}{\pi_\theta(o)} - 1 - \log\frac{\pi_{ref}(o)}{\pi_\theta(o)}\right) = \underbrace{\sum_{o} \pi_{ref}(o)}_{=\,1} - \underbrace{\sum_{o} \pi_\theta(o)}_{=\,1} + \sum_{o} \pi_\theta(o) \log\frac{\pi_\theta(o)}{\pi_{ref}(o)} = \mathbb{D}_{KL}(\pi_\theta \,\|\, \pi_{ref})
$$

In the first part $$\pi_\theta$$ cancels, and the chances of the reference add up to 1. In the second, the chances of the policy add up to 1. The two ones cancel. In the third, the minus sign turns the fraction in the log over, and what is left is the definition of the KL. Note where the weights came from: the tokens must be sampled from $$\pi_\theta$$ itself. After the first step on a batch they come from the old policy, and the average can miss the KL.

Say the policy gives two tokens 0.2 and 0.8, and the old policy and the reference both give 0.5 and 0.5. The true KL is 0.193. The average of $$k_3$$ over tokens of the old policy is 0.339, which is 76% too high.

**Why it is never negative.** Look at the slope of $$k_3$$. The slope of $$x$$ is 1 and the slope of $$\log x$$ is $$1/x$$, so:

$$
k_3'(x) = 1 - \frac{1}{x}, \qquad k_3(1) = 1 - \log 1 - 1 = 0
$$

Below $$x = 1$$ the slope is negative, so the curve falls toward 1. Above $$x = 1$$ it is positive, so the curve rises again. The lowest point is thus at $$x = 1$$, and there the value is 0. In other words, $$\log x$$ never rises above the straight line $$x - 1$$, and $$k_3$$ is the gap between them.

{{FIG:rk2_tangent|In short: the straight line x - 1 touches log x at x = 1 and lies above it everywhere else. Equation 2 is the height of the gap. At x = 2 the gap is 1 - 0.693 = 0.307.}}

**Why it is calm near the reference.** Let the two models almost agree, $$x = 1 + u$$ with a small $$u$$. There, $$\log(1+u)$$ is close to $$u - \frac{1}{2}u^2$$. Put that into both estimates:

$$
k_1(1+u) \approx -u, \qquad k_3(1+u) \approx \tfrac{1}{2}u^2
$$

With $$u = 0.1$$ these are $$-0.1$$ and 0.005; the exact values are $$-0.0953$$ and 0.0047. So one value of $$k_1$$ can be 20 times larger than one value of $$k_3$$, with either sign, while their averages are the same.

Now with numbers. The first table is $$k_1 = -\log x$$ (the simple estimate) and $$k_3$$ for a few ratios. Then two small distributions over 5 tokens, the exact KL, and 100,000 sampled tokens:

```text
== 3. Equation 2, the k3 estimator: x - log x - 1 with x = pi_ref / pi_theta
   x      k1 = -log x    k3 = x - log x - 1
  0.25     +1.3863         0.6363
  0.50     +0.6931         0.1931
  0.90     +0.1054         0.0054
  1.00     +0.0000         0.0000
  1.10     -0.0953         0.0047
  2.00     -0.6931         0.3069
  4.00     -1.3863         1.6137
pi_theta = [0.500, 0.200, 0.150, 0.100, 0.050]
pi_ref   = [0.400, 0.300, 0.100, 0.100, 0.100]
true KL(pi_theta || pi_ref) = sum pi_theta log(pi_theta/pi_ref) = 0.05664
exact average of k3 under pi_theta                         = 0.05664
100,000 tokens sampled from pi_theta: mean k1 0.05613 (std 0.3213, 25.0% of samples below 0)
                                      mean k3 0.05662 (std 0.0659, smallest 0.0000)
```

Check one row by hand. For $$x = 2$$: $$2 - \log 2 - 1 = 2 - 0.6931 - 1 = 0.3069$$. Both estimators average to about the true KL of 0.0566. But a single $$k_1$$ is below zero for 25% of the sampled tokens. Its spread (0.3213) is also almost five times the spread of $$k_3$$ (0.0659).

Both are fair on average, so the gain from $$k_3$$ is not that it is "more right". In this example the gain is a smaller spread for the same average, so fewer samples give a steady estimate. That is not a law: when the reference gives a rare token much more probability than the policy does, $$k_3$$ can spread more than $$k_1$$.

{{SCENE:ds_r2_valley|The KL estimate of one token as a landscape. One direction is the chance that the policy gives the token, the other the chance that the reference gives it, and the height is the estimate. Equation 2 is a valley: its floor is the diagonal where the two models agree, and no point lies below zero. The plain estimate k1 is a slope that goes through the zero plane: at policy 0.2 and reference 0.8 it is -1.386, where Equation 2 gives 1.614.}}

### The gradient of Equation 2 is a different KL

"Unbiased" is a fact about the value, not about its gradient. The gradient is a separate question, and training uses the gradient. Only $$\pi_\theta$$ depends on the weights, and it stands at the bottom of $$x$$. So the gradient of $$x$$ is $$-x\, \nabla_\theta \log \pi_\theta(o)$$, and the gradient of $$-\log x$$ is $$+\nabla_\theta \log \pi_\theta(o)$$. Add them, then average over tokens from $$\pi_\theta$$:

$$
\nabla_\theta\, k_3 = (1 - x)\, \nabla_\theta \log \pi_\theta(o), \qquad \sum_{o} \pi_\theta(o)\, (1 - x)\, \nabla_\theta \log \pi_\theta(o) = -\sum_{o} \pi_{ref}(o)\, \nabla_\theta \log \pi_\theta(o) = \nabla_\theta\, \mathbb{D}_{KL}(\pi_{ref} \,\|\, \pi_\theta)
$$

In the average, the 1 drops out: it is the baseline proof with $$b = 1$$. The $$x$$ turns $$\pi_\theta$$ into $$\pi_{ref}$$. The result is the gradient of the KL with its two sides swapped. So, with tokens from the current policy, Equation 2 reports one KL and pulls on the other.

A small check, with a policy that gives a right answer 0.2 and a reference that gives it 0.5. The slope of the true KL for the weight $$z$$ is $$0.2 \times 0.8 \times \log\frac{0.2/0.8}{0.5/0.5} = -0.222$$. The average slope of $$k_3$$ is $$0.2 - 0.5 = -0.3$$. Both pull the policy toward the reference, with different force. At 0.45 against 0.5 they nearly agree: $$-0.0497$$ and $$-0.05$$. So close to the reference the difference hardly matters.

DeepSeek repaired this later. V3.2 multiplies the estimate by the ratio $$\rho$$ before it takes the gradient ([its §3.1, Equation 7](https://arxiv.org/abs/2512.02556)). At a fixed start of the answer, the product rule gives two parts, and $$k_3 + 1 - x = -\log x$$ joins them:

$$
\nabla_\theta (\rho\, k_3) = \rho\, k_3\, \nabla_\theta \log \pi_\theta(o) + \rho\, (1 - x)\, \nabla_\theta \log \pi_\theta(o) = \rho\, (-\log x)\, \nabla_\theta \log \pi_\theta(o)
$$

Average this over tokens of the old policy, and $$\rho$$ turns the old chances into the new ones. The result is the gradient of the true KL. This holds on average; one sampled token can still be off. It also works when $$\rho$$ is 1, because the slope of $$\rho$$ is not 0 there. [The maths of the GRPO objective](/writings/deepseek-the-maths-of-the-grpo-objective/#the-kl-term) shows it with numbers.

{{FIG:p2_k3|The two per-token KL estimates as functions of x, the ratio of reference to policy probability. The plain estimate k1 = -log x goes below zero when x is above 1. Equation 2, k3 = x - log x - 1, stays at or above zero and touches zero only at x = 1.}}

### Why the KL goes into the loss, not into the reward

There is one more choice in Equation 1. PPO for language models usually subtracts the KL penalty from the reward, at every token (DeepSeekMath, Equation 2):

$$
r_t = r_\varphi(q, o_{\le t}) - \beta \log\frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{ref}(o_t \mid q, o_{<t})}
$$

$$r_\varphi$$ is the score of the reward model. In this setting it arrives once: it is 0 for every token but the last. The second part is a fee for this token.

PPO maximises the sum of these rewards, so the fees of all tokens add up. Say the fee is 0.0001 for each token on average (our number, for illustration). An answer of 500 tokens pays 0.05. An answer of 10,000 tokens pays 1.0, as much as a right answer earns.

The GRPO objective takes the mean over the tokens in place of the sum, so both answers pay 0.0001. It is the mean that removes the length, not the place of the term. The place has its own effect: a fee outside the reward does not enter the comparison inside the group.

The later long version of the paper gives this reason. In PPO the penalty falls on the cumulative KL, which "may implicitly penalize the length of the response". R1-Zero's answers had to grow long, so a penalty that grows with length would work against it.

> [!TAKEAWAYS] Key takeaways
> - The ratio $$\rho$$ corrects for old samples. With whole-answer ratios, the old model's answers give the average reward of the new model. Per-token ratios do not give this exact average.
> - At ratio 1 the gradient of $$\rho A$$ for a whole answer has the form of REINFORCE, with $$A$$ as the weight. The group-based $$A$$ changes its average. The mean over tokens also divides it by the length of the answer. Far from 1, a few answers carry most of the weight, and the estimate gets noisy.
> - The clip with $$\varepsilon$$ removes the incentive to move a token's probability far from the old model in one batch, but does not forbid it. The min keeps every mistake fully penalised.
> - R1's Equation 1 writes the ratio for a whole answer. DeepSeekMath, our code and TRL with matching settings take the min of the clipped and unclipped terms for each token, then average over the answer. If each of 300 tokens becomes 1% more likely, the whole answer becomes 19.79 times more likely.
> - Equation 2 is the k3 estimator $$x - \log x - 1$$: never negative. At one place in the text, with tokens from the current policy, its average is the true KL there (0.05664 in our example).
> - With the same tokens, the average gradient of k3 belongs to the KL with its two sides swapped. Near the reference the two nearly agree. With tokens from an old policy, neither fact holds in general. DeepSeek-V3.2 corrects this: it multiplies k3 by the ratio before it takes the gradient.
> - The KL term goes into the loss, not into the reward, and as a mean over tokens. So long answers do not pay more, and the group comparison stays clean.

Next: [the group baseline, and GRPO in code](#equation-3-the-group-is-the-baseline).

<!--PAGE
slug: r1-the-group-baseline-and-the-code
title: "The Group Baseline, and GRPO in Code"
description: "Equation 3 of DeepSeek-R1: what the group mean and the standard deviation do to the push. Then GRPO from scratch, checked against TRL."
covers: "§2.2.1, Equation 3"
-->

[The page before](#equation-1-term-by-term) read the ratio, the clip and the KL term. One symbol is still open: the advantage $$A_i$$, the number that says which answers to push up. This page derives it from a group of answers. Then it puts the three equations into code and takes one real step on a small model.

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

{{FIG:sk2_bars|In short: when one answer of four is right, it gets an advantage of +1.732 and each wrong answer gets -0.577. The bars are drawn to scale.}}

### A shortcut for rewards of 0 and 1

With rewards of 0 and 1, one number decides everything: the pass rate $$\hat{p}$$, the share of right answers in the group. The mean is $$\hat{p}$$. A right answer is $$1 - \hat{p}$$ above it, and a wrong one is $$\hat{p}$$ below it.

So the average of the squares is $$\hat{p}(1-\hat{p})^2 + (1-\hat{p})\hat{p}^2$$. Take out the common factor $$\hat{p}(1-\hat{p})$$, and the rest is $$(1-\hat{p}) + \hat{p} = 1$$. The std is thus $$\sqrt{\hat{p}(1-\hat{p})}$$. Divide the two distances by it:

$$
A_{\text{right}} = \frac{1-\hat{p}}{\sqrt{\hat{p}(1-\hat{p})}} = \sqrt{\frac{1-\hat{p}}{\hat{p}}}, \qquad A_{\text{wrong}} = \frac{-\hat{p}}{\sqrt{\hat{p}(1-\hat{p})}} = -\sqrt{\frac{\hat{p}}{1-\hat{p}}}
$$

Check it with one right answer of four: $$\hat{p} = 1/4$$ gives $$\sqrt{3} = 1.732$$ and $$-\sqrt{1/3} = -0.577$$, as above. In a group of 16 with one right answer, that answer gets $$\sqrt{15} = 3.873$$ and each wrong one $$-0.258$$. The rarer the success, the larger its push. If the std divides by $$G-1$$, multiply every advantage by $$\sqrt{(G-1)/G}$$.

The scene puts such a group of 16 on a ring.

{{SCENE:ds_r2_ring|Sixteen answers to one question stand on a ring. Right answers rise and wrong ones sink, as far as their advantage says. One right answer gets +3.873, and each of the other fifteen only -0.258. With eight right, all pushes have size 1. With fifteen right, the one mistake gets -3.873. With sixteen right nothing moves.}}

### What the group mean does to the average push

[The baseline proof](#the-baseline-why-it-is-allowed-and-why-it-helps) had a condition: the baseline must not depend on the answer that it judges. The group mean breaks it, because $$r_i$$ is one of the numbers in the mean. How bad is that? Take $$r_i$$ out of the mean:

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

Giving no reward signal is correct: if all answers are equally good, there is nothing to prefer, but it has a cost. A group that comes out all right or all wrong wastes its $$G$$ samples. That happens most with questions far too easy or far too hard for the model. R1-Zero also pays for the format, so its total rewards can differ when all answers are wrong. [Part 3](part-3-rewards-and-the-template.md#how-often-does-a-group-teach-anything) works out how often a group is useful.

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

That last option multiplies the KL estimate by the ratio, as V3.2 does, for two reasons. The tokens come from the old policy, and the proof that the average of $$k_3$$ is the KL needs tokens from the current one. And even at ratio 1, [the plain gradient](#the-gradient-of-equation-2-is-a-different-kl) belongs to the swapped KL. We switch the option off to match Equation 2 as printed.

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

{{FIG:sk2_scale|In short: in our real group, two right answers at +1.62 balance six wrong answers at -0.54. The advantages of a group always add up to zero.}}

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

{{FIG:p2_step|The change of each answer's log-probability after one AdamW step with learning rate 1e-7 on our group. The two right answers (A = +1.62) went up by 1.77 and 1.98; the six wrong answers (A = -0.54) went down by between 0.37 and 1.89.}}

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
