---
title: "GRPO: Learning from a Group of Answers"
description: "How a score becomes a change of the weights: the policy gradient from zero, the baseline, PPO's critic, and the group that replaces it in GRPO."
part: 2.1
covers: "§2.1, §2.2, §2.2.1"
date: 2026-11-21
tags: [deepseek, grpo, reinforcement-learning, ppo, reasoning]
---

DeepSeek-R1-Zero learned to reason from one short rule: try a question many times, then make the better tries more likely. This page derives that rule from zero and shows where GRPO came from. [The next page](r1-the-grpo-objective.md#equation-1-term-by-term) reads the objective, and [the third](r1-the-group-baseline-and-the-code.md#equation-3-the-group-is-the-baseline) the group baseline, with code that runs.

<figure class="fig"><svg viewBox="0 0 680 200" role="img" aria-label="You are here: GRPO is the reinforcement learning step that turns DeepSeek-V3-Base into R1-Zero, and it runs again in two stages of the R1 pipeline."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">DeepSeek-R1-Zero (§2.2)</text><rect class="box" x="20.0" y="38.0" width="180.0" height="46.0" rx="8"/><text class="t-note" x="110.0" y="58.0" text-anchor="middle">DeepSeek-V3-Base</text><text class="t-tick" x="110.0" y="74.0" text-anchor="middle">pre-trained</text><rect class="box-on" x="235.0" y="38.0" width="180.0" height="46.0" rx="8"/><text class="t-note" x="325.0" y="58.0" text-anchor="middle">RL with GRPO</text><text class="t-tick" x="325.0" y="74.0" text-anchor="middle">this part</text><line class="edge" x1="200.0" y1="61.0" x2="233.0" y2="61.0" marker-end="url(#ah)"/><rect class="box" x="450.0" y="38.0" width="180.0" height="46.0" rx="8"/><text class="t-note" x="540.0" y="58.0" text-anchor="middle">DeepSeek-R1-Zero</text><text class="t-tick" x="540.0" y="74.0" text-anchor="middle">the result</text><line class="edge" x1="415.0" y1="61.0" x2="448.0" y2="61.0" marker-end="url(#ah)"/><text class="t-title" x="20.0" y="126.0" text-anchor="start">DeepSeek-R1 (§2.3): GRPO runs in two of the four stages</text><rect class="box" x="20.0" y="140.0" width="112.0" height="42.0" rx="8"/><text class="t-note" x="76.0" y="158.0" text-anchor="middle">cold-start SFT</text><text class="t-tick" x="76.0" y="174.0" text-anchor="middle">from V3-Base</text><rect class="box-on" x="152.0" y="140.0" width="112.0" height="42.0" rx="8"/><text class="t-note" x="208.0" y="165.0" text-anchor="middle">RL with GRPO</text><line class="edge" x1="132.0" y1="161.0" x2="150.0" y2="161.0" marker-end="url(#ah)"/><rect class="box" x="284.0" y="140.0" width="112.0" height="42.0" rx="8"/><text class="t-note" x="340.0" y="158.0" text-anchor="middle">sampling + SFT</text><text class="t-tick" x="340.0" y="174.0" text-anchor="middle">V3-Base again</text><line class="edge" x1="264.0" y1="161.0" x2="282.0" y2="161.0" marker-end="url(#ah)"/><rect class="box-on" x="416.0" y="140.0" width="112.0" height="42.0" rx="8"/><text class="t-note" x="472.0" y="165.0" text-anchor="middle">RL with GRPO</text><line class="edge" x1="396.0" y1="161.0" x2="414.0" y2="161.0" marker-end="url(#ah)"/><rect class="box" x="548.0" y="140.0" width="112.0" height="42.0" rx="8"/><text class="t-note" x="604.0" y="165.0" text-anchor="middle">DeepSeek-R1</text><line class="edge" x1="528.0" y1="161.0" x2="546.0" y2="161.0" marker-end="url(#ah)"/></svg><figcaption>You are here. GRPO is the reinforcement learning step of the paper. It turns DeepSeek-V3-Base into R1-Zero, and it runs again in two of the four stages that make DeepSeek-R1.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="Three steps down. Step one: the average reward, a sum over all answers of chance times reward. Step two: the reward is fixed, so the gradient acts on the chance, and the chance in front is gone. Step three: the log brings the chance back in front, so a few sampled answers are enough."><path class="sk-f0" d="M22 12L438 12Q450 12 450 24L450 78Q450 90 438 90L22 90Q10 90 10 78L10 24Q10 12 22 12Z"/><path class="sk-l0" d="M20.8 11.3 C106.3 13.8, 188.5 13.7, 437.1 11.3 M21.7 11.9 C166.8 14.7, 313.1 14.7, 438 11.6 M438 12 C445.1 10.6, 449.7 15.7, 450.5 25.7 M438.7 12.6 C448.4 11.5, 450.5 15.7, 450.7 26.2 M450 25.9 C450.7 42.5, 451.3 57.5, 449.6 80 M449.3 24.1 C448.8 39, 450.1 52.2, 450.4 78.9 M450 78 C448.6 85.7, 445.1 89.9, 436.7 92.2 M451.3 78.6 C448.9 84.7, 443.5 91, 435.7 87.7 M438.1 89.7 C286.7 92.2, 133.4 91.3, 23.2 90.7 M437.5 90.5 C337.5 89.1, 236.3 89.3, 22.5 89.9 M22 90 C15.6 91.8, 12 85.5, 8.3 76.6 M23.5 88.3 C14.5 92.1, 9 87.1, 12.3 79.2 M9.6 79.7 C12.1 58.3, 11.7 44.1, 10.4 25.3 M9.5 76.9 C9.2 57.3, 9.7 38.3, 10.3 24.6 M10 24 C10.7 17.7, 14.5 10.4, 23.3 10 M10.8 25.6 C11.5 15.3, 14.8 12.8, 23.6 13.7 M22 12 C22 12, 22 12, 22 12 M22 12 C22 12, 22 12, 22 12"/><text class="sk-t sk-b" x="230" y="44.4" font-size="22" text-anchor="middle">chance × reward</text><text class="sk-t sk-cq" x="230" y="72.6" font-size="19.5" text-anchor="middle">summed over all answers</text><path class="sk-fbad" d="M72 134L488 134Q500 134 500 146L500 200Q500 212 488 212L72 212Q60 212 60 200L60 146Q60 134 72 134Z"/><path class="sk-lbad" d="M72.5 135 C154.9 131.7, 239.3 132.3, 487.8 134.7 M71.9 133.5 C226.6 132.4, 380.3 133.2, 488.2 133.4 M488 134 C497.8 132.1, 500 136.7, 500.9 144.5 M487.8 134.4 C494.8 135.2, 498.8 138.7, 501.1 147.4 M500.3 144.1 C498.7 159.4, 500 172.3, 498 202 M500.3 146.3 C500.2 158.3, 499.4 168.9, 499 199.9 M500 200 C500.7 206, 494.6 214.1, 486.8 211.7 M501.1 198.5 C501.3 208.3, 495.7 212.1, 487.9 214 M487.2 212.2 C326.4 211.1, 164.2 212.1, 73.2 212.9 M488.3 212.5 C373.2 211.8, 257.2 211.5, 72 212 M72 212 C66.1 211.9, 62 205.9, 61.5 198.1 M70.3 210.4 C64.9 213.3, 59.9 208.9, 58.6 198.8 M58.6 198.5 C59.9 185, 60.7 167.6, 60.8 147.8 M60.2 199.5 C59.9 184.5, 59.2 169.9, 59.9 145.2 M60 146 C61.1 135.8, 65.6 133.1, 70.6 133.9 M61.2 146.9 C61.4 136.1, 63.1 132.4, 72 133.5 M72 134 C72 134, 72 134, 72 134 M72 134 C72 134, 72 134, 72 134"/><text class="sk-t sk-b" x="280" y="166.4" font-size="22" text-anchor="middle">reward × gradient of chance</text><text class="sk-t sk-cq" x="280" y="194.6" font-size="19.5" text-anchor="middle">the chance in front is gone</text><path class="sk-f3" d="M122 256L578 256Q590 256 590 268L590 322Q590 334 578 334L122 334Q110 334 110 322L110 268Q110 256 122 256Z"/><path class="sk-l3 sk-hatch" d="M113.2 258.7 C113.2 258.7, 113.2 258.7, 113.2 258.7 M113.2 258.7 C113.2 258.7, 113.2 258.7, 113.2 258.7 M111.9 273.2 C118.5 268.9, 120.1 264.3, 124.6 261.1 M112.8 273.7 C117.3 267.2, 121.9 262.6, 125.4 260.1 M114.7 286.6 C117.3 282.2, 125.1 275.8, 138.8 260.2 M112.4 287.3 C118.6 279.4, 125.9 271.7, 137.1 258.2 M113.3 300.3 C123.2 289.7, 131 280.5, 147.5 258.2 M113.7 298.8 C120.5 290.5, 129.6 280.6, 148.1 258 M111.4 314.9 C131.6 292.3, 150.6 271.5, 161.7 257.5 M113.2 313.1 C126.8 300.5, 138.8 283.4, 159.8 258.5 M114 328.8 C127.5 312.6, 137.9 299.3, 173.9 259.3 M112.4 326.8 C133.5 304.9, 155.5 281.5, 173 258.8 M119.6 335.8 C139.4 313.7, 159.1 293.6, 182.7 260.7 M117.3 335.9 C133.9 316.3, 150.9 296, 185.7 259.6 M131.8 335.3 C143.2 317.7, 156.6 300.5, 196.4 258.2 M129.1 335.6 C146.1 316.8, 160.8 300, 196.7 259.5 M142.4 336.5 C166.2 306.3, 189 276.7, 207.2 259.2 M142.8 336.4 C165 310.9, 186.9 282.7, 207.9 260 M154.8 334.6 C182 306.3, 205.7 280, 218.8 258.2 M154.9 334.7 C176.9 310.1, 199.4 283.4, 220.7 258.7 M164.2 336.3 C192.4 307.2, 217.8 275, 233.2 257.4 M165.2 334.6 C187.9 310, 209.5 285, 231.5 259 M176.8 334.4 C201.3 310.3, 223.7 282.6, 246.3 256.8 M177.9 336.4 C192.2 318.2, 209 297.6, 244.5 259.6 M190.8 334.4 C213 307.1, 235.8 282.4, 254.4 259.7 M189.1 336.3 C210.6 313, 229.2 288.2, 255.7 258 M203.1 333.7 C222.4 313.5, 241.5 288.4, 267.1 259 M202.1 335.9 C217.2 317.7, 235.1 298.9, 268.4 258.2 M213 334.9 C239.6 305.7, 265.9 276.8, 281.7 261.3 M213.1 335.6 C228.7 319.7, 242.8 302.9, 279.2 259.6 M227.6 333.9 C251.4 306.6, 274.8 276.7, 292.1 259.6 M224.8 336 C239.5 319.2, 253.7 304.1, 292.5 259.7 M236.1 336.5 C262.5 312.5, 281.9 285, 303.4 257.2 M238.4 336 C260.3 308, 283.9 282.4, 305 259.1 M250.6 333.6 C266.4 313.8, 284.3 295.6, 317.6 258.7 M250 334.8 C270 311.1, 291.5 289.3, 316 259.8 M261.4 336.4 C275.6 315.9, 295 298.6, 327 258.3 M260.4 335.6 C275.2 320.1, 287.9 304.2, 326.5 258.5 M274.1 333.4 C292.5 312.1, 315.2 288.7, 338.7 257.3 M272.3 335.8 C290.9 314.2, 308.6 294, 340 259 M286.7 334.7 C305.1 311, 327.8 282.5, 351.3 261.2 M285.1 335.2 C300 316.7, 317.4 297.7, 351 258.4 M295.5 333.8 C316 313.4, 335.4 287.8, 361.9 257.2 M297.7 335.8 C318.3 310.9, 340.7 285.2, 364.1 259.3 M308.5 337.2 C326.9 314.8, 343.5 295.4, 377.1 260.3 M309 335 C331.3 307.8, 354.3 282.8, 374.5 258.5 M320.8 335.1 C340.6 311, 363.2 287.6, 386.1 258.9 M320.8 334.7 C341.9 312.4, 362.3 289.7, 388.4 258.5 M330.7 336.9 C346.8 316.8, 363.1 304.6, 398.4 260.6 M332.5 335.5 C356.3 309.2, 379 281.9, 399.8 260.3 M346.7 337 C371.4 309.3, 396.3 276.9, 410.8 257.1 M345 334.4 C364 311.5, 384.3 288.8, 411.2 258.5 M355.4 336.7 C373.1 316.2, 387.2 302.5, 424 260.3 M357.1 334.3 C374.7 313.8, 395.2 292.4, 422.4 259.8 M367.4 337.1 C385 318.1, 398.6 301.9, 436.3 258.4 M368.8 335.6 C383.9 319.3, 397 304.1, 435.4 258.9 M381 334.4 C397.3 318.4, 410.2 295.8, 445.2 257.3 M381.2 336.7 C406.3 306.4, 431.2 278.1, 447.1 259.4 M392.4 335 C418.6 304.9, 442.9 279.4, 461.3 257.1 M391.4 336.7 C418.3 306, 446 275.7, 458.1 259.1 M404.7 336.9 C421.8 310.8, 444.7 291.5, 470.2 258.2 M404.9 335.6 C417.3 320, 431.6 302.4, 469.4 260.3 M415.3 336.4 C436.2 314.4, 451.4 292.5, 483.6 257.1 M415.3 334.7 C432.1 317.7, 447.4 301.2, 483.2 258.5 M429 336.3 C451.7 309.5, 473.3 283.6, 493.9 260.4 M428.3 335.3 C442.3 319.7, 456.5 303.6, 493.7 258.9 M438.2 333.6 C458.7 310.8, 480 291.8, 507.9 258.8 M441.4 335.4 C463 309.1, 485.2 282.7, 506.2 258.2 M453.1 336.7 C474.5 313.9, 495.1 286.1, 517.5 259 M452.5 335 C475 310.2, 495.7 284.1, 519.6 259.5 M463 336.5 C486.9 310.1, 508.6 283.5, 530.3 257.5 M463.6 336.6 C488.2 307.3, 514 276.1, 529 260.3 M476.5 336.5 C501.8 307.1, 529.4 276.4, 544 259.7 M475.9 336.5 C498.4 310.1, 520.3 284.2, 542.7 259.4 M486.8 337 C505.6 315.4, 523.9 291.3, 555.1 257.4 M488.9 336.1 C504.6 314.8, 522.7 295.5, 554.7 259.1 M502.1 334.9 C520.9 310.4, 541.4 286.3, 565 257.1 M500.6 334.3 C526.8 306, 553.9 275.3, 566.5 259.2 M513 333.2 C531.6 312.1, 551.6 289.1, 578.6 257.3 M510.9 334.8 C530 314.3, 550.2 291.1, 577.8 257.8 M522.5 336.3 C545.8 308.7, 571.6 279.4, 588.4 260.2 M523.9 336.4 C537.6 320.3, 550.6 304.4, 589.3 260.6 M533.7 334.3 C552.5 313.6, 575.1 290.7, 589.1 273.8 M534.4 335.5 C547.7 321.2, 561.1 304.5, 589.3 274.1 M546.2 337.3 C560.5 320.4, 578.1 302.7, 588.6 287.2 M548.5 334.9 C561.2 320.7, 573.7 304.4, 589.5 287.1 M560.5 333.6 C568.6 325, 578.4 312.9, 587 299.7 M559.1 335.5 C568.5 324.7, 577.9 313.9, 589.3 301.5 M569.6 333.1 C574.3 330.6, 583 325.2, 586.9 315.9 M572.5 335.2 C576.1 330.5, 579.9 326.4, 587.8 314.8"/><path class="sk-l3" d="M121.3 255.8 C212.6 259.6, 304.6 259.1, 577 257 M122.3 255.8 C219 257.5, 316.7 257.7, 577.6 256.3 M578 256 C584.4 257.5, 590.6 261.1, 591.7 268.8 M576.1 255.9 C587.7 255.6, 590.4 257.7, 592 267.9 M590.9 267.2 C587.7 282, 590.4 301.4, 589.1 324 M590 268.6 C589.2 285.8, 591 303.9, 590.7 322.2 M590 322 C590.3 329.2, 588.1 336, 577 333 M590.9 320.7 C590.9 328.5, 585 332.2, 577.2 334.7 M578 335 C469.8 332.8, 363.2 332.9, 123 333.2 M577.7 334.5 C420.7 334, 262.5 334, 122.1 334.1 M122 334 C112.8 334.4, 111.9 329, 109.2 323.5 M122.6 332.5 C115.8 333.7, 111.8 330.5, 111.5 321.2 M110.9 322.8 C111.3 311.9, 110.1 297.2, 111.6 266.4 M109.4 322.8 C111.2 306.1, 110.3 289.5, 109 269 M110 268 C112 259, 113.2 256.5, 124.2 255.3 M112.1 267.5 C111.1 260.8, 114.8 254.7, 123.9 255.9 M122 256 C122 256, 122 256, 122 256 M122 256 C122 256, 122 256, 122 256"/><text class="sk-t sk-b" x="350" y="288.4" font-size="22" text-anchor="middle">chance × reward × gradient of log</text><text class="sk-t sk-cq" x="350" y="316.6" font-size="19.5" text-anchor="middle">the chance is back in front</text><path class="sk-l0" d="M101.6 92.5 C100.9 102.1, 102.4 109.5, 99.2 130.3 M101 95 C100.7 103.5, 100.8 111.7, 99.6 130.3"/><path class="sk-l0" d="M100.1 130.6 C98 127.7, 97.1 126, 93.5 118.4 M99.7 130.1 C98.4 127.5, 96.6 124.3, 93.3 118.9"/><path class="sk-l0" d="M99.7 130.2 C101.3 127.4, 103 126.1, 107.4 119.3 M99.8 129.8 C101.8 127.2, 103.5 123.5, 106.9 118.8"/><text class="sk-t" x="118" y="119" font-size="19.5" text-anchor="start">move 1: the reward is a fixed number</text><path class="sk-l0" d="M147.8 215.4 C151.4 221.3, 147.7 232.4, 148.8 251.4 M149.9 216.8 C149 227.2, 150.1 238, 151 251.5"/><path class="sk-l0" d="M150.3 251.4 C148.4 250.3, 147.2 246.7, 143.3 241.6 M150.1 252 C148 248.5, 145.4 244.8, 143 240.6"/><path class="sk-l0" d="M149.9 252.6 C151.7 250, 153.1 246.9, 157.2 241 M150.2 251.7 C152.4 248.2, 154.8 244.7, 156.6 240.5"/><text class="sk-t" x="168" y="241" font-size="19.5" text-anchor="start">move 2: the slope of a log</text><path class="sk-l3" d="M348.4 338.4 C348.4 345, 348.3 350.9, 348.4 372.5 M351.1 338.5 C349.5 350.9, 349.5 364.3, 350.1 374.9"/><path class="sk-l3" d="M350.6 373.7 C348.7 371.4, 347.3 369.1, 343.2 363.3 M349.7 373.9 C347.7 369.6, 345 365.2, 343.5 363.1"/><path class="sk-l3" d="M350.1 373.3 C352.1 371, 353.2 369.2, 357.1 362.6 M349.9 373.6 C351.5 371.5, 352.6 369.7, 357.1 363"/><text class="sk-t sk-b" x="350" y="404" font-size="21" text-anchor="middle">now a few sampled answers</text><text class="sk-t" x="350" y="430" font-size="20" text-anchor="middle">can stand for all of them</text></svg><figcaption>In short: the reward is a fixed number, so the gradient acts on the chance of each answer. The log puts the chance back in front, and then a few sampled answers can stand for all of them.</figcaption></figure>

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

The proof has one condition. $$b$$ left the sum because it was the same number for every answer. It may depend on the question, but not on the answer that it judges. Williams states the same condition. Keep it in mind: GRPO's baseline breaks it a little, and [the third page](r1-the-group-baseline-and-the-code.md#what-the-group-mean-does-to-the-average-push) measures by how much.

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
> Look at the shape of PPO's objective. It already has the ratio, the clip and the min. GRPO keeps all of that. GRPO changes where $$A$$ comes from. It also moves the KL penalty, a fee for drifting away from a reference model ([the next page](r1-the-grpo-objective.md#the-kl-penalty-stay-near-the-reference) defines it).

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

When each token has its own reward, $$r$$ becomes the sum of all rewards from token $$t$$ on, $$\sum_{j=t}^{T} r_j$$. PPO for language models is such a case, because it charges [a KL fee at every token](r1-the-grpo-objective.md#why-the-kl-goes-into-the-loss-not-into-the-reward).

With $$\lambda = 0.95$$ the first token gets $$0.1 - 0.95 \times 0.3 + 0.95^2 \times 0.7 = 0.447$$. The final reward counts less, and the critic's own guesses count more. That is good only if the critic is good.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_r2_critic"></div><figcaption>The critic guesses 0.5, 0.6 and 0.3 before the three tokens, and then the reward 1 arrives. Each change of the outlook is a block. The blocks move to the right and stack up to the advantage of token 1. With lambda 1 they add up to 0.5. With 0.95, the later blocks shrink and the sum is 0.447.</figcaption></figure>

The later long version of the R1 paper (its Supplementary A.3) tests $$\lambda$$ on another model, DeepSeek-Coder-V2-Lite, with the MATH task. PPO did "considerably worse" than GRPO at $$\lambda = 0.95$$, and came close to it at 1.0. So PPO is sensitive to $$\lambda$$. The test does not show that poor guesses of the critic were the cause.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="The guesses of the critic along an answer of three tokens: 0.5, 0.6 and 0.3, then the final reward 1. The jumps are plus 0.1, minus 0.3 and plus 0.7. Together they go from 0.5 to 1, a rise of 0.5."><path class="sk-l0" d="M29.1 329.4 C140.8 331.8, 250.1 331.6, 579.3 329.4 M29.8 329.9 C221.8 332.7, 414.7 332.7, 580 329.7"/><path class="sk-l1 sk-thick" d="M50.9 206.9 C69.4 203.4, 91.7 204.4, 149.6 206.3 M49.8 204 C87.6 203.9, 123.8 205.4, 150.4 203.9"/><text class="sk-t sk-c1 sk-b" x="100" y="193" font-size="22" text-anchor="middle">0.5</text><text class="sk-t sk-cq" x="100" y="358" font-size="19.5" text-anchor="middle">token 1</text><path class="sk-l1 sk-thick" d="M179.7 180.7 C201.2 178.5, 218.9 180.7, 280.9 179.5 M180.2 180.4 C219.2 179.4, 259.3 180.4, 280.9 180.9"/><text class="sk-t sk-c1 sk-b" x="230" y="168" font-size="22" text-anchor="middle">0.6</text><text class="sk-t sk-cq" x="230" y="358" font-size="19.5" text-anchor="middle">token 2</text><path class="sk-l1 sk-thick" d="M308.4 254.6 C328.7 258.1, 350.4 257.1, 407.9 257.1 M310.6 254.6 C330.7 255, 352.6 255.3, 409.1 255.6"/><text class="sk-t sk-c1 sk-b" x="360" y="283" font-size="22" text-anchor="middle">0.3</text><text class="sk-t sk-cq" x="360" y="358" font-size="19.5" text-anchor="middle">token 3</text><path class="sk-l3 sk-thick" d="M441.6 78.5 C460.5 80.6, 482 80.8, 539.2 80.3 M441 81 C464.4 80.1, 488 79.8, 539.6 80.3"/><text class="sk-t sk-c3 sk-b" x="490" y="68" font-size="22" text-anchor="middle">1.0</text><text class="sk-t sk-cq" x="490" y="358" font-size="19.5" text-anchor="middle">reward</text><path class="sk-l3" d="M166.3 206.7 C164.3 200.6, 165.5 197.6, 166.5 181.6 M165.1 205.2 C166.2 200.2, 166 193.6, 166 183"/><path class="sk-l3" d="M165.7 183.2 C167.2 184.9, 168.9 188, 173.4 194.6 M165.8 182.8 C167.7 186.3, 169.3 188.9, 172.9 194.1"/><path class="sk-l3" d="M165.2 182.8 C165.2 184.6, 162.6 188.1, 158.9 193.9 M166 183.3 C163.7 186.4, 162.1 189.8, 159.6 194"/><text class="sk-t sk-c3 sk-b" x="156" y="162" font-size="21" text-anchor="end">+0.1</text><path class="sk-lbad" d="M296.9 178.3 C294.7 196, 295.1 206.7, 296.1 254.1 M296.3 180 C297.2 203.3, 295.8 225.7, 295.2 251.2"/><path class="sk-lbad" d="M295.9 252.6 C295 250, 293.7 246.9, 289.8 241 M296.2 251.7 C293.8 248.2, 291.6 244.7, 289.2 240.5"/><path class="sk-lbad" d="M295.4 252.2 C296.8 249.7, 298.1 247, 302.1 240.3 M296.4 252.2 C298.2 247.9, 300.6 244, 302.8 241.2"/><text class="sk-t sk-cbad sk-b" x="286" y="225.5" font-size="21" text-anchor="end">−0.3</text><path class="sk-l3" d="M427.6 254.3 C426.1 219.4, 425.8 184.9, 425.7 84.2 M425.3 254.7 C425 188.5, 424.6 122.1, 426.6 83.6"/><path class="sk-l3" d="M426.1 82.3 C428.1 84.5, 429.2 87.1, 433.1 93.9 M425.9 82.6 C427.5 85.1, 428.6 87.8, 433.1 94.3"/><path class="sk-l3" d="M425.7 83.5 C424.5 85.7, 422.9 87.2, 418.6 94.9 M426 83.1 C424.4 85.2, 423.3 88, 419.1 94.2"/><text class="sk-t sk-c3 sk-b" x="416" y="175.5" font-size="21" text-anchor="end">+0.7</text><text class="sk-t sk-b" x="20" y="30" font-size="21" text-anchor="start">the critic guesses the final reward</text><text class="sk-t sk-b" x="300" y="410" font-size="23" text-anchor="middle">+0.1 − 0.3 + 0.7 = 0.5 = 1 − 0.5</text></svg><figcaption>In short: the critic guesses the final reward before each token. Its guesses move by +0.1, -0.3 and +0.7, and the moves add up to the reward minus the first guess: 1 - 0.5 = 0.5.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 680 346" role="img" aria-label="PPO keeps four models, two of them trained. GRPO as used for R1-Zero keeps a trained policy and a frozen reference; the reward is a program and there is no critic."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="170.0" y="24.0" text-anchor="middle">PPO</text><rect class="box-on" x="20.0" y="40.0" width="300.0" height="46.0" rx="8"/><text class="t-note" x="170.0" y="60.0" text-anchor="middle">policy</text><text class="t-tick" x="170.0" y="76.0" text-anchor="middle">trained</text><rect class="box" x="20.0" y="98.0" width="300.0" height="46.0" rx="8"/><text class="t-note" x="170.0" y="118.0" text-anchor="middle">reference</text><text class="t-tick" x="170.0" y="134.0" text-anchor="middle">frozen</text><rect class="box" x="20.0" y="156.0" width="300.0" height="46.0" rx="8"/><text class="t-note" x="170.0" y="176.0" text-anchor="middle">reward model</text><text class="t-tick" x="170.0" y="192.0" text-anchor="middle">frozen</text><rect class="box-on" x="20.0" y="214.0" width="300.0" height="46.0" rx="8"/><text class="t-note" x="170.0" y="234.0" text-anchor="middle">value model (critic)</text><text class="t-tick" x="170.0" y="250.0" text-anchor="middle">trained, same size</text><text class="t-strong t-note" x="170.0" y="288.0" text-anchor="middle">7B policy: 252 GB of weights and optimizer state</text><text class="t-title" x="510.0" y="24.0" text-anchor="middle">GRPO in R1-Zero</text><rect class="box-on" x="360.0" y="40.0" width="300.0" height="46.0" rx="8"/><text class="t-note" x="510.0" y="60.0" text-anchor="middle">policy</text><text class="t-tick" x="510.0" y="76.0" text-anchor="middle">trained</text><rect class="box" x="360.0" y="98.0" width="300.0" height="46.0" rx="8"/><text class="t-note" x="510.0" y="118.0" text-anchor="middle">reference</text><text class="t-tick" x="510.0" y="134.0" text-anchor="middle">frozen</text><rect class="box-ghost" x="360.0" y="156.0" width="300.0" height="46.0" rx="8"/><text class="t-note" x="510.0" y="176.0" text-anchor="middle">reward: rules</text><text class="t-tick" x="510.0" y="192.0" text-anchor="middle">a program, no weights</text><rect class="box-ghost" x="360.0" y="214.0" width="300.0" height="46.0" rx="8"/><text class="t-note" x="510.0" y="234.0" text-anchor="middle">no critic</text><text class="t-tick" x="510.0" y="250.0" text-anchor="middle">the group is the baseline</text><text class="t-strong t-note" x="510.0" y="288.0" text-anchor="middle">7B policy: 126 GB of weights and optimizer state</text><line class="edge-dim" x1="340.0" y1="14.0" x2="340.0" y2="296.0"/><text class="t-muted" x="20.0" y="316.0" text-anchor="start">Filled boxes are trained (weights, gradients and Adam state: 16 bytes per parameter).</text><text class="t-muted" x="20.0" y="334.0" text-anchor="start">Plain boxes only run forward passes (2 bytes per parameter). Dashed boxes need no memory.</text></svg><figcaption>PPO and GRPO side by side. PPO keeps four models and trains two of them, the policy and the value model. GRPO as used for R1-Zero trains only the policy, keeps a frozen reference, scores answers with a program, and has no critic. The memory figures come from our script.</figcaption></figure>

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

Here is the whole loop on a real group from our run. The model is Qwen2.5-0.5B-Instruct, the question comes from GSM8K, and the details are [on the third page](r1-the-group-baseline-and-the-code.md#one-real-grpo-step-on-a-small-model).

<figure class="fig"><svg viewBox="0 0 680 400" role="img" aria-label="The GRPO loop on our real group: one question, 8 sampled answers, a 0 or 1 reward for each, the group-normalised advantages, and the update."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="20.0" y="150.0" width="110.0" height="50.0" rx="8"/><text class="t-note" x="75.0" y="172.0" text-anchor="middle">question q</text><text class="t-tick" x="75.0" y="188.0" text-anchor="middle">GSM8K</text><text class="t-title" x="250.0" y="24.0" text-anchor="middle">8 answers from pi_old</text><text class="t-title" x="410.0" y="24.0" text-anchor="middle">reward r_i</text><text class="t-title" x="560.0" y="24.0" text-anchor="middle">advantage A_i</text><rect class="box" x="190.0" y="38.0" width="120.0" height="28.0" rx="8"/><text class="t-tick" x="250.0" y="56.0" text-anchor="middle">answer 0</text><line class="edge" x1="130.0" y1="175.0" x2="188.0" y2="52.0"/><rect class="box" x="380.0" y="38.0" width="60.0" height="28.0" rx="8"/><text class="t-tick" x="410.0" y="56.0" text-anchor="middle">0</text><line class="edge" x1="312.0" y1="52.0" x2="378.0" y2="52.0" marker-end="url(#ah)"/><rect class="box" x="520.0" y="38.0" width="80.0" height="28.0" rx="8"/><text class="t-tick" x="560.0" y="56.0" text-anchor="middle">-0.54</text><line class="edge" x1="442.0" y1="52.0" x2="518.0" y2="52.0" marker-end="url(#ah)"/><rect class="box" x="190.0" y="74.0" width="120.0" height="28.0" rx="8"/><text class="t-tick" x="250.0" y="92.0" text-anchor="middle">answer 1</text><line class="edge" x1="130.0" y1="175.0" x2="188.0" y2="88.0"/><rect class="box" x="380.0" y="74.0" width="60.0" height="28.0" rx="8"/><text class="t-tick" x="410.0" y="92.0" text-anchor="middle">0</text><line class="edge" x1="312.0" y1="88.0" x2="378.0" y2="88.0" marker-end="url(#ah)"/><rect class="box" x="520.0" y="74.0" width="80.0" height="28.0" rx="8"/><text class="t-tick" x="560.0" y="92.0" text-anchor="middle">-0.54</text><line class="edge" x1="442.0" y1="88.0" x2="518.0" y2="88.0" marker-end="url(#ah)"/><rect class="box" x="190.0" y="110.0" width="120.0" height="28.0" rx="8"/><text class="t-tick" x="250.0" y="128.0" text-anchor="middle">answer 2</text><line class="edge" x1="130.0" y1="175.0" x2="188.0" y2="124.0"/><rect class="box" x="380.0" y="110.0" width="60.0" height="28.0" rx="8"/><text class="t-tick" x="410.0" y="128.0" text-anchor="middle">0</text><line class="edge" x1="312.0" y1="124.0" x2="378.0" y2="124.0" marker-end="url(#ah)"/><rect class="box" x="520.0" y="110.0" width="80.0" height="28.0" rx="8"/><text class="t-tick" x="560.0" y="128.0" text-anchor="middle">-0.54</text><line class="edge" x1="442.0" y1="124.0" x2="518.0" y2="124.0" marker-end="url(#ah)"/><rect class="box" x="190.0" y="146.0" width="120.0" height="28.0" rx="8"/><text class="t-tick" x="250.0" y="164.0" text-anchor="middle">answer 3</text><line class="edge" x1="130.0" y1="175.0" x2="188.0" y2="160.0"/><rect class="box" x="380.0" y="146.0" width="60.0" height="28.0" rx="8"/><text class="t-tick" x="410.0" y="164.0" text-anchor="middle">0</text><line class="edge" x1="312.0" y1="160.0" x2="378.0" y2="160.0" marker-end="url(#ah)"/><rect class="box" x="520.0" y="146.0" width="80.0" height="28.0" rx="8"/><text class="t-tick" x="560.0" y="164.0" text-anchor="middle">-0.54</text><line class="edge" x1="442.0" y1="160.0" x2="518.0" y2="160.0" marker-end="url(#ah)"/><rect class="box" x="190.0" y="182.0" width="120.0" height="28.0" rx="8"/><text class="t-tick" x="250.0" y="200.0" text-anchor="middle">answer 4</text><line class="edge" x1="130.0" y1="175.0" x2="188.0" y2="196.0"/><rect class="box-1" x="380.0" y="182.0" width="60.0" height="28.0" rx="8"/><text class="t-tick" x="410.0" y="200.0" text-anchor="middle">1</text><line class="edge" x1="312.0" y1="196.0" x2="378.0" y2="196.0" marker-end="url(#ah)"/><rect class="box-on" x="520.0" y="182.0" width="80.0" height="28.0" rx="8"/><text class="t-tick" x="560.0" y="200.0" text-anchor="middle">+1.62</text><line class="edge" x1="442.0" y1="196.0" x2="518.0" y2="196.0" marker-end="url(#ah)"/><rect class="box" x="190.0" y="218.0" width="120.0" height="28.0" rx="8"/><text class="t-tick" x="250.0" y="236.0" text-anchor="middle">answer 5</text><line class="edge" x1="130.0" y1="175.0" x2="188.0" y2="232.0"/><rect class="box-1" x="380.0" y="218.0" width="60.0" height="28.0" rx="8"/><text class="t-tick" x="410.0" y="236.0" text-anchor="middle">1</text><line class="edge" x1="312.0" y1="232.0" x2="378.0" y2="232.0" marker-end="url(#ah)"/><rect class="box-on" x="520.0" y="218.0" width="80.0" height="28.0" rx="8"/><text class="t-tick" x="560.0" y="236.0" text-anchor="middle">+1.62</text><line class="edge" x1="442.0" y1="232.0" x2="518.0" y2="232.0" marker-end="url(#ah)"/><rect class="box" x="190.0" y="254.0" width="120.0" height="28.0" rx="8"/><text class="t-tick" x="250.0" y="272.0" text-anchor="middle">answer 6</text><line class="edge" x1="130.0" y1="175.0" x2="188.0" y2="268.0"/><rect class="box" x="380.0" y="254.0" width="60.0" height="28.0" rx="8"/><text class="t-tick" x="410.0" y="272.0" text-anchor="middle">0</text><line class="edge" x1="312.0" y1="268.0" x2="378.0" y2="268.0" marker-end="url(#ah)"/><rect class="box" x="520.0" y="254.0" width="80.0" height="28.0" rx="8"/><text class="t-tick" x="560.0" y="272.0" text-anchor="middle">-0.54</text><line class="edge" x1="442.0" y1="268.0" x2="518.0" y2="268.0" marker-end="url(#ah)"/><rect class="box" x="190.0" y="290.0" width="120.0" height="28.0" rx="8"/><text class="t-tick" x="250.0" y="308.0" text-anchor="middle">answer 7</text><line class="edge" x1="130.0" y1="175.0" x2="188.0" y2="304.0"/><rect class="box" x="380.0" y="290.0" width="60.0" height="28.0" rx="8"/><text class="t-tick" x="410.0" y="308.0" text-anchor="middle">0</text><line class="edge" x1="312.0" y1="304.0" x2="378.0" y2="304.0" marker-end="url(#ah)"/><rect class="box" x="520.0" y="290.0" width="80.0" height="28.0" rx="8"/><text class="t-tick" x="560.0" y="308.0" text-anchor="middle">-0.54</text><line class="edge" x1="442.0" y1="304.0" x2="518.0" y2="304.0" marker-end="url(#ah)"/><text class="t-muted" x="560.0" y="340.0" text-anchor="middle">Equation 3</text><text class="t-muted" x="410.0" y="340.0" text-anchor="middle">is it right?</text><path class="edge" d="M600,310 C660,360 120,380 75,202" marker-end="url(#ah)"/><text class="t-note" x="340.0" y="386.0" text-anchor="middle">update the policy with Equation 1: raise the answers with A &gt; 0, lower the ones with A &lt; 0</text></svg><figcaption>The GRPO loop on our real group. One GSM8K question, eight answers sampled from the model, a reward of 1 for a right final answer and 0 for a wrong one, the group-normalised advantages of Equation 3, and an update that raises the answers with a positive advantage.</figcaption></figure>

> [!TAKEAWAYS] Key takeaways
> - Every RL stage of R1-Zero and R1 uses one learning rule, GRPO. R1 also has supervised stages. The distilled models get only SFT, on the set of 800,000 examples that also trained R1.
> - The policy gradient (REINFORCE, 1992) averages "reward times the gradient of the log-probability" over sampled answers. The log is what turns the gradient into an average that sampling can estimate.
> - The reward needs no gradient, so a program that says "right" or "wrong" is enough.
> - A baseline that does not depend on the judged answer leaves the average push the same. A good one also makes it less noisy: in our two-answer model the variance falls from 0.1024 to 0.0576.
> - PPO gets its baseline from a critic. With $$\gamma = \lambda = 1$$ and one reward at the end, GAE is that reward minus the critic's guess.
> - PPO with a separate critic trains a second network about as large as the policy. For a 7B policy our count gives 252 GB for PPO with a reward model and 126 GB for GRPO with rule rewards, half. The critic alone is 112 GB of the difference.
> - GRPO replaces the critic with a measurement: sample $$G$$ answers to the same question and use the mean reward of the group as the baseline.

Next: [the GRPO objective, term by term](r1-the-grpo-objective.md#equation-1-term-by-term).

