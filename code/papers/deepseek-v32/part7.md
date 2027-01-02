---
title: "Keeping RL Stable: When to Ignore Your Old Mistakes"
description: "The model learns from answers that an older version of itself wrote. Equations 8 and 9 decide which of those answers no longer help."
part: 7
covers: "§3.1, Equations 8 and 9"
date: 2027-01-01
tags: [deepseek, reinforcement-learning, grpo, stability, llm]
---

Your teacher returns an essay that you wrote three years ago, full of red ink. "Never write like this!" But you have not written like this for years. If you try hard to avoid those old mistakes, you may spoil the good habits that you have now.

A model in RL gets such old essays all the time. It writes many answers at once, because writing is slow. A program marks them. Then the model learns from them in several small steps, and each step changes the model. By the last step, some answers belong to an older version of itself.

This page shows how DeepSeek decides which of those answers to ignore.

## Why the answers are never quite the model's own {§3.1}

> [!PAPER] · §3.1, Off-Policy Sequence Masking · page 7
> [![Two sources of off-policy behaviour: reused batches and different software](/img/papers/deepseek-v32/p7-two-causes.png)](/img/papers/deepseek-v32/p7-two-causes.png)
>
> **What it says:** A large batch is "split into multiple mini-batches for several gradient update steps". This "inherently introduces off-policy behavior". On top comes "training-inference inconsistency".
>
> **What it means:**
>
> There are two reasons why the model that learns is not the model that wrote. The sketch shows both.

> [!DEFINITION] Off-policy
> The policy is the model as a chooser of words: a chance for every next word. Training is **on-policy** when the answers were drawn with exactly the chances that we now train. It is **off-policy** when they were drawn with other chances. An older version of the model is enough for that, and so is a different way of rounding.

{{FIG:rk7_stale|First, the model changes while it works through one pile of answers. Second, the program that writes and the program that trains do not compute exactly the same chances. The two chances are our example.}}

### Same weights, other numbers?

The first reason is easy to believe. The second is strange: how can two programs with the same weights disagree? Ask Python:

```python
(0.1 + 1e20) - 1e20     # 0.0
0.1 + (1e20 - 1e20)     # 0.1
```

A computer keeps only so many digits. Next to a huge number, 0.1 is rounded away. So the order of an addition changes the result. A model does a huge number of additions for each word. Three things can change how they round:

- **Batch size.** A server answers many people at once. [A study by Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) names the changing batch size as the main reason why the same question gets different answers, even with no randomness.
- **Number format.** Weights and results are often kept in 16 bits or fewer. [Qi et al. (2025)](https://arxiv.org/abs/2510.26788) trace much of the mismatch to the rounding of one common 16-bit format.
- **Different code.** The writing program is built for speed, and the training program for gradients.

Each rounding error is tiny. But after many operations, the chance of a word can differ a lot. Qi et al. saw cases near 1 in one program and near 0 in the other. The Thinking Machines study also trained a model with RL. Without a correction for this mismatch, the reward collapsed partway.

## Put a bad answer away if it is too old {§3.1}

> [!PAPER] · §3.1 · page 8
> [![Mask negative sequences with a large policy divergence](/img/papers/deepseek-v32/p7-mask-idea.png)](/img/papers/deepseek-v32/p7-mask-idea.png)
>
> **What it says:** "we mask negative sequences that introduce significant policy divergence", measured between the sampling policy and the current one.
>
> **What it means:**
>
> A sequence is one whole answer. Two forces act on each of its tokens. The **reward part** makes the token more or less likely. The **KL part** is the leash to a reference model, from [the last page](v32-the-kl-fix.md).
>
> To mask an answer means to switch off its reward part, for all its tokens. This happens only if two things are true: it was a bad answer, and the model has moved far away from it.

{{FIG:decide|Only an answer that is both bad and far away is masked.}}

## Three answers by hand

Ask the model three times: "Where is the silver key?" Each answer has two tokens, and only A is right. A gets the mark 0.75, because it loses a little for its length. B and C get 0. The mean is $$0.75/3 = 0.25$$, and the advantage is the mark minus the mean.

| Answer | Advantage | Old chances | New chances | New / old |
|---|---|---|---|---|
| A, "blue teapot" | +0.50 | 0.25, 0.4 | 0.20, 0.25 | 0.8, 0.625 |
| B, "my cup" | -0.25 | 0.125, 0.8 | 0.12, 0.8 | 0.96, 1 |
| C, "a drawer" | -0.25 | 0.5, 0.2 | 0.1, 0.4 | 0.2, 2 |

The second chance is the chance of the second word **after** the first one. Other first words take the rest of the chance. We say that an advantage below 0 is a "bad" answer: worse than its group.

How far has the model moved from an answer? For this question we turn the fraction around. Take C:

| Token of C | Old | New | New / old, for the reward | Old / new, for the distance |
|---|---|---|---|---|
| a | 0.5 | 0.1 | 0.2 | 5 |
| drawer | 0.2 | 0.4 | 2 | 0.5 |

The model now starts with "a" five times less often. But after "a", it says "drawer" twice as often. Take the logarithm of old / new for each token, and average. We call the result the **drift** of the answer. If each token is now half as likely, the drift is $$\log 2 = 0.69$$. If nothing changed, it is 0.

Say that the limit is 0.1:

1. **C**: $$(\log 5 + \log 0.5)/2 = (1.609 - 0.693)/2 = 0.458$$. It is bad and far away, so it is **masked**.
2. **B**: $$(0.041 + 0)/2 = 0.020$$. It is bad, but the model would still say it. It **stays**.
3. **A**: $$(0.223 + 0.470)/2 = 0.347$$. It is far away, but it is a good answer. It **stays**.

The same three answers, with the limit as a glass plate:

{{SCENE:ds_v32_drift|Each bar is log(old / new) for one token. The two bars of an answer melt into their average, the drift. An answer turns grey only if it is bad and its drift is above the plate. Raise the limit to 0.5 and nothing is masked. With the drift alone, the good answer A is lost too.}}

You can run the whole rule:

```python
import math

def drift(old, new):
    return sum(math.log(o / n) for o, n in zip(old, new)) / len(old)

def mask(adv, old, new, limit):
    return 0 if adv < 0 and drift(old, new) > limit else 1   # both conditions, or the answer stays

print(drift([0.5, 0.2], [0.1, 0.4]))                 # answer C: 0.458
print(mask(-0.25, [0.5, 0.2], [0.1, 0.4], 0.1))      # 0
```

> [!TIP] Try it yourself
> Change the limit in the last line from 0.1 to 0.5. Say what you expect before you run it.

## Equation 9: the same rule in symbols {§3.1}

$$
M_{i,t} = \begin{cases} 0 & \text{if } \hat{A}_{i,t} < 0 \ \text{ and } \ \dfrac{1}{|o_i|}\displaystyle\sum_{t=1}^{|o_i|} \log\dfrac{\pi_{old}(o_{i,t})}{\pi_\theta(o_{i,t})} > \delta \\[2mm] 1 & \text{otherwise} \end{cases}
$$

We left out "after the question and the earlier words" to keep the line short.

| Symbol | Meaning | For answer C |
|---|---|---|
| $$M_{i,t}$$ | the mask, the same for all tokens $$t$$ of answer $$i$$ | 0 |
| $$\hat{A}_{i,t}$$ | the advantage | -0.25 |
| $$\lvert o_i \rvert$$ | the number of tokens in the answer | 2 |
| $$\pi_{old}$$ | the chance of the token when it was written | 0.5, 0.2 |
| $$\pi_\theta$$ | the chance of the token now | 0.1, 0.4 |
| $$\delta$$ | the limit, a number that the engineers choose | 0.1 |

> [!PAPER] · §3.1, Equation 9 · page 8
> [![Equation 9 and the note on the sampling probability](/img/papers/deepseek-v32/p7-equation9.png)](/img/papers/deepseek-v32/p7-equation9.png)
>
> **What it says:** Here $$\pi_{old}$$ is the "sampling probability directly returned by the inference framework", so the drift covers "both sources of off-policyness".
>
> **What it means:**
>
> This is a small and clever choice. They could ask the training program for the old chances. But then the rounding differences would be hidden. By saving the number that the writing program really used, one measure catches both problems: old answers and different software.

The paper does not give a value for $$\delta$$.

<details><summary>Where does the drift come from? It is built from KL estimates</summary>

It is Schulman's simplest estimate, $$k_1$$, for the pair $$\mathrm{KL}(\pi_{old} \,\|\, \pi_\theta)$$. Do not mix it up with the leash, which compares the new model with the **reference**.

At one fixed place in the text, average log(old / new) over words from the old model. In the long run, the result is exactly the KL for the next word. Equation 9 averages such values over one answer. This is not the KL between whole answers: for that, you add up the logs of an answer and do not divide by its length.

There is a second reason for care. The model has already learned from other answers of the same batch, and in our test below from these very answers. Read the drift as an alarm, not as an exact distance.

One answer can have a negative drift: the model now likes it more. Such an answer is never masked.

The open library [TRL](https://github.com/huggingface/trl) has this rule too. It is off by default, and its notes name 0.5 as an example limit.

</details>

## Equation 8: what the mask changes {§3.1}

In short, each token now counts as:

$$
\text{reward part} \times M \;-\; \text{KL part}
$$

> [!PAPER] · §3.1, Equation 8 · page 8
> [![Equation 8: the GRPO objective with the mask M](/img/papers/deepseek-v32/p7-equation8.png)](/img/papers/deepseek-v32/p7-equation8.png)
>
> **What it says:** "we introduce a binary mask" $$M$$ "into the GRPO loss".
>
> **What it means:**
>
> Put your finger on $$M$$. It is the only new symbol. It multiplies the reward part and not the KL part. So the marks of a masked answer no longer push its tokens, but the leash still holds. Its mark also stays in the group mean.

$$
\mathcal{J}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \Big(\min\big(r_{i,t}\hat{A}_{i,t},\ \mathrm{clip}(r_{i,t}, 1-\varepsilon, 1+\varepsilon)\,\hat{A}_{i,t}\big)\, M_{i,t} - \beta\, \mathbb{D}_{KL}\Big)\right]
$$

The rest is [Equation 5](part-6-grpo-and-the-kl-fix.md#equation-5-whole). $$\mathbb{E}$$ averages over questions and their groups, $$G$$ is the number of answers, and $$r$$ is new chance / old chance. The clip limits one copy of $$r$$ to the range from $$1-\varepsilon$$ to $$1+\varepsilon$$, and the other copy stays free. $$\beta$$ sets the strength of the KL part.

Work out the reward part of C, with $$\varepsilon = 0.2$$:

1. The first ratio is 0.2. Plain: $$0.2 \times (-0.25) = -0.05$$. Clipped to 0.8: $$-0.20$$. The min takes $$-0.20$$.
2. The second ratio is 2. Plain: $$2 \times (-0.25) = -0.50$$. Clipped to 1.2: $$-0.30$$. The min takes $$-0.50$$.
3. The average is $$-0.3500$$. The mask turns it into 0.

In the same way, A gives 0.3563 and B gives $$-0.2450$$. Without the mask, the group gives $$(0.3563 - 0.2450 - 0.3500)/3 = -0.0796$$. With it, the group gives $$+0.0371$$. We still divide by 3.

[![Terminal: drift and mask for the three answers, and the size of the push for several ratios](/img/papers/deepseek-v32/v32_part7_mask-run.png)](/img/papers/deepseek-v32/v32_part7_mask-run.png)

## Why only the bad ones?

> [!PAPER] · §3.1 · page 8
> [![Only negative sequences are masked: learn from your own mistakes](/img/papers/deepseek-v32/p7-only-negative.png)](/img/papers/deepseek-v32/p7-only-negative.png)
>
> **What it says:** "the model benefits the most by learning from its own mistakes", but "highly off-policy negative samples can be detrimental". The mask helps "in certain training scenarios".
>
> **What it means:**
>
> A mistake that you still make is a good lesson. A mistake that you no longer make is noise. The authors call this an intuition, and they show no plot. So let us look for a reason in the equation.

Take one token and ask how hard the reward part pushes it. The **push** is the slope of the reward part when the logarithm of the token's chance changes. Inside the limits this slope is $$r \times \hat{A}$$. Where the clip holds, it is 0. For an advantage of size 1:

{{FIG:push|The size of the push. For a good answer it stops at a ratio of 1.2. For a bad answer it starts at 0.8 and grows without a limit. The two dots are the ratios of answer C, drawn for an advantage of -1.}}

- **Good answer:** the push is at most 1.2. An old good answer can only push gently, and it pulls the model **back** to something that worked.
- **Bad answer:** the push grows with the ratio. At ratio 10 its size is 10.

Look at C again. Its advantage is -0.25, so each push is a quarter of the picture. The clip already stops the push on "a", with ratio 0.2. But "drawer" has ratio 2, so its push has size $$2 \times 0.25 = 0.5$$. That is twice as hard as for a fresh token.

The model now likes that word more, perhaps for good reasons. The mask turns this push into 0. This is our reading of the equation, not the paper's.

But the mask is no guarantee. Take a bad answer with ratios 0.2 and 10. The second change is larger than the first, so the drift is $$-\log(0.2 \times 10)/2 = -0.35$$. It is not masked, and for an advantage of -1 its second token still gets a push of size 10.

There is a second asymmetry. A good answer says "go there", and that is one place. A bad answer only says "not there", and the chance must go somewhere, anywhere.

## Watch it happen on a small model

Does drift really grow during training, and for which answers? We ran a tiny GRPO lesson with Qwen2.5-0.5B-Instruct. It wrote 64 answers to eight sums such as "17 + 26 - 9", eight for each. Then it took 48 update steps: six rounds through the same answers. There was no KL part, so the leash was off.

We computed the old chances again from the finished answers, with the first weights. So this test shows only the drift from learning, not the difference between two programs.

Of the 64 answers, 14 were good and 34 were bad. The other 16 came from groups where every answer was wrong, so their advantage is 0 and they teach nothing.

{{FIG:drift|Averages without the mask. The bad answers drift away. The good ones become slightly more likely, so their average drift falls below zero.}}

On average the bad answers drift away, to 0.188, and the good ones do not: they end at -0.049. That fits the rule: the lesson itself drives the bad answers off. At the end, 27 of the 34 bad answers had a drift above 0.05. Then we started again from the first weights, with the same answers and the mask on, $$\delta = 0.05$$:

| After 48 steps | Average drift of the bad answers |
|---|---|
| mask off | 0.188 |
| mask on | 0.289 |

The same answer can be masked in several rounds. In total, 151 of 204 bad answers shown to the model were skipped. Yet the drift did **not** get smaller. It got larger.

That is a useful surprise. The mask is not a leash. It stops listening to an old answer, but the other answers keep moving the model. Its job is to keep bad lessons out, not to keep the model near.

<details><summary>The full output</summary>

[![Terminal: drift of good and bad answers over 48 steps, without and with the mask](/img/papers/deepseek-v32/v32_part7_drift-run.png)](/img/papers/deepseek-v32/v32_part7_drift-run.png)

</details>

> [!NOTE] What this test does not show
> This is one run with one small model and a learning rate of 2e-7. We did not measure stability, or the quality of new answers. So we cannot confirm the paper's claim about stability. We also went through the same answers six times, to make the drift visible. R1-Zero did it [once](/papers/deepseek-r1/r1-the-group-baseline-and-the-code).

> [!WARNING] A common mistake
> Do not mask every answer that drifted. Answer A drifted a lot, and it is the best teacher in the group. The rule needs **both** conditions.

> [!TAKEAWAYS]
> - Answers are off-policy for two reasons: the model changes while it works through one batch, and the writing program rounds differently from the training program.
> - Drift is the average of log(old chance / new chance) over one answer.
> - Equation 9 masks an answer only if it is bad **and** its drift is above $$\delta$$.
> - Equation 8 multiplies the reward part by the mask. The KL leash stays, if one is used, and the mark still counts in the group mean.
> - Bad answers are the risky ones: their push grows with the ratio, without a limit. A good answer gets no push above the ratio $$1 + \varepsilon$$.

## Check yourself

<details><summary>Why is the old chance taken from the writing program?</summary>

Then the drift also contains the rounding differences between the two programs, not only the change of the weights.

</details>

<details><summary>An answer has advantage -0.25 and drift -0.3. Is it masked?</summary>

No. The drift is not above the limit. The new model likes this bad answer even more than before, so the lesson is still needed.

</details>

<details><summary>With a limit of 0.5, which of A, B and C is masked?</summary>

None. The drift of C is 0.458, which is below 0.5. This is the answer to the exercise.

</details>

<details><summary>What still acts on a masked answer?</summary>

The KL part, if $$\beta$$ is above 0. The mask multiplies only the reward part. And its mark still counts in the group mean.

</details>

The mask treats the damage after the two programs disagree. Can we make them disagree less? DeepSeek has two tricks for that, and [the next page](v32-keep-routing-and-mask.md) tests both.

## The page on one map

{{MAP:part-7-keeping-rl-stable}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the study on changing answers](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)

<!--PAGE
slug: v32-keep-routing-and-mask
title: "Keep Routing, Keep the Mask: Practise Under the Same Rules"
description: "Two small habits that make training repeat the exact choices made while writing: the same experts, and the same list of allowed words."
covers: "§3.1, Keep Routing and Keep Sampling Mask"
-->

[The last page](part-7-keeping-rl-stable.md) showed how to ignore an old mistake. Can we also prevent some of the disagreement that makes an answer look old?

DeepSeek saves two things while the model writes: which **experts** worked, and which **words** were allowed. Training then uses the same ones.

## Keep Routing {§3.1}

V3.2 is a [mixture of experts](/writings/deepseek-2-the-v3-architecture). Most of its layers hold 256 small networks, called experts. A **router** gives each of them a score, and 8 of them work on a token. (One more expert always works, and the real choice has a few extra rules. We leave them out.)

A choice like this has a sharp edge. The last expert to get in works, and the next one does not, even when their scores are almost the same. Here is a toy router that uses the best two of four:

{{FIG:rk7_flip|Each expert has a score from the router and an answer of its own. Experts 2 and 3 are almost tied, so a tiny nudge swaps them, and the output jumps.}}

The scores of the two experts that work become shares with a softmax, $$e^{s}$$ divided by the sum:

$$
w_1 = \frac{e^{2.0}}{e^{2.0} + e^{1.3}} = 0.668, \qquad w_2 = 1 - w_1 = 0.332
$$

1. While writing, experts 1 and 2 work: $$0.668 \times 1 + 0.332 \times 3 = 1.66$$.
2. In training, rounding adds 0.0002 to the score of expert 3. Now experts 1 and 3 work: $$0.668 \times 1 + 0.332 \times (-2) = 0.00$$.

A change in the fourth decimal of a score moved the output by 1.66.

Follow the token through the three cases. The third one is the repair, which comes next:

{{SCENE:ds_v32_experts|One token and four experts. The height of a tower is its router score, and only the best two work. Experts 2 and 3 look equally tall. In training with a free choice, expert 3 wins by a hair and the output falls from 1.66 to 0.00. With the saved choice it is 1.66 again.}}

> [!PAPER] · §3.1, Keep Routing · page 8
> [![Inconsistent expert routing causes abrupt shifts](/img/papers/deepseek-v32/p7-routing.png)](/img/papers/deepseek-v32/p7-routing.png)
>
> **What it says:** Differences between the programs, and the updates, cause "inconsistent expert routing" "even for identical inputs". This brings "abrupt shifts in the active parameter subspace".
>
> **What it means:**
>
> The "active parameter subspace" is the set of weights that really worked on this token. If another expert works in training, two things go wrong. The new chance is computed by other weights, so it can jump. And the lesson goes to an expert that did not write the answer, as if you graded the wrong student.

> [!PAPER] · §3.1, Keep Routing · page 8
> [![Keep Routing: save the expert routes while sampling and use the same in training](/img/papers/deepseek-v32/p7-routing-fix.png)](/img/papers/deepseek-v32/p7-routing-fix.png)
>
> **What it says:** "we preserve the expert routing paths used during sampling" and "enforce the same routing paths during training". It was "crucial", and in use "since DeepSeek-V3-0324".
>
> **What it means:**
>
> While the model writes, it also saves a list: for each token and each layer, which experts worked. In training, the router does not choose again. It reads the list.
>
> DeepSeek says only that the paths are kept.
>
> In our code, as in the R3 method below, only the **choice** is saved. Training computes the scores and answers of these experts again. So it can still learn how much each one should count. The name V3-0324 tells us that DeepSeek did this from March 2025, long before this paper.

The change in code is one line:

```python
top = score.topk(2).indices if keep is None else keep   # keep = the choice saved while sampling
return top, (score[top].softmax(-1) * OUT[top]).sum()
```

### How often does it happen for real?

Another team measured it in October 2025 on a model with 30 billion weights, Qwen3-30B-A3B.

> [!PAPER] Ma et al. (2025), Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers, version 3 · §3.2 · page 6
> [![About 10% of routers choose other experts, and 94% of tokens are affected](/img/papers/deepseek-v32/p7-r3-numbers.png)](/img/papers/deepseek-v32/p7-r3-numbers.png)
>
> **What it says:** "approximately 10% of the routers select different experts". And "94% of tokens select a different expert in at least one layer".
>
> **What it means:**
>
> In that test, the two programs chose the same experts in about 90% of the cases. But a token passes through many layers, and each one is a new chance to flip. So almost every token meets at least one flip. Their method, Rollout Routing Replay or R3, is the same idea as Keep Routing.

We can see it on a laptop. We took granite-3.1-1b-a400m, a small open mixture of experts with 24 layers. It has 32 experts in each layer and uses 8. It wrote 10,240 tokens.

Then it read the finished text three times, with the same weights. The first reading is the "writer": it uses 16-bit numbers (BF16), and we save its routes. The other two are the "trainer", in 32-bit numbers (FP32): once with free routes, once with the saved ones.

[![Terminal: rounding, the toy router, and the real mixture of experts with free and kept routes](/img/papers/deepseek-v32/v32_part7_routing-run.png)](/img/papers/deepseek-v32/v32_part7_routing-run.png)

{{FIG:route|Kept routes cut the average KL by almost half. Tokens with a ratio that is off by more than 1.2 times become more than seven times rarer.}}

- One router choice is a set of 8 experts, for one token in one layer. 4.2% of these sets changed, and 53.7% of the tokens had at least one change.
- With free routes, the average KL between writer and trainer is 0.00226. With kept routes it is 0.00124.
- Count the tokens where one chance is more than 1.2 times the other. With free routes they are 1.98% of all tokens. With kept routes they are 0.26%.

Nothing had been trained yet. These errors come from rounding alone. Kept routes do not remove them all, because the experts themselves still compute in another format.

> [!NOTE] What this test does not show
> Our two "programs" are one program with two number formats. Real pairs of programs differ in other ways. We also did not run RL, so we show less mismatch, not better training.

## Keep Sampling Mask {§3.1}

This mask has nothing to do with the mask of the last page. That one switched off the reward part of a whole answer. This one is a list of allowed words, one list for each place in the text.

Mira looks "inside the blue ...". The model gives chances to four words:

| Word | Chance |
|---|---|
| teapot | 0.50 |
| cup | 0.30 |
| box | 0.12 |
| théière (French for teapot) | 0.08 |

**Top-p sampling** cuts off the unlikely words. Start with the most likely word, and add words until their chances reach **at least** $$p$$. With $$p = 0.8$$ we stop after "cup", because $$0.50 + 0.30 = 0.80$$. The other words cannot be drawn. **Top-k** is similar: it keeps a fixed number of words.

The two that stay must add up to 1 again, so divide by 0.80:

$$
\tilde{\pi}(w) = \frac{\pi(w)}{\sum_{v \in S} \pi(v)} \quad \text{for } w \in S, \qquad \tilde{\pi}(w) = 0 \ \text{ otherwise}
$$

$$S$$ is the set of words that stay, and the wave over $$\pi$$ means "after the cut". So "teapot" is drawn with $$0.50/0.80 = 0.625$$ and "cup" with $$0.375$$.

> [!PAPER] · §3.1, Keep Sampling Mask · page 8
> [![Top-p avoids rare tokens, but the action spaces no longer match](/img/papers/deepseek-v32/p7-sampling.png)](/img/papers/deepseek-v32/p7-sampling.png)
>
> **What it says:** Cutting "avoids sampling extremely low-probability tokens". But it makes "a mismatch between the action spaces" of the old and new policy, which "violates the principles of importance sampling".
>
> **What it means:**
>
> The action space is the list of words that may be chosen. The writer chose from two words. The trainer thinks about all four. So the two sets of chances describe two different games.

{{FIG:rk7_cut|The model has not changed at all, but without the cut the trainer sees a ratio of 0.8.}}

### The broken ratio

Before any update, the weights are the same. If both sides also compute the same chances after the cut, every ratio is 1. But only the sampler made the cut. It used 0.625 for "teapot", and the trainer computes 0.50:

$$
r = \frac{0.50}{0.625} = 0.8 \quad \text{(cut forgotten)}, \qquad \tilde{r} = \frac{0.50/0.80}{0.625} = 1 \quad \text{(cut kept)}
$$

Now let training change the model to teapot 0.40, cup 0.40, box 0.12, théière 0.08. Importance sampling has a simple test: the **expected** ratio must be 1. "Expected" means the long-run average over many draws. We draw "teapot" more often than "cup", so its ratio counts more. Multiply each ratio by the chance of drawing that word, and add:

$$
\text{cut forgotten: } 0.625 \times \frac{0.40}{0.625} + 0.375 \times \frac{0.40}{0.375} = 0.40 + 0.40 = 0.80
$$

$$
\text{cut kept: } 0.625 \times \frac{0.50}{0.625} + 0.375 \times \frac{0.50}{0.375} = 0.50 + 0.50 = 1.00
$$

The 0.50 in the second line is the new chance after the cut: $$0.40/(0.40 + 0.40)$$.

In general, the expected ratio without the cut is $$\sum_{w \in S} \pi_\theta(w)$$: the part of the new model that lies inside the list. With the cut kept, we divide by exactly this sum, so the result is 1.

This has a price. At this place, the marks now train the model **inside the list** only. A cut word gets no direct push. Its chance can still change, because all words share the same weights.

The KL part needs care too. [Equation 7](v32-the-kl-fix.md) is right only if the new model can say every word of the reference. One way is to cut the reference with the same list, and rescale it. That measures the KL between the cut models. The paper does not say how DeepSeek handles this.

> [!PAPER] · §3.1, Keep Sampling Mask · page 8
> [![Save the truncation mask and apply it to the new policy](/img/papers/deepseek-v32/p7-sampling-fix.png)](/img/papers/deepseek-v32/p7-sampling-fix.png)
>
> **What it says:** "we preserve the truncation masks during sampling" and apply them in training. Top-p with this mask "effectively preserves language consistency during RL training".
>
> **What it means:**
>
> The writer saves which words were allowed at each place. The trainer uses the same list, not a new one of its own. The list belongs to the old model, even if the new model would cut elsewhere.

### Why could this stop the model from mixing languages?

The paper gives no reason. Here is one that you can compute. The question was in English. Go back to the first chances, 0.50, 0.30, 0.12 and 0.08.

Say "cup" was drawn and was a mistake, with advantage $$-0.5$$. "Cup" is pushed down. Who goes up?

We take only the plain term $$r\hat{A}$$, without the clip, the sequence mask and the KL part. For a softmax, its push on the score of word $$j$$ is $$\hat{A}\, r\,(1 - \pi_j)$$ for the drawn word and $$-\hat{A}\, r\, \pi_j$$ for every other word. With the cut forgotten, the drawn word "cup" has $$r = 0.30/0.375 = 0.8$$. So the push on "théière" is $$0.5 \times 0.8 \times 0.08 = +0.032$$. For the row "cut kept", use the values after the cut: $$\tilde{r} = 1$$, and the chances 0.625, 0.375, 0 and 0.

| Push on the score of | teapot | cup | box | théière |
|---|---|---|---|---|
| cut forgotten | +0.200 | -0.280 | +0.048 | +0.032 |
| cut kept | +0.312 | -0.312 | 0 | 0 |

Without the saved list, a mistake with "cup" lifts the French word a little. A good mark for "cup" would push it down. So a word that could never be drawn is moved by the marks of other words. With the list, it gets no direct push. This is our explanation. We did not test it in a long run.

### On a real model

Qwen2.5-0.5B-Instruct wrote 6,044 tokens with top-p 0.9. We saved the chances that it really drew from, and the lists of allowed words. Then the same model read the text again, as the trainer would. Nothing was trained in between, so with equal lists every ratio should be 1, up to rounding.

[![Terminal: the four words by hand, the pushes, and the ratios on a real model](/img/papers/deepseek-v32/v32_part7_topp-run.png)](/img/papers/deepseek-v32/v32_part7_topp-run.png)

The lists are short: the median is 3 allowed tokens, out of 151,936 scores. With the saved lists, every ratio rounds to 1.000. Without them, the average ratio is 0.933.

The drift of [Equation 9](part-7-keeping-rl-stable.md#equation-9-the-same-rule-in-symbols) is fooled as well. Over all 6,044 tokens, the average of log(old / new) is 0.070, although the weights did not move. (Equation 9 takes this average for each answer alone.) This holds if the writing program reports the chance **after** the cut. Programs differ here, so check yours.

> [!TIP] Try it yourself
> Change the cut in `v32_part7_topp.py` from 0.8 to 0.9. Which words stay now? What is the plain ratio of "teapot" before any update?

> [!WARNING] A common mistake
> Do not let the trainer make its own top-p list, even with the same $$p$$. The model has changed, so a word that was drawn may be outside the new list. Its new chance would be 0, and the logarithm of 0 breaks the training step.

## All the repairs together

| Problem | Repair | What is saved or switched |
|---|---|---|
| the leash can pull too hard when the new chance is far below the reference | [Equation 7](v32-the-kl-fix.md) | nothing new, only the ratio |
| an old bad answer misleads | [Equations 8 and 9](part-7-keeping-rl-stable.md) | one switch for each answer |
| other experts work in training | Keep Routing | the experts, for each token and layer |
| other words are allowed in training | Keep Sampling Mask | the allowed words, for each place |

The last three deal with one gap: the model that wrote is not quite the model that learns. Equation 7 repairs the KL part for the next word, but not the choice of the words before it. It also repairs a slope that is wrong even when the two models are equal. The paper does not show a test that removes one repair at a time. So we do not know how much each one adds.

> [!TAKEAWAYS]
> - A router picks experts at a sharp edge. A tiny rounding difference can swap two that are almost tied.
> - Keep Routing saves the choice of experts while writing and reuses it in training. In our test it cut the mismatch almost in half.
> - Top-p and top-k change the real chances of the words. Forget that, and a model that did not change seems to have changed.
> - Keep Sampling Mask gives the trainer the same list of allowed words, so the expected ratio is 1 again.

## Check yourself

<details><summary>What can a small rounding error do in a mixture of experts?</summary>

Rounding errors can grow in any network. A router adds one more way: it makes a yes or no choice, so a tiny change can bring in a different expert.

</details>

<details><summary>What exactly does Keep Routing freeze?</summary>

The choice of experts for each token and layer. In our code and in R3, their scores and outputs are computed again and can learn.

</details>

<details><summary>With a cut at 0.9, which words stay?</summary>

Teapot, cup and box: 0.50 + 0.30 = 0.80 is not enough, and 0.92 is. Each is divided by 0.92, so the plain ratio is 0.92. This is the answer to the exercise.

</details>

<details><summary>Two masks: what does each one switch off?</summary>

The sequence mask of Equation 9 switches off the reward part of one whole answer. The sampling mask gives the chance 0 to words that were not allowed at one place.

</details>

These are the safety rules of practice. What should the model practise? [Part 8](part-8-thinking-with-tools.md) gives it tools, and asks it to think while it uses them.

## The page on one map

{{MAP:v32-keep-routing-and-mask}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [Ma et al., the R3 method](https://arxiv.org/abs/2510.11370) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
