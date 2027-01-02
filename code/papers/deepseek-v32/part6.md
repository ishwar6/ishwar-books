---
title: "GRPO: Learning From a Group of Answers"
description: "How DeepSeek-V3.2 practises after reading the library: specialists, one shared RL stage, and a rule that compares four answers with their own average."
part: 6
covers: "§3, §3.1, Equations 5 and 6"
date: 2027-01-01
tags: [deepseek, reinforcement-learning, grpo, llm]
---

Ask one model four times where Mira hid the silver key. It picks words by chance, so it can answer differently each time. Once it says "in the blue teapot". Twice it says "in the cup". Once it says "in the drawer". The key is in the teapot.

Nobody explained how to find it. We have only four tries and four marks. How can the model learn from that?

The first half of this series made reading cheap. Now the model must practise.

> [!DEFINITION] Reinforcement learning (RL)
> Learning from marks. The model writes an answer, something scores it, and the model changes its weights so that good answers become more likely.

## The group is the teacher {§3.1}

Is a mark of 1 good? You cannot know from one mark alone. If every try gets 1, none did better than the others, and there is no difference to learn from. So compare each mark with the average of its own group.

{{FIG:rk6_group|The mean of 1, 0, 0, 0 is 0.25. The right answer stands 0.75 above it. Each wrong answer stands 0.25 below it.}}

Subtract the group average from each mark. The result is called the **advantage**. It can be negative:

$$
\hat{A}_{i,t} = R_i - \mathrm{mean}(\mathbf{R})
$$

$$R_i$$ is the mark of answer $$i$$, and $$\mathbf{R}$$ is the list of all marks in the group. The small $$t$$ counts the tokens. The mark belongs to the whole answer, so every token $$t$$ of an answer gets the same advantage.

Here the mean is $$(1 + 0 + 0 + 0)/4 = 0.25$$, and the advantages are $$0.75, -0.25, -0.25, -0.25$$. They add up to 0. The group only says "this try was better than that one".

This is **GRPO**, Group Relative Policy Optimization. A **policy** is the model seen as a chooser: for each next word, it gives a chance to every possible word. Our page on [GRPO in the R1 series](/papers/deepseek-r1/part-2-grpo) builds the method from zero.

> [!WARNING] A common mistake
> A negative advantage does not mean "wrong", and a positive one does not mean "right". They mean "below" and "above this group". If rewards are 0.9 and 1.0, the 0.9 is pushed down.

### Why V3.2's formula has no division

> [!PAPER] · §3.1, the text after Equation 6 · page 7
> [![The ratio of Equation 6, and the advantage as reward minus the group mean](/img/papers/deepseek-v32/p6-advantage.png)](/img/papers/deepseek-v32/p6-advantage.png)
>
> **What it says:** The advantage comes from "subtracting the average reward of the group from the reward of output" $$o_i$$.
>
> **What it means:**
>
> The older recipe had one more step. An earlier sentence still says "normalizing", but the formula itself only subtracts the mean.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.2 · page 14
> [![DeepSeekMath divides by the group standard deviation](/img/papers/deepseek-v32/p6-math-std.png)](/img/papers/deepseek-v32/p6-math-std.png)
>
> **What it says:** The rewards are normalized by subtracting the average "and dividing by the group standard deviation".
>
> **What it means:**
>
> The **standard deviation** measures how far the marks usually lie from the mean. The first R1 paper divides by it too. V3.2 does not.

What did the division do? Take a group of $$G = 16$$ answers, and let $$\bar{R}$$ be their mean:

$$
\sigma = \sqrt{\frac{1}{G}\sum_{i=1}^{G}(R_i - \bar{R})^2}
$$

With 1 right answer of 16, the mean is $$1/16 = 0.0625$$ and the advantage is $$0.9375$$. For marks of 0 and 1, the formula becomes $$\sqrt{0.0625 \times 0.9375} = 0.242$$. Dividing gives $$0.9375 / 0.242 = 3.87$$.

{{FIG:std|Compare each orange bar with its blue partner. With 1 or 15 right answers the division multiplies the advantage by 4.13. With 8 right it doubles it.}}

So the division enlarges the push most for very hard and very easy questions. [Liu et al. (2025)](https://arxiv.org/abs/2503.20783) call this a bias and advise against it. It also fails when all marks are equal, because it is then 0 divided by 0. DeepSeek does not say why it dropped the division.

## Who gives the marks? {§3}

> [!PAPER] · §3, Mixed RL Training · page 6
> [![Rewards for reasoning and agent tasks, and rubrics for general tasks](/img/papers/deepseek-v32/p6-rewards.png)](/img/papers/deepseek-v32/p6-rewards.png)
>
> **What it says:** Reasoning and agent tasks get a "rule-based outcome reward, length penalty, and language consistency reward". For general tasks, "each prompt has its own rubrics for evaluation".
>
> **What it means:**
>
> Some questions have an answer that a program can check. Others do not. So there are two kinds of marks.

| Task | Who grades it? | What is checked? | Example (ours) |
|---|---|---|---|
| reasoning, agents | rules in a program | the result | is the key in the teapot? 1 or 0 |
| | | the length | a small minus for rambling |
| | | the language | asked in English, answered in English |
| general tasks | another model | a list for this prompt | polite? names the key? under 50 words? |
| some search tasks | another model | a list of qualities | does the advice give reasons? |

The list is a **rubric**. In general tasks each prompt has its own, because a good poem and a good apology need different checks. A **generative reward model** is a language model that is used as the judge. The paper does not describe what this judge writes.

Search is the mixed case: some of its questions have one right answer, and others need a judge ([Part 9](part-9-practice-tasks-for-agents.md)).

The paper does not say how the separate marks are added up, or how large the penalties are.

## The school around it {§3}

> [!PAPER] · §3 · page 5
> [![Post-training has two steps and also uses sparse attention](/img/papers/deepseek-v32/p6-pipeline.png)](/img/papers/deepseek-v32/p6-pipeline.png)
>
> **What it says:** Post-training uses "sparse attention in the same way" as the sparse training before it. It "includes specialist distillation and mixed RL training".
>
> **What it means:**
>
> Pre-training is the library: the model reads a huge amount of text. Post-training is the school after it. V3.2 goes to the same school as V3.2-Exp, with two classes: learn from specialists, then practise everything together.

{{FIG:pipeline|The base model becomes several specialists. Their work teaches one student, and one shared practice stage finishes the model.}}

> [!PAPER] · §3, Specialist Distillation · pages 5 and 6
> [![Six specialist domains, and the gap closes after RL](/img/papers/deepseek-v32/p6-specialists.png)](/img/papers/deepseek-v32/p6-specialists.png)
>
> **What it says:** There are "six specialized domains", besides writing and general questions. A model trained on the specialists' data is "only marginally below those" specialists. Later RL "effectively eliminated" the gap.
>
> **What it means:**
>
> Each specialist starts from the same base model and practises one field, with a lot of RL. Then the specialists write worked examples, and one student learns from all of them. This copying is called **distillation**.
>
> Each field has examples in two styles: with long thinking, and with a direct answer. Different models write the two styles.
>
> The paper gives no table for the gap. We have only its word that the gap was small and then closed.

> [!PAPER] · §3, Mixed RL Training · page 6
> [![Reasoning, agent and alignment training are merged into one RL stage](/img/papers/deepseek-v32/p6-mixed-rl.png)](/img/papers/deepseek-v32/p6-mixed-rl.png)
>
> **What it says:** "we merge reasoning, agent, and human alignment training into one RL stage", which avoids "catastrophic forgetting".
>
> **What it means:**
>
> Train a network only on maths, and then only on code. The new lessons change the same weights, so its maths can get worse. This is **catastrophic forgetting**. A mixed stage helps: the model meets a little of everything all the time, so the old lessons stay in practice.

### Speciale: the same school, other rules

> [!PAPER] · §3 · page 6
> [![How V3.2 and V3.2-Speciale were trained](/img/papers/deepseek-v32/p6-speciale.png)](/img/papers/deepseek-v32/p6-speciale.png)
>
> **What it says:** V3.2 had "thousands of steps of continued RL training". Speciale was "trained exclusively on reasoning data with a reduced length penalty". It also uses the "dataset and reward method from DeepSeekMath-V2" for proofs.
>
> **What it means:**
>
> Three things change: the subjects (reasoning only), the penalty for long answers (reduced, but the paper gives no number), and the marks for proofs.

<details><summary>How does Speciale reward an honest self-check?</summary>

A proof cannot be marked by its last line. [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570) (§2.2) asks the model for a proof **and** a check of that proof. We use its published numbers here. The V3.2 paper does not say if Speciale used the same ones. The mark is:

$$
R = R_{format}\,(0.76\, R_Y + 0.24\, R_Z), \qquad R_Z = (1 - |s' - s|)\; R_{meta}
$$

$$R_Y$$ is the mark $$s$$ that a second model, the verifier, gives to the proof: 0, 0.5 or 1. The verifier can be wrong too. $$s'$$ is the mark that the first model gives itself. $$R_{format}$$ is 1 if the form is right. $$R_{meta}$$ is high if the faults that the self-check names are real and fit its mark, even if it missed one. We set both to 1.

Say the proof has a gap and the verifier gives 0.5. If the model admits the gap, $$R_Z = 1$$ and $$R = 0.76 \times 0.5 + 0.24 \times 1 = 0.62$$. If it claims a perfect proof, it is wrong by 0.5, so $$R_Z = 0.5$$ and $$R = 0.50$$. Honesty pays.

</details>

## How far may one push go? {§3.1}

Now we know **which** answers to push. The model takes several small learning steps on the same pile of answers. After the first step it is a slightly different model, but the answers are still from the old one. So we need to know how far each word has moved.

### The ratio (Equation 6)

If "teapot" had chance 0.4 and now has 0.6, its **ratio** is $$0.6 / 0.4 = 1.5$$.

$$
r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{old}(o_{i,t} \mid q, o_{i,<t})}
$$

Read $$\pi(\text{word} \mid \text{before})$$ as "the chance that the model gives to this word, after this text". The text is the question $$q$$ and the tokens so far, $$o_{i,<t}$$.

The ratio has a second use. The old model writes "teapot" in 0.4 of the cases. Count each of them 1.5 times, and you get $$0.4 \times 1.5 = 0.6$$. That is how often the new model would write it. This trick is called **importance sampling**. In general, for any score $$f$$ of a word:

$$
\sum_{\text{words}} \pi_{old}\cdot \frac{\pi_\theta}{\pi_{old}}\cdot f = \sum_{\text{words}} \pi_\theta \cdot f
$$

The old chance cancels. This needs one condition: every word that the new model can say must be possible for the old one too. [Part 7](v32-keep-routing-and-mask.md) shows what happens when that fails.

> [!NOTE] One token, not the whole answer
> This ratio corrects one token, after a fixed text. For a whole answer you multiply the ratios of all its tokens. Two words that each rise from 0.5 to 0.6 lift the answer from 0.25 to 0.36. GRPO does not do that. Equation 5 is a practical stand-in, not an exact correction.

### The clip, side by side

The clip replaces a ratio outside the limits with the limit itself. The paper does not print its limits. We take 0.8 and 1.2, from $$\varepsilon = 0.2$$ in the original [PPO paper](https://arxiv.org/abs/1707.06347). Look at two tokens:

| Step | Token of the right answer | Token of a wrong answer |
|---|---|---|
| advantage | 0.75 | -0.25 |
| ratio | 1.5 | 0.6 |
| clipped ratio | 1.2 | 0.8 |
| ratio × advantage | 1.125 | -0.15 |
| clipped ratio × advantage | 0.9 | -0.2 |
| **the smaller one counts** | **0.9** | **-0.2** |

Both results stay the same if the ratio moves a little more. So these tokens get no more push from their marks in this step.

Walk along both rows of the table:

{{SCENE:ds_v32_credit|The credit of a token against its ratio. For the right answer it climbs to 0.9 and then stays flat. For a wrong answer it is flat at -0.2 below the ratio 0.8, but there is no flat part on the other side. Pick a token, and compare the grey part with the thin line, which has no clip.}}

The ratio itself is not locked, and it can pass the limit. Only the **credit** for going further stops. And if a wrong answer rises to ratio 1.5, the smaller value is $$1.5 \times (-0.25) = -0.375$$. No clip there: it is still pushed down.

### Equation 5, whole

> [!PAPER] · §3.1, Equation 5 · page 7
> [![Equation 5: the GRPO objective](/img/papers/deepseek-v32/p6-equation5.png)](/img/papers/deepseek-v32/p6-equation5.png)
>
> **What it says:** GRPO works on "a group of responses" that are "sampled from the old policy" for each question.
>
> **What it means:**
>
> "Old" is the important word. The model first writes a pile of answers. Then it takes several small learning steps on that pile. After the first step it is already a slightly different model, but the answers are still from the old one.

$$
\mathcal{J}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \Big(\min\big(r_{i,t}\hat{A}_{i,t},\ \mathrm{clip}(r_{i,t}, 1-\varepsilon, 1+\varepsilon)\,\hat{A}_{i,t}\big) - \beta\, \mathbb{D}_{KL}\Big)\right]
$$

It looks heavy, but you know most pieces:

| Piece | Meaning | In our story |
|---|---|---|
| $$\mathcal{J}(\theta)$$ | the score to raise by changing the weights $$\theta$$ | the lesson |
| $$\mathbb{E}$$ | the average over many questions and groups | many questions |
| $$\frac{1}{G}\sum_i$$ | the average over the $$G$$ answers | 4 tries |
| $$\frac{1}{\lvert o_i \rvert}\sum_t$$ | the average over the tokens of answer $$o_i$$ | the words of one try |
| $$r_{i,t}$$ | new chance divided by old chance | how far we moved already |
| $$\mathrm{clip}$$, $$\min$$ | the smaller value of the table above | no credit past the limit |
| $$\beta\,\mathbb{D}_{KL}$$ | a fee for leaving the reference model | the next page |

### One group by hand

This is a separate small example. We keep the marks 1, 0, 0, 0, but take four answers of two tokens, each with a different first token. (Equal answers would have equal ratios.)

1. **Answer 1**, advantage 0.75, ratios 1.1 and 1.5. The tokens give $$1.1 \times 0.75 = 0.825$$ and 0.9. The average is 0.8625.
2. **Answer 2**, advantage $$-0.25$$, ratios 0.9 and 0.6. The tokens give $$-0.225$$ and $$-0.2$$. The average is $$-0.2125$$.
3. **Answers 3 and 4**, ratios 1. Each gives $$-0.25$$.

The reward part: $$(0.8625 - 0.2125 - 0.25 - 0.25)/4 = 0.0375$$.

Then comes the fee. With an invented KL of 0.02 and $$\beta = 0.1$$, the full score is $$0.0375 - 0.1 \times 0.02 = 0.0355$$.

What does 0.0375 mean? Before any change, every ratio was 1, so the reward part was the average of the four advantages: 0. Now it is above 0, so the model improved its score on this group.

**But how can a score of 0 teach anything?** Training follows the slope, not the score. For one written token, let $$g = \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})$$. This list of numbers says how the logarithm of the token's chance changes with each weight. The old chance is fixed, so the slope of the ratio is $$r_{i,t}\,g$$. An unclipped token therefore pushes with:

$$
\frac{1}{G\,|o_i|}\; r_{i,t}\,\hat{A}_{i,t}\; g
$$

At the start, each token of answer 1 gets $$0.75/(4 \times 2) = 0.09375$$. Each token of a wrong answer gets $$-0.25/8 = -0.03125$$. These numbers add up to 0, but each belongs to a **different token**, with its own $$g$$. So the pushes need not cancel.

A positive advantage pushes its token up, and a negative one pushes its token down. The sum of all pushes is the gradient. The optimizer, the rule that updates the weights, turns it into the change, often with a part of earlier gradients. All words share the same weights, and their chances must add up to 1. So one word can still move against its own push.

Note the $$|o_i|$$ below the line. Take two unclipped tokens with equal advantages and equal ratios. The one in a 2-token answer gets 5 times the factor of the one in a 10-token answer. Liu et al. call this a length bias. It is not the length penalty, which is part of the mark.

Here is the whole group in Python. You can paste it and run it:

```python
R = [1, 0, 0, 0]
ratios = [(1.1, 1.5), (0.9, 0.6), (1, 1), (1, 1)]

mean = sum(R) / len(R)
scores = []
for reward, pair in zip(R, ratios):
    advantage = reward - mean
    tokens = []
    for ratio in pair:
        clipped = max(0.8, min(ratio, 1.2))
        tokens.append(min(ratio * advantage, clipped * advantage))
    scores.append(sum(tokens) / len(tokens))

print(round(sum(scores) / len(scores), 4))    # 0.0375
```

Our longer script does the same by loops and by PyTorch:

[![Terminal: the advantages, the value of each answer, and 0.0375 by loops and by PyTorch](/img/papers/deepseek-v32/v32_part6_group-run.png)](/img/papers/deepseek-v32/v32_part6_group-run.png)

> [!TIP] Try it yourself
> Change the first line to `R = [1, 1, 1, 1]`. Predict the result before you run it. Then find the four advantages for the marks 1, 1, 0, 0 by hand.

> [!TAKEAWAYS]
> - One model answers the same question several times. The advantage is the mark minus the group mean.
> - V3.2 no longer divides by the standard deviation.
> - The ratio says how far one token has moved since the old model wrote it. The clip stops the credit when it has moved enough. It does not lock the ratio.
> - Rules grade the reasoning and agent tasks. A model with a rubric grades the general tasks, and also some search tasks.
> - Specialists in six domains teach one student. Then one mixed RL stage helps it keep all its skills.

## Check yourself

<details><summary>All four answers get the same total mark of 1. What do the marks teach?</summary>

Nothing. The mean is 1 and every advantage is 0. Only the KL fee can still give a push. This is also the first answer to the exercise. For 1, 1, 0, 0 the advantages are 0.5, 0.5, -0.5 and -0.5. (Four **right** answers can still differ: a length penalty gives them different marks.)

</details>

<details><summary>A token had chance 0.5 and now has 0.3. Its advantage is -0.25. Which value counts, and why?</summary>

The ratio is 0.3 / 0.5 = 0.6. The two values are -0.15 and, with the clip, -0.2. The smaller one counts: -0.2. It no longer changes if the token falls further, so there is no extra credit.

</details>

<details><summary>And if the advantage of that token is +0.75?</summary>

The values are 0.45 and 0.6. The smaller one is 0.45, without the clip. The token moved the wrong way, so it still gets a push up.

</details>

<details><summary>The advantages add up to 0. Why does the model still change?</summary>

Each advantage pushes its own tokens, and different tokens push the weights in different directions. So the pushes need not cancel.

</details>

<details><summary>Why mix all the tasks in one RL stage?</summary>

Training one skill after another can overwrite the earlier skills. A mixed stage keeps all of them in practice.

</details>

We still need the KL fee, $$\mathbb{D}_{KL}$$. DeepSeek found that the usual way to compute it can give one rare word far too much influence. [The next page](v32-the-kl-fix.md) shows why, and repairs it.

## The page on one map

{{MAP:part-6-grpo-and-the-kl-fix}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [DeepSeekMath, where GRPO began](https://arxiv.org/abs/2402.03300) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)

<!--PAGE
slug: v32-the-kl-fix
title: "The KL Fix: A Leash That Pulls the Right Way"
description: "What KL divergence is, how to estimate it from a few words, why the usual estimate can give one rare word a weight of almost -5,000, and how one ratio repairs it."
covers: "§3.1, Equation 7"
-->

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

{{FIG:rk6_gap|At x = 2 the gap is 2 - 0.69 - 1 = 0.31. At x = 4 it is 4 - 1.39 - 1 = 1.61.}}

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

{{FIG:weight|The size of each weight, without its sign. Both axes grow by factors. At a new chance of 0.00005, k3 has weight 4,999 and Equation 7 has 0.004.}}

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

{{FIG:slopes|Equation 7 has the same slopes as the true KL. The plain k3 pushes too hard, and it moves the score of "cup" in the wrong direction.}}

Look at the "cup" row. The true KL raises its score, and the plain $$k_3$$ lowers it. (Its chance depends on all three scores, so the chance need not fall.)

Roll down both slopes:

{{SCENE:ds_v32_leash|The true KL as a valley over the scores of "cup" and "box". The ball starts at the new model and rolls to the reference. With Equation 7 it first climbs towards a higher score for "cup", as the true KL asks. With plain k3 it leaves the thin line on the other side from the first step. This is our small descent with exact averages.}}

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

{{MAP:v32-the-kl-fix}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [Schulman's note on KL estimates](http://joschu.net/blog/kl-approx.html) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
