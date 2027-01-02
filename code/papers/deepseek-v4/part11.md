---
title: "One Student, Many Teachers"
description: "How DeepSeek-V4 joins more than ten specialists in one model: on-policy distillation, equation 29 by hand, and a test that shows how noisy a single word is."
part: 11
covers: "§5.1.2 with equation 29, §5.2.2"
date: 2027-01-01
tags: [deepseek, distillation, kl-divergence, post-training, llm]
---

A pupil has a maths teacher, a coding teacher and a writing teacher. The pupil does not become three people. They write their own homework, and each teacher corrects the pages of their own subject.

That is how V4 gets its last shape. First, DeepSeek makes specialists: one is strong in maths, one in code, and so on. But you do not want to choose between more than ten models. You want one.

{{FIG:rk11_school|The student writes, and the right teacher corrects.}}

## The idea {§5.1.2}

> [!DEFINITION] Distillation
> A model learns to behave like another model. The one that shows is the **teacher**, the one that learns is the **student**.

> [!PAPER] · §5.1.2 · page 32
> [![On-policy distillation and equation 29](/img/papers/deepseek-v4/p11-idea.png)](/img/papers/deepseek-v4/p11-idea.png)
>
> **What it says:** V4 uses "multi-teacher On-Policy Distillation" for "merging expert capabilities into the final model". The student learns "on its own generated trajectories".
>
> **What it means:**
>
> "On-policy" means: the text comes from the student itself, not from the teacher. So the teacher corrects the mistakes that this student really makes. V3.2 had a stage of mixed reinforcement learning in this place. V4 replaced it completely.

> [!PAPER] · §5.1.2 · page 33
> [![Each task has its own teacher](/img/papers/deepseek-v4/p11-context.png)](/img/papers/deepseek-v4/p11-context.png)
>
> **What it says:** the student "selectively learns from the specialized expert relevant to the current task context". There are "more than ten teacher models".
>
> **What it means:**
>
> A maths question goes to the maths teacher, and a program to the coding teacher. Older ways average the weights of several models, or run one stage of reinforcement learning over mixed subjects. The paper says that both often lose quality. It shows no comparison.

## How far is the student from the teacher? {§Eq 29}

$$
\mathcal{L}_{\text{OPD}}(\theta) = \sum_{i=1}^{N} w_i \cdot D_{\text{KL}}\left(\pi_\theta \,\|\, \pi_{E_i}\right)
$$

| Symbol | Meaning |
|---|---|
| $$\theta$$ | the weights of the student, which training changes |
| $$\mathcal{L}_{\text{OPD}}$$ | the loss: the number that training makes smaller |
| $$\pi_\theta$$ | the student: how likely it finds each next word |
| $$\pi_{E_i}$$ | teacher number $$i$$ |
| $$N$$ | the number of teachers |
| $$w_i$$ | how important this teacher is |
| $$D_{\text{KL}}$$ | the gap between two lists of chances |

Start with the sum. Each teacher counts only for the tasks of its own subject. Say there are two teachers. The gap to the maths teacher is 0.10 and the gap to the coding teacher is 0.20. With the weights 0.6 and 0.4, all of them invented, the loss is

$$
0.6 \times 0.10 + 0.4 \times 0.20 = 0.14
$$

Now the gap itself, called the **KL divergence**. For one place in the text it is:

$$
D_{\text{KL}}(\pi_\theta \| \pi_E) = \sum_{v} \pi_\theta(v) \, \log \frac{\pi_\theta(v)}{\pi_E(v)}
$$

Read it slowly. For each word $$v$$, divide the two chances and take the natural logarithm. It is above zero if the student likes the word more than the teacher does. Then take the average, with the student's own chances as weights.

We say "word" to keep it short. The model really works with tokens, which can also be parts of words or signs.

**By hand.** Let there be only three words:

{{FIG:words|The student is less sure of "cat" than the teacher.}}

| Word | Student | Teacher | Logarithm | Student × logarithm |
|---|---|---|---|---|
| cat | 0.5 | 0.7 | −0.336 | −0.168 |
| dog | 0.3 | 0.2 | 0.405 | 0.122 |
| bird | 0.2 | 0.1 | 0.693 | 0.139 |

Add the last column with all its decimals: $$-0.16824 + 0.12164 + 0.13863 = 0.09203$$. So the gap is 0.092. (The rounded numbers in the table would give 0.093.)

If both lists were equal, the logarithm would be 0 for every word with a chance above 0. A word with no chance at all adds nothing. So the gap would be 0, and it can never be below zero.

**Why this direction?** You could also swap student and teacher, in the fraction and in the weights. That is called forward KL, and here it gives 0.085. The order in the paper is called reverse KL.

Reverse KL punishes the student hard if it gives a good chance to a word that the teacher finds very unlikely. A word to which the student gives no chance adds nothing by itself. But that chance then sits on other words, and the gap can still be large. This direction also fits the plan: the average uses the student's chances, and the student writes the text.

## One word, or the whole list? {§5.1.2}

The student has written "bird". A cheap method compares the two chances of this word only: $$\log(0.2 / 0.1) = 0.693$$. It takes this number as the gap. But the true gap is 0.092. And if the student writes "cat", the same method says −0.336, although a gap is never below zero.

{{FIG:rk11_mark|Left: only the written word gets a mark. Right: all words get one.}}

On average this is right. Each word appears as often as its chance says, and the average of the logarithms is the KL. But one single try can be far off.

> [!PAPER] · §5.1.2 · page 33
> [![Why the full vocabulary is used](/img/papers/deepseek-v4/p11-full.png)](/img/papers/deepseek-v4/p11-full.png)
>
> **What it says:** the estimate from one word has "high variance in gradient estimation and often causes training instability". So V4 uses "full-vocabulary logit distillation".
>
> **What it means:**
>
> Variance is the jumping of a measurement from try to try. V4 compares the whole list of more than 100,000 tokens at each place. For the text that the student wrote, the gap at that place is then exact. Chance is not gone: the student still draws its text by chance. And the whole list needs more computing and memory.
>
> The formula in the picture has the teacher on top, so its sign is the opposite of ours: −0.693 for "bird". It is a reward, not the loss itself. The loss is minus this reward times the logarithm of the student's chance for "bird". The letters sg mean: in this step, treat the reward as a fixed number.

How large is the noise? We let a small model, Qwen2.5-0.5B-Instruct, write eight answers. A larger one, Qwen2.5-1.5B-Instruct, read them as its teacher. That gave 726 places. At each place we drew 2,000 new words from the student's list:

[![Terminal: the full list against one word](/img/papers/deepseek-v4/v4_part11_kl-run.png)](/img/papers/deepseek-v4/v4_part11_kl-run.png)

Both methods agree on average: 0.319 and 0.318. But the single tries spread widely. Their standard deviation, a usual measure of spread, is 0.627 on average over all places. That is about twice the gap itself. And 45% of the tries were below zero.

Learning uses something else: the **gradient**. Before the chances, the model gives each word a score, the **logit**. The gradient says how the gap changes if a score goes up a little. For a word $$v$$ it is

$$
\pi_\theta(v) \left( \log \frac{\pi_\theta(v)}{\pi_E(v)} - D_{\text{KL}} \right)
$$

For "cat" that is $$0.5 \times (-0.336 - 0.092) = -0.214$$. For "dog" it is 0.094 and for "bird" 0.120. To make the gap smaller, go against the gradient: raise the score of "cat", and lower the other two.

The cheap method must guess this gradient from one word too. Call the written word $$y$$. Then the guess for each word $$v$$ is

$$
\log \frac{\pi_\theta(y)}{\pi_E(y)} \left( \mathbf{1}_{v = y} - \pi_\theta(v) \right)
$$

The sign $$\mathbf{1}_{v = y}$$ is 1 for the written word and 0 for all others. Say the student wrote "bird", so the logarithm is $$\log 2$$. For "cat" the guess is $$\log 2 \times (0 - 0.5) = -0.347$$. For "dog" it is −0.208, and for "bird" $$\log 2 \times (1 - 0.2) = 0.555$$.

The exact values were −0.214, 0.094 and 0.120. This guess is right on average too, but here even the direction for "dog" is wrong. How far off is a guess in a real model?

{{FIG:noise|Both bars are averages over 726 places. The root-mean-square (RMS) error of a guess from one word is larger than the gradient itself.}}

The exact gradient has an average length of 0.183. At each place we also made 20 separate guesses, each from one word. We squared the distance of each guess from the exact gradient, averaged the squares, and took the square root. This is the **root-mean-square error**. Its average over all places is 0.615, more than three times as large. So in this test, one word brings a lot of noise into the gradient.

> [!WARNING] What this test does not show
> We trained nothing, so we do not know how much this noise would hurt. In training, many places are averaged, and part of the noise cancels out. We used eight questions and one random start. And our two models are small, general models, not a student and a specialist.

## How to keep more than ten huge teachers at hand {§5.2.2}

Each teacher may have trillions of weights. They cannot all sit in the memory of the GPUs. They lie in a shared storage, and each is loaded when it is needed.

The lists are a problem too. One list has more than 100,000 numbers, for each place in each text.

> [!PAPER] · §5.2.2 · page 34
> [![Keep the hidden states](/img/papers/deepseek-v4/p11-states.png)](/img/papers/deepseek-v4/p11-states.png)
>
> **What it says:** V4 is "caching only the last-layer teacher hidden states", and uses them to "reconstruct the full logits on the fly".
>
> **What it means:**
>
> The long list is made at the very end of the model. So V4 stores a short row of numbers from the last layer, and makes the long list again when it is needed. The paper does not say exactly which row it stores.

**By hand.** Suppose the teacher is built like V4-Pro. In [its published code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py), the four copies from [Part 3](part-3-safer-shortcuts.md) are first joined into one row of 7,168 numbers. After a rescaling, one multiplication turns it into 129,280 scores, one for each entry of the vocabulary.

If V4 stores the joined row, with equal precision, it saves a factor of $$129{,}280 / 7{,}168 \approx 18$$. If it stores all four copies, the factor is only $$129{,}280 / 28{,}672 \approx 4.5$$. Both ways, the same last steps can make the list again.

> [!PAPER] · §5.2.2 · page 34
> [![Sort the work by teacher](/img/papers/deepseek-v4/p11-order.png)](/img/papers/deepseek-v4/p11-order.png)
>
> **What it says:** DeepSeek will "order training samples by teacher index", so that "at most one teacher head resides in device memory".
>
> **What it means:**
>
> The head is the last part of the model, which makes the list. Training goes in small portions, called mini-batches. Inside each one, the work is sorted: first all maths pages, then all code pages. So each head is loaded only once per mini-batch.

Count how often a head must be loaded in each order:

{{SCENE:pp_v4_teachers|Twelve pages of the student, three subjects, and room for one teacher's head. Compare the mixed order with the sorted one: the pages are the same, but the heads change less often.}}

> [!TIP] Try it yourself
> Student: cat 0.5, dog 0.5. Teacher: cat 0.25, dog 0.75. What is the gap?

<details><summary>The answer</summary>

$$0.5 \times \log(0.5/0.25) + 0.5 \times \log(0.5/0.75) = 0.347 - 0.203 = 0.144$$.

</details>

> [!TAKEAWAYS]
> - V4 joins more than ten specialists in one model with on-policy distillation.
> - The student writes the text itself, and the teacher of that subject corrects it.
> - The gap is the reverse KL: zero if both agree, and never below zero.
> - One word alone gives a noisy estimate. V4 compares the full list of possible tokens.
> - To make that possible, it stores short rows from the last layer and not the long lists.

## Check yourself

<details><summary>Why does the student write the text, and not the teacher?</summary>

Then the corrections meet the mistakes that the student really makes.

</details>

<details><summary>The one-word estimate is right on average. Why is it still a problem?</summary>

A single estimate can be far off. In our test, 45% of the estimates were below zero, although the gap never is. The gradient was a second measurement. There, the root-mean-square error of one guess was, on average, more than three times as large as the gradient itself.

</details>

<details><summary>What is stored for each token, and what is computed again?</summary>

A short row from the last layer of the teacher is stored. The list over all tokens is computed again with the teacher's head.

</details>

The student has now learned from its teachers, each in its own subject. [Part 12](part-12-small-numbers-and-interruptions.md) shows how the same stage of training prepares the model for smaller numbers, and what happens when somebody pulls the plug.

## The page on one map

{{MAP:part-11-one-student-many-teachers}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [MiniLLM, the work on reverse KL that V4 cites](https://arxiv.org/abs/2306.08543) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)
