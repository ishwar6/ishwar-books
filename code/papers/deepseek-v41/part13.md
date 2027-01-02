---
title: "Training Without Waiting"
description: "In training by trial, most answers are short and a few are very long. We simulate four ways to hand out questions, from 5% of the places in use to 99%, and look at the price."
part: 13
covers: "§5.2, §5.2.1 to §5.2.4"
date: 2027-01-02
tags: [deepseek, reinforcement-learning, asynchronous-training, distributed-training, llm]
---

A school class goes on a trip. Twenty-nine children are in the bus. One is still looking for a shoe.

Nobody does anything wrong here. And still, twenty-nine people wait, because the plan says: we leave together.

Training by trial has the same problem, and it is not small. The model writes many answers. Then it learns from them, and then it writes the next ones. If the plan is "we leave together", much of the time goes into waiting for a shoe.

## The long tail {§5.2}

> [!PAPER] · §5.2 · page 30
> [![The long-tail problem](/img/papers/deepseek-v41/p13-tail.png)](/img/papers/deepseek-v41/p13-tail.png)
>
> **What it says:** "the long-tail problem" has been "a major bottleneck for training efficiency". The authors now allow "asynchronous generation of samples". It keeps the number of answers in work "sufficiently high".
>
> **What it means:**
>
> A **rollout** is one try: the model answers a question or works on a task. Most are short. A few are ten times longer. In a diagram of the lengths, these few form a long, thin tail.
>
> **Asynchronous** means that learning can start before all answers are finished. The unfinished ones pause, and go on later.

A **place** is room for one answer that is being written. Say that each place writes one token in a **tick** of the clock. Eight answers to one question start together, with 1, 1, 1, 2, 2, 3, 4 and 18 thousand tokens. Nothing new starts until the last one is done. How much of the time of the 8 places was used?

$$
\frac{1 + 1 + 1 + 2 + 2 + 3 + 4 + 18}{8 \times 18} = \frac{32}{144} = 22\%
$$

{{FIG:rk13_tail|One long answer, and 78% of the time of all places is unused.}}

Agents make it worse. One of them may need two minutes, the next two hours.

## One machine, two jobs {§5.2.1}

> [!PAPER] · §5.2.1 · page 30
> [![Writing and learning share the same machines](/img/papers/deepseek-v41/p13-share.png)](/img/papers/deepseek-v41/p13-share.png)
>
> **What it says:** writing and training run "on the same physical devices" and take turns. Each task has "an upper bound on the number of in-flight samples", and the system holds this number.
>
> **What it means:**
>
> **In flight** means started and not finished. Some systems use one group of GPUs for writing and another for learning. Then somebody must find the right sizes, and they change during training. Here, all GPUs write, then all learn, then all write again.

So the goal is clear: as long as the machines write, all places should be in use. But when do you send out the next question?

## Three ways to hand out work {§5.2.1}

> [!PAPER] · §5.2.1 · page 30
> [![Batch, prompt or sample: three sizes of dispatch](/img/papers/deepseek-v41/p13-dispatch.png)](/img/papers/deepseek-v41/p13-dispatch.png)
>
> **What it says:** the authors tried three ways. Full batches were "too coarse". Whole questions "stalled easily on long-tail samples". The final way is "sample-level dispatch".
>
> **What it means:**
>
> In this training, several answers to the same question, with the same effort, form a **group**. They are compared with each other, as in [Part 12](part-12-a-dial-for-thinking.md). The method is called GRPO.
>
> - **By batch:** start with a few batches. After each training step, send one whole new batch.
> - **By question:** when a group is complete, send one new question.
> - **By answer:** count the finished answers, from any group. As soon as there are enough for a new group, send a new question.

The third sounds almost the same as the second. It is not. Look at the 8 answers above. Seven are done early. By question, their 7 places stay empty until the eighth is finished. By answer, those 7 and one from another group are 8, and the next question starts.

We simulated 256 places. Each question gets 8 answers. Learning starts when 16 whole groups are complete, which is 128 answers. This is so under all rules. They differ only in when a new question is sent.

The lengths are random: half are under 2,000 tokens, and a few are over 20,000. The average is 3,663, from a separate draw of a million lengths.

[![Terminal: four rules, and what they cost](/img/papers/deepseek-v41/v41_part13_wait-run.png)](/img/papers/deepseek-v41/v41_part13_wait-run.png)

{{FIG:busy|Only the last rule keeps the places full. The two in the middle fill up with groups that wait for one long answer.}}

| Rule | Places in use | Ticks for one step |
|---|---|---|
| wait for all | 5% | 39,294 |
| a full batch after each step | 23% | 7,972 |
| a new question for each complete group | 30% | 6,180 |
| a new question for any 8 answers | 99% | 1,866 |

The first rule can use only 128 of the 256 places, because one batch has no more. The other rules start with two batches. Even so, the large difference is waiting. The times are averages of ten runs, without the first 20 steps of each. From the worst rule to the best, the writing for one step becomes 21 times shorter. We do not count the time for learning, so a whole step gains less.

Could it be better than 1,866? On average, one step uses 128 answers of about 3,663 tokens, which is 468,864 tokens. If 256 places each write one token in a tick, this takes $$468{,}864 / 256 \approx 1{,}832$$ ticks. So there is hardly anything left to gain.

{{SCENE:pp_v41_dispatch|A wall of places. Choose a rule, let time run, and see which places go dark.}}

## The first side effect: short ones come first {§5.2.2}

> [!PAPER] · §5.2.2 · page 31
> [![Two side effects](/img/papers/deepseek-v41/p13-bias.png)](/img/papers/deepseek-v41/p13-bias.png)
>
> **What it says:** there is "a length-distribution bias", because "shorter sequences tend to complete first". And there are "off-policy samples", which were written partly or fully by older versions of the model.
>
> **What it means:**
>
> Start many groups at the same moment, and learn from the first ones that are complete. These are mostly groups without a very long answer. The model would learn from a distorted picture, with too many short answers and too few long ones.

{{FIG:bias|The first training steps see answers that are much too short. Then the long ones arrive.}}

With our last rule, the answers of the first three steps have 2,404 tokens on average. The true average of our random lengths is about 3,663. Later, the long ones arrive, and in the last 60 steps the average is 3,675. So in our simulation, this is a problem of the beginning. The paper, too, sees it mostly early in training.

> [!PAPER] · §5.2.2 · page 31
> [![Four repairs](/img/papers/deepseek-v41/p13-fix.png)](/img/papers/deepseek-v41/p13-fix.png)
>
> **What it says:** against the bias, the system can "limit concurrency on a per-dataset basis", and it supports "discarding early-returned short samples". Against old answers, it limits "the maximum off-policy ratio", and a mask "eliminates the contribution of tokens with excessive staleness".
>
> **What it means:**
>
> The first two are against the bias. A data set with quick answers can get a limit, so that it does not fill all places and the first batches. And at the start, some of the short answers can be thrown away. The other two are against old answers: not too many in one step, and no very old tokens.

## The second side effect: old answers {§5.2.2}

A long answer lives through several training steps. Its beginning was written by an older model, which would choose other words today. A short answer can be old too: it may have waited through several steps for the last one of its group.

In our simulation, the average answer was started 6.5 steps before it is used. With "wait for all", it is 0. That is the price of full machines.

{{FIG:rk13_ages|One answer can have pieces of different age. A mask takes out the oldest.}}

The **mask** works token by token. Suppose that the limit is 4 steps. An answer has 3,000 tokens that are 6 steps old, 2,000 that are 2 steps old, and 1,000 new ones. Then the first 3,000 are left out of the learning, and the other 3,000 are used. The answer itself stays whole, because the later tokens were written with the early ones in view.

The 6.5 depends on our choice: one step uses 128 answers, and up to 256 are in flight. With more answers in each step, they would be younger. The paper does not publish its numbers.

## Stop anywhere, go on anywhere {§5.2.3}

The same GPUs write and learn. So the writing must stop each time, in the middle of many sentences. In our simulation, these are about 250.

> [!PAPER] · §5.2.3 · page 31
> [![Stop at any token, continue with the saved memory](/img/papers/deepseek-v41/p13-stop.png)](/img/papers/deepseek-v41/p13-stop.png)
>
> **What it says:** "token-level interruption" can halt the writing at any token. The KV cache and the choice of experts "are persisted at token granularity". So the answers continue "exactly where they left off".
>
> **What it means:**
>
> Think of a bookmark and a notebook. Without the notebook, you would have to read the book again from page 1 to go on writing. The model's notebook is its memory, the KV cache. It is saved, and after the training step it is loaded again.

How much would be lost otherwise? At the start of a training step in our simulation, the unfinished answers hold about 1.5 million tokens together. That is 3.2 times as many as the step itself uses.

There is one impurity. The saved memory was made by the older model, and the new one goes on with it. The paper says so openly, but not how much it matters.

And there is a gift. If another job suddenly needs the GPUs, the training can stop and continue in the same way.

## Remember who was asked {§5.2.1}

> [!PAPER] · §5.2.1 · page 31
> [![Routing replay over several versions](/img/papers/deepseek-v41/p13-replay.png)](/img/papers/deepseek-v41/p13-replay.png)
>
> **What it says:** the authors use "concatenated routing-replay". For an answer that spans several versions, they join the choices of experts from each piece, "rather than discarding and recomputing" them.
>
> **What it means:**
>
> An **expert** is a small network inside a layer. In each layer, 6 of 384 experts are chosen for a token, and one more always works. Learning should correct those who really did the work. But after a training step, the model might choose others for the same token. Then the correction would go to the wrong people.
>
> So the system keeps a list: this token, these experts. For a long answer, the lists of all versions are joined end to end.

## More than forty teachers {§5.2.4}

At the very end, one student learns from many specialists.

> [!PAPER] · §5.2.4 · page 31
> [![Over 40 teachers](/img/papers/deepseek-v41/p13-opd.png)](/img/papers/deepseek-v41/p13-opd.png)
>
> **What it says:** the last stage trains on data from all domains "using over 40 teacher models".

> [!PAPER] · §5.2.4 · page 32
> [![Teachers of different designs](/img/papers/deepseek-v41/p13-opd2.png)](/img/papers/deepseek-v41/p13-opd2.png)
>
> **What it says:** the teachers "may differ architecturally from one another and from the student". The system allows "an effectively unbounded number" of them, and switches between them "at negligible cost".
>
> **What it means:**
>
> This is **on-policy distillation**, OPD. The student writes an answer. The teacher for this subject reads it, and gives at each place a chance to every possible next token. Training then brings the chances of the student closer to these. [The V4 series](/papers/deepseek-v4/part-11-one-student-many-teachers) explains the formula and how the teachers are loaded.
>
> A teacher gives only probabilities for tokens. So it does not matter how it is built inside, as long as both use the same vocabulary.

One difficulty is new. During this stage, the authors change the mixture: more of one data set, another teacher. With "wait for all", such a change happens between two steps. Now answers from the old and the new plan are in flight together. So the system must know for each answer under which plan it was started.

> [!WARNING] What our simulation does not show
> The lengths are random numbers, not those of a real model. Each answer gets one token in each tick, no matter how many others are in work. On a real GPU, the speed of an answer can change when the machine is fuller. And we measure only time: how much old answers harm the learning is not tested here. The paper gives no numbers for its own gain.

> [!TIP] Try it yourself
> Five groups have 8 places each. In each group, 6 answers are done and 2 are still in work. How many new questions does each of the two last rules send?

<details><summary>The answer</summary>

By question: none, because no group is complete. 30 places are empty. By answer: $$5 \times 6 = 30$$ are done, which is enough for 3 new questions with 8 answers each. Only 6 places stay empty, until 2 more answers are done.

</details>

> [!TAKEAWAYS]
> - A few very long answers make a team wait, if everybody must be ready together.
> - Counting single answers instead of whole groups kept 99% of the places in use in our simulation, against 30%.
> - Short answers return first, so the first training steps are distorted. Limits for each data set and dropping early short answers help.
> - Answers may be partly written by older versions. Their share is limited, and very old tokens are skipped.
> - The writing can stop at any token and continue, because the memory and the choice of experts are saved.

## Check yourself

<details><summary>Why does the length bias disappear after a while?</summary>

The long answers that were started at the beginning are finished later. After some steps, as many long ones arrive as were started. If nothing else changes, the mixture is then right.

</details>

<details><summary>Why are old tokens masked, and not the whole answer dropped?</summary>

The newer part of a long answer is still useful. And if long answers were always dropped, the model would again see too many short ones.

</details>

<details><summary>What goes wrong if the experts are chosen again during learning?</summary>

The model has changed, so it may choose others. Then experts are corrected for words that they did not help to write.

</details>

The training is done. Time to ask how good the result is. [Part 14](part-14-results.md) reads the tables.

## The page on one map

{{MAP:part-13-training-without-waiting}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
