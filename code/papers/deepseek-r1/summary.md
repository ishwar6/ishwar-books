---
title: "The Whole Paper on One Page: Learning to Reason from Right and Wrong"
label: Summary
order: -1
description: "DeepSeek-R1 from start to end in one sitting: the problem, the five ideas, one drawing of the whole system, the results in one table, and the limits."
covers: "The whole paper, §1 to §5"
date: 2027-01-02
tags: [deepseek, reasoning, reinforcement-learning, grpo, distillation, summary]
---
Ask a language model for 15% of 80. It can write a number at once, or it can write its steps first: 10% is 8, 5% is 4, so 12. For hard questions, the steps make the difference. This paper asks if a model can get better at such steps from scores alone, with no lessons in worked solutions.

## The paper in five sentences

1. A language model can learn to reason from a score alone: is the final answer right, and is the answer in the right format?
2. DeepSeek gave a base model only this score, with no worked examples first, and its result on a maths exam rose from 15.6% to 71.0%.
3. That model, **R1-Zero**, wrote longer answers and checked its own work more often, but its text was hard to read.
4. Four training stages, which switch between copying examples and learning from scores, turned the skill into **DeepSeek-R1**, close to OpenAI's o1 on maths.
5. About 800,000 samples from this process then taught six small models to reason, by plain copying.

## The problem: who can write down good thinking?

A language model starts as a **base model**. It has read a huge amount of text and learned mainly one skill: predict the next **token**, a word or a piece of a word. It does not yet answer questions in a careful way.

The usual next step is **supervised fine-tuning (SFT)**. The model gets questions with good answers and learns to copy them. People, or other models, must first write those answers. For long reasoning this is slow, and the best steps for a person may not be the best steps for a model.

Now look at our question again. To *write* a model solution, you need the steps. To *check* an answer, you need one number: 12.

Ask the model four times, and say that it ends with 12, 1.2, 20 and 95. A three-line program can mark them: 1, 0, 0, 0. Nobody wrote a solution, and still we know which number was right. We do not know if its steps were sound: "10% is 7, 5% is 5, so 12" gets the mark too.

Learning from such marks is called **reinforcement learning (RL)**: try, get a score, and make the good tries more likely.

{{FIG:sk1_ways|In short: supervised fine-tuning shows the steps, and the model copies them. Here, reinforcement learning marks only the result. R1-Zero learned in the second way, with one more mark for the format. R1 used both ways.}}

There was already a sign that long thinking pays. OpenAI's o1 wrote a long **chain of thought**, its steps in words, before each answer, and it scored far better on hard problems. Its makers said that they used RL, but they did not publish the full recipe. The paper calls good use of more thinking time "an open question for the research community".

## Idea 1: reward the result, not the steps {§2.2.2, §2.2.3}

**The problem.** RL does whatever the score pays for. So what should the score be? One choice is a second neural network that judges each answer.

But a network can be fooled. Over a long training run, the model can find answers that the judge likes and that are still bad. This is **reward hacking**.

**The idea.** Use rules that a program can check. R1-Zero gets two rewards.

The **accuracy reward** asks if the final answer is right. For maths, the program compares it with the known answer. For code, it runs tests. The **format reward** asks if the thinking stands between the tags `<think>` and `</think>`.

$$
r = r_{\text{accuracy}} + r_{\text{format}}
$$

Here $$r$$ is the reward of one answer, and each part is 1 or 0. (Version 1 of the paper names the two rewards. A later, longer version says that they are added with equal weight.) An answer with the right number but no thinking tags gets $$1 + 0 = 1$$. The same number with its thinking in tags gets $$1 + 1 = 2$$. A wrong answer in perfect tags gets $$0 + 1 = 1$$.

{{FIG:sk3_grid|In short: the reward is the accuracy point plus the format point. An answer that passes both checks scores 2, one check scores 1, and neither scores 0.}}

The question reaches the model inside a short **template**: a fixed text that says to think first, then answer, each in its own tags. It does not say "check your work" or "try another way". The authors left this out on purpose, to see what the model finds by itself.

**What it changed.** Training needs no worked solutions, only questions with answers that can be checked. That is also its limit. No such rule can mark a poem.

The full part: [rewards that a program can check](part-3-rewards-and-the-template.md), then [reward hacking and the template](r1-reward-hacking-and-the-template.md).

## Idea 2: compare answers with each other {§2.2.1}

**The problem.** Here we count only the accuracy mark, 1 or 0. A mark of 1 means little by itself. On an easy question, every try gets 1, and no try is better than another. On a hard question, a 1 is rare and precious.

So training is steadier with a **baseline**: the usual score for this question. Then only "better than usual" is pushed up.

A common method, PPO (Proximal Policy Optimization), trains a second network to guess this baseline. It is called a critic, and it is typically as large as the model itself. The model here has 671 billion **parameters**, the numbers that training adjusts. A second one of that size is a heavy price.

**The idea.** Do not guess the usual score. Measure it. Ask the same question several times, and use the average score of the group. This is **GRPO**, Group Relative Policy Optimization, which DeepSeek had published a year earlier. Each answer gets an **advantage**:

$$
A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}
$$

$$G$$ is the number of answers in the group, and $$r_i$$ is the reward of answer number $$i$$. The mean is the baseline. The std, the standard deviation, is the typical distance from the mean. Dividing by it gives every question pushes of a similar size.

Now the learning step. The model wrote each token with some chance. A positive $$A_i$$ adjusts the parameters to raise the chances of that answer's tokens, and a negative one to lower them. All tokens of an answer share one $$A_i$$, so no single step is judged.

Try it on our four answers, with the marks 1, 0, 0, 0. The mean is $$0.25$$. The std is $$\sqrt{(0.75^2 + 3 \times 0.25^2)/4} = 0.433$$. So the right answer gets $$0.75/0.433 = +1.732$$, and each wrong one gets $$-0.25/0.433 = -0.577$$. One rare success gets one big push.

(The std has two common forms. This page divides by the group size, 4. Our code and the demo divide by one less, 3, which gives +1.5 and -0.5. The directions are the same.)

{{FIG:sk2_bars|In short: when one answer of four is right, it gets an advantage of +1.732, and each wrong answer gets -0.577. The bars are drawn to scale.}}

If all answers get the same reward, every distance from the mean is 0. The std is 0 too, so code adds a tiny number to it, and every advantage becomes 0. This reward then teaches nothing. This matters at the start of training. Say the model solves a question once in 100 tries. Then a group of 16 holds both right and wrong answers with a chance of only $$1 - 0.99^{16} - 0.01^{16} = 0.149$$.

The scene shows a group of 16. Change the number of right answers, and watch who gets the push.

{{SCENE:ds_r2_ring|Sixteen answers to one question stand on a ring. Right answers rise and wrong ones sink, as far as their advantage says. One right answer gets +3.873, and each of the other fifteen only -0.258. With eight right, all pushes have size 1. With fifteen right, the one mistake gets -3.873. With sixteen right nothing moves.}}

**Two safety belts.** The full objective, the number that training tries to raise, is Equation 1 of the paper. It adds two controls, because one lucky group should not change the model too much.

- The **clip** compares the chance of an answer now with its chance when it was written. The paper writes this ratio for a whole answer, while code usually takes it for each token. If a good token goes from 0.20 to 0.25, the ratio is 1.25. With a limit of 20% (our example), the objective stops paying above 1.2.
- The **KL penalty** is a cost for answers whose chances differ from those of a reference, usually an earlier copy of the model. It works like an elastic leash.

**What it changed.** RL needs no critic, only an average of scores that it already has.

The full part: [learning from a group of answers](part-2-grpo.md), [the objective term by term](r1-the-grpo-objective.md), and [the group baseline in code](r1-the-group-baseline-and-the-code.md). In [the demo](/papers/deepseek-r1/demo) you can score answers and follow one GRPO step with your own settings.

## Idea 3: let it run, and watch {§2.2.4}

**The problem.** Is such a thin signal enough? The authors say that no open work had yet shown it: RL alone, with no SFT first, teaching a model to reason. They ran it on **DeepSeek-V3-Base**, a base model with 671 billion parameters. The result is **R1-Zero**.

**How to measure it.** The main test is AIME 2024, a maths competition with 30 hard problems. The model samples with a little randomness, so one try is partly luck. So the paper reports **pass@1**: the chance that one sampled answer is right. To estimate it, they ask each question $$k$$ times and take the share of right answers:

$$
\text{pass@1} = \frac{1}{k} \sum_{i=1}^{k} p_i
$$

$$p_i$$ is 1 if answer $$i$$ is right, and 0 if not. For our four tries, it is $$(1 + 0 + 0 + 0)/4 = 0.25$$. The score of a test is the mean over its questions. A second score takes a vote: sample 64 answers, and grade only the most common one. If 12 comes three times in eight answers, and five wrong numbers come once each, pass@1 is only 0.375, but the vote is right.

**What happened.** Pass@1 on AIME rose from 15.6% early in training to 71.0%. With the vote of 64 it was 86.7%. The o1 model of September 2024 had 74.4% and 83.3%. R1-Zero was weaker on code: 50.0 against 63.4 on LiveCodeBench, a test of contest programs.

Something else grew too. The average answer went from about 530 tokens to about 9,000, as we read it from the paper's plots. No rule paid for length. When the longer answers in a group are right more often, GRPO pushes length up with them. That is a possible reason, and the paper does not test it.

{{FIG:p4_fig3_sketch|The average answer length during training, redrawn from the later version of the paper, one point for every 500 steps. It goes from 529 tokens to about 8,900 near step 8,000. Then the authors doubled the length limit, and the mean rises to about 11,600 near step 8,500.}}

The paper's most famous example is an "aha moment". In the middle of some algebra, the model writes: "Wait, wait. Wait. That's an aha moment I can flag here." Then it starts again from the first equation. Nobody had told it to do so. Read this with care: the excerpt stops before the end, so we do not see if the second try was right.

**What it changed.** RL alone can make a base model reason far better. But nobody had scored how the thinking reads. R1-Zero's text was often hard to follow, and it mixed languages.

The full part: [what pure RL achieved](part-4-r1-zero-and-the-aha-moment.md), [why the answers grew](r1-zero-longer-answers.md), and [the aha moment, solved by hand](r1-zero-aha-moment.md).

## Idea 4: switch between copying and trying {§2.3}

**The problem.** R1-Zero could think, but people could not use it well. It also practised only on tasks with checkable answers, not on letters or translations. How do you keep the skill and add clear language and general ability?

**The idea.** Use both ways of learning in turn. SFT plants a behaviour by example, and RL makes it stronger. The recipe has four stages.

1. **Cold start (SFT).** Fine-tune the base model on "thousands" of long, readable chains of thought, each with a short summary at the end. RL then starts from a model that already writes clearly.
2. **Reasoning RL.** Run GRPO again, as for R1-Zero, and add a reward for staying in one language.
3. **Keep the good answers (SFT).** The model from stage 2 writes many answers. Only right and readable ones are kept, a filter called **rejection sampling**. This gives about 600,000 reasoning samples. About 200,000 others, such as writing and translation, join them. A *fresh* copy of the base model learns from all 800,000.
4. **RL for all tasks.** Rules still score maths, code and logic. For general requests, **reward models** score what people prefer. These are neural judges, which R1-Zero avoided.

The new reward is a simple share, added to the accuracy reward. (The paper does not say if the format reward stays.)

$$
r = r_{\text{accuracy}} + \frac{\text{words in the target language}}{\text{all words}}
$$

The words are those of the chain of thought. Take an English question and two right answers. The first thinks in English only and gets $$1 + 1 = 2$$.

The second drifts into Chinese, and only 6 of its 11 words are English (we count each Chinese character as a word). It gets $$1 + 6/11 = 1.545$$. Both are right, but the clean one now wins inside the group. The authors report "a slight degradation" in performance, without numbers in version 1. They accept it, because people can read the result.

{{FIG:p5_restart|The surprise of stage 3. The model after stage 2, here called Dev-2, only writes data. Its own weights stop there. A fresh copy of DeepSeek-V3-Base learns from that data, together with 200k samples from DeepSeek-V3. Dev-2 and Dev-3 are names from the later version of the paper.}}

Stage 4 has one more careful choice. The helpfulness judge sees only the final summary, so it does not score the style of the thinking. The safety check reads everything.

**What it changed.** R1 reaches 79.8% on AIME, and its answers end with a summary that people can read.

The full part: [the pipeline and the cold start](part-5-the-r1-pipeline.md), [stages 2 and 3](r1-reasoning-rl-and-rejection-sampling.md), and [the data mix and stage 4](r1-data-mix-and-the-last-rl-stage.md).

## Idea 5: hand the skill to small models {§2.4, §3.2, §4.1}

**The problem.** A model with 671 billion parameters is too large for most people to run. Can a small one reason too?

**The idea.** Let it copy. The same 800,000 samples fine-tune six open models, from 1.5 to 70 billion parameters. This is **distillation**: a small student learns from the outputs of a large teacher. There is no RL here, only the usual **loss** of SFT, a cost that training makes small:

$$
L = -\frac{1}{T} \sum_{t=1}^{T} \log p_t
$$

$$T$$ is the number of tokens in the teacher's answer. The student sees the question and the teacher's text so far, and $$p_t$$ is the chance that it gives to the teacher's next token. The cost of one token is $$-\log p_t$$, with the natural logarithm: 0.693 for a chance of 0.5, and close to 0 for a sure guess. For three tokens with chances 0.5, 0.25 and 0.9, the loss is $$(0.693 + 1.386 + 0.105)/3 = 0.728$$.

**What it changed.** The students became strong at maths for their size. The 32B student gets 72.6% on AIME. Even the 1.5B student gets 28.9%, above the 9.3% of GPT-4o. That is a fact about maths: on science questions, the same small model is far behind GPT-4o, 33.8 against 49.9.

Then comes the best experiment of the paper. Take one 32B base model and teach it in two ways. With over 10,000 steps of RL on its own, it reaches 47.0% on AIME. With copied samples, it reaches 72.6%. A likely reason is that RL can only reward what a model already finds by itself, and a small model rarely finds the best patterns. The paper does not test this reason.

{{FIG:sk6_balance|In short: the same Qwen2.5-32B model, taught two ways. Copying the 800,000 samples gives 72.6 on AIME 2024. Over 10K steps of RL on the model alone give 47.0.}}

The full part: [how a small model copies R1](part-6-distillation.md) and [the distilled models, tested](r1-distilled-models-tested.md).

## Two ideas that failed {§4.2}

The authors also tell what did not work for them. They add that this does not prove the ideas wrong.

- **A reward for each step.** A process reward model marks every step, not only the result. But it is hard to say what one step is, and hard to know if it is right. The judge is again a network that can be fooled.
- **Tree search.** AlphaGo found strong Go moves by searching a tree of possible games. Text has far more possible next moves than a board. The search also needs a model that can judge half a solution, and that model is hard to train.

Both ideas look inside the reasoning. What worked scores the finished answer. [The full page](r1-failed-ideas-and-limits.md) works through both with small examples.

## How the ideas fit together

Now put the pieces in one drawing. Start at the top, and follow one road at a time.

{{FIG:rks_system|The whole paper in one drawing. Orange boxes copy examples, and blue boxes learn from scores. The left road makes R1-Zero, the right road makes R1, and the violet box of data also teaches the six small models.}}

The **left road** is an experiment: RL straight on the base model. It shows that the signal is enough. The **right road** is the recipe for a useful model. Each copying stage prepares a better start for the RL stage after it. The base model enters this road twice, at stage 1 and again at stage 3.

The **violet box** is the centre of the paper. It is the place where a skill becomes text. RL finds good reasoning, and the filter keeps it. Then another model can learn it by reading: a fresh copy of the large one, or a small one.

## The results in one table {§3.1}

DeepSeek-V3 is the chat model made from the same base, with its own fine-tuning and RL. So the first two columns compare two finished models, not single training stages. All values are from Table 4 of the paper, and higher is better.

| Test | What it asks | DeepSeek-V3 | **DeepSeek-R1** | OpenAI o1-1217 |
|---|---|---|---|---|
| AIME 2024 | hard contest maths | 39.2 | **79.8** | 79.2 |
| MATH-500 | contest maths | 90.2 | **97.3** | 96.4 |
| Codeforces | contest code, a rating | 1134 | **2029** | 2061 |
| LiveCodeBench | newer contest code | 36.2 | **65.9** | 63.4 |
| GPQA Diamond | hard science questions | 59.1 | **71.5** | 75.7 |
| MMLU | broad knowledge | 88.5 | **90.8** | 91.8 |
| SWE-bench Verified | repairs in real software | 42.0 | **49.2** | 48.9 |
| SimpleQA | short facts | 24.9 | **30.1** | 47.0 |
| IF-Eval | exact instructions | 86.1 | **83.3** | not given |

Read down the two DeepSeek columns. The largest gains are in maths and contest code, where a program can check the answer. On broad knowledge the gain is small. On exact instructions R1 is a little *worse* than V3.

{{FIG:rks_aime|AIME 2024, one answer at a time (pass@1), from Tables 2, 4, 5 and 6. At the top, three models that start from the same base, next to o1. At the bottom, one 32B model taught in two ways.}}

Three cautions before you quote a number.

- **The test is small.** AIME has 30 problems, and another 30 would give another score. Our careful estimate of that typical change, the standard error, is $$\sqrt{0.798 \times 0.202 / 30} = 0.073$$, or 7.3 points. It treats each problem as one independent trial. So 79.8 against 79.2 does not show which is better. The jump from 39.2 is much larger than such noise.
- **The o1-1217 scores are from official reports.** The authors did not run that model themselves.
- **Versions differ.** We use version 1 of the paper. The later version trains R1-Zero for longer and reports 77.9% on AIME, not 71.0%.

The full part: [how R1 is scored](part-7-results-failures-and-limits.md) and [voting and Table 4](r1-pass-at-k-voting-and-table-4.md).

## Limits, and what the paper does not show {§5}

The authors name four limits. R1 is behind V3 at calling functions, chats of many turns, role-play and JSON output. It may think in English when the question is in a third language. Examples in the prompt make it worse, so they advise a direct question and a clear output format. And it gained little on software engineering, because the slow tests there held back RL.

The paper also leaves questions open:

- **Key settings are missing** in version 1, such as the group size, the clip limit and the strength of the KL penalty. The later version gives many of them.
- **Did RL create the habit of checking, or only make it common?** [A later study](https://arxiv.org/abs/2503.20783) found that base models already do it sometimes.
- **Was the fresh start in stage 3 needed?** The paper does not compare it with going on from the stage 2 model.
- **How far does it scale down?** In our own small test, GRPO took a 0.5B chat model from 16.5% to 39.0% on school maths. Part of that gain can be better format, because our checker needs the tags. The answers that we saved show no aha moment. The same method on a 0.5B base model, in a shorter run, took it from 10.0% down to 4.0%. These are single runs with easy problems and short answers ([the laptop run](r1-the-laptop-run.md)).

This page leaves out the Chinese benchmarks, the prompt details of each test, and the history before R1.

## What to remember

1. Checking an answer is much easier than writing a solution. That gap is what lets RL teach reasoning.
2. Two rules, right answer and right format, were enough to take R1-Zero from 15.6% to 71.0% on AIME.
3. GRPO compares each answer with the other answers to the same question. The group average replaces a second large network.
4. No rule asked for long answers or self-checks, and both grew during RL. The paper does not isolate the cause.
5. R1 switches between copying and trying: SFT gives a clean start, and RL improves it.
6. Good reasoning, once written down and filtered, can be taught by copying. On the same 32B model, copying beat RL by 25.6 points on AIME.
7. R1 gains most on maths and contest code. On broad knowledge it gains little, and on exact instructions it loses a little.

## Check yourself

<details>
<summary>1. Why can RL teach reasoning when nobody has written the reasoning down?</summary>

The model writes its own steps. A program checks only the final answer and the format. GRPO then pushes up the answers that beat their group, with all their steps, good or bad.

</details>

<details>
<summary>2. Two of four answers are right, with rewards 1, 1, 0, 0. What are the advantages? What if all four are right?</summary>

The mean is 0.5 and the std is 0.5. So the right answers get $$(1 - 0.5)/0.5 = +1$$ and the wrong ones get $$-1$$. If all four are right, every reward equals the mean. All advantages are 0, and the reward teaches nothing.

</details>

<details>
<summary>3. Why does R1 need a cold start, when R1-Zero did without one?</summary>

R1-Zero shows that RL alone works, but its text was hard to read. A few thousand clear examples give RL a better start: a model that already writes readable thinking with a summary. The authors also say that it avoids an unstable early phase.

</details>

<details>
<summary>4. What leaves stage 2 and goes into stage 3: the weights of the model, or its answers?</summary>

Its answers. The good ones are kept as data, and a fresh copy of DeepSeek-V3-Base learns from them. The weights of the stage 2 model are not used again.

</details>

<details>
<summary>5. A friend says: "R1 beats o1 at maths, 79.8 to 79.2." What do you answer?</summary>

The gap is 0.6 points, and the typical error of a score on 30 problems is about 7 points. This test cannot tell which is better, or that they are equal. The o1 score also comes from a published report, not from the same test run.

</details>

## Where to go next

| Your question | Read |
|---|---|
| What are RL, human feedback and PPO? | [The road to R1](background-the-road-to-r1.md), then [from human feedback to R1's question](r1-rlhf-and-ppo.md) |
| What does the paper claim, line by line? | [Part 1](part-1-the-big-idea.md), then [its contributions](r1-running-a-distilled-model.md#contributions) |
| Where does each term of GRPO come from? | [Part 2](part-2-grpo.md), then [Equations 1 and 2](r1-the-grpo-objective.md) and [Equation 3](r1-the-group-baseline-and-the-code.md) |
| How can a program grade maths and code? | [Part 3](part-3-rewards-and-the-template.md) |
| What did R1-Zero really learn? | [Part 4](part-4-r1-zero-and-the-aha-moment.md) |
| How do I build a model that people can use? | [Part 5](part-5-the-r1-pipeline.md) |
| How do small models learn from large ones? | [Part 6](part-6-distillation.md) |
| How far can I trust the scores? | [Part 7](part-7-results-failures-and-limits.md) |
| Can I train one myself? | [Part 8](part-8-train-a-reasoner-from-scratch.md), with the commands in [the laptop run](r1-the-laptop-run.md#run-it-yourself), or replay our run in [the demo](/papers/deepseek-r1/demo) |

## The paper and the code

[The paper, version 1 (January 2025)](https://arxiv.org/abs/2501.12948v1) · [official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)
