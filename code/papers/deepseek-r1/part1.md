---
title: "The Big Idea: Reasoning from a Reward"
description: "Reinforcement learning with a simple score, and no fine-tuning on worked solutions first, made a model reason much better. We read the title, the abstract, Figure 1 and the introduction of the paper."
part: 1
covers: "Title, Abstract, Figure 1, §1"
date: 2026-11-21
tags: [deepseek, reasoning, reinforcement-learning, chain-of-thought, distillation, llm]
---

In January 2025, a lab in Hangzhou released a reasoning model. Its reported scores on competition maths were about the same as those of the best closed model of the time. It also published how, and the method was the surprise. Its first model, DeepSeek-R1-Zero, was not fine-tuned on any worked solution.

The lab took a pre-trained model, which could already reason a little, and let it try questions. Two rules scored each try: was the final answer right, and was the reasoning written inside the right tags. From that score, its reasoning became much longer and much better.

The main model, DeepSeek-R1, starts again from the same pre-trained model. It learns from thousands of worked examples first, then goes through more stages.

This series reads that paper. The [DeepSeek section](/deepseek) puts R1 among the lab's other models, before and after it.

Each piece below shows the exact lines of the paper, then explains them.

## The title {§Title}

> [!PAPER] · Title · page 1
> [![The title of the paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](/img/papers/deepseek-r1/p1-title.png)](/img/papers/deepseek-r1/p1-title.png)
>
> **What it says:** "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning."
>
> **What it means:**
>
> The key word is "incentivizing". There are two ways to teach a student long division. You can show the steps on the board and ask the student to copy them. Or you can give a worksheet, mark only the final answers, and give a point for each right one. The second student must find a method that works, because nothing else earns points.
>
> Before this paper, the usual way to teach a language model to reason was the first way. You show it many worked solutions and train it to copy them. The title says that the authors did the second. For R1-Zero, they skipped fine-tuning on worked steps and rewarded the result and the format. The reasoning that its base model already had grew much stronger. R1 also used worked examples.
>
> "Reasoning capability" means the skill to solve a problem in several dependent steps, where step 3 needs the result of step 2. Maths, code and logic puzzles are the main tests. "LLMs" are large language models, and "R1" is the name of the model. The abstract calls the R1 models the "first-generation reasoning models" of the company DeepSeek. A preview, R1-Lite, was online two months earlier.

> [!DEFINITION] Reinforcement learning (RL)
> Learning from a score instead of from examples. The model tries something, and a reward rule gives a number: for example, 1 for a right final answer and 0 for a wrong one. Training then makes the tries with high rewards more likely. The score does not show a correct attempt. RL can start from a raw model, as in R1-Zero, or come after training on examples, as in R1.

{{FIG:sk1_ways|In short: supervised fine-tuning shows the steps and the model copies them. Reinforcement learning marks the result. R1-Zero learned only in the second way, with one more reward for the format. R1 used both ways.}}

## The abstract {§Abstract}

> [!PAPER] · Abstract · page 1
> [![The first two sentences of the abstract, with first-generation reasoning models and large-scale reinforcement learning without supervised fine-tuning as a preliminary step highlighted](/img/papers/deepseek-r1/p1-abstract-1.png)](/img/papers/deepseek-r1/p1-abstract-1.png)
>
> **What it says:** "DeepSeek-R1-Zero, a model trained via large-scale reinforcement learning (RL) without supervised fine-tuning (SFT) as a preliminary step, demonstrates remarkable reasoning capabilities."
>
> **What it means:**
>
> The paper has two models, and this sentence names the stranger one. **DeepSeek-R1-Zero** starts from a **base model**: a model that has only read a very large amount of text and learned to predict the next token. Such a model can continue a text, but nobody has trained it to answer questions or to follow instructions.
>
> The normal next step is **supervised fine-tuning** (SFT): train the model on many examples of good answers, written by people or by a stronger model. Then RL comes after, to polish. R1-Zero skips the SFT step completely. RL starts on the raw base model. The paper does not explain the "Zero" in the name, but it fits: zero fine-tuning examples of how to answer.
>
> Why is this bold? A base model is a bad student for RL. RL can only reward what the model already does now and then. If all the tries of a group get the same score, the reward gives no signal. The format rule can give a first signal, even when every answer is wrong.
>
> But to get better at maths, the model must sometimes be right. The paper bets that a strong base model sometimes writes a right solution, and that RL can grow that rare success into a habit.

> [!DEFINITION] Base model
> A language model after pre-training only. It has read trillions of tokens (web pages, books, code and maths among them) and predicts the next token. It has not been fine-tuned on question-and-answer examples. Give it the start of a text and it writes a plausible continuation. Here the base model is DeepSeek-V3-Base. Our run on [the next page](r1-running-a-distilled-model.md) uses a small one, Qwen2.5-Math-1.5B.

> [!DEFINITION] Supervised fine-tuning (SFT)
> More training of a pre-trained model on chosen examples of input and desired output. The loss is the same next-token loss as in pre-training, but usually only on the desired outputs. [The background page](background-the-road-to-r1.md#supervised-fine-tuning-from-base-model-to-chat-model) has the equation. The model learns to copy the style and the steps of the examples. SFT is learning from examples; RL is learning from a score.

> [!PAPER] · Abstract · page 1
> [![The middle of the abstract, with naturally emerges and poor readability, and language mixing highlighted](/img/papers/deepseek-r1/p1-abstract-2.png)](/img/papers/deepseek-r1/p1-abstract-2.png)
>
> **What it says:** "Through RL, DeepSeek-R1-Zero naturally emerges with numerous powerful and intriguing reasoning behaviors. However, it encounters challenges such as poor readability, and language mixing."
>
> **What it means:**
>
> "Naturally emerges" is the claim that made the paper famous. During RL, R1-Zero began to write longer solutions. It checked its own steps, and sometimes it stopped and tried another approach. Table 3 of the paper shows one such stop: "Wait, wait. Wait. That's an aha moment I can flag here." Nobody wrote a rule for these habits.
>
> They became more frequent during RL. The paper does not test whether they made the answers more accurate. [Part 4](r1-zero-aha-moment.md#was-the-aha-moment-new) shows that the base model already did some of this before RL.
>
> The second sentence is the price. The rewards checked only the final answer and the tags around the reasoning. They did not care if the reasoning was pleasant to read. So R1-Zero's reasoning was often hard to follow, and it could switch between English and Chinese in the middle of a thought. For a score, this does not matter. For a person who wants to read the reasoning, it does.

> [!PAPER] · Abstract · page 1
> [![The next sentences of the abstract, with multi-stage training and cold-start data before RL and comparable to OpenAI-o1-1217 highlighted](/img/papers/deepseek-r1/p1-abstract-3.png)](/img/papers/deepseek-r1/p1-abstract-3.png)
>
> **What it says:** "we introduce DeepSeek-R1, which incorporates multi-stage training and cold-start data before RL. DeepSeek-R1 achieves performance comparable to OpenAI-o1-1217 on reasoning tasks."
>
> **What it means:**
>
> **DeepSeek-R1** is the fix, and the model that people used in 2025. "Cold-start data" is a small set of good, readable worked solutions. The model first learns from them with SFT, and only then starts RL.
>
> "Multi-stage" means that SFT and RL alternate: four stages in all. [Part 5](part-5-the-r1-pipeline.md) explains each one. The reported scores are close to those of **OpenAI-o1-1217**, the version of OpenAI's o1 reasoning model from 17 December 2024. At that time, o1 was the strongest reasoning model, and OpenAI had said only that it used large-scale RL. It had not published the recipe.

> [!PAPER] · Abstract · page 1
> [![The last sentence of the abstract, with six dense models, the sizes 1.5B to 70B distilled from DeepSeek-R1, and Qwen and Llama highlighted](/img/papers/deepseek-r1/p1-abstract-4.png)](/img/papers/deepseek-r1/p1-abstract-4.png)
>
> **What it says:** "we open-source DeepSeek-R1-Zero, DeepSeek-R1, and six dense models (1.5B, 7B, 8B, 14B, 32B, 70B) distilled from DeepSeek-R1 based on Qwen and Llama."
>
> **What it means:**
>
> The paper releases the weights of both big models and of six small ones. The small ones are not new designs. They are existing open models, Qwen2.5 from Alibaba and Llama from Meta, fine-tuned on about 800,000 samples that the paper calls "curated with DeepSeek-R1" (§2.4). They are the same samples that stage 3 of R1 trains on (§2.3.3). About 600,000 are reasoning samples, written by the RL model of stage 2, before the final R1 existed. About 200,000 are general samples from DeepSeek-V3's pipeline, partly reused from its SFT data.
>
> Training on them is **distillation**: a big teacher writes worked solutions, and a small student learns them with SFT.
>
> "Dense" is the opposite of DeepSeek-V3's design. V3 and R1 are mixture-of-experts models: 671 billion parameters in all, but only 37 billion of them work on each token. A dense model has no such experts: each layer uses the same feed-forward network for every token. The smallest student is called 1.5B, although its released file holds about 1.78 billion numbers. It runs on a laptop, and we run it on [the next page](r1-running-a-distilled-model.md).

> [!DEFINITION] Distillation
> Training a small "student" model on outputs written by a big "teacher" model. Here the paper names DeepSeek-R1 as the teacher; most samples come from its stage-2 model. The training is plain SFT on worked answers, reasoning included. The student learns the teacher's habits without the teacher's size.

These few sentences describe the whole paper. The picture below puts them on one map. Each later part of this series zooms into one box.

{{FIG:p1_map|The paper in one picture. Road 1: reinforcement learning straight on the base model gives DeepSeek-R1-Zero. Road 2: four stages, two of SFT and two of RL, give DeepSeek-R1. Road 3: the 800,000 samples collected for stage 3 also fine-tune six small models. The part of this series that explains each step is under it.}}

## Figure 1 {§Figure 1}

> [!PAPER] · Figure 1 · page 1
> [![Figure 1 of the paper: grouped bars for AIME 2024, Codeforces, GPQA Diamond, MATH-500, MMLU and SWE-bench Verified, for DeepSeek-R1, OpenAI-o1-1217, DeepSeek-R1-32B, OpenAI-o1-mini and DeepSeek-V3](/img/papers/deepseek-r1/p1-figure1.png)](/img/papers/deepseek-r1/p1-figure1.png)
>
> **What it says:** "Benchmark performance of DeepSeek-R1." Six groups of bars, one per benchmark, and five models in each group.
>
> **What it means:**
>
> Read the figure group by group. The striped bar is DeepSeek-R1, and the dark grey bar next to it is OpenAI-o1-1217. The two bars are close in every group: R1 is ahead by 0.6 points on AIME and by 0.9 on MATH-500. The o1 model is ahead by 4.2 points on GPQA Diamond and by 1.0 on MMLU. That closeness is the headline.
>
> One caution: DeepSeek did not run o1-1217 itself. Its scores come from OpenAI's official reports (§3, page 12), so the prompts and settings may differ.
>
> Now look at the last bar of each group, DeepSeek-V3. V3 and R1 share the same base model. They differ only in post-training, but V3 is no blank page: its post-training also had reasoning data from an internal R1 model ([V3 report](https://arxiv.org/abs/2412.19437), §5.1).
>
> On AIME, V3 gets 39.2 and R1 gets 79.8. On Codeforces, 58.7 against 96.3. But on MMLU, the gap is only 88.5 against 90.8. So the two post-training recipes differ a lot in maths and contest code, and little on MMLU. The figure cannot say which part of the recipe made the difference.
>
> The third bar is the surprise of the figure. DeepSeek-R1-32B is a distilled student, about twenty times smaller than R1 in total parameters. It beats o1-mini on four of the six benchmarks.

The six benchmarks test different skills. **AIME 2024** is the American Invitational Mathematics Examination: 30 hard competition problems, each with a whole-number answer from 0 to 999. **MATH-500** is 500 problems from a large set of school competition maths. **GPQA Diamond** has 198 multiple-choice science questions written by experts so that a web search does not help. **MMLU** is multiple-choice questions in 57 subjects, which test knowledge and problem solving.

**Codeforces** is a site for programming contests. **SWE-bench Verified** asks the model to fix real bugs in real Python projects.

> [!DEFINITION] Pass@1 and percentile
> **Pass@1** is the chance that one answer is right. The paper samples $$k$$ answers to each question, with $$k$$ from 4 to 64, and checks each one. Then it averages: $$\text{pass@1} = \frac{1}{k}\sum_{i=1}^{k} p_i$$, with $$p_i = 1$$ for a right answer and 0 for a wrong one. The score is the mean of this over all questions. **Percentile** on Codeforces is the share of human contest players with a lower rating than the model. [Part 7](part-7-results-failures-and-limits.md) explains every score in full.

Here is the same figure, redrawn from the paper's numbers, so you can hover each bar:

{{FIG:p1_fig1|Figure 1 of the paper, redrawn from its numbers. R1 and o1-1217 are within about 4 points of each other on every benchmark; the o1-1217 scores are OpenAI's own. DeepSeek-V3, from the same base model, is far behind on AIME 2024 (39.2) and Codeforces (58.7), but close on MMLU (88.5).}}

The weak group is SWE-bench Verified. R1 fixes 49.2% of the bugs, and V3 already fixed 42.0%. Section 5 of the paper gives the reason. RL on software tasks is slow, because each test of a fix takes a long time. So R1 got little RL on this kind of task.

## Introduction {§1}

> [!PAPER] · §1 · page 3
> [![The second paragraph of the Introduction, with post-training, enhance accuracy on reasoning tasks, align with social values, adapt, and relatively minimal computational resources against pre-training highlighted](/img/papers/deepseek-r1/p1-intro-posttraining.png)](/img/papers/deepseek-r1/p1-intro-posttraining.png)
>
> **What it says:** "post-training has emerged as an important component of the full training pipeline. It has been shown to enhance accuracy on reasoning tasks, align with social values, and adapt to user preferences, all while requiring relatively minimal computational resources against pre-training."
>
> **What it means:**
>
> A large language model is trained in two phases. In **pre-training**, it reads trillions of tokens and learns to predict the next one. This phase costs almost all of the compute. In **post-training**, the model learns how to behave. It learns to answer a question instead of continuing it, to refuse harmful requests, and to reason with care.
>
> This framing matters for the whole paper. R1 does not change the model's architecture or its pre-training. Everything new happens in post-training.

> [!DEFINITION] Post-training
> All the training that comes after pre-training: SFT on examples, RL from a reward, or both. It uses far less compute than pre-training. It turns a base model, which only continues text, into an assistant that answers, follows instructions and, here, reasons.

> [!PAPER] · §1 · page 3
> [![The Introduction lines on OpenAI's o1, with the first to introduce inference-time scaling by increasing the length of the Chain-of-Thought reasoning process and effective test-time scaling remains an open question highlighted](/img/papers/deepseek-r1/p1-intro-o1.png)](/img/papers/deepseek-r1/p1-intro-o1.png)
>
> **What it says:** OpenAI's o1 models "were the first to introduce inference-time scaling by increasing the length of the Chain-of-Thought reasoning process". But "the challenge of effective test-time scaling remains an open question for the research community."
>
> **What it means:**
>
> A **chain of thought** is the working that a model writes before its answer, like the working that a student writes on scrap paper. In 2022, researchers found that a model gets more maths problems right when it writes its steps first. Each written step is text that the next step can read. The model uses its own output as working memory.
>
> o1 took this further. It writes a very long chain of thought, often thousands of tokens, before it answers. On its hard tests, more tokens of thinking gave better answers on average. This is **inference-time scaling**, or test-time scaling. You can get a better answer from more compute when you ask the question, not only when you train the model.
>
> The second sentence is the gap that this paper fills. OpenAI showed that long thinking works, and said that it trained o1 with [large-scale reinforcement learning](https://openai.com/index/learning-to-reason-with-llms/). It gave no recipe. "Open question" is a polite way to say: nobody outside OpenAI had a public recipe that matched o1.

{{FIG:sk1_time|In short: chain of thought came in 2022, and o1 showed in September 2024 that long thinking works but came without its recipe. R1 published a method in January 2025.}}

> [!DEFINITION] Chain-of-thought (CoT)
> The intermediate steps that a model writes before its final answer. Instead of "18", the model writes "16 - 3 - 4 = 9 eggs to sell, 9 × 2 = 18 dollars, so the answer is 18". A long CoT, as in o1 and R1, can include checks, mistakes, corrections and second attempts.

> [!DEFINITION] Test-time scaling
> Better answers from more computation at the moment of use ("test time" or "inference time"), not from a bigger model or more training. The two main ways are a longer chain of thought for one answer, and many answers to the same question with a vote.

> [!PAPER] · §1 · page 3
> [![The Introduction lines on earlier work, with process-based reward models, reinforcement learning, Monte Carlo Tree Search and Beam Search, and none of these methods has achieved general reasoning performance comparable highlighted](/img/papers/deepseek-r1/p1-intro-prior.png)](/img/papers/deepseek-r1/p1-intro-prior.png)
>
> **What it says:** prior work explored "process-based reward models", "reinforcement learning", and "search algorithms such as Monte Carlo Tree Search and Beam Search". "However, none of these methods has achieved general reasoning performance comparable to OpenAI's o1 series models."
>
> **What it means:**
>
> Before and around the release of o1, many groups looked for ways to better reasoning. The paper names three families. A **process reward model** (PRM) is a second model that scores each step of a solution, not only the final answer. It is like a teacher who marks every line of the working.
>
> **Search** methods write many partial solutions, score them, and keep growing the best ones, as a chess program explores a tree of moves. Monte Carlo Tree Search is the method of AlphaGo; beam search keeps the best few partial answers at each step. Other groups tried RL.
>
> The phrase "general reasoning" is the key. Some of these methods worked on one narrow test. None reached o1 across maths, code and science together. The paper itself tried PRM and tree search and reports both as failures in §4.2. [Part 7](r1-failed-ideas-and-limits.md#unsuccessful-attempts) reads why: it is hard to say what one "step" is, and a learned scorer can be fooled.

> [!PAPER] · §1 · page 3
> [![The Introduction paragraph on pure RL, with pure reinforcement learning, without any supervised data, self-evolution through, DeepSeek-V3-Base as the base model and GRPO highlighted](/img/papers/deepseek-r1/p1-intro-purerl.png)](/img/papers/deepseek-r1/p1-intro-purerl.png)
>
> **What it says:** "we take the first step toward improving language model reasoning capabilities using pure reinforcement learning (RL). Our goal is to explore the potential of LLMs to develop reasoning capabilities without any supervised data, focusing on their self-evolution through a pure RL process. Specifically, we use DeepSeek-V3-Base as the base model and employ GRPO (Shao et al., 2024) as the RL framework".
>
> **What it means:**
>
> "Pure" means no SFT and no process reward model. There is only RL with two rule-based rewards: one for a right final answer, one for the right format. Compared with the methods of the last paragraph, this is the simplest design. There is no second model that marks the steps and no search tree. There are only the base model, a set of questions with known answers, and a rule that checks each answer.
>
> "Self-evolution" says what the authors want to watch. No fine-tuning example shows the model how to reason. So R1-Zero is also an experiment: which habits of thinking does the reward make stronger?
>
> Be careful with the word "invent". The later version of the paper says that V3-Base had seen "a significant volume of reasoning trace data" in its pre-training text. The base model already reflects now and then, before any RL. [Part 4](r1-zero-aha-moment.md#was-the-aha-moment-new) shows the evidence.
>
> The two named parts are the base and the algorithm. **DeepSeek-V3-Base** is DeepSeek's large pre-trained model; [DeepSeek, from the Ground Up, Part 2](/writings/deepseek-2-the-v3-architecture/) explains its architecture. **GRPO** (Group Relative Policy Optimization) is the RL algorithm, from DeepSeek's earlier DeepSeekMath paper. For each question it samples a group of answers and compares each answer with the average of its group. [Part 2](part-2-grpo.md) writes it from scratch.

> [!DEFINITION] GRPO, in one paragraph
> For each question, the model writes a group of several answers. An answer with a reward above the group's average is pushed up, and one below it is pushed down. The difference is divided by the standard deviation of the rewards. If all rewards are equal, they give no push, and the code must avoid a division by zero.
>
> A clip takes away the gain from large changes. A KL penalty pulls the model toward a reference model, even when all rewards are equal. The group average replaces the separate "critic" model that older RL methods train. [Part 2](part-2-grpo.md) gives the equations.

> [!PAPER] · §1 · page 3
> [![The Introduction lines on R1-Zero's results, with thousands of RL steps, pass@1 score on AIME 2024 increases from 15.6% to 71.0%, with majority voting, 86.7% and OpenAI-o1-0912 highlighted](/img/papers/deepseek-r1/p1-intro-aime.png)](/img/papers/deepseek-r1/p1-intro-aime.png)
>
> **What it says:** "After thousands of RL steps, DeepSeek-R1-Zero exhibits super performance on reasoning benchmarks. For instance, the pass@1 score on AIME 2024 increases from 15.6% to 71.0%, and with majority voting, the score further improves to 86.7%, matching the performance of OpenAI-o1-0912."
>
> **What it means:**
>
> These three numbers are the evidence for the title. The paper's curve starts at step 200 of RL, and there the model has 15.6% on AIME. Each question is tried 16 times, and the score is the mean. That equals about 4.7 right problems out of 30 for one try at each. At the end of RL it is 71.0%, about 21 of 30. The paper gives no score for the base model before RL.
>
> The model size and the pre-training stayed the same, and there was no supervised fine-tuning on worked reasoning.
>
> One setting did change, which only the later version tells. At step 8,200 the length limit for training answers doubled. The score was 67.7% there, then 71.0% at step 8,400 and 73.8% at step 8,600. That version trains longer and ends at 77.9% ([Part 4](part-4-r1-zero-and-the-aha-moment.md)).
>
> The third number uses a different way to answer. The model writes 64 answers to each problem, and the most common final answer counts. With this vote, R1-Zero gets 86.7%. Table 2 of the paper puts o1-0912, the September 2024 version of o1, at 74.4% with one answer and 83.3% with the vote. So R1-Zero is close with one answer and ahead with the vote.
>
> Why does a vote help? Wrong answers tend to be different from each other, and right answers tend to agree. If a model is right 60% of the time, and its wrong answers scatter over many values, the right value usually wins the vote. The next section works this out, and [our run](#pass1-and-majority-voting-by-code) counts a real vote.

> [!DEFINITION] Majority voting (cons@64)
> Sample many answers to the same question, read the final answer of each, and return the most common one. The paper uses 64 samples and calls the score "cons@64" (consensus of 64). It is a form of test-time scaling: about 64 times the writing, for one answer that is often, not always, more accurate. Wang et al. (2022) named it self-consistency.

### Why a vote helps

The paper gives no formula for the vote, so we work one out. Take the hardest case for the vote: all the wrong answers agree with each other. Then there are only two answers, right and wrong. Each sample is right with probability $$p$$, and the samples are drawn independently. With an odd number $$k$$ of samples, the vote is right when more than half of them are right:

$$
P(\text{vote right}) = \sum_{j=(k+1)/2}^{k} \binom{k}{j}\, p^{j}\, (1-p)^{k-j}
$$

Build it from the inside. One given order with $$j$$ right and $$k - j$$ wrong samples has the probability $$p^j (1-p)^{k-j}$$, because independent chances multiply. The sign $$\binom{k}{j}$$ counts the orders: the ways to choose which $$j$$ of the $$k$$ samples are the right ones. The sum adds every case with a majority.

By hand, with $$p = 0.6$$ and $$k = 5$$:

- 3 right: $$10 \times 0.6^3 \times 0.4^2 = 0.3456$$
- 4 right: $$5 \times 0.6^4 \times 0.4 = 0.2592$$
- 5 right: $$0.6^5 = 0.0778$$

The sum is 0.683. So five samples and a vote lift 60% to 68%. With 63 samples it is 94.6%.

The scene drops all 32 orders of five samples.

{{SCENE:ds_r1_paths|Five samples, one level for each. A ball goes right when the sample is right, and there are 32 ways down. The size of a ball is the chance of its path. The green bars, 3, 4 and 5 right, win the vote. With 0.6 for one sample they add up to 0.683. Switch to 0.4, and they add up to only 0.317.}}

The paper's 64 is an even number, so a tie is possible. With $$p = 0.6$$, the right answer has more than half of the 64 votes in 93.3% of cases. In another 2.7% it has exactly half, and a tie rule must decide.

{{FIG:rk1_votes|In short: five samples, each right with probability 0.6. Three, four or five right samples win the vote, and those three bars add up to 0.683.}}

Now put in $$p = 0.4$$. Five samples give 0.317, less than 0.4. The vote makes the favourite stronger, and here the wrong answer is the favourite. Real wrong answers often scatter, so a right answer can win with under half of the votes.

Say $$p = 0.4$$, and six wrong answers share the other 0.6 equally. Count every way that 15 samples can fall. The right answer then has the most votes, with no tie, 82.4% of the time. This is why the formula is a hard case and not a forecast for AIME.

There is a limit. As the number of samples grows, the vote returns the model's most likely answer more and more surely, right or wrong. With few samples, the gain depends on how all the answers are spread, and on the tie rule. Say the right answer has 0.40 and two wrong ones have 0.41 and 0.19. With 15 samples, the right answer leads alone 40.7% of the time, or wins 46.1% if the answer seen first takes a tie. [The maths page of the DeepSeek section](/writings/deepseek-the-maths-of-the-grpo-objective/#rung-15-passk-and-majority-voting) compares the vote with "at least one of $$k$$ is right".

{{FIG:p1_aime|The AIME 2024 numbers of the introduction next to the models it compares with. Reinforcement learning alone takes R1-Zero from 15.6% (at step 200, the first point of the curve) to 71.0%, and a vote of 64 answers takes it to 86.7%, above the 83.3% of o1-0912 with the same vote.}}

> [!PAPER] · §1 · page 3
> [![The Introduction lines on R1-Zero's problems, with poor readability, and language mixing, small amount of cold-start data and multi-stage training pipeline highlighted](/img/papers/deepseek-r1/p1-intro-r1-1.png)](/img/papers/deepseek-r1/p1-intro-r1-1.png)
>
> **What it says:** "However, DeepSeek-R1-Zero encounters challenges such as poor readability, and language mixing. To address these issues and further enhance reasoning performance, we introduce DeepSeek-R1, which incorporates a small amount of cold-start data and a multi-stage training pipeline."
>
> **What it means:**
>
> Note the two goals in the second sentence. One is to fix the readability. The other is to "further enhance reasoning performance". So the cold start is not only cosmetic. DeepSeek-R1 gets 79.8% pass@1 on AIME, against R1-Zero's 71.0%.
>
> But the data, the stages and the rewards differ too, so this does not measure the cold start alone.
>
> Why could a few thousand examples help? At the start of pure RL, the base model writes mostly bad attempts, so the reward is rare and learning is slow and unstable. A few thousand clear worked solutions give the model a good starting format. RL then improves a model that already writes sensible solutions.

> [!PAPER] · §1 · page 3
> [![The Introduction paragraph on the R1 pipeline, with thousands of cold-start data, reasoning-oriented RL, rejection sampling on the RL checkpoint, retrain the DeepSeek-V3-Base model, additional RL process, prompts from all scenarios and on par with OpenAI-o1-1217 highlighted](/img/papers/deepseek-r1/p1-intro-r1-2.png)](/img/papers/deepseek-r1/p1-intro-r1-2.png)
>
> **What it says:** "we begin by collecting thousands of cold-start data to fine-tune the DeepSeek-V3-Base model. Following this, we perform reasoning-oriented RL like DeepSeek-R1-Zero. Upon nearing convergence in the RL process, we create new SFT data through rejection sampling on the RL checkpoint, combined with supervised data from DeepSeek-V3 [...], and then retrain the DeepSeek-V3-Base model. After fine-tuning with the new data, the checkpoint undergoes an additional RL process, taking into account prompts from all scenarios."
>
> **What it means:**
>
> This is the whole R1 recipe in four steps, road 2 on the map above.
>
> 1. **Cold start.** SFT of V3-Base on thousands of long, readable worked solutions.
> 2. **Reasoning RL.** The RL of R1-Zero, on maths, code, science and logic. One reward is new: it pays for thinking in the language of the question (§2.3.2).
> 3. **Rejection sampling and SFT.** The RL model writes many answers to each question; only the right, readable ones are kept. With writing and general data from DeepSeek-V3, this makes about 800,000 examples (§2.3.3). A fresh copy of V3-Base is fine-tuned on them.
> 4. **RL for all scenarios.** A last RL stage on all kinds of prompts, for helpfulness and safety as well as reasoning.
>
> Step 3 has a detail that is easy to miss: "retrain the DeepSeek-V3-Base model". They do not continue from the RL model. They go back to the base and fine-tune it on the best outputs of the RL model. The RL model is used as a writer of training data, a teacher, not as the next starting point. [Part 5](r1-data-mix-and-the-last-rl-stage.md#why-stage-3-starts-again-from-v3-base) explains why.

> [!DEFINITION] Rejection sampling
> Generate many answers, test each one, throw away the ones that fail, and keep the rest as training data. Here "fail" means a wrong final answer, mixed languages, or a messy format. It turns a model that is right only some of the time into a clean data set of right answers.

> [!PAPER] · §1 · page 3
> [![The Introduction paragraph on distillation, with distillation, direct distillation from DeepSeek-R1 outperforms applying RL on it and reasoning patterns discovered by larger base models highlighted](/img/papers/deepseek-r1/p1-intro-distill.png)](/img/papers/deepseek-r1/p1-intro-distill.png)
>
> **What it says:** "Using Qwen2.5-32B (Qwen, 2024b) as the base model, direct distillation from DeepSeek-R1 outperforms applying RL on it. This demonstrates that the reasoning patterns discovered by larger base models are crucial for improving reasoning capabilities."
>
> **What it means:**
>
> Both ways start from the same model, and the result is clear. Take one 32-billion-parameter base model and train it two ways. Way 1: give it large-scale RL in the style of R1-Zero, for more than 10,000 steps. Way 2: fine-tune it on the examples collected for R1's third stage. Way 2 wins: Table 6 of the paper has 72.6% against 47.0% on AIME. The two ways do not use the same data or the same compute, so this compares two recipes, not two laws.
>
> The reading: a small model has trouble finding good reasoning by itself, by trial and reward. A big model can find it. Once the big model has found it, a small model can learn it cheaply by copying. A student who reads a master's worked solutions learns faster than a student who must find every method alone. [Part 6](r1-distilled-models-tested.md#distillation-or-rl) reads this experiment in detail.

> [!PAPER] · §1 · page 3
> [![The last lines of the Introduction, with distilled 14B model outperforms, QwQ-32B-Preview and new record on the reasoning benchmarks among dense models highlighted](/img/papers/deepseek-r1/p1-intro-opensource.png)](/img/papers/deepseek-r1/p1-intro-opensource.png)
>
> **What it says:** "our distilled 14B model outperforms state-of-the-art open-source QwQ-32B-Preview (Qwen, 2024a) by a large margin, and the distilled 32B and 70B models set a new record on the reasoning benchmarks among dense models."
>
> **What it means:**
>
> QwQ-32B-Preview was the best open reasoning model before R1, from the Qwen team. A distilled model less than half its size beats it. The point is not the 14B model itself. The point is that the reasoning of R1 moves into other models with plain SFT. In this paper, that worked better than large-scale RL on a small model.
>
> It is not free: the later version counts 804,745 samples of 5,355 tokens on average. That is about 4.3 billion tokens, read two to three times.

> [!TAKEAWAYS] Key takeaways
> - **The title's idea:** reward the result, not the steps. R1-Zero got RL with a reward for a right final answer and a right format, and no supervised fine-tuning on worked reasoning before it.
> - **Two models.** R1-Zero is RL straight on DeepSeek-V3-Base. R1 adds a cold start and alternates two SFT and two RL stages, to fix readability and language mixing and to reason better.
> - **The evidence:** R1-Zero's AIME 2024 pass@1 rose from 15.6% (step 200) to 71.0% with RL alone. A vote of 64 answers gives 86.7%. R1 reaches 79.8%, next to the 79.2% that OpenAI reports for o1-1217.
> - **Same base, different post-training:** DeepSeek-V3 gets 39.2% on AIME and R1 gets 79.8%. On MMLU, the gap is only 88.5% against 90.8%.
> - **Test-time scaling:** a longer chain of thought, or many answers and a vote, can buy accuracy with compute at answer time.
> - **A vote makes the favourite stronger.** With $$p = 0.6$$, five samples and a vote are right 68% of the time, in the hardest case for the vote.
> - **Distillation beats small-model RL:** a 32B model fine-tuned on R1's stage-3 examples gets 72.6% on AIME. The same base with large-scale RL gets 47.0%.

**Next:** [Running a Distilled R1 on a Laptop](r1-running-a-distilled-model.md) asks the smallest R1 student and its base model the same question. Then it reads §1.1 and §1.2.

[DeepSeek-R1, version 1, the one we read](https://arxiv.org/abs/2501.12948v1) · [the later, longer version 2](https://arxiv.org/abs/2501.12948v2) · [official repository](https://github.com/deepseek-ai/DeepSeek-R1)

<!--PAGE
slug: r1-running-a-distilled-model
title: "Running a Distilled R1 on a Laptop"
description: "We run the released 1.5B model next to its base model, choose a token by hand, count a real vote, and read the paper's own summary of its results."
covers: "§1.1, §1.2"
-->

[The page before this one](part-1-the-big-idea.md) read the paper's title, abstract and introduction. It ended with a claim: the reasoning of R1 moves into small models with plain fine-tuning. This page tests that on a laptop. Then it reads the authors' own list of what is new, and their summary of the results.

## Running a distilled model

The smallest student, DeepSeek-R1-Distill-Qwen-1.5B, is small enough for a laptop. Its base model is Qwen2.5-Math-1.5B (§2.4). So we can do something that is hard with the 671B models. We ask the same question to the base model and to the reasoning model, on one machine, and look at every token. The script is `r1_part1.py`; both models run on an Apple laptop GPU (`mps`) in float32. Only the sampling step of our own loop runs on the CPU.

At 4 bytes for each number, the weights of the two models take 13.3 GB of memory, so a laptop with 16 GB is tight.

```text
== 1. The two models (float32 on mps)
  deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B  params 1,777,088,000  layers 28  d_model 1536  heads 12  vocab 151,936
  Qwen/Qwen2.5-Math-1.5B                     params 1,543,714,304  layers 28  d_model 1536  heads 12  vocab 151,936
  same shapes: True; mean |difference| of one weight matrix (layer 0 up_proj): 0.00406
```

The two models have the same 28 layers, the same width and the same output size. (`vocab` in the log is that output size. The tokenizer has 151,665 entries, and the other 271 rows are padding.) Every weight matrix has the same shape. The parameter counts differ only because the base model shares one matrix between its input and output layers. The distilled model has two separate ones, with different values. Each has 151,936 × 1,536 = 233,373,696 numbers, which is exactly the difference.

The SFT moved the weights: in the one matrix that we compared, the mean change is 0.004.

The prompts differ too. The student gets its chat format and an open `<think>` tag, and the base model gets plain text. So the runs below compare each model as it is used. They do not isolate the effect of the weights.

### One decoding step, by hand

A language model writes one token at a time. At each step it gives a score, a **logit**, to every row of its output: 151,936 scores here, 271 of them for padding. A decoding rule turns the scores into one chosen token. The paper's evaluation (§3, page 12) uses "a sampling temperature of 0.6 and a top-$$p$$ value of 0.95". We use these two values in all our sampling runs. The greedy test below uses no sampling.

**Temperature** divides every logit by a number $$T$$ before the softmax:

$$
p_i = \frac{\exp(z_i / T)}{\sum_{j} \exp(z_j / T)}
$$

Read it from left to right. $$z_i$$ is the logit of token $$i$$, and $$p_i$$ is its probability. The sum in the denominator runs over all tokens, so the probabilities add up to 1. With $$T = 1$$ this is the plain softmax. The R1 paper gives only the value 0.6. The formula with $$T$$ is Equation 1 of [Hinton et al. (2015)](https://arxiv.org/abs/1503.02531).

What does $$T$$ change? Divide the probabilities of two tokens. The sum is the same in both, so it cancels:

$$
\frac{p_i}{p_j} = \frac{\exp(z_i / T)}{\exp(z_j / T)} = \exp\Big(\frac{z_i - z_j}{T}\Big)
$$

Only the gap between the two logits counts, and $$T$$ divides that gap. Take logits 2 and 1. With $$T = 1$$, the first token is $$e^{1} = 2.72$$ times as likely as the second. With $$T = 0.6$$ it is $$e^{1/0.6} = 5.29$$ times as likely.

The two ends are easy to see. When $$T$$ goes toward 0, every gap becomes huge, and the top token takes everything, as in greedy decoding. (If two tokens tie for the top, they share it. Greedy decoding must pick one.) When $$T$$ gets very large, every gap goes to 0, and all tokens become equally likely. The R1 authors avoid greedy decoding because it made long answers repeat themselves more often (§3). At $$T = 0.6$$ the model still varies, but it stays near its good guesses.

**Top-$$p$$** then sorts the tokens by probability and keeps the smallest group $$V$$ at the top whose probabilities add up to at least $$p$$. It throws away the rest and rescales the kept ones so that they add up to 1 again:

$$
\sum_{i \in V} p_i \ge p, \qquad p'_i = \begin{cases} p_i \,/ \sum_{j \in V} p_j & \text{if } i \in V \\ 0 & \text{otherwise} \end{cases}
$$

Here $$p$$ alone is the limit, 0.95, and $$p_i$$ is the probability of token $$i$$. The rule comes from [Holtzman et al. (2020)](https://arxiv.org/abs/1904.09751), who call it nucleus sampling (§3.1, Equation 2). Why not keep a fixed number of tokens? Sometimes only two words make sense, and sometimes two hundred do. The size of $$V$$ follows the model's own doubt.

Dividing by the sum keeps the ratio of any two kept tokens as it was. A long tail of thousands of unlikely tokens can still hold a few percent in total. Top-$$p$$ cuts that tail, so the model does not pick a strange token by bad luck.

Here is Method 1, our own Python. Each function does one step:

```python
def softmax(z):
    """z: (V,) logits -> (V,) probabilities that add up to 1."""
    e = torch.exp(z - z.max())           # subtract the max so exp never overflows
    return e / e.sum()


def temperature_probs(logits, temperature):
    """Divide the logits by the temperature, then softmax. T < 1 makes the top token more likely."""
    return softmax(logits / temperature)                                  # (V,)


def top_p_filter(p, top_p):
    """Keep the smallest set of top tokens whose probabilities add up to at least top_p; renormalise. p: (V,)."""
    order = torch.argsort(p, descending=True)                             # (V,) token ids, most likely first
    sorted_p = p[order]
    before = torch.cumsum(sorted_p, 0) - sorted_p                         # mass of the tokens ranked above each one
    keep_sorted = before < top_p                                          # keep a token while the set is still short of top_p
    keep = torch.zeros_like(p, dtype=torch.bool)
    keep[order[keep_sorted]] = True
    q = torch.where(keep, p, torch.zeros_like(p))
    return q / q.sum(), int(keep.sum())
```

The line with `before` is the one to read twice. For each token in the sorted list, it is the total probability of the tokens ranked above it. A token stays while that total is still below 0.95. So the token that crosses 0.95 stays too, and every token after it goes.

Method 2 is the library. The `transformers` package has the same two steps as `TemperatureLogitsWarper` and `TopPLogitsWarper`, the classes that `model.generate` uses. We run both on four toy logits, and then on the real logits of the distilled model for its first token:

```text
== 2. Temperature and top-p on four toy logits
  token   logit   p (T=1)   p (T=0.6)   after top-p 0.95   library
  "18"     2.00     0.609       0.783              0.787     0.787
  "9"      1.00     0.224       0.148              0.149     0.149
  "16"     0.50     0.136       0.064              0.065     0.065
  "2"     -1.00     0.030       0.005              0.000     0.000
  top-p keeps 3 of 4 tokens; max |ours - library| = 6.0e-08

  real logits: the first token the distilled model writes after the GSM8K prompt (vocabulary 151,936)
    'Okay'         p (T=0.6) = 0.7923
    'Alright'      p (T=0.6) = 0.2069
    'First'        p (T=0.6) = 0.0006
    'Hmm'          p (T=0.6) = 0.0001
    'To'           p (T=0.6) = 0.0000
  top-p 0.95 keeps 2 tokens of 151,936; max |ours - library| = 0.0e+00
```

Check the toy row by hand.

With $$T = 1$$, the weight of "18" is $$e^{2} = 7.39$$, and the others are 2.72, 1.65 and 0.37. The four add up to 12.12, if you round only at the end. So $$p = 7.39 / 12.12 = 0.61$$, and the script prints 0.609. With $$T = 0.6$$ the four weights are 28.03, 5.29, 2.30 and 0.19. Their sum is 35.82, and $$28.03 / 35.82 = 0.783$$.

Then top-$$p$$ adds them up, and here we keep more digits. The first two give $$0.78266 + 0.14782 = 0.93048$$, still short of 0.95. The third adds 0.06424 and brings the sum to 0.995, so the fourth token goes. The three that stay are divided by 0.995, and 0.783 becomes 0.787. Our numbers and the library's agree to $$10^{-7}$$.

The real step is more extreme. Of 151,936 output scores, only two survive top-$$p$$: "Okay" and "Alright". For this prompt, the distilled model always opens its thinking with one of these two words. Its training examples are the likely source of the habit.

{{FIG:rk1_cut|In short: lay the four probabilities end to end and cut at 0.95. The token that crosses the line stays, and everything after it goes.}}

{{SCENE:ds_r1_temper|The four toy tokens at six temperatures. Each row is one temperature, and the height of a bar is the probability of a token. At 0.2 the first token has almost everything, 0.993. At 3 the four are close, from 0.372 to 0.137. With top-p at 0.95, the cold rows keep fewer tokens and the hot rows keep all four.}}

{{FIG:p1_sampling|One decoding step on four toy tokens, with the numbers printed by our script. The softmax turns logits into probabilities; temperature 0.6 sharpens them; top-p 0.95 cuts the last token and rescales the other three.}}

### Greedy decoding: our loop against the library

Greedy decoding has no randomness: it always takes the token with the highest logit. So it is a clean test of our own generation loop. With the same logits, the same rule for ties and the same stopping rule, our loop and `model.generate` should write the same tokens.

```python
@torch.no_grad()
def our_generate(model, ids, max_new, eos_id, greedy=False, seed=0):
    """Method 1: our own token-by-token loop. The first call reads the whole prompt and fills the KV cache;
    every later call feeds one token and reuses the cache. ids: (1, n) prompt token ids."""
    gen = torch.Generator().manual_seed(seed)
    out = model(input_ids=ids, use_cache=True)                            # prefill: logits (1, n, V)
    past, logits = out.past_key_values, out.logits[0, -1]
    new = []
    for _ in range(max_new):
        tok = pick(logits, gen, greedy)
        new.append(tok)
        if tok == eos_id:
            break
        out = model(input_ids=torch.tensor([[tok]], device=ids.device), past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[0, -1]               # (V,) scores for the next token
    return new
```

The first call reads the whole prompt at once and keeps the keys and values of every layer. This is the KV cache, which [LLM Inference, Part 2](/writings/llm-inference-2-kv-cache/) explains. Each later call feeds only the newest token. `pick` is either `argmax` or our temperature and top-$$p$$ functions followed by one random draw.

```text
== 3. Greedy decoding, 128 new tokens: our loop (KV cache) against model.generate
  our loop 128 tokens, generate 128 tokens, equal at 128 of 128 positions: True
  first 12 tokens: ['Okay', ',', 'Ġso', 'ĠI', 'Ġneed', 'Ġto', 'Ġfigure', 'Ġout', 'Ġhow', 'Ġmuch', 'Ġmoney', 'ĠJanet']
```

All 128 tokens are the same. (The mark "Ġ" means "a space comes before this token".) With sampling, the two methods write different tokens, even with the same seed. Our loop draws its random numbers on the CPU, and the library draws them on the GPU. The same seed does not give the same numbers there. The rule is the same: on the toy logits and on this first step, both give the same distribution.

### The distilled model thinks

Now the real question, the first problem of the GSM8K test set, a set of school word problems. We add the instruction that the official repository recommends for maths, "Please reason step by step, and put your final answer within \boxed{}."

The model's chat format wraps the question in special tokens and ends the prompt with `<think>`, so the model starts inside its thinking. Our own sampling loop writes at most 2,048 new tokens. Here is the start of what it wrote (the full text is in `results/r1_part1_stdout.txt`):

```text
== 4. GSM8K test question 0, distilled model, our own sampling loop (T 0.6, top-p 0.95, seed 0, max 2,048 new tokens)
  | Okay, so Janet has ducks that lay 16 eggs every day. She eats three eggs for breakfast each morning and bakes muffins for her friends with four eggs each day. Then, she sells the remaining eggs at the farmers' market for $2 each. I need to figure out how much money she makes every day from selling these eggs.
  ...
  | So, she eats 3 eggs every morning. There are 24 hours in a day, but since she eats breakfast every morning, which is 12 times a day, right? Because a day has 24 hours, so 24 divided by 2 is 12. So, she eats 3 eggs 12 times a day. Let me calculate how many eggs she eats for breakfast in a day.
  | That would be 3 eggs/morning * 12 mornings/day = 36 eggs.
  | Wait, hold on. That can't be right because she only has 16 eggs a day. If she eats 36 eggs for breakfast, that's way more than she has. That must be a mistake in my reasoning.
  | Let me rethink that. She eats 3 eggs for breakfast every morning. Since a day has 24 hours, but she only eats breakfast once a day. So, she eats 3 eggs once a day. So, that's 3 eggs.
  ...
  ...
  | Then, she sells these 9 eggs at the farmers' market for $2 each. So, she makes 9 * $2 = $18 per day.
  | 
  | Wait, that seems like a lot. Let me confirm each step again.
```

This is a small model, and it makes a silly mistake: twelve breakfasts a day. But look at what it does next. "Wait, hold on. That can't be right because she only has 16 eggs a day." It checks the result against the problem, sees the contradiction, and starts again. This is the self-verification of §1.1, in a 1.5B model on a laptop.

Where does the habit come from? The distillation may have taught the style. But one sample cannot show that, and our prompt also asks for step-by-step work.

The sample also does not show that checks make answers better in general. [Liu et al. (2025)](https://arxiv.org/abs/2503.20783) tested this on R1-Zero. They picked questions where R1-Zero had checked itself at least once in eight tries, and took 100 answers to each. For nearly half of these questions, the answers with such checks were not more accurate, as a group, than those without (Appendix F).

Then the model keeps checking. It finds 18 dollars early, and then it checks again, and again. The end of its thinking and the start of its answer:

```text
  | **Final Answer**
  | \boxed{18}
  | </think>
  | 
  | Janet’s ducks lay 16 eggs per day. She eats 3 eggs for breakfast every morning and 4 eggs for muffins every day. The remaining eggs are sold at the farmers' market for $2 each. 
  ...
  new tokens 2048 in 134.3 s (15.2 tokens/s); thinking tokens 1907; answer tokens 140; closed </think>: True
  boxed answer None, gold '18'; correct (our checker) False; correct (math-verify) False
```

The thinking took 1,907 tokens for a problem that needs two subtractions and one product.

It ended with `\boxed{18}` inside the thinking. Then the model began a clean answer for the reader. Our limit of 2,048 tokens cut it off after 140 tokens, before its box. So the code marks it wrong. The reasoning was right; the budget was too small. The paper allows 32,768 new tokens for every benchmark (§3).

{{FIG:p1_anatomy|The answer of our own sampling loop, split at the closing think tag: 1,907 thinking tokens, then 140 tokens of the answer before the 2,048-token limit cut it off.}}

> [!DEFINITION] The think tags
> R1-Zero was trained to put its reasoning between `<think>` and `</think>`, and its answer after it. R1 and the distilled models keep this format. We split the output at `</think>` to count the thinking tokens. The text after the tag is a short, clean answer for the reader. [Part 3](r1-reward-hacking-and-the-template.md#training-template) shows the template that started the habit.

How does the code check an answer? For the student, it takes the content of the last `\boxed{...}` after `</think>`. For the base model it takes the first box, because a base model can answer and then run on to a new text. Then it compares the content with the right answer. With no box, the answer counts as wrong.

One limit: the pattern for the base model misses a box with braces inside, such as a fraction. Our two answers are whole numbers, so this changes nothing here.

Method 1 is our own checker. It removes spaces, commas, dollar signs, a final full stop and every `\text{...}` part, which often holds a unit. Then it compares the strings. A unit in plain letters stays, so "18 dollars" does not match "18". Method 2 is `math-verify`, a library that parses both answers as maths, so "0.5" and "\frac{1}{2}" count as equal. A rule that a program can check, with no human and no judge model, is exactly the kind of reward that R1-Zero trained on.

```python
def check(pred, gold):
    """Return (ours, math_verify): is the boxed answer equal to the gold answer?"""
    ours = pred is not None and norm(pred) == norm(gold)
    mv = pred is not None and bool(verify(parse('$' + gold + '$'), parse('$\\boxed{' + pred + '}$')))
    return ours, mv
```

Method 2 for generation is `model.generate` with the same settings: `do_sample=True, temperature=0.6, top_p=0.95`. We add `top_k=0`, because the library otherwise keeps only the 50 most likely tokens. Its random draws differ from ours, so it writes a different sample:

```text
== 5. The same question with model.generate (do_sample, T 0.6, top-p 0.95, seed 0, max 2,048 new tokens)
  new tokens 872; thinking tokens 732; answer tokens 139; closed </think>: True
  boxed answer '18'; correct (our checker) True; correct (math-verify) True
```

This sample thought for 732 tokens, closed the tag, and gave a boxed 18 in 139 more tokens. Both checkers agree that it is right. Two samples of the same model with the same rule can differ. One stopped after 872 tokens, and the other was still writing at the limit of 2,048. Thinking length varies a lot from sample to sample.

### The base model, same words

Now the same words go to the base model, Qwen2.5-Math-1.5B. A base model is not trained to chat. Its tokenizer does ship a chat template, but we give it the question and the instruction as plain text. We use our own sampling loop with the same settings and at most 1,024 new tokens.

```text
== 6. The same question, the same words, base model Qwen2.5-Math-1.5B (no chat format; T 0.6, top-p 0.95, seed 0, max 1,024)
  | To determine how much Janet makes every day at the farmers' market, we need to follow these steps:
  ...
  | 4. The number of eggs remaining to be sold is \(16 - 3 - 4 = 9\) eggs per day.
  | 5. Each egg is sold for $2, so the revenue per day is \(9 \times 2 = 18\) dollars.
  ...
  | The final answer is \(\boxed{18}\). Janet makes $18 every day at the farmers' market.<|endoftext|>
  new tokens 377; stopped by end-of-text: True; contains <think>: False; boxed answers found: ['18']
  first boxed answer '18'; correct (our checker) True; correct (math-verify) True
```

The base model is right in 377 tokens. It writes a short plan, does the arithmetic, then writes a Python program to check it and prints the program's "output". There is no `<think>`, no "Wait", and no second attempt.

This is worth a pause, because it is not the naive story. The base model is not a blank page. Qwen2.5-Math was pre-trained on a great deal of extra maths, and it already writes short chains of thought. What the distilled model shows on top is the long, self-checking style. On an easy problem, that style costs many tokens and buys nothing.

### Pass@1 and majority voting, by code

The last test uses a harder problem from MATH-500: "What is the least positive integer multiple of 30 that can be written with only the digits 0 and 2?" A brute-force loop over the multiples of 30 confirms the answer 2220. Each model writes 8 samples. The distilled model may use up to 6,144 new tokens, and the base model up to 1,024.

```text
  -- distilled model, max 6,144 new tokens, 701 s for the batch of 8
  sample 0:  6144 tokens, thinking     -, "Wait" x80  answer None         correct False (math-verify False)
  sample 1:  6144 tokens, thinking     -, "Wait" x41  answer None         correct False (math-verify False)
  sample 2:  5197 tokens, thinking  4759, "Wait" x33  answer '2220'       correct True (math-verify True)
  sample 3:  6144 tokens, thinking     -, "Wait" x62  answer None         correct False (math-verify False)
  sample 4:  3465 tokens, thinking  3202, "Wait" x16  answer '2220'       correct True (math-verify True)
  sample 5:  2202 tokens, thinking  1969, "Wait" x5   answer '2220'       correct True (math-verify True)
  sample 6:  6144 tokens, thinking     -, "Wait" x19  answer None         correct False (math-verify False)
  sample 7:  3624 tokens, thinking  3287, "Wait" x17  answer '2220'       correct True (math-verify True)
  pass@1 = 4/8 = 0.500; votes {'2220': 4}; majority answer '2220'; majority correct: True
  -- base model, max 1,024 new tokens, 48 s for the batch of 8
  ...
  pass@1 = 7/8 = 0.875; votes {'2220': 7, '210': 1}; majority answer '2220'; majority correct: True
```

Every finished sample of the distilled model is right: four of four. The other four were still thinking at 6,144 tokens, with up to 80 "Wait"s. For these, this script is kinder than the GSM8K one: with no `</think>`, it searches the whole unfinished text for a box. It found none, so the score is the same under both rules. The paper (§3, page 12) scores this with the formula from [the definition box](#figure-1):

$$
\text{pass@1} = \frac{1}{k} \sum_{i=1}^{k} p_i
$$

Here $$k = 8$$ is the number of samples, and $$p_i$$ is 1 if sample $$i$$ is right and 0 if not. So pass@1 is $$\frac{1}{8}(0+0+1+0+1+1+0+1) = 0.5$$.
 
The vote counts only the samples that gave an answer, and all four say 2220. So the majority answer is right, although only half of the samples were.

{{FIG:sk1_vote|In short: the distilled model answered one question eight times. Four samples said 2220 and four gave no answer, so pass@1 is 4/8 and the vote is still right.}}

The base model is right in 7 of 8 samples, with 196 to 589 tokens each. One sample said 210, a multiple of 30 with a 1 in it. Its vote is 7 to 1 for 2220.

### How sure is a score from eight samples?

Pass@1 is an estimate of the model's true chance $$q$$ of a right answer, and eight samples are few. How far can the estimate be off by luck? One sample is 1 with probability $$q$$ and 0 with probability $$1 - q$$. Its mean is $$q$$. Its variance is the mean of the square minus the square of the mean. The square of 0 or 1 is the number itself, so this is $$q - q^2 = q(1 - q)$$.

The variances of independent samples add up, so the sum of $$k$$ samples has variance $$k\, q(1 - q)$$. Dividing by $$k$$ divides a variance by $$k^2$$. The square root of the result is the typical error, the **standard error**:

$$
\text{SE} = \sqrt{\frac{q\,(1 - q)}{k}}
$$

We do not know $$q$$, so we put in the measured score. The distilled model has $$\sqrt{0.5 \times 0.5 / 8} = 0.18$$, and the base model has $$\sqrt{0.875 \times 0.125 / 8} = 0.12$$. So 0.500 against 0.875 on one question is a hint, not a proof. Four times as many samples only halve the error. This is why the paper samples up to 64 answers on its smallest test sets.

{{FIG:p1_samples|The eight samples of each model on one MATH-500 problem, from our run. The distilled model's bars are long: four samples finish with the right answer and four reach the 6,144-token limit. The base model's bars are short, and seven of eight are right.}}

So, on our laptop and with these limits, the base model did as well or better on both questions. This does not contradict the paper. Table 5 gives the distilled 1.5B model 83.9% on MATH-500, with up to 32,768 tokens per answer. Our 6,144 tokens cut half of its answers.

In this run, the smallest student wrote in a long, careful style like R1's, and it often checked too long. The prompts, the weights and the token limits all differ, so the run cannot say what produced the style. Test-time scaling is not free. It can buy accuracy with tokens, and a small model does not always know when to stop. [Part 6](r1-distilled-models-tested.md) reads the paper's full table of the students, and runs this student and its base model on 16 MATH-500 problems. Part 7 reads the scoring rules in detail.

## Contributions {§1.1}

> [!PAPER] · §1.1 · page 4
> [![The first contribution, with directly apply RL to the base model, explore chain-of-thought (CoT), self-verification, reflection, and generating long CoTs, and incentivized purely through RL, without the need for SFT highlighted](/img/papers/deepseek-r1/p1-contrib-zero.png)](/img/papers/deepseek-r1/p1-contrib-zero.png)
>
> **What it says:** "We directly apply RL to the base model without relying on supervised fine-tuning (SFT) as a preliminary step. This approach allows the model to explore chain-of-thought (CoT) [...]. DeepSeek-R1-Zero demonstrates capabilities such as self-verification, reflection, and generating long CoTs [...]. Notably, it is the first open research to validate that reasoning capabilities of LLMs can be incentivized purely through RL, without the need for SFT."
>
> **What it means:**
>
> "Explore" is the right verb for RL. The model writes many different chains of thought; the reward tells it which ones led somewhere. Over thousands of steps, RL pushes toward the styles that earn more reward. **Self-verification** means checking a result, for example by putting the answer back into the equation. **Reflection** means going back to an earlier step and judging it again.
>
> Read "first open research" with care. The claim is not that nobody had done this. OpenAI may have done something similar for o1, but it published no method. The claim is that this is the first open evidence that RL without SFT first can strengthen reasoning. With open weights, anyone can test how the models behave. The weights alone cannot prove how they were trained; that needs new training runs.

> [!PAPER] · §1.1 · page 4
> [![The second contribution, with two RL stages, two SFT stages and seed highlighted](/img/papers/deepseek-r1/p1-contrib-pipeline.png)](/img/papers/deepseek-r1/p1-contrib-pipeline.png)
>
> **What it says:** "The pipeline incorporates two RL stages aimed at discovering improved reasoning patterns and aligning with human preferences, as well as two SFT stages that serve as the seed for the model's reasoning and non-reasoning capabilities."
>
> **What it means:**
>
> This sentence gives each stage a job. The two SFT stages are "seeds": they plant a behaviour. The first plants a readable reasoning style; the second plants general skills such as writing and answering facts. The two RL stages make the plants grow. The first finds better reasoning; the second makes the model helpful and safe for people.
>
> A rule of thumb hides here. SFT is good at teaching a format and a style quickly, because the model sees the target directly. RL is good at improving a skill past the level of the examples, because it rewards results, not imitation. R1 alternates the two to use both strengths.

> [!PAPER] · §1.1 · page 4
> [![The first distillation contribution, with reasoning patterns of larger models can be distilled into smaller models and better performance compared to the reasoning patterns discovered through RL on small models highlighted](/img/papers/deepseek-r1/p1-contrib-distill-1.png)](/img/papers/deepseek-r1/p1-contrib-distill-1.png)
>
> **What it says:** "the reasoning patterns of larger models can be distilled into smaller models, resulting in better performance compared to the reasoning patterns discovered through RL on small models."
>
> **What it means:**
>
> This is the practical lesson for anyone without a giant model. If you want a small reasoning model, first try to fine-tune it on a strong reasoner's outputs. In the paper's test this beat large-scale RL on the small model.
>
> RL on a small model is not useless. In the later version, Qwen2-Math-7B gets 22.3% on AIME after about 10,000 RL steps. Its separately trained instruct version gets 7.9%. The paper adds that RL on top of the distilled model gives more gains (§3.2), but it leaves that step to others.

> [!PAPER] · §1.1 · page 4
> [![The second distillation contribution, with 55.5% on AIME 2024, 72.6% on AIME 2024, 94.3% on MATH-500, 57.2% on LiveCodeBench, comparable to o1-mini and the sizes 1.5B to 70B highlighted](/img/papers/deepseek-r1/p1-contrib-distill-2.png)](/img/papers/deepseek-r1/p1-contrib-distill-2.png)
>
> **What it says:** "DeepSeek-R1-Distill-Qwen-7B achieves 55.5% on AIME 2024, surpassing QwQ-32B-Preview. Additionally, DeepSeek-R1-Distill-Qwen-32B scores 72.6% on AIME 2024, 94.3% on MATH-500, and 57.2% on LiveCodeBench. [...] We open-source distilled 1.5B, 7B, 8B, 14B, 32B, and 70B checkpoints based on Qwen2.5 and Llama3 series".
>
> **What it means:**
>
> Put the 32B student next to the final R1. On AIME, DeepSeek-R1 gets 79.8% and the 32B student gets 72.6%, with about one twentieth of the parameters. The stage-2 model that wrote its reasoning examples is not the final R1. It [scored 74.0%](part-5-the-r1-pipeline.md#better-than-r1-zero) in the later paper. **LiveCodeBench** is a set of programming problems from recent contests, here from August 2024 to January 2025. So the model is less likely to have seen them in training.
>
> Our 1.5B model is the smallest of the six. Table 5 gives it 28.9% pass@1 on AIME and 83.9% on MATH-500. That is weak against R1, but higher than GPT-4o on both (9.3% and 74.6%).

## Summary of evaluation results {§1.2}

> [!PAPER] · §1.2 · page 4
> [![The reasoning results, with 79.8% Pass@1 on AIME 2024, 97.3%, 2,029 Elo rating on Codeforces, 96.3% human participants and slightly better than highlighted](/img/papers/deepseek-r1/p1-results-reasoning.png)](/img/papers/deepseek-r1/p1-results-reasoning.png)
>
> **What it says:** "DeepSeek-R1 achieves a score of 79.8% Pass@1 on AIME 2024, slightly surpassing OpenAI-o1-1217. On MATH-500, it attains an impressive score of 97.3% [...] it achieves 2,029 Elo rating on Codeforces outperforming 96.3% human participants in the competition. For engineering-related tasks, DeepSeek-R1 performs slightly better than DeepSeek-V3".
>
> **What it means:**
>
> An **Elo rating** is a skill number from chess, also used by Codeforces. A player who beats strong players gains many points, and one who loses to weak players drops many. A rating of 2,029 puts R1 above 96.3% of the human contest players. These are people who choose to do programming contests, not average programmers.
>
> What does a gap in rating mean? The Elo model turns the ratings $$R_A$$ and $$R_B$$ of two players into the chance that A does better than B: $$P = 1 / (1 + 10^{-(R_A - R_B)/400})$$. It is the sigmoid of the [reward model](r1-rlhf-and-ppo.md#from-a-ranking-to-a-loss) with other units, and the 400 is a convention. Equal ratings give one half, and a lead of 400 gives $$10/11 = 0.91$$.
>
> Table 4 has o1-1217 at 2,061, V3 at 1,134 and R1 at 2,029. By this model, R1 would do better than V3 in 99.4% of contests and better than o1 in 45.4%. That is our reading of the ratings, not a match that anybody played.
>
> The last sentence is honest. On engineering tasks, such as fixing bugs in a real code base, R1 is only "slightly better" than V3. Contest problems are short and have tests that a program can run quickly. Real software tasks are long and slow to check, so RL had little data there.

> [!PAPER] · §1.2 · page 4
> [![The knowledge results, with 90.8% on MMLU, 84.0% on MMLU-Pro, and 71.5% on GPQA Diamond, slightly below that of OpenAI-o1-1217, and SimpleQA highlighted](/img/papers/deepseek-r1/p1-results-knowledge.png)](/img/papers/deepseek-r1/p1-results-knowledge.png)
>
> **What it says:** DeepSeek-R1 scores "90.8% on MMLU, 84.0% on MMLU-Pro, and 71.5% on GPQA Diamond. While its performance is slightly below that of OpenAI-o1-1217 on these benchmarks, DeepSeek-R1 surpasses other closed-source models". On "the factual benchmark SimpleQA, DeepSeek-R1 outperforms DeepSeek-V3".
>
> **What it means:**
>
> Knowledge tests ask what the model knows, not only how well it thinks. Most knowledge comes from pre-training, so post-training should change these scores less. It still helps: R1 beats V3 on all three. The authors say that the gain comes mainly from science and maths questions (§3.1). Table 4 has only the totals, so we cannot check this. It also has no MMLU-Pro score for o1-1217.
>
> **SimpleQA** asks short factual questions, such as a date or a name. R1 gets 30.1% and V3 gets 24.9% (Table 4). Here R1 is behind o1-1217, which gets 47.0% in the paper's table. [OpenAI's own table](https://openai.com/index/o1-and-new-tools-for-developers/) for that version has 42.6%. Thinking longer does not help much if a fact was never learned.

> [!PAPER] · §1.2 · page 5
> [![The other results, with 87.6% on AlpacaEval 2.0, 92.3% on ArenaHard and long-context understanding highlighted](/img/papers/deepseek-r1/p1-results-others.png)](/img/papers/deepseek-r1/p1-results-others.png)
>
> **What it says:** "It achieves an impressive length-controlled win-rate of 87.6% on AlpacaEval 2.0 and a win-rate of 92.3% on ArenaHard [...]. Additionally, DeepSeek-R1 demonstrates outstanding performance on tasks requiring long-context understanding".
>
> **What it means:**
>
> **AlpacaEval 2.0** and **ArenaHard** mix open requests with questions that have a right answer, such as a small equation to solve. What sets them apart is the scoring: there is no answer key. A strong judge model, GPT-4-Turbo, compares the model's answer with a fixed reference answer and picks the better one. The **win rate** is, roughly, the share of comparisons that the model wins. Both tests estimate it with a statistical model and not with a plain count.
>
> "Length-controlled" corrects for a known bias: judges like long answers. It asks what the win rate would be if both answers had [the same length](https://arxiv.org/abs/2404.04475).
>
> These scores show that reasoning training did not make R1 a narrow maths machine. The last RL stage, on prompts of all kinds, kept it a good general assistant. [Part 7](r1-pass-at-k-voting-and-table-4.md#deepseek-r1-evaluation) reads all of Table 4.

> [!TAKEAWAYS] Key takeaways
> - **Our run:** the released 1.5B student caught its own mistake ("That can't be right because she only has 16 eggs a day"). It also overthought: 1,907 thinking tokens on a two-step problem, and 4 of 8 MATH-500 samples still thinking at 6,144 tokens.
> - **Pass@1 and the vote, by code:** the student's pass@1 was 4/8 = 0.500, but its majority answer, 2220, was right. The base model got 7/8 in 196 to 589 tokens each.
> - **Two methods agree:** our temperature and top-p match the transformers warpers to 6.0e-08, and our greedy loop writes the same 128 tokens as model.generate.
> - **Temperature divides every gap between two logits**, and top-p cuts the tail that is left. The paper uses 0.6 and 0.95.
> - **Eight samples give a rough score.** The typical error is 0.18 when the score is 0.5.
> - **What the authors claim as new:** the first open evidence that RL, without SFT first, can strengthen reasoning. They add a pipeline of four stages and six distilled models.
> - **The results in one line:** on maths and contest code, R1 is about level with the scores that OpenAI reports for o1-1217. On knowledge tests it is a little behind. On software engineering it is only slightly better than V3.

**Next, in [Part 2](part-2-grpo.md):** §2.1 and §2.2.1, the RL algorithm. Part 2 reads Equations 1 to 3 of GRPO term by term, writes the objective from scratch in Python, and checks it against a library.

<details>
<summary>Run it yourself</summary>

The script behind this part is [`code/papers/deepseek-r1/r1_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-r1/r1_part1.py). It needs `common.py` from the same folder, so clone the repository, as below. It loads both 1.5B models and runs every step above. The limits are 128 new tokens for the greedy check and 2,048 for the distilled model's GSM8K samples. The base model gets 1,024, and the distilled model's MATH-500 samples get 6,144.

It uses float32, seed 0, and the Apple laptop GPU (`mps`), or the CPU. The longest step, 8 samples of up to 6,144 tokens, took 701 s. The numbers are saved in `results/r1_part1.json`.

```bash
git clone https://github.com/ishwar6/ishwar-books
cd ishwar-books/code/papers/deepseek-r1
pip install torch transformers datasets math-verify
python r1_part1.py     # downloads DeepSeek-R1-Distill-Qwen-1.5B and Qwen2.5-Math-1.5B (about 3.5 GB and 3.1 GB)
```

<figure><img src="/img/papers/deepseek-r1/r1_part1-run.png" alt="Terminal output of r1_part1.py: the two models, the sampling table, the greedy check and the start of the distilled model's thinking" loading="lazy" /><figcaption>The first lines of the output of r1_part1.py, as it ran for this article.</figcaption></figure>

</details>

> [!TIP] Try it
> Score a group of answers with the two reward rules and work one GRPO update by hand. Then replay our training run, step by step: [the interactive demo](/papers/deepseek-r1/demo).

## The paper and the code

[DeepSeek-R1, version 1, the one we read](https://arxiv.org/abs/2501.12948v1) · [the later, longer version 2](https://arxiv.org/abs/2501.12948v2) · [official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)
