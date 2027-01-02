---
title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"
short: DeepSeek-R1
description: "The January 2025 paper that taught a language model to reason with reinforcement learning and two simple rules for reward. Eight parts, with the paper's own text, worked equations, GRPO written from scratch in Python, and real runs on the released distilled model."
authors: [Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, and others]
org: DeepSeek-AI
year: 2025
venue: arXiv 2025 (Nature 2025)
arxiv: "2501.12948"
code: https://github.com/deepseek-ai/DeepSeek-R1
accent: "#4d6bfe"
date: 2026-11-21
parts: 8
tags: [deepseek, reasoning, reinforcement-learning, grpo, llm]
learn:
  - "What a reasoning model is, and why longer thinking at answer time can give better answers"
  - "How GRPO works: sample a group of answers, score them, and push the model toward the better ones without a critic model"
  - "Why two rule-based rewards (is the answer right, is the format right) were enough, and why the authors avoided a neural reward model"
  - "How DeepSeek-R1-Zero learned to think longer and to check its own work, and what the aha moment really shows"
  - "The four stages that turn R1-Zero's raw skill into DeepSeek-R1, a model people can read and use"
  - "How about 800,000 samples collected with R1 teach a small model to reason, and why distillation beat RL on the same small model"
  - "What the results tables show, what failed (process rewards and tree search), and what R1 still cannot do"
  - "How to write GRPO yourself in Python and train a small model to reason on your own laptop"
---

## Why this paper

Large language models were good at writing, but weak at hard multi-step problems such as competition maths. In 2024 one company showed that a model gets much better when it thinks for a long time before it answers. It said that it used large-scale reinforcement learning, but it did not publish the recipe.

This paper shows one way, in the open. For the first model, R1-Zero, the authors took a base model and gave it only reinforcement learning. Two simple rules gave the reward: is the final answer right, and is the thinking inside the right tags. This model was not fine-tuned on any worked solution. It learned to think longer, to check its own steps and to try a new approach when the first one failed. The paper then turns this raw skill into DeepSeek-R1, and releases the weights. Its reported scores on reasoning tests were close to those of OpenAI's o1, the strongest closed reasoning model of the time.

The paper also shows that the reasoning of a big model can be copied into small models with plain fine-tuning. A 1.5-billion-parameter model trained this way runs on a laptop, and we use it in this series.

## How the eight parts are organised

Each part follows the paper's own sections. A part has two or three pages, and each page takes 14 to 25 minutes.

**Short on time?** [The whole paper on one page](r1-the-whole-paper-on-one-page.md) tells it all in about 18 minutes.

**Before Part 1 (optional): the background.** [The Road to R1](background-the-road-to-r1.md) shows how a language model learns, thinks in steps, and learns from a score. [From Human Feedback to R1's Question](r1-rlhf-and-ppo.md) goes on to rankings, the KL leash and PPO.

1. **The big idea**: the title, the abstract, Figure 1 and §1.
   - [Reasoning from a Reward](part-1-the-big-idea.md): what the paper claims and what it releases.
   - [Running a Distilled R1 on a Laptop](r1-running-a-distilled-model.md): run the small model, and sample a token by hand.
2. **GRPO**: §2.1 to §2.2.1, Equations 1 to 3.
   - [Learning from a Group of Answers](part-2-grpo.md): from a reward to a push on the model.
   - [The GRPO Objective, Term by Term](r1-the-grpo-objective.md): the ratio, the clip and the KL term.
   - [The Group Baseline, and GRPO in Code](r1-the-group-baseline-and-the-code.md): the advantage, and one real step.
3. **Rewards and the template**: §2.2.2, §2.2.3 and Table 1.
   - [Rewards That a Program Can Check](part-3-rewards-and-the-template.md): the accuracy rule and the format rule.
   - [Reward Hacking, and the Prompt That Starts Training](r1-reward-hacking-and-the-template.md): why there is no neural reward model here.
4. **R1-Zero**: §2.2.4, Table 2, Figures 2 and 3, Table 3.
   - [What Pure RL Achieved](part-4-r1-zero-and-the-aha-moment.md): the scores, the vote and the noise.
   - [Why the Answers Grew Longer](r1-zero-longer-answers.md): length, with no reward for length.
   - [The Aha Moment, Solved by Hand](r1-zero-aha-moment.md): the famous "Wait", checked line by line.
5. **The R1 pipeline**: §2.3.
   - [The Pipeline and the Cold Start](part-5-the-r1-pipeline.md): the four stages, and the first data.
   - [Reasoning RL and Rejection Sampling](r1-reasoning-rl-and-rejection-sampling.md): a reward for language, and a filter.
   - [The 800k Data Mix and the Last RL Stage](r1-data-mix-and-the-last-rl-stage.md): one model for all tasks.
6. **Distillation**: §2.4, §3.2, §4.1, Tables 5 and 6.
   - [How a Small Model Copies R1](part-6-distillation.md): what the student learns from.
   - [The Distilled Models, Tested](r1-distilled-models-tested.md): copying against RL on the same small model.
7. **Results, failures and limits**: §3, §3.1, §4.2, §5 and Table 4.
   - [How R1 Is Scored](part-7-results-failures-and-limits.md): pass@1, sampling and error bars.
   - [Pass@k, Majority Vote, and Table 4](r1-pass-at-k-voting-and-table-4.md): what the results show.
   - [Two Failed Ideas, and the Limits of R1](r1-failed-ideas-and-limits.md): process rewards and tree search.
8. **GRPO from scratch on a pretrained model**: the whole method in one short Python package.
   - [The Prompt, the Rewards, the Samples](part-8-train-a-reasoner-from-scratch.md): from a question to scored answers.
   - [GRPO as Code](r1-grpo-as-code.md): each equation, its line and its test.
   - [The Laptop Run](r1-the-laptop-run.md): what 122 steps of GRPO did to a small model.

**The maths is tested.** Each displayed equation on these pages has its source, the reason it matters, and a test in [our code](https://github.com/ishwar6/ishwar-books/tree/main/code/deepseek/eqs). If the signs are new to you, start with [the maths from zero](/writings/deepseek-10-the-maths-from-zero/).

## How to read the boxes

- A **teal "From the paper" box** shows the exact lines of the paper as a highlighted screenshot. Click the screenshot to see it at full size. Under it, **What it says** gives the main words of the paper. **What it means** then explains those lines, and what the authors mean but do not write. When the box shows a different paper, the box gives the name of that paper.
- A **yellow definition box** explains a technical word the first time it occurs. If you know the word, skip the box.
- The small **Paper §2.2** tag above a heading tells you which section of the paper you read.
- A **green "Key takeaways" box** ends each page with the facts to remember.

Code blocks show real code, and the output under a code block is what that code printed. The scripts are in [`code/papers/deepseek-r1`](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1).

We follow the first version of the paper (arXiv v1, 22 January 2025), the version most people read. A longer version came out later with the Nature article; where it adds a useful fact, the part says so.

## What you need to know first

You need to know what a language model does: it reads text and predicts the next token. Every other term is explained when it first occurs. The [Transformer series](/papers/transformer/) explains the model inside, and [DeepSeek, from the Ground Up](/writings/deepseek-1-every-model-and-what-is-open/) places R1 among DeepSeek's other models.
